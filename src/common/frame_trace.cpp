// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>
#include "common/frame_trace.h"

#if defined(__linux__) && !defined(__ANDROID__)
#include <csignal>
#include <ctime>
#include <execinfo.h>
#include <sys/syscall.h>
#include <ucontext.h>
#include <unistd.h>
#define FRAME_TRACE_SAMPLER 1
#endif

// What the recompiler adds to (externals/dynarmic, address_space.cpp), which knows nothing of
// this project's headers
extern "C" {
std::atomic<std::uint64_t> azahar_trace_jit_ns{0};
std::atomic<std::uint64_t> azahar_trace_jit_count{0};
std::atomic<std::uint64_t> azahar_trace_jitinv_ns{0};
std::atomic<std::uint64_t> azahar_trace_jitinv_count{0};
}

namespace Common::FrameTrace {

namespace {

constexpr std::array<const char*, static_cast<std::size_t>(Cat::Count)> NAMES{
    "jit",      "jitinv",   "fileread", "cro",        "waitgpu",   "waitvbl",
    "glbusy",   "progbin",  "proglink", "progpreload", "texup",    "texdown",  "handover",
};

std::FILE* OpenFromEnv(const char* name) {
    const char* const path = std::getenv(name);
    if (path == nullptr || path[0] == '\0') {
        return nullptr;
    }
    return std::fopen(path, "w");
}

std::FILE* const trace_file = OpenFromEnv("AZAHAR_FRAME_TRACE");
std::FILE* const profile_file = OpenFromEnv("AZAHAR_PROFILE");
std::mutex file_mutex;

double EnvNumber(const char* name, double otherwise) {
    const char* const value = std::getenv(name);
    return value != nullptr && value[0] != '\0' ? std::atof(value) : otherwise;
}

const double slow_ms = EnvNumber("AZAHAR_FRAME_TRACE_MS", 20.0);
const double profile_ms = EnvNumber("AZAHAR_PROFILE_MS", 40.0);
constexpr double TAIL_AFTER_MS = 50.0;
constexpr u32 TAIL_FRAMES = 120;

std::atomic<u32> frame_number{0};
u32 tail_left = 0;
std::chrono::steady_clock::time_point frame_start;
const std::chrono::steady_clock::time_point trace_start = std::chrono::steady_clock::now();
u64 frame_cpu_start = 0;

u64 ThreadCpuNanoseconds() {
#if defined(__linux__)
    timespec now{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now);
    return static_cast<u64>(now.tv_sec) * 1'000'000'000ull + static_cast<u64>(now.tv_nsec);
#else
    return 0;
#endif
}

#ifdef FRAME_TRACE_SAMPLER
constexpr int MAX_DEPTH = 20;
struct Sample {
    u32 frame;
    u32 depth;
    void* pcs[MAX_DEPTH];
};
struct ThreadSampler {
    timer_t timer{};
    bool has_timer{};
    bool unwind{};
    char kind{};
    std::vector<Sample> samples;
    std::atomic<u32> count{0};
    std::atomic<bool> armed{false};
};
thread_local ThreadSampler* thread_sampler = nullptr;

void OnSample(int, siginfo_t*, void* context) {
    ThreadSampler* const sampler = thread_sampler;
    if (sampler == nullptr || !sampler->armed.load(std::memory_order_relaxed)) {
        return;
    }
    const u32 index = sampler->count.load(std::memory_order_relaxed);
    if (index >= sampler->samples.size()) {
        return;
    }
    Sample& sample = sampler->samples[index];
    sample.frame = frame_number.load(std::memory_order_relaxed);
    void* pc = nullptr;
    void* lr = nullptr;
#if defined(__aarch64__)
    const auto* const uc = static_cast<const ucontext_t*>(context);
    pc = reinterpret_cast<void*>(uc->uc_mcontext.pc);
    lr = reinterpret_cast<void*>(uc->uc_mcontext.regs[30]);
#elif defined(__x86_64__)
    const auto* const uc = static_cast<const ucontext_t*>(context);
    pc = reinterpret_cast<void*>(uc->uc_mcontext.gregs[REG_RIP]);
#endif
    // The stack is only walked where the region asks for it (the thread that draws, in the
    // driver): walked from recompiled guest code the unwinder never came back, the emulation
    // thread spun in it for good
    void* stack[MAX_DEPTH + 4];
    const int found = sampler->unwind ? backtrace(stack, MAX_DEPTH + 4) : 0;
    // (The handler and the kernel's way back come first; what was interrupted follows)
    int from = found;
    for (int i = 0; i < found; i++) {
        if (stack[i] == pc) {
            from = i;
            break;
        }
    }
    u32 depth = 0;
    if (from == found) {
        // Not found by the unwinder (recompiled code): the place itself and where it would
        // return to
        sample.pcs[depth++] = pc;
        if (lr != nullptr) {
            sample.pcs[depth++] = lr;
        }
    } else {
        for (int i = from; i < found && depth < MAX_DEPTH; i++) {
            sample.pcs[depth++] = stack[i];
        }
    }
    sample.depth = depth;
    sampler->count.store(index + 1, std::memory_order_relaxed);
}

ThreadSampler* SamplerOfThread(char kind, std::size_t room) {
    if (thread_sampler != nullptr) {
        return thread_sampler;
    }
    static std::once_flag installed;
    std::call_once(installed, [] {
        // (The unwinder is loaded with the first call, which may allocate)
        void* warm[4];
        backtrace(warm, 4);
        struct sigaction action {};
        action.sa_sigaction = OnSample;
        action.sa_flags = SA_SIGINFO | SA_RESTART;
        sigemptyset(&action.sa_mask);
        sigaction(SIGPROF, &action, nullptr);
    });
    auto* const sampler = new ThreadSampler;
    sampler->kind = kind;
    sampler->samples.resize(room);
    sigevent event{};
    event.sigev_notify = SIGEV_THREAD_ID;
    event.sigev_signo = SIGPROF;
#ifndef sigev_notify_thread_id
#define sigev_notify_thread_id _sigev_un._tid
#endif
    event.sigev_notify_thread_id = static_cast<pid_t>(syscall(SYS_gettid));
    sampler->has_timer = timer_create(CLOCK_MONOTONIC, &event, &sampler->timer) == 0;
    thread_sampler = sampler;
    return sampler;
}

void Arm(ThreadSampler& sampler, bool on) {
    if (!sampler.has_timer) {
        return;
    }
    sampler.armed.store(on, std::memory_order_relaxed);
    itimerspec spec{};
    if (on) {
        spec.it_interval.tv_nsec = 1'000'000;
        spec.it_value.tv_nsec = 1'000'000;
    }
    timer_settime(sampler.timer, 0, &spec, nullptr);
}

void WriteMaps() {
    const char* const path = std::getenv("AZAHAR_PROFILE");
    if (path == nullptr) {
        return;
    }
    std::FILE* const in = std::fopen("/proc/self/maps", "r");
    std::FILE* const out = std::fopen((std::string{path} + ".maps").c_str(), "w");
    if (in != nullptr && out != nullptr) {
        char line[512];
        while (std::fgets(line, sizeof(line), in) != nullptr) {
            // (Only what can hold code)
            if (std::strstr(line, " r-xp ") != nullptr || std::strstr(line, " rwxp ") != nullptr) {
                std::fputs(line, out);
            }
        }
    }
    if (in != nullptr) {
        std::fclose(in);
    }
    if (out != nullptr) {
        std::fclose(out);
    }
}

/// The sampler's samples to the file, and the sampler empty again. Not while it is armed.
void WriteSamples(ThreadSampler& sampler, double frame_ms) {
    const u32 count = sampler.count.exchange(0, std::memory_order_relaxed);
    if (count == 0 || profile_file == nullptr) {
        return;
    }
    std::scoped_lock lock{file_mutex};
    static bool maps_written = false;
    if (!maps_written) {
        maps_written = true;
        WriteMaps();
    }
    std::fprintf(profile_file, "R %c %u %.1f %u\n", sampler.kind,
                 frame_number.load(std::memory_order_relaxed), frame_ms, count);
    for (u32 i = 0; i < count; i++) {
        const Sample& sample = sampler.samples[i];
        std::fprintf(profile_file, "S %c %u", sampler.kind, sample.frame);
        for (u32 d = 0; d < sample.depth; d++) {
            std::fprintf(profile_file, " %lx", reinterpret_cast<unsigned long>(sample.pcs[d]));
        }
        std::fputc('\n', profile_file);
    }
    std::fflush(profile_file);
}
#endif

} // Anonymous namespace

namespace Detail {
bool tracing = trace_file != nullptr;
bool profiling = profile_file != nullptr;
std::atomic<u64> nanoseconds[static_cast<std::size_t>(Cat::Count)]{};
std::atomic<u32> times[static_cast<std::size_t>(Cat::Count)]{};

void BeginRegion() {
#ifdef FRAME_TRACE_SAMPLER
    ThreadSampler* const sampler = SamplerOfThread('g', 4096);
    sampler->unwind = true;
    Arm(*sampler, true);
#endif
}

void EndRegion() {
#ifdef FRAME_TRACE_SAMPLER
    ThreadSampler* const sampler = thread_sampler;
    if (sampler == nullptr) {
        return;
    }
    Arm(*sampler, false);
    if (sampler->count.load(std::memory_order_relaxed) >= 64) {
        WriteSamples(*sampler, 0.0);
    }
#endif
}
} // namespace Detail

void BeginFrame() {
    if (!Detail::tracing && !Detail::profiling) [[likely]] {
        return;
    }
    frame_start = std::chrono::steady_clock::now();
    frame_cpu_start = ThreadCpuNanoseconds();
#ifdef FRAME_TRACE_SAMPLER
    if (Detail::profiling) {
        ThreadSampler* const sampler = SamplerOfThread('e', 2048);
        sampler->count.store(0, std::memory_order_relaxed);
        Arm(*sampler, true);
    }
#endif
}

void EndFrame() {
    if (!Detail::tracing && !Detail::profiling) [[likely]] {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    const double run_ms = std::chrono::duration<double, std::milli>(now - frame_start).count();
    const double cpu_ms = static_cast<double>(ThreadCpuNanoseconds() - frame_cpu_start) / 1e6;
    const u32 frame = frame_number.fetch_add(1, std::memory_order_relaxed);
#ifdef FRAME_TRACE_SAMPLER
    if (Detail::profiling && thread_sampler != nullptr) {
        Arm(*thread_sampler, false);
        if (run_ms >= profile_ms) {
            WriteSamples(*thread_sampler, run_ms);
        }
    }
#endif
    if (!Detail::tracing) {
        return;
    }
    Add(Cat::Jit, azahar_trace_jit_ns.exchange(0, std::memory_order_relaxed),
        static_cast<u32>(azahar_trace_jit_count.exchange(0, std::memory_order_relaxed)));
    Add(Cat::JitInvalidate, azahar_trace_jitinv_ns.exchange(0, std::memory_order_relaxed),
        static_cast<u32>(azahar_trace_jitinv_count.exchange(0, std::memory_order_relaxed)));
    std::array<u64, static_cast<std::size_t>(Cat::Count)> ns;
    std::array<u32, static_cast<std::size_t>(Cat::Count)> n;
    for (std::size_t i = 0; i < ns.size(); i++) {
        ns[i] = Detail::nanoseconds[i].exchange(0, std::memory_order_relaxed);
        n[i] = Detail::times[i].exchange(0, std::memory_order_relaxed);
    }
    const bool slow = run_ms >= slow_ms;
    if (run_ms >= TAIL_AFTER_MS) {
        tail_left = TAIL_FRAMES;
    } else if (tail_left != 0) {
        tail_left--;
    }
    if (!slow && tail_left == 0) {
        return;
    }
    std::scoped_lock lock{file_mutex};
    std::fprintf(trace_file, "F %u t %.3f run %.2f cpu %.2f", frame,
                 std::chrono::duration<double>(now - trace_start).count(), run_ms, cpu_ms);
    for (std::size_t i = 0; i < ns.size(); i++) {
        if (ns[i] != 0 || n[i] != 0) {
            std::fprintf(trace_file, " %s %.2f/%u", NAMES[i], static_cast<double>(ns[i]) / 1e6,
                         n[i]);
        }
    }
    std::fputc('\n', trace_file);
    std::fflush(trace_file);
}

void Note(const char* text) {
    if (!Detail::tracing) {
        return;
    }
    std::scoped_lock lock{file_mutex};
    std::fprintf(trace_file, "N %u t %.3f %s\n", frame_number.load(std::memory_order_relaxed),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - trace_start)
                     .count(),
                 text);
    std::fflush(trace_file);
}

} // namespace Common::FrameTrace
