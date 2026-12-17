// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

// What a slow frame was spent on, for the libretro core.
//
// AZAHAR_FRAME_TRACE=<file> writes a line for every retro_run that took AZAHAR_FRAME_TRACE_MS
// (20) or longer, and for the two seconds after one of 50 ms: how long it took, how much of
// that the emulation thread was on the processor, and what the places below added up to in it.
// The OpenGL thread's own work is counted as it comes, so it is that of the same stretch of
// time and not of the same frame.
//
// AZAHAR_PROFILE=<file> samples the emulation thread a thousand times a second while a frame
// runs, and the thread that draws while it makes a program; the call stacks of the slow frames
// (and of all program making) go to the file, as addresses, with the process's map beside it
// (<file>.maps). tests/cs/symbolize.py names them.
//
// Without either this costs a load and a branch where a scope is.

#include <atomic>
#include <chrono>
#include "common/common_types.h"

namespace Common::FrameTrace {

enum class Cat : u8 {
    Jit,           ///< Guest code translated because it was run
    JitInvalidate, ///< Translated code thrown out
    FileRead,      ///< Reads of host files
    Cro,           ///< Loading, linking and unloading the game's modules
    WaitGpu,       ///< The emulation thread waiting for the thread that draws
    WaitVBlank,    ///< The same at a VBlank, for the image
    GlBusy,        ///< The thread that draws at work
    ProgBinary,    ///< Programs made of their binaries
    ProgLink,      ///< Programs compiled and linked
    ProgPreload,   ///< Programs made ahead of their first draw
    TexUpload,     ///< Textures decoded and uploaded
    TexDownload,   ///< Surfaces read back
    HandOver,      ///< Emulation thread: arming and copying pages as a command is handed over
    Count,
};

namespace Detail {
extern bool tracing;
extern bool profiling;
extern std::atomic<u64> nanoseconds[static_cast<std::size_t>(Cat::Count)];
extern std::atomic<u32> times[static_cast<std::size_t>(Cat::Count)];
} // namespace Detail

inline bool Enabled() {
    return Detail::tracing;
}

inline void Add(Cat cat, u64 nanoseconds, u32 times = 1) {
    if (Detail::tracing) [[unlikely]] {
        Detail::nanoseconds[static_cast<std::size_t>(cat)].fetch_add(nanoseconds,
                                                                     std::memory_order_relaxed);
        Detail::times[static_cast<std::size_t>(cat)].fetch_add(times, std::memory_order_relaxed);
    }
}

class [[nodiscard]] Scope {
public:
    explicit Scope(Cat cat_) : cat{cat_} {
        if (Detail::tracing) [[unlikely]] {
            start = std::chrono::steady_clock::now();
        }
    }
    ~Scope() {
        if (Detail::tracing) [[unlikely]] {
            Add(cat, static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now() - start)
                                          .count()));
        }
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    std::chrono::steady_clock::time_point start;
    Cat cat;
};

/// Around a retro_run, on the emulation thread
void BeginFrame();
void EndFrame();

/// A line of its own in the trace, for what happens once in a while
void Note(const char* text);

namespace Detail {
void BeginRegion();
void EndRegion();
} // namespace Detail

/// Samples the calling thread until the scope ends (AZAHAR_PROFILE)
class [[nodiscard]] ProfileRegion {
public:
    ProfileRegion() {
        if (Detail::profiling) [[unlikely]] {
            Detail::BeginRegion();
        }
    }
    ~ProfileRegion() {
        if (Detail::profiling) [[unlikely]] {
            Detail::EndRegion();
        }
    }
    ProfileRegion(const ProfileRegion&) = delete;
    ProfileRegion& operator=(const ProfileRegion&) = delete;
};

} // namespace Common::FrameTrace
