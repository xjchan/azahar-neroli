// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include "common/logging/log.h"
#include "common/thread.h"
#include "video_core/gl_render_thread.h"

#if defined(__linux__) && !defined(__ANDROID__)
#include <dlfcn.h>
#define GL_RENDER_THREAD_EGL 1
#endif

namespace VideoCore::GlRenderThread {

namespace {

#ifdef GL_RENDER_THREAD_EGL
// What of EGL is needed, by its numbers: the core has no EGL headers
using EglDisplay = void*;
using EglContext = void*;
using EglSurface = void*;
using EglConfig = void*;
constexpr int EGL_NONE_ = 0x3038;
constexpr int EGL_CONFIG_ID_ = 0x3028;
constexpr int EGL_CONTEXT_MAJOR_ = 0x3098;
constexpr int EGL_CONTEXT_MINOR_ = 0x30FB;
constexpr int EGL_WIDTH_ = 0x3057;
constexpr int EGL_HEIGHT_ = 0x3056;

struct Egl {
    EglDisplay (*GetCurrentDisplay)();
    EglContext (*GetCurrentContext)();
    unsigned (*QueryContext)(EglDisplay, EglContext, int, int*);
    unsigned (*ChooseConfig)(EglDisplay, const int*, EglConfig*, int, int*);
    EglContext (*CreateContext)(EglDisplay, EglConfig, EglContext, const int*);
    unsigned (*DestroyContext)(EglDisplay, EglContext);
    EglSurface (*CreatePbufferSurface)(EglDisplay, EglConfig, const int*);
    unsigned (*DestroySurface)(EglDisplay, EglSurface);
    unsigned (*MakeCurrent)(EglDisplay, EglSurface, EglSurface, EglContext);
    int (*GetError)();
    bool loaded{};

    bool Load() {
        if (loaded) {
            return true;
        }
        const auto get = [](auto& fn, const char* name) {
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(RTLD_DEFAULT, name));
            return fn != nullptr;
        };
        loaded = get(GetCurrentDisplay, "eglGetCurrentDisplay") &&
                 get(GetCurrentContext, "eglGetCurrentContext") &&
                 get(QueryContext, "eglQueryContext") && get(ChooseConfig, "eglChooseConfig") &&
                 get(CreateContext, "eglCreateContext") &&
                 get(DestroyContext, "eglDestroyContext") &&
                 get(CreatePbufferSurface, "eglCreatePbufferSurface") &&
                 get(DestroySurface, "eglDestroySurface") && get(MakeCurrent, "eglMakeCurrent") &&
                 get(GetError, "eglGetError");
        return loaded;
    }
};

Egl egl;
EglDisplay share_display{};
EglContext share_context{};
EglConfig share_config{};
int share_major{3};
EglContext worker_context{};
EglSurface worker_surface{};
/// (One compiler thread at a time)
// One small surface per compiler context (with several compiler threads, a surface can be current
// on one context only)
std::mutex lone_mutex;
std::unordered_map<EglContext, EglSurface> lone_surfaces;
#endif

std::atomic<bool> active{false};
std::atomic<std::thread::id> worker_id{};
std::atomic<std::uint64_t> hops{0};
Dispatcher dispatch;

} // Anonymous namespace

bool Requested() {
#ifdef GL_RENDER_THREAD_EGL
    static const bool requested = [] {
        const char* value = std::getenv("AZAHAR_GL_RENDER_THREAD");
        return value && value[0] != '\0' && value[0] != '0';
    }();
    return requested;
#else
    return false;
#endif
}

bool CaptureShareContext() {
#ifdef GL_RENDER_THREAD_EGL
    if (!egl.Load()) {
        LOG_ERROR(Render_OpenGL, "Render thread: EGL is not there to be asked");
        return false;
    }
    share_display = egl.GetCurrentDisplay();
    share_context = egl.GetCurrentContext();
    if (!share_display || !share_context) {
        LOG_ERROR(Render_OpenGL, "Render thread: the frontend's context is not an EGL context");
        return false;
    }
    int config_id = 0;
    share_config = nullptr;
    if (egl.QueryContext(share_display, share_context, EGL_CONFIG_ID_, &config_id) &&
        config_id != 0) {
        const int attributes[] = {EGL_CONFIG_ID_, config_id, EGL_NONE_};
        int count = 0;
        EglConfig config{};
        if (egl.ChooseConfig(share_display, attributes, &config, 1, &count) && count == 1) {
            share_config = config;
        }
    }
    share_major = 3;
    egl.QueryContext(share_display, share_context, EGL_CONTEXT_MAJOR_, &share_major);
    LOG_INFO(Render_OpenGL, "Render thread: sharing with the frontend's context (config {}, ES {})",
             config_id, share_major);
    return true;
#else
    return false;
#endif
}

bool MakeWorkerCurrent() {
#ifdef GL_RENDER_THREAD_EGL
    if (!share_context) {
        return false;
    }
    if (!worker_context) {
        const int with_minor[] = {EGL_CONTEXT_MAJOR_, share_major, EGL_CONTEXT_MINOR_, 1,
                                  EGL_NONE_};
        const int major_only[] = {EGL_CONTEXT_MAJOR_, share_major, EGL_NONE_};
        worker_context = egl.CreateContext(share_display, share_config, share_context,
                                           share_major >= 3 ? with_minor : major_only);
        if (!worker_context) {
            worker_context =
                egl.CreateContext(share_display, share_config, share_context, major_only);
        }
        if (!worker_context) {
            LOG_ERROR(Render_OpenGL, "Render thread: no shared context, EGL error {:#x}",
                      egl.GetError());
            return false;
        }
    }
    // Without a surface where that goes, with a small one otherwise: nothing is drawn to it
    if (!egl.MakeCurrent(share_display, nullptr, nullptr, worker_context)) {
        if (share_config && !worker_surface) {
            const int attributes[] = {EGL_WIDTH_, 16, EGL_HEIGHT_, 16, EGL_NONE_};
            worker_surface = egl.CreatePbufferSurface(share_display, share_config, attributes);
        }
        if (!worker_surface ||
            !egl.MakeCurrent(share_display, worker_surface, worker_surface, worker_context)) {
            LOG_ERROR(Render_OpenGL, "Render thread: context cannot be made current, EGL error "
                                     "{:#x}",
                      egl.GetError());
            egl.DestroyContext(share_display, worker_context);
            worker_context = nullptr;
            return false;
        }
    }
    worker_id.store(std::this_thread::get_id());
    active.store(true);
    LOG_INFO(Render_OpenGL, "Render thread: OpenGL is used on a thread of its own");
    return true;
#else
    return false;
#endif
}

void DestroyWorker() {
#ifdef GL_RENDER_THREAD_EGL
    if (!worker_context) {
        return;
    }
    egl.MakeCurrent(share_display, nullptr, nullptr, nullptr);
    if (worker_surface) {
        egl.DestroySurface(share_display, worker_surface);
        worker_surface = nullptr;
    }
    egl.DestroyContext(share_display, worker_context);
    worker_context = nullptr;
    active.store(false);
    worker_id.store(std::thread::id{});
#endif
}

void* MakeLoneContextCurrent() {
#ifdef GL_RENDER_THREAD_EGL
    if (!share_context || !egl.loaded) {
        return nullptr;
    }
    const int with_minor[] = {EGL_CONTEXT_MAJOR_, share_major, EGL_CONTEXT_MINOR_, 1, EGL_NONE_};
    const int major_only[] = {EGL_CONTEXT_MAJOR_, share_major, EGL_NONE_};
    EglContext context = egl.CreateContext(share_display, share_config, nullptr,
                                           share_major >= 3 ? with_minor : major_only);
    if (!context) {
        context = egl.CreateContext(share_display, share_config, nullptr, major_only);
    }
    if (!context) {
        LOG_ERROR(Render_OpenGL, "Compiler thread: no context, EGL error {:#x}", egl.GetError());
        return nullptr;
    }
    if (!egl.MakeCurrent(share_display, nullptr, nullptr, context)) {
        EglSurface lone_surface{};
        if (share_config) {
            const int attributes[] = {EGL_WIDTH_, 16, EGL_HEIGHT_, 16, EGL_NONE_};
            lone_surface = egl.CreatePbufferSurface(share_display, share_config, attributes);
        }
        if (lone_surface) {
            std::scoped_lock lock{lone_mutex};
            lone_surfaces[context] = lone_surface;
        }
        if (!lone_surface ||
            !egl.MakeCurrent(share_display, lone_surface, lone_surface, context)) {
            if (lone_surface) {
                std::scoped_lock lock{lone_mutex};
                lone_surfaces.erase(context);
                egl.DestroySurface(share_display, lone_surface);
            }
            LOG_ERROR(Render_OpenGL, "Compiler thread: context cannot be made current, EGL "
                                     "error {:#x}",
                      egl.GetError());
            egl.DestroyContext(share_display, context);
            return nullptr;
        }
    }
    return context;
#else
    return nullptr;
#endif
}

void DestroyLoneContext(void* context) {
#ifdef GL_RENDER_THREAD_EGL
    if (!context) {
        return;
    }
    egl.MakeCurrent(share_display, nullptr, nullptr, nullptr);
    {
        std::scoped_lock lock{lone_mutex};
        if (const auto it = lone_surfaces.find(context); it != lone_surfaces.end()) {
            egl.DestroySurface(share_display, it->second);
            lone_surfaces.erase(it);
        }
    }
    egl.DestroyContext(share_display, context);
#endif
}

bool Active() {
    return active.load(std::memory_order_relaxed);
}

bool OnRenderThread() {
    return !active.load(std::memory_order_relaxed) ||
           worker_id.load(std::memory_order_relaxed) == std::this_thread::get_id();
}

void SetDispatcher(Dispatcher dispatcher) {
    dispatch = std::move(dispatcher);
}

void Run(const std::function<void()>& work) {
    if (OnRenderThread() || !dispatch) {
        work();
        return;
    }
    hops.fetch_add(1, std::memory_order_relaxed);
    dispatch(work);
}

std::uint64_t TakeHops() {
    return hops.exchange(0, std::memory_order_relaxed);
}

Host::Host() : thread{[this] { Loop(); }} {}

Host::~Host() {
    if (thread.joinable()) {
        Quit();
        thread.join();
    }
}

void Host::Loop() {
    Common::SetCurrentThreadName("GpuDecoder");
    std::unique_lock lock{mutex};
    while (true) {
        wake.wait(lock, [this] { return has_work || quit; });
        if (!has_work) {
            return;
        }
        std::function<void()> now = std::move(work);
        work = nullptr;
        has_work = false;
        lock.unlock();
        now();
        lock.lock();
        busy = false;
        done.notify_all();
    }
}

void Host::Run(const std::function<void()>& work_) {
    std::unique_lock lock{mutex};
    done.wait(lock, [this] { return !busy; });
    work = work_;
    has_work = true;
    busy = true;
    wake.notify_one();
    done.wait(lock, [this] { return !busy; });
}

void Host::Post(std::function<void()> work_) {
    std::unique_lock lock{mutex};
    done.wait(lock, [this] { return !busy; });
    work = std::move(work_);
    has_work = true;
    busy = true;
    wake.notify_one();
}

void Host::WaitPosted() {
    std::unique_lock lock{mutex};
    done.wait(lock, [this] { return !busy; });
}

std::thread Host::TakeThread() {
    return std::move(thread);
}

void Host::Quit() {
    {
        std::scoped_lock lock{mutex};
        quit = true;
    }
    wake.notify_all();
}

} // namespace VideoCore::GlRenderThread
