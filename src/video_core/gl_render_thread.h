// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>

/// Prototype of a render thread for OpenGL (AZAHAR_GL_RENDER_THREAD=1): the thread that
/// decodes the emulated GPU's commands gets a context of its own, shared with the one of the
/// frontend, and everything the renderer has is made and used there. The thread of the
/// frontend only copies the finished image. Nothing here needs OpenGL or EGL headers.
namespace VideoCore::GlRenderThread {

/// Whether the environment asks for it
[[nodiscard]] bool Requested();

/// Thread of the frontend, its context current: takes note of the display and the context
/// the worker's context is to share with. False where that cannot be done (no EGL).
bool CaptureShareContext();

/// Worker thread: makes a context that shares with the one noted and makes it current
bool MakeWorkerCurrent();

/// Worker thread: lets go of the context and destroys it
void DestroyWorker();

/// Whether a worker context is in use: then OpenGL is the worker thread's alone
[[nodiscard]] bool Active();

/// A context that shares nothing with any other, made current on the calling thread: for a
/// thread that compiles programs and hands them on as binaries. (Two contexts that use the
/// same program at once crash this device's driver, so none is shared.) Null if there is no
/// frontend context to take the display and the configuration from, or the host refuses.
void* MakeLoneContextCurrent();

/// Called on the thread it is current on
void DestroyLoneContext(void* context);

/// Whether the caller may use the renderer's OpenGL objects: always, unless a worker
/// context is in use and this is another thread
[[nodiscard]] bool OnRenderThread();

/// How work gets to the worker thread from elsewhere, and waits for it to be done there
using Dispatcher = std::function<void(const std::function<void()>&)>;
void SetDispatcher(Dispatcher dispatcher);

/// Runs `work` where OpenGL may be used: here, or on the worker thread, waiting for it
void Run(const std::function<void()>& work);

/// For the log: calls that went to the worker thread from elsewhere since last asked
std::uint64_t TakeHops();

/// The thread itself. It serves one piece of work at a time, each waited for by the caller,
/// and one that is not waited for: the decoding loop.
class Host {
public:
    Host();
    ~Host();

    /// Runs `work` on the thread and returns when it is done
    void Run(const std::function<void()>& work);
    /// Has the thread run `work` and returns at once, see WaitPosted
    void Post(std::function<void()> work);
    /// Returns when what was given to Post has returned
    void WaitPosted();
    /// The thread itself, for who wants to hold it. Whoever takes it joins it, after Quit.
    std::thread TakeThread();
    void Quit();

private:
    void Loop();

    std::mutex mutex;
    std::condition_variable wake;
    std::condition_variable done;
    std::function<void()> work;
    bool has_work{};
    bool busy{};
    bool quit{};
    std::thread thread;
};

} // namespace VideoCore::GlRenderThread
