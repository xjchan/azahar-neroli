// Copyright 2022 Citra Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <string>
#include <fmt/format.h>
#include "common/alignment.h"
#include "common/assert.h"
#include "common/logging/log.h"
#include "common/microprofile.h"
#include "video_core/renderer_opengl/gl_driver.h"
#include "video_core/renderer_opengl/gl_stream_buffer.h"
#include "video_core/renderer_opengl/gl_present_skip.h"

MICROPROFILE_DEFINE(OpenGL_StreamBuffer, "OpenGL", "Stream Buffer Orphaning",
                    MP_RGB(128, 128, 192));

namespace OpenGL {

namespace {

bool EnvIs1(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && value[0] == '1' && value[1] == '\0';
}

using Clock = std::chrono::steady_clock;

// Everything below is used by the one thread that owns the renderer's OpenGL objects.

/// PEEL_GL_STREAM_STATS=1
struct StreamStats {
    bool in_use = false;
    const char* name = "";
    long long size = 0;
    unsigned long long bytes = 0;
    unsigned long long maps = 0;
    unsigned long long wraps = 0;   // whole-buffer re-maps, or changes of segment
    unsigned long long blocked = 0; // of those, how many had to wait for the GPU
    unsigned long long drains = 0;  // waits for all the GPU work recorded so far (an old-style
                                    // re-map with INVALIDATE, or a ring that ran out in a frame)
    unsigned long long wrap_ns = 0;
    // Segment fences of earlier frames (PEEL_GL_STREAM_RING): looked at with glClientWaitSync
    // (the drains included), passed over as known done (PEEL_GL_RING_FENCE_SKIP=1), and the
    // time spent in those glClientWaitSync calls
    unsigned long long fence_waits = 0;
    unsigned long long fence_skips = 0;
    unsigned long long fence_wait_ns = 0;
};
// Room for every stream buffer of two rasterizers at once (a savestate load makes a new one);
// a slot is given back when its buffer goes
std::array<StreamStats, 16> stream_stats{};
unsigned stream_stats_frames = 0;
bool StatsOn() {
    static const bool on = EnvIs1("PEEL_GL_STREAM_STATS");
    return on;
}

/// Fences at the ends of the last frames, for PEEL_GL_STREAM_RING
struct FrameFence {
    u64 frame = 0;
    GLsync fence = nullptr;
};
constexpr std::size_t FRAME_FENCES = 8;
std::array<FrameFence, FRAME_FENCES> frame_fences{};
u64 current_frame = 0;
int ring_buffers = 0;

/// PEEL_GL_RING_FENCE_SKIP=1: the ring remembers how far the GPU is known to be done, so that a
/// segment left in a frame already known done is taken again without asking GL. With Mesa's
/// glthread every glClientWaitSync (as glGetSynciv and glIsSync) first waits until the GL
/// thread has run everything queued so far, so a check of a fence long signaled still stops
/// the thread that records the draws in the middle of a frame. Nothing new is waited for:
/// a frame counts as done only once a fence at its end (or after it) was seen signaled by
/// glClientWaitSync, and a fence is signaled only once every command before it in its context
/// is complete, so all the frames before it are done as well.
bool RingFenceSkip() {
    static const bool on = EnvIs1("PEEL_GL_RING_FENCE_SKIP");
    return on;
}
/// Every frame before this one is known done by the GPU (PEEL_GL_RING_FENCE_SKIP=1)
u64 frames_done = 0;
/// PEEL_GL_STREAM_STATS=1: fences looked at in NoteFrame for frames_done
unsigned long long frame_end_polls = 0;

void NoteFramesDone(u64 frames) {
    if (frames > frames_done) {
        frames_done = frames;
    }
}

bool Signaled(GLenum result) {
    return result == GL_ALREADY_SIGNALED || result == GL_CONDITION_SATISFIED;
}

/// True when the wait had to block
bool WaitFence(GLsync fence) {
    GLenum result = glClientWaitSync(fence, 0, 0);
    if (result != GL_TIMEOUT_EXPIRED) {
        if (result == GL_WAIT_FAILED) {
            glFinish();
        }
        return false;
    }
    do {
        result = glClientWaitSync(fence, GL_SYNC_FLUSH_COMMANDS_BIT, 1'000'000'000);
    } while (result == GL_TIMEOUT_EXPIRED);
    if (result == GL_WAIT_FAILED) {
        // Never hand out memory the GPU may still read
        glFinish();
    }
    return true;
}

const char* TargetName(GLenum target) {
    switch (target) {
    case GL_ARRAY_BUFFER:
        return "vertex";
    case GL_ELEMENT_ARRAY_BUFFER:
        return "index";
    case GL_UNIFORM_BUFFER:
        return "uniform";
    case GL_TEXTURE_BUFFER:
        return "texbuf";
    default:
        return "other";
    }
}

} // Anonymous namespace

OGLStreamBuffer::OGLStreamBuffer(Driver& driver, GLenum target, GLsizeiptr size,
                                 bool prefer_coherent, const char* label)
    : gl_target(target), buffer_size(size) {
    left_in_frame.fill(NEVER);
    gl_buffer.Create();
    glBindBuffer(gl_target, gl_buffer.handle);

    GLsizeiptr allocate_size = size;
    if (driver.HasBug(DriverBug::VertexArrayOutOfBound) && target == GL_ARRAY_BUFFER) {
        allocate_size *= 2;
    }

    // GLES: EXT_buffer_storage (same enums/semantics as ARB) also allows persistent mapping.
    // Without it every Map/Unmap goes through glMapBufferRange, which is costly on Panfrost.
    if (GLAD_GL_ARB_buffer_storage || (GLAD_GL_EXT_buffer_storage && glBufferStorageEXT)) {
        persistent = true;
        // GLES (Panfrost): a coherent mapping saves a glFlushMappedBufferRange on every Unmap
        // (vertex, index and uniform data: 2-3 per draw). AZAHAR_NONCOHERENT=1 restores the old.
        coherent = prefer_coherent || (!GLAD_GL_ARB_buffer_storage && !std::getenv("AZAHAR_NONCOHERENT"));
        GLbitfield flags =
            GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | (coherent ? GL_MAP_COHERENT_BIT : 0);
        if (GLAD_GL_ARB_buffer_storage && glBufferStorage) {
            glBufferStorage(gl_target, allocate_size, nullptr, flags);
        } else {
            glBufferStorageEXT(gl_target, allocate_size, nullptr, flags);
        }
        mapped_ptr = static_cast<u8*>(glMapBufferRange(
            gl_target, 0, buffer_size, flags | (coherent ? 0 : GL_MAP_FLUSH_EXPLICIT_BIT)));
        // Segments of a multiple of 256 bytes: the start of each keeps every power-of-two
        // alignment asked for here (the uniform offset alignment included)
        segment_size = (buffer_size / SEGMENTS) & ~static_cast<GLsizeiptr>(255);
        ring = mapped_ptr != nullptr && segment_size > 0 && EnvIs1("PEEL_GL_STREAM_RING") &&
               glFenceSync && glClientWaitSync && glDeleteSync;
    } else {
        glBufferData(gl_target, allocate_size, nullptr, GL_STREAM_DRAW);
    }
    const char* name = label ? label : TargetName(target);
    if (StatsOn()) {
        for (std::size_t i = 0; i < stream_stats.size(); i++) {
            if (!stream_stats[i].in_use) {
                stats_slot = static_cast<int>(i);
                stream_stats[i] = StreamStats{};
                stream_stats[i].in_use = true;
                stream_stats[i].name = name;
                stream_stats[i].size = static_cast<long long>(size);
                break;
            }
        }
    }
    if (ring) {
        ++ring_buffers;
        LOG_INFO(Render_OpenGL, "Stream buffer {} ({} KiB): a ring of {} segments of {} KiB",
                 name, size / 1024, SEGMENTS, segment_size / 1024);
    }
}

OGLStreamBuffer::~OGLStreamBuffer() {
    if (stats_slot >= 0) {
        stream_stats[stats_slot].in_use = false;
    }
    if (ring && --ring_buffers == 0) {
        for (FrameFence& entry : frame_fences) {
            if (entry.fence) {
                glDeleteSync(entry.fence);
                entry.fence = nullptr;
            }
        }
    }
    if (persistent) {
        glBindBuffer(gl_target, gl_buffer.handle);
        glUnmapBuffer(gl_target);
    }
    gl_buffer.Release();
}

GLuint OGLStreamBuffer::GetHandle() const {
    return gl_buffer.handle;
}

GLsizeiptr OGLStreamBuffer::GetSize() const {
    return buffer_size;
}

void OGLStreamBuffer::NoteFrame() {
    if (ring_buffers > 0) {
        // The frame's work was just handed to the GPU (or is, with the frontend's swap right
        // after): this fence adds no submission of its own
        FrameFence& entry = frame_fences[current_frame % FRAME_FENCES];
        if (entry.fence) {
            // Eight frames ago: done long since, but a fence is never dropped unchecked
            WaitFence(entry.fence);
            glDeleteSync(entry.fence);
            if (RingFenceSkip()) {
                NoteFramesDone(entry.frame + 1);
            }
        }
        if (RingFenceSkip()) {
            // Right after the frame's own fence and flush (and the wait above): whatever was
            // queued for the GL thread has just been run, so these checks wait for nothing.
            // Oldest first, up to the first fence not signaled yet (they signal in order).
            const u64 oldest = current_frame >= FRAME_FENCES - 1 ? current_frame - (FRAME_FENCES - 1) : 0;
            for (u64 f = std::max(frames_done, oldest); f < current_frame; f++) {
                const FrameFence& older = frame_fences[f % FRAME_FENCES];
                if (!older.fence || older.frame != f) {
                    break;
                }
                frame_end_polls++;
                if (!Signaled(glClientWaitSync(older.fence, 0, 0))) {
                    break;
                }
                NoteFramesDone(f + 1);
            }
        }
        entry.frame = current_frame;
        entry.fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        if (!entry.fence) {
            glFinish();
        }
    }
    ++current_frame;

    if (!StatsOn()) {
        return;
    }
    constexpr unsigned FRAMES = 300;
    if (++stream_stats_frames < FRAMES) {
        return;
    }
    std::string text;
    for (StreamStats& s : stream_stats) {
        // (Every buffer there is, also one not written in these VBlanks)
        if (!s.in_use) {
            continue;
        }
        text += fmt::format("{}{} {} KiB: {:.1f} KiB, {:.1f} maps, {:.3f} wraps, {:.3f} blocked, "
                            "{:.3f} drains, {:.3f} ms in wraps, {:.3f} fence waits, "
                            "{:.3f} fence skips, {:.3f} ms in fence waits",
                            text.empty() ? "" : "; ", s.name, s.size / 1024,
                            static_cast<double>(s.bytes) / 1024.0 / FRAMES,
                            static_cast<double>(s.maps) / FRAMES,
                            static_cast<double>(s.wraps) / FRAMES,
                            static_cast<double>(s.blocked) / FRAMES,
                            static_cast<double>(s.drains) / FRAMES,
                            static_cast<double>(s.wrap_ns) / 1e6 / FRAMES,
                            static_cast<double>(s.fence_waits) / FRAMES,
                            static_cast<double>(s.fence_skips) / FRAMES,
                            static_cast<double>(s.fence_wait_ns) / 1e6 / FRAMES);
        const char* name = s.name;
        const long long size = s.size;
        s = StreamStats{};
        s.in_use = true;
        s.name = name;
        s.size = size;
    }
    if (RingFenceSkip()) {
        text += fmt::format("; ring fence skip: {:.3f} frame-end polls, {} frames known done of {}",
                            static_cast<double>(frame_end_polls) / FRAMES, frames_done,
                            current_frame);
        frame_end_polls = 0;
    }
    if (PresentSkip::SkipUnchanged() || PresentSkip::NoPreload()) {
        // (Taken and reset: the counts of the emulation thread's present come in as they are)
        auto& c = PresentSkip::counts;
        const auto take = [](std::atomic<u64>& n) {
            return static_cast<double>(n.exchange(0)) / FRAMES;
        };
        const double composes = take(c.composes), composes_skipped = take(c.composes_skipped);
        const double compose_kpx = take(c.compose_px_skipped) / 1000.0;
        const double presents = take(c.presents), repeated = take(c.presents_repeated);
        const double refused = take(c.repeats_refused);
        const double present_kpx = take(c.present_px_skipped) / 1000.0;
        const double clears_present = take(c.clears_present), clears_blit = take(c.clears_blit);
        const double clear_kpx = take(c.clear_px) / 1000.0;
        text += fmt::format("; present skip: {:.3f} composes, {:.3f} composes skipped ({:.1f} kpx), "
                            "{:.3f} presents, {:.3f} presents skipped as dupes ({:.1f} kpx), "
                            "{:.3f} dupes refused; no preload: {:.3f} present clears, {:.3f} blit "
                            "clears ({:.1f} kpx not loaded)",
                            composes, composes_skipped, compose_kpx, presents, repeated,
                            present_kpx, refused, clears_present, clears_blit, clear_kpx);
    }
    if (PresentSkip::index_check.on.load(std::memory_order_relaxed)) {
        auto& c = PresentSkip::index_check;
        text += fmt::format("; index check: {} indexed draws re-read, {} changed, {} outside the "
                            "range, {} index bytes (all so far: {} / {} / {})",
                            c.checked.exchange(0), c.changed.exchange(0), c.range_bad.exchange(0),
                            c.bytes.exchange(0),
                            c.total_checked.load(), c.total_changed.load(),
                            c.total_range_bad.load());
    }
    LOG_INFO(Render_OpenGL, "Stream buffers a vblank: {}", text);
    stream_stats_frames = 0;
}

bool OGLStreamBuffer::WaitSegment(int index) {
    const u64 frame = left_in_frame[index];
    if (frame == NEVER) {
        return false;
    }
    StreamStats* stats = stats_slot >= 0 ? &stream_stats[stats_slot] : nullptr;
    bool blocked = false;
    const bool skip = RingFenceSkip();
    if (frame < current_frame) {
        if (skip && frame < frames_done) {
            // The GPU is known to be done with that frame: no GL call at all
            if (stats) {
                stats->fence_skips++;
            }
            left_in_frame[index] = NEVER;
            return true;
        }
        // The fence at the end of that frame comes after every draw that read the segment
        const FrameFence& entry = frame_fences[frame % FRAME_FENCES];
        if (entry.fence && entry.frame == frame) {
            const auto start = stats ? Clock::now() : Clock::time_point{};
            blocked = WaitFence(entry.fence);
            if (stats) {
                stats->fence_waits++;
                stats->fence_wait_ns += static_cast<unsigned long long>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start)
                        .count());
            }
            if (skip) {
                // (Done now, or glFinish was called)
                NoteFramesDone(frame + 1);
            }
        }
        // (Not there any more: it was waited for when it made room for a newer one)
        left_in_frame[index] = NEVER;
    } else {
        // Left earlier in this same frame: the frame has gone through the whole ring. All
        // that is recorded so far is waited for once; after that no segment holds anything
        // the GPU still reads, so the rest of the frame goes on without another wait until
        // it has gone through the whole ring once more. At worst one wait for every buffer
        // size of data, as without the ring.
        const auto start = stats ? Clock::now() : Clock::time_point{};
        if (GLsync fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0)) {
            blocked = WaitFence(fence);
            glDeleteSync(fence);
        } else {
            glFinish();
            blocked = true;
        }
        if (stats) {
            stats->fence_waits++;
            stats->fence_wait_ns += static_cast<unsigned long long>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start)
                    .count());
        }
        if (skip) {
            // Everything recorded so far is done, the frames before this one with it
            NoteFramesDone(current_frame);
        }
        left_in_frame.fill(NEVER);
        window_drains++;
        if (stats) {
            stats->drains++;
            LOG_INFO(Render_OpenGL,
                     "Stream buffer {}: the whole ring used up in frame {} ({} KiB in it so far)",
                     stats->name, current_frame,
                     frame_bytes_frame == current_frame ? frame_bytes / 1024 : 0);
        }
    }
    if (blocked && stats) {
        stats->blocked++;
    }
    return true;
}

std::tuple<u8*, GLintptr, bool> OGLStreamBuffer::MapRing(GLsizeiptr size, GLintptr alignment) {
    const auto align = [alignment](GLintptr pos) {
        return alignment > 0 ? static_cast<GLintptr>(Common::AlignUp<std::size_t>(pos, alignment))
                             : pos;
    };
    // The segments in use now, run_first..segment, are one stretch of memory
    const GLintptr run_end = (segment + 1) * segment_size;
    GLintptr pos = align(std::max<GLintptr>(buffer_pos, run_first * segment_size));
    if (pos + size <= run_end) {
        buffer_pos = pos;
        return std::make_tuple(mapped_ptr + pos, pos, false);
    }

    const auto start = Clock::now();
    for (int i = run_first; i <= segment; i++) {
        left_in_frame[i] = current_frame;
    }
    // A chunk starts at the beginning of a segment and takes as many as it needs (more than
    // one only for a chunk larger than a segment, as with a small buffer): whatever stays
    // bound after the caller is told "invalidated" then lies in the segments taken here
    const auto segments_for = [&](int first) {
        const GLintptr begin = first * segment_size;
        return static_cast<int>((align(begin) - begin + size + segment_size - 1) / segment_size);
    };
    int first = segment + 1;
    int count = first < SEGMENTS ? segments_for(first) : SEGMENTS + 1;
    if (first + count > SEGMENTS) {
        first = 0;
        count = segments_for(0);
    }
    if (count > SEGMENTS) {
        // Nearly the whole buffer at once (not seen in practice): it is let go entirely
        left_in_frame.fill(current_frame);
        count = SEGMENTS;
    }
    for (int i = first; i < first + count; i++) {
        WaitSegment(i);
    }
    run_first = first;
    segment = first + count - 1;
    pos = align(first * segment_size);
    ASSERT(pos + size <= buffer_size);
    buffer_pos = pos;
    if (stats_slot >= 0) {
        stream_stats[stats_slot].wraps++;
        stream_stats[stats_slot].wrap_ns += static_cast<unsigned long long>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
    }
    return std::make_tuple(mapped_ptr + pos, pos, true);
}

std::tuple<u8*, GLintptr, bool> OGLStreamBuffer::Map(GLsizeiptr size, GLintptr alignment) {
    ASSERT_MSG(size <= buffer_size, "Requested size {} exceeds buffer size {}", size, buffer_size);
    ASSERT(alignment <= buffer_size);
    mapped_size = size;
    if (stats_slot >= 0) {
        stream_stats[stats_slot].maps++;
    }

    if (ring) {
        if (current_frame - window_start >= WINDOW_FRAMES) {
            ReviewRing();
        }
        // Where the buffer would be without the ring: how often it would have been re-mapped
        old_pos = alignment > 0 ? Common::AlignUp<std::size_t>(old_pos, alignment) : old_pos;
        if (old_pos + size > buffer_size) {
            old_pos = 0;
            window_old_wraps++;
        }
        if (!ring_given_up) {
            return MapRing(size, alignment);
        }
    }

    if (alignment > 0) {
        buffer_pos = Common::AlignUp<std::size_t>(buffer_pos, alignment);
    }

    bool invalidate = false;
    const auto start = Clock::now();
    if (buffer_pos + size > buffer_size) {
        buffer_pos = 0;
        invalidate = true;

        if (persistent) {
            glUnmapBuffer(gl_target);
        }
    }

    if (invalidate || !persistent) {
        MICROPROFILE_SCOPE(OpenGL_StreamBuffer);
        GLbitfield flags = GL_MAP_WRITE_BIT | (persistent ? GL_MAP_PERSISTENT_BIT : 0) |
                           (coherent ? GL_MAP_COHERENT_BIT : GL_MAP_FLUSH_EXPLICIT_BIT) |
                           (invalidate ? GL_MAP_INVALIDATE_BUFFER_BIT : GL_MAP_UNSYNCHRONIZED_BIT);
        mapped_ptr = static_cast<u8*>(
            glMapBufferRange(gl_target, buffer_pos, buffer_size - buffer_pos, flags));
        mapped_offset = buffer_pos;
    }
    window_drains += invalidate;
    if (invalidate && stats_slot >= 0) {
        stream_stats[stats_slot].wraps++;
        stream_stats[stats_slot].drains++;
        stream_stats[stats_slot].wrap_ns += static_cast<unsigned long long>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
    }

    return std::make_tuple(mapped_ptr + buffer_pos - mapped_offset, buffer_pos, invalidate);
}

void OGLStreamBuffer::Unmap(GLsizeiptr size) {
    ASSERT(size <= mapped_size);

    if (!coherent && size > 0) {
        glFlushMappedBufferRange(gl_target, buffer_pos - mapped_offset, size);
    }

    if (!persistent) {
        glUnmapBuffer(gl_target);
    }

    if (stats_slot >= 0) {
        stream_stats[stats_slot].bytes += static_cast<unsigned long long>(size);
    }
    window_bytes += static_cast<u64>(size);
    if (stats_slot >= 0) {
        if (frame_bytes_frame != current_frame) {
            frame_bytes_frame = current_frame;
            frame_bytes = 0;
        }
        frame_bytes += static_cast<u64>(size);
    }
    old_pos += size;
    buffer_pos += size;
}

void OGLStreamBuffer::ReviewRing() {
    const u64 frames = current_frame - window_start;
    const u64 size = static_cast<u64>(buffer_size);
    if (!ring_given_up) {
        // Waiting for the GPU more often than the buffer would have been re-mapped without the
        // ring (each re-map a wait as well), the ring is let go
        if (window_drains > window_old_wraps) {
            ring_given_up = true;
            // The next chunk re-maps the buffer as without the ring, and callers write anew
            // what they keep bound
            buffer_pos = buffer_size;
            LOG_INFO(Render_OpenGL,
                     "Stream buffer {}: {} waits for the GPU in {} frames for {} KiB of data, "
                     "back to re-mapping when full",
                     stats_slot >= 0 ? stream_stats[stats_slot].name : TargetName(gl_target),
                     window_drains, frames, window_bytes / 1024);
        }
    } else if (window_bytes * 2 <= frames * size) {
        // Half the buffer or less a frame: well within what the ring takes without waiting.
        // What the re-mapped buffer still holds may be read by the GPU work of this very frame,
        // so the first segment taken waits for all of it, once.
        ring_given_up = false;
        left_in_frame.fill(current_frame);
        run_first = segment = SEGMENTS - 1;
        buffer_pos = buffer_size;
        LOG_INFO(Render_OpenGL, "Stream buffer {}: {} KiB in {} frames, a ring again",
                 stats_slot >= 0 ? stream_stats[stats_slot].name : TargetName(gl_target),
                 window_bytes / 1024, frames);
    }
    window_start = current_frame;
    window_bytes = 0;
    window_drains = 0;
    window_old_wraps = 0;
}

} // namespace OpenGL
