// Copyright 2022 Citra Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <tuple>
#include "video_core/renderer_opengl/gl_resource_manager.h"

namespace OpenGL {

class Driver;

class OGLStreamBuffer : private NonCopyable {
public:
    /// label: the name in PEEL_GL_STREAM_STATS logs (the kind of buffer when not given)
    explicit OGLStreamBuffer(Driver& driver, GLenum target, GLsizeiptr size,
                             bool prefer_coherent = false, const char* label = nullptr);
    ~OGLStreamBuffer();

    GLuint GetHandle() const;
    GLsizeiptr GetSize() const;

    /*
     * Allocates a linear chunk of memory in the GPU buffer with at least "size" bytes
     * and the optional alignment requirement.
     * If the buffer is full, the whole buffer is reallocated which invalidates old chunks.
     * The return values are the pointer to the new chunk, the offset within the buffer,
     * and the invalidation flag for previous chunks.
     * The actual used size must be specified on unmapping the chunk.
     */
    std::tuple<u8*, GLintptr, bool> Map(GLsizeiptr size, GLintptr alignment = 0);

    void Unmap(GLsizeiptr size);

    /// Once a VBlank, where its image has been composed (the render thread) or drawn for the
    /// frontend's swap (no render thread): notes the end of a frame of GPU work for
    /// PEEL_GL_STREAM_RING (a fence that costs no extra submission, the work is flushed there
    /// anyway) and, with PEEL_GL_STREAM_STATS=1, logs what the stream buffers took every 300
    /// VBlanks.
    static void NoteFrame();

private:
    /// Eight: a frame can take up to seven eighths of a buffer without waiting (the segment
    /// it starts in may still be read by the frame before)
    static constexpr int SEGMENTS = 8;
    static constexpr u64 NEVER = ~u64{0};

    /// PEEL_GL_STREAM_RING=1: a persistently mapped buffer is used as a ring of segments.
    /// A segment is written again only once the GPU is done with the frame in which it was
    /// last left (the fence of that frame, made where the frame is flushed anyway), instead
    /// of re-mapping the whole buffer with INVALIDATE: for a persistent mapping that makes
    /// Panfrost flush and wait for every job using the buffer, so the GPU runs dry and the
    /// thread that records the next jobs waits with it. Callers are told "invalidated" at
    /// each change of segment, so that what stays bound (uniforms, lookup tables) is written
    /// anew in the new segment and nothing recorded later reads a segment once it is left.
    /// A chunk larger than a segment (a small buffer) takes several in a row. A frame that
    /// goes through the whole ring waits once for all the GPU work so far and then has the
    /// whole ring again, so it never waits more often than without the ring.
    std::tuple<u8*, GLintptr, bool> MapRing(GLsizeiptr size, GLintptr alignment);
    /// Waits until the GPU is done with a segment; true if it was in use at all
    bool WaitSegment(int segment);
    /// Every WINDOW_FRAMES: a ring that waited for the GPU more often than the buffer would
    /// have been re-mapped without it (a data-heavy game) goes back to re-mapping, and back
    /// to the ring once the data is down to half the buffer a frame
    void ReviewRing();
    static constexpr u64 WINDOW_FRAMES = 60;

    OGLBuffer gl_buffer;
    GLenum gl_target;

    bool coherent = false;
    bool persistent = false;
    bool ring = false;

    GLintptr buffer_pos = 0;
    GLsizeiptr buffer_size = 0;
    GLintptr mapped_offset = 0;
    GLsizeiptr mapped_size = 0;
    u8* mapped_ptr = nullptr;

    GLsizeiptr segment_size = 0;
    /// The segments in use: run_first..segment
    int run_first = 0;
    int segment = 0;
    /// The frame in which each segment was last left, NEVER for one not in use
    std::array<u64, SEGMENTS> left_in_frame{};

    bool ring_given_up = false;
    u64 window_start = 0;
    u64 window_bytes = 0;
    u64 window_drains = 0;
    u64 window_old_wraps = 0;
    /// Where buffer_pos would be without the ring
    GLintptr old_pos = 0;
    /// PEEL_GL_STREAM_STATS=1: what was written in frame frame_bytes_frame
    u64 frame_bytes = 0;
    u64 frame_bytes_frame = 0;

    int stats_slot = -1;
};

} // namespace OpenGL
