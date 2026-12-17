// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include "video_core/rasterizer_cache/framebuffer_base.h"
#include "video_core/rasterizer_cache/rasterizer_cache_base.h"
#include "video_core/rasterizer_cache/surface_base.h"
#include "video_core/renderer_opengl/gl_blit_helper.h"

namespace VideoCore {
struct Material;
class RendererBase;
} // namespace VideoCore

namespace OpenGL {

struct FormatTuple {
    GLint internal_format;
    GLenum format;
    GLenum type;

    bool operator==(const FormatTuple& other) const noexcept {
        return std::tie(internal_format, format, type) ==
               std::tie(other.internal_format, other.format, other.type);
    }
};

class Surface;
class Driver;

/**
 * Provides texture manipulation functions to the rasterizer cache
 * Separating this into a class makes it easier to abstract graphics API code
 */
class TextureRuntime {
    friend class Surface;
    friend class Framebuffer;

public:
    explicit TextureRuntime(const Driver& driver, VideoCore::RendererBase& renderer);
    ~TextureRuntime();

    /// Gets an opaque tick-value used to indicate to the garbage collector when a surface was made.
    u64 GetResourceTick();

    /// Gets an opaque tick-value used to indicate to the garbage collector what surfaces can be
    /// safely deleted.
    u64 GetResourceFreeTick() {
        return GetResourceTick();
    }

    /// What the cache tells the Vulkan runtime for its blits that wait: none wait here
    void NoteSurfaceRemoved(Surface&) {}
    bool StillNeeded(Surface&) {
        return false;
    }
    bool MayTakeOverNow(const Surface&) const {
        return false;
    }

    /// Submits and waits for current GPU work.
    void Finish();

    /// Returns true if the provided pixel format cannot be used natively by the runtime.
    bool NeedsConversion(const Surface& surface) const;

    /// Returns true if surfaces may have half the resolution scale along an axis. Off unless
    /// AZAHAR_GL_HALF_SCALE_TARGETS=1: render targets that the game only ever shows shrunk to
    /// half size (its own anti-aliasing) are then rendered at that half size.
    bool SupportsHalfScaleTargets() const noexcept {
        return half_scale_targets;
    }

    /// Also without upscaling (half of 1x). Every surface here keeps a guest-size image next
    /// to the one drawn to whenever the two differ in size, so nothing takes 1x to mean
    /// "drawn at the guest size" once IsUnscaled() is what is asked.
    bool SupportsHalfScaleTargetsBelowNative() const noexcept {
        return half_scale_targets;
    }

    /// Also targets never drawn with a depth buffer (AZAHAR_GL_HALF_SCALE_TARGETS=2)
    bool HalfScaleTargetsWithoutDepth() const noexcept {
        return half_scale_without_depth;
    }

    /// Maps an internal staging buffer of the provided size of pixel uploads/downloads
    VideoCore::StagingData FindStaging(u32 size, bool upload);

    /// Returns the OpenGL format tuple associated with the provided pixel format
    const FormatTuple& GetFormatTuple(VideoCore::PixelFormat pixel_format) const;
    const FormatTuple& GetFormatTuple(VideoCore::CustomPixelFormat pixel_format);
    bool SupportsCustomFormat(VideoCore::CustomPixelFormat pixel_format) const;

    /// Attempts to reinterpret a rectangle of source to another rectangle of dest
    bool Reinterpret(Surface& source, Surface& dest, const VideoCore::TextureCopy& copy);

    /// Returns true if RelayoutTextures can convert from source to dest
    bool CanRelayoutTextures(const Surface&, const Surface&) const noexcept {
        return false;
    }

    /// Fills part of dest from source, which holds the same guest bytes with another layout
    bool RelayoutTextures(Surface&, Surface&, const VideoCore::TextureRelayout&) {
        return false;
    }

    /// Fills the rectangle of the texture with the clear value provided
    void ClearTexture(Surface& surface, const VideoCore::TextureClear& clear);

    /// Copies a rectangle of source to another rectange of dest
    bool CopyTextures(Surface& source, Surface& dest,
                      std::span<const VideoCore::TextureCopy> copies);

    bool CopyTextures(Surface& source, Surface& dest, const VideoCore::TextureCopy& copy) {
        return CopyTextures(source, dest, std::array{copy});
    }

    /// Blits a rectangle of source to another rectange of dest
    bool BlitTextures(Surface& source, Surface& dest, const VideoCore::TextureBlit& blit);

    /// Generates mipmaps for all the available levels of the texture
    void GenerateMipmaps(Surface& surface);

    /// Resolve a surface's MSAA texture into the surface's appropriate non-MSAA texture
    void ResolveTexture(Surface& surface, u32 level = 0, u32 layer = 0) {
        blit_helper.ResolveTexture(surface, level, layer);
    }

private:
    /// Returns the OpenGL driver class
    const Driver& GetDriver() const {
        return driver;
    }

    /// Fills the rectangle of the surface with the value provided, without an fbo.
    bool ClearTextureWithoutFbo(Surface& surface, const VideoCore::TextureClear& clear);

private:
    const Driver& driver;
    const VideoCore::RendererBase& renderer;
    BlitHelper blit_helper;
    std::vector<u8> staging_buffer;
    std::array<OGLFramebuffer, 3> draw_fbos;
    std::array<OGLFramebuffer, 3> read_fbos;
    bool half_scale_targets{};
    bool half_scale_without_depth{};
};

class Surface : public VideoCore::SurfaceBase {
public:
    explicit Surface(TextureRuntime& runtime, const VideoCore::SurfaceParams& params,
                     const VideoCore::SurfaceFlagBits& initial_flag_bits = {});
    explicit Surface(TextureRuntime& runtime, const VideoCore::SurfaceBase& surface,
                     const VideoCore::Material* material);
    ~Surface();

    Surface(const Surface&) = delete;
    Surface& operator=(const Surface&) = delete;

    Surface(Surface&& o) noexcept = default;
    Surface& operator=(Surface&& o) noexcept = default;

    [[nodiscard]] const FormatTuple& Tuple() const noexcept {
        return tuple;
    }

    /// Returns the texture handle at index, otherwise the first one if not valid.
    GLuint Handle(u32 index = 1) const noexcept;

    /// Returns a copy of the upscaled texture handle, used for feedback loops.
    GLuint CopyHandle() noexcept;

    /// Uploads pixel data in staging to a rectangle region of the surface texture
    void Upload(const VideoCore::BufferTextureCopy& upload, const VideoCore::StagingData& staging);

    /// Uploads the custom material to the surface allocation.
    void UploadCustom(const VideoCore::Material* material, u32 level);

    /// Downloads pixel data to staging from a rectangle region of the surface texture
    void Download(const VideoCore::BufferTextureCopy& download,
                  const VideoCore::StagingData& staging, bool wait = true);

    /// Attaches a handle of surface to the specified framebuffer target
    void Attach(GLenum target, u32 level, u32 layer, u32 handle = 1);

    /// Scales up the surface to match the new resolution scale and sample-count.
    void ScaleUp(Common::ResolutionScale new_scale, u8 new_sample_count);

    /// Returns the bpp of the internal surface format
    u32 GetInternalBytesPerPixel() const;

private:
    /// Performs blit between the scaled/unscaled images
    void BlitScale(const VideoCore::TextureBlit& blit, bool up_scale);

    /// Attempts to download without using an fbo
    bool DownloadWithoutFbo(const VideoCore::BufferTextureCopy& download,
                            const VideoCore::StagingData& staging);

private:
    const Driver* driver;
    TextureRuntime* runtime;
    std::array<OGLTexture, 4> textures;
    OGLTexture copy_texture;
    FormatTuple tuple;
};

class Framebuffer : public VideoCore::FramebufferParams {
public:
    explicit Framebuffer(TextureRuntime& runtime, const VideoCore::FramebufferParams& params,
                         const Surface* color, const Surface* depth_stencil);
    ~Framebuffer();

    Framebuffer(const Framebuffer&) = delete;
    Framebuffer& operator=(const Framebuffer&) = delete;

    Framebuffer(Framebuffer&& o) noexcept = default;
    Framebuffer& operator=(Framebuffer&& o) noexcept = default;

    [[nodiscard]] Common::ResolutionScale Scale() const noexcept {
        return res_scale;
    }

    /// Host pixels per guest pixel of the attachments, along each axis
    [[nodiscard]] VideoCore::SurfaceScale Scaling() const noexcept {
        return scale;
    }

    [[nodiscard]] u32 Samples() const noexcept {
        return sample_count;
    }

    [[nodiscard]] GLuint Handle() const noexcept {
        return framebuffer.handle;
    }

    [[nodiscard]] GLuint Attachment(VideoCore::SurfaceType type) const noexcept {
        return attachments[Index(type)];
    }

    [[nodiscard]] bool HasAttachment(VideoCore::SurfaceType type) const noexcept {
        return static_cast<bool>(attachments[Index(type)]);
    }

private:
    Common::ResolutionScale res_scale;
    /// res_scale with the half scale of the attachments (colour and depth always share it)
    VideoCore::SurfaceScale scale{};
    u32 sample_count{1};
    std::array<GLuint, 4> attachments{};
    OGLFramebuffer framebuffer;
};

class Sampler {
public:
    explicit Sampler(TextureRuntime&, VideoCore::SamplerParams params);
    ~Sampler();

    Sampler(const Sampler&) = delete;
    Sampler& operator=(const Sampler&) = delete;

    Sampler(Sampler&&) = default;
    Sampler& operator=(Sampler&&) = default;

    [[nodiscard]] GLuint Handle() const noexcept {
        return sampler.handle;
    }

private:
    OGLSampler sampler;
};

class DebugScope {
public:
    template <typename... T>
    explicit DebugScope(TextureRuntime& runtime, Common::Vec4f color,
                        fmt::format_string<T...> format, T... args)
        : DebugScope{runtime, color,
                     LabelWanted() ? fmt::format(format, std::forward<T>(args)...) : std::string{}} {}
    explicit DebugScope(TextureRuntime& runtime, Common::Vec4f, std::string_view label);
    ~DebugScope();

private:
    /// Whether the label is looked at (renderer_debug). With AZAHAR_GL_INVALIDATE_MEMO=1 a
    /// label nobody looks at is not made; otherwise it is made as before.
    static bool LabelWanted();

    inline static GLuint global_scope_depth = 0;
    const GLuint local_scope_depth{};
};

struct Traits {
    using Runtime = OpenGL::TextureRuntime;
    using Sampler = OpenGL::Sampler;
    using Surface = OpenGL::Surface;
    using Framebuffer = OpenGL::Framebuffer;
    using DebugScope = OpenGL::DebugScope;
};

using RasterizerCache = VideoCore::RasterizerCache<Traits>;

} // namespace OpenGL
