// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <cstdlib>
#include "common/scope_exit.h"
#include "common/settings.h"
#include "video_core/custom_textures/material.h"
#include "video_core/renderer_base.h"
#include "video_core/renderer_opengl/gl_driver.h"
#include "video_core/renderer_opengl/gl_pass_stats.h"
#include "video_core/renderer_opengl/gl_present_skip.h"
#include "video_core/renderer_opengl/gl_state.h"
#include "video_core/renderer_opengl/gl_texture_mailbox.h"
#include "video_core/renderer_opengl/gl_texture_runtime.h"
#include "video_core/renderer_opengl/pica_to_gl.h"

namespace OpenGL {

namespace {

using VideoCore::MapType;
using VideoCore::PixelFormat;
using VideoCore::SurfaceFlagBits;
using VideoCore::SurfaceType;
using VideoCore::TextureType;

constexpr GLenum TEMP_UNIT = GL_TEXTURE15;

constexpr FormatTuple DEFAULT_TUPLE = {GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE};

static constexpr std::array<FormatTuple, 4> DEPTH_TUPLES = {{
    {GL_DEPTH_COMPONENT16, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT}, // D16
    {},
    {GL_DEPTH_COMPONENT24, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT},   // D24
    {GL_DEPTH24_STENCIL8, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8}, // D24S8
}};

static constexpr std::array<FormatTuple, 5> COLOR_TUPLES = {{
    {GL_RGBA8, GL_RGBA, GL_UNSIGNED_INT_8_8_8_8},     // RGBA8
    {GL_RGB8, GL_BGR, GL_UNSIGNED_BYTE},              // RGB8
    {GL_RGB5_A1, GL_RGBA, GL_UNSIGNED_SHORT_5_5_5_1}, // RGB5A1
    {GL_RGB565, GL_RGB, GL_UNSIGNED_SHORT_5_6_5},     // RGB565
    {GL_RGBA4, GL_RGBA, GL_UNSIGNED_SHORT_4_4_4_4},   // RGBA4
}};

static constexpr std::array<FormatTuple, 5> COLOR_TUPLES_OES = {{
    {GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE},            // RGBA8
    {GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE},            // RGB8
    {GL_RGB5_A1, GL_RGBA, GL_UNSIGNED_SHORT_5_5_5_1}, // RGB5A1
    {GL_RGB565, GL_RGB, GL_UNSIGNED_SHORT_5_6_5},     // RGB565
    {GL_RGBA4, GL_RGBA, GL_UNSIGNED_SHORT_4_4_4_4},   // RGBA4
}};

static constexpr std::array<FormatTuple, 8> CUSTOM_TUPLES = {{
    DEFAULT_TUPLE,
    {GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, GL_UNSIGNED_BYTE},
    {GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, GL_UNSIGNED_BYTE},
    {GL_COMPRESSED_RG_RGTC2, GL_COMPRESSED_RG_RGTC2, GL_UNSIGNED_BYTE},
    {GL_COMPRESSED_RGBA_BPTC_UNORM_ARB, GL_COMPRESSED_RGBA_BPTC_UNORM_ARB, GL_UNSIGNED_BYTE},
    {GL_COMPRESSED_RGBA_ASTC_4x4, GL_COMPRESSED_RGBA_ASTC_4x4, GL_UNSIGNED_BYTE},
    {GL_COMPRESSED_RGBA_ASTC_6x6, GL_COMPRESSED_RGBA_ASTC_6x6, GL_UNSIGNED_BYTE},
    {GL_COMPRESSED_RGBA_ASTC_8x6, GL_COMPRESSED_RGBA_ASTC_8x6, GL_UNSIGNED_BYTE},
}};

[[nodiscard]] GLbitfield MakeBufferMask(SurfaceType type) {
    switch (type) {
    case SurfaceType::Color:
    case SurfaceType::Texture:
    case SurfaceType::Fill:
        return GL_COLOR_BUFFER_BIT;
    case SurfaceType::Depth:
        return GL_DEPTH_BUFFER_BIT;
    case SurfaceType::DepthStencil:
        return GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT;
    default:
        UNREACHABLE_MSG("Invalid surface type!");
    }
    return GL_COLOR_BUFFER_BIT;
}

[[nodiscard]] u32 FboIndex(VideoCore::SurfaceType type) {
    switch (type) {
    case VideoCore::SurfaceType::Color:
    case VideoCore::SurfaceType::Texture:
    case VideoCore::SurfaceType::Fill:
        return 0;
    case VideoCore::SurfaceType::Depth:
        return 1;
    case VideoCore::SurfaceType::DepthStencil:
        return 2;
    default:
        UNREACHABLE_MSG("Invalid surface type!");
    }
    return 0;
}

[[nodiscard]] OGLTexture MakeHandle(GLenum target, u32 width, u32 height, u32 levels, u32 samples,
                                    const FormatTuple& tuple, std::string_view debug_name = "") {
    OGLTexture texture{};
    texture.Create();

    if (samples > 1) {
        ASSERT(target == GL_TEXTURE_2D);
        glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, texture.handle);
        glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, samples, tuple.internal_format, width,
                                  height, true);
    } else {
        glBindTexture(target, texture.handle);
        glTexStorage2D(target, levels, tuple.internal_format, width, height);
    }

    glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(target, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(target, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    if (!debug_name.empty() && glObjectLabel) {
        glObjectLabel(GL_TEXTURE, texture.handle, debug_name.size(), debug_name.data());
    }

    return texture;
}

} // Anonymous namespace

TextureRuntime::TextureRuntime(const Driver& driver_, VideoCore::RendererBase& renderer_)
    : driver{driver_}, renderer{renderer_}, blit_helper{driver} {
    for (std::size_t i = 0; i < draw_fbos.size(); ++i) {
        draw_fbos[i].Create();
        read_fbos[i].Create();
    }
    // 1: 3D scenes (targets drawn with depth) that are only shown shrunk are drawn at the size
    // they are shown at. 2: every target shown only shrunk, post-processing ones too.
    const char* half = std::getenv("AZAHAR_GL_HALF_SCALE_TARGETS");
    half_scale_targets = half && (half[0] == '1' || half[0] == '2');
    half_scale_without_depth = half && half[0] == '2';
    if (half_scale_targets) {
        LOG_INFO(Render_OpenGL,
                 "Render targets shown only shrunk are rendered at half scale ({}) "
                 "(AZAHAR_GL_HALF_SCALE_TARGETS)",
                 half_scale_without_depth ? "all of them" : "3D scenes, drawn with depth");
    }
}

TextureRuntime::~TextureRuntime() = default;

u64 TextureRuntime::GetResourceTick() {
    return renderer.GetCurrentFrame();
}

void TextureRuntime::Finish() {}

bool TextureRuntime::NeedsConversion(const Surface& surface) const {
    const auto& pixel_format = surface.pixel_format;
    const bool should_convert = pixel_format == PixelFormat::RGBA8 || // Needs byteswap
                                pixel_format == PixelFormat::RGB8;    // Is converted to RGBA8
    return driver.IsOpenGLES() && should_convert;
}

VideoCore::StagingData TextureRuntime::FindStaging(u32 size, bool upload) {
    if (size > staging_buffer.size()) {
        staging_buffer.resize(size);
    }
    return VideoCore::StagingData{
        .size = size,
        .offset = 0,
        .mapped = std::span{staging_buffer.data(), size},
    };
}

const FormatTuple& TextureRuntime::GetFormatTuple(PixelFormat pixel_format) const {
    if (pixel_format == PixelFormat::Invalid) {
        return DEFAULT_TUPLE;
    }

    const auto type = GetFormatType(pixel_format);
    const std::size_t format_index = static_cast<std::size_t>(pixel_format);

    if (type == SurfaceType::Color) {
        ASSERT(format_index < COLOR_TUPLES.size());
        return (driver.IsOpenGLES() ? COLOR_TUPLES_OES : COLOR_TUPLES)[format_index];
    } else if (type == SurfaceType::Depth || type == SurfaceType::DepthStencil) {
        const std::size_t tuple_idx = format_index - 14;
        ASSERT(tuple_idx < DEPTH_TUPLES.size());
        return DEPTH_TUPLES[tuple_idx];
    }

    return DEFAULT_TUPLE;
}

const FormatTuple& TextureRuntime::GetFormatTuple(VideoCore::CustomPixelFormat pixel_format) {
    const std::size_t format_index = static_cast<std::size_t>(pixel_format);
    return CUSTOM_TUPLES[format_index];
}

bool TextureRuntime::SupportsCustomFormat(VideoCore::CustomPixelFormat pixel_format) const {
    return driver.IsCustomFormatSupported(pixel_format);
}

bool TextureRuntime::Reinterpret(Surface& source, Surface& dest,
                                 const VideoCore::TextureCopy& copy) {
    const PixelFormat src_format = source.pixel_format;
    const PixelFormat dst_format = dest.pixel_format;

    const DebugScope scope(*this, Common::Vec4f{}, "TextureRuntime::Reinterpret ({} -> {})",
                           VideoCore::PixelFormatAsString(src_format),
                           VideoCore::PixelFormatAsString(dst_format));

    ASSERT_MSG(src_format != dst_format, "Reinterpretation with the same format is invalid");
    PassStats::Note(PassStats::Pass::Reinterpret, u64{copy.extent.width} * copy.extent.height);
    if (src_format == PixelFormat::D24S8 && dst_format == PixelFormat::RGBA8) {
        return blit_helper.ConvertDS24S8ToRGBA8(source, dest, copy);
    } else if (src_format == PixelFormat::RGBA4 && dst_format == PixelFormat::RGB5A1) {
        return blit_helper.ConvertRGBA4ToRGB5A1(source, dest, copy);
    }

    LOG_WARNING(Render_OpenGL, "Unimplemented reinterpretation {}({:#x}) -> {}({:#x})",
                VideoCore::PixelFormatAsString(src_format), source.Tuple().internal_format,
                VideoCore::PixelFormatAsString(dst_format), dest.Tuple().internal_format);
    return false;
}

bool TextureRuntime::ClearTextureWithoutFbo(Surface& surface,
                                            const VideoCore::TextureClear& clear) {
    const DebugScope scope(
        *this, Common::Vec4f{}, "TextureRuntime::ClearTextureWithoutFbo ({}, {}, {}, {})",
        clear.value.color.r(), clear.value.color.g(), clear.value.color.b(), clear.value.color.a());

    if (!driver.HasArbClearTexture() || driver.HasBug(DriverBug::BrokenClearTexture)) {
        return false;
    }
    GLenum format{};
    GLenum type{};
    switch (surface.type) {
    case SurfaceType::Color:
    case SurfaceType::Texture:
        format = GL_RGBA;
        type = GL_FLOAT;
        break;
    case SurfaceType::Depth:
        format = GL_DEPTH_COMPONENT;
        type = GL_FLOAT;
        break;
    case SurfaceType::DepthStencil:
        format = GL_DEPTH_STENCIL;
        type = GL_FLOAT_32_UNSIGNED_INT_24_8_REV;
        break;
    default:
        UNREACHABLE_MSG("Unknown surface type {}", surface.type);
    }
    glClearTexSubImage(surface.Handle(), clear.texture_level, clear.texture_rect.left,
                       clear.texture_rect.bottom, clear.texture_layer,
                       clear.texture_rect.GetWidth(), clear.texture_rect.GetHeight(), 1, format,
                       type, &clear.value);

    if (surface.sample_count > 1) {
        // Clear MSAA too
        glClearTexSubImage(surface.Handle(3), clear.texture_level, clear.texture_rect.left,
                           clear.texture_rect.bottom, clear.texture_layer,
                           clear.texture_rect.GetWidth(), clear.texture_rect.GetHeight(), 1, format,
                           type, &clear.value);
    }
    return true;
}

void TextureRuntime::ClearTexture(Surface& surface, const VideoCore::TextureClear& clear) {
    const DebugScope scope(*this, Common::Vec4f{}, "TextureRuntime::ClearTexture ({}, {}, {}, {})",
                           clear.value.color.r(), clear.value.color.g(), clear.value.color.b(),
                           clear.value.color.a());

    PassStats::Note(PassStats::Pass::Clear, clear.texture_rect.GetArea());
    if (ClearTextureWithoutFbo(surface, clear)) {
        return;
    }

    OpenGLState state = OpenGLState::GetCurState();
    state.scissor.enabled = true;
    state.scissor.x = clear.texture_rect.left;
    state.scissor.y = clear.texture_rect.bottom;
    state.scissor.width = clear.texture_rect.GetWidth();
    state.scissor.height = clear.texture_rect.GetHeight();
    state.draw.draw_framebuffer = draw_fbos[FboIndex(surface.type)].handle;
    state.Apply();

    const auto ClearBuffer = [&surface, &state, &clear]() {
        switch (surface.type) {
        case SurfaceType::Color:
        case SurfaceType::Texture:
            state.color_mask.red_enabled = true;
            state.color_mask.green_enabled = true;
            state.color_mask.blue_enabled = true;
            state.color_mask.alpha_enabled = true;
            state.Apply();
            glClearBufferfv(GL_COLOR, 0, clear.value.color.AsArray());
            break;
        case SurfaceType::Depth:
            state.depth.write_mask = GL_TRUE;
            state.Apply();
            glClearBufferfv(GL_DEPTH, 0, &clear.value.depth);
            break;
        case SurfaceType::DepthStencil:
            state.depth.write_mask = GL_TRUE;
            state.stencil.write_mask = -1;
            state.Apply();
            glClearBufferfi(GL_DEPTH_STENCIL, 0, clear.value.depth, clear.value.stencil);
            break;
        default:
            UNREACHABLE_MSG("Unknown surface type {}", surface.type);
        }
    };

    surface.Attach(GL_DRAW_FRAMEBUFFER, clear.texture_level, clear.texture_layer);
    ClearBuffer();

    if (surface.GetSampleCount() > 1) {
        // Clear MSAA too
        surface.Attach(GL_DRAW_FRAMEBUFFER, clear.texture_level, clear.texture_layer, 3);
        ClearBuffer();
    }
}

bool TextureRuntime::CopyTextures(Surface& source, Surface& dest,
                                  std::span<const VideoCore::TextureCopy> copies) {
    const DebugScope scope(*this, Common::Vec4f{}, "TextureRuntime::CopyTexture ({} copies)",
                           copies.size());

    const GLenum src_textarget = source.texture_type == VideoCore::TextureType::CubeMap
                                     ? GL_TEXTURE_CUBE_MAP
                                     : GL_TEXTURE_2D;
    const GLenum dest_textarget =
        dest.texture_type == VideoCore::TextureType::CubeMap ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D;

    for (const auto& copy : copies) {
        PassStats::Note(PassStats::Pass::Copy, u64{copy.extent.width} * copy.extent.height);
        glCopyImageSubData(source.Handle(), src_textarget, copy.src_level, copy.src_offset.x,
                           copy.src_offset.y, copy.src_layer, dest.Handle(), dest_textarget,
                           copy.dst_level, copy.dst_offset.x, copy.dst_offset.y, copy.dst_layer,
                           copy.extent.width, copy.extent.height, 1);
    }
    return true;
}

bool TextureRuntime::BlitTextures(Surface& source, Surface& dest,
                                  const VideoCore::TextureBlit& blit) {
    const DebugScope scope(*this, Common::Vec4f{}, "TextureRuntime::BlitTextures");
    PassStats::Note(PassStats::Pass::Blit, blit.dst_rect.GetArea());

    // Match the PICA box filter in one draw directly from the scaled source.
    if (blit.native_src_rect && driver.IsOpenGLES() && source.pixel_format == PixelFormat::RGBA8 &&
        dest.pixel_format == PixelFormat::RGBA8 && source.texture_type == TextureType::Texture2D &&
        dest.texture_type == TextureType::Texture2D && source.sample_count == 1 &&
        !dest.IsCustom() && dest.sample_count == 1 && blit_helper.DownscaleRGBA8(source, dest, blit)) {
        return true;
    }

    // Must resolve images first
    // Todo(wunk): Add a "dirty" flag for msaa resolves to avoid redundant image resolves
    if (source.sample_count > 1) {
        blit_helper.ResolveTexture(source, blit.src_level, blit.src_layer);
    }
    if (dest.sample_count > 1) {
        blit_helper.ResolveTexture(dest, blit.dst_level, blit.dst_layer);
    }

    OpenGLState state = OpenGLState::GetCurState();
    state.scissor.enabled = false;
    state.draw.read_framebuffer = read_fbos[FboIndex(source.type)].handle;
    state.draw.draw_framebuffer = draw_fbos[FboIndex(dest.type)].handle;
    state.Apply();

    source.Attach(GL_READ_FRAMEBUFFER, blit.src_level, blit.src_layer);
    dest.Attach(GL_DRAW_FRAMEBUFFER, blit.dst_level, blit.dst_layer);

    // Note: shadow map is treated as RGBA8 format in PICA, as well as in the rasterizer cache, but
    // doing linear intepolation componentwise would cause incorrect value.
    const GLbitfield buffer_mask = MakeBufferMask(source.type);
    auto src = blit.src_rect;
    GLenum filter = GL_NEAREST;
    if (blit.native_src_rect) {
        const auto& guest = *blit.native_src_rect;
        if (!source.IsUnscaled()) {
            // Resolve the requested region into the surface's existing guest-size texture.
            // Filtering a 4:1 (or fractional) host rectangle directly only reads the middle
            // samples, rather than the four guest pixels of the PICA box filter.
            source.Attach(GL_DRAW_FRAMEBUFFER, blit.src_level, blit.src_layer, 0);
            glBlitFramebuffer(src.left, src.bottom, src.right, src.top, guest.left, guest.bottom,
                              guest.right, guest.top, GL_COLOR_BUFFER_BIT, GL_NEAREST);
            source.Attach(GL_READ_FRAMEBUFFER, blit.src_level, blit.src_layer, 0);
            dest.Attach(GL_DRAW_FRAMEBUFFER, blit.dst_level, blit.dst_layer);
        }
        src = guest;
        filter = GL_LINEAR; // A 2:1 linear blit averages the four guest texels.
    }
    if (PresentSkip::NoPreload() && buffer_mask == GL_COLOR_BUFFER_BIT && &source != &dest &&
        dest.texture_type == TextureType::Texture2D && dest.sample_count <= 1 &&
        !dest.IsCustom()) {
        // PEEL_GL_NO_PRELOAD_FULL_OVERWRITE: a blit into all of the destination level (its
        // image is GetScaledWidth x GetScaledHeight, see Surface) clears it first, without a
        // scissor (off here), so that a tiler does not load what it held into its tiles
        const u32 level_width = std::max(dest.GetScaledWidth() >> blit.dst_level, 1u);
        const u32 level_height = std::max(dest.GetScaledHeight() >> blit.dst_level, 1u);
        const auto& d = blit.dst_rect;
        if (std::min(d.left, d.right) == 0 && std::max(d.left, d.right) == level_width &&
            std::min(d.bottom, d.top) == 0 && std::max(d.bottom, d.top) == level_height) {
            state.color_mask.red_enabled = true;
            state.color_mask.green_enabled = true;
            state.color_mask.blue_enabled = true;
            state.color_mask.alpha_enabled = true;
            state.Apply();
            glClear(GL_COLOR_BUFFER_BIT);
            PresentSkip::counts.clears_blit++;
            PresentSkip::counts.clear_px += u64{level_width} * level_height;
        }
    }
    glBlitFramebuffer(src.left, src.bottom, src.right, src.top, blit.dst_rect.left,
                      blit.dst_rect.bottom, blit.dst_rect.right, blit.dst_rect.top, buffer_mask,
                      filter);

    return true;
}

void TextureRuntime::GenerateMipmaps(Surface& surface) {
    const DebugScope scope(*this, Common::Vec4f{}, "TextureRuntime::GenerateMipmaps");

    OpenGLState state = OpenGLState::GetCurState();

    const auto generate = [&](u32 index) {
        state.texture_units[0].texture_2d = surface.Handle(index);
        state.texture_units[0].target = GL_TEXTURE_2D;
        state.Apply();
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, surface.levels - 1);
        glGenerateMipmap(GL_TEXTURE_2D);
    };

    generate(1);
    if (surface.HasNormalMap()) {
        generate(2);
    }
}

Surface::Surface(TextureRuntime& runtime_, const VideoCore::SurfaceParams& params,
                 const VideoCore::SurfaceFlagBits& initial_flag_bits)
    : SurfaceBase{params, initial_flag_bits}, driver{&runtime_.GetDriver()}, runtime{&runtime_},
      tuple{runtime->GetFormatTuple(pixel_format)} {
    if (pixel_format == PixelFormat::Invalid) {
        return;
    }

    glActiveTexture(TEMP_UNIT);
    const GLenum target =
        texture_type == VideoCore::TextureType::CubeMap ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D;

    textures[0] = MakeHandle(target, width, height, levels, 1, tuple, DebugName(false));
    // (A half scale target at 1x is smaller than the guest image and needs its own image too)
    if (!IsUnscaled()) {
        textures[1] = MakeHandle(target, GetScaledWidth(), GetScaledHeight(), levels, 1, tuple,
                                 DebugName(true, false));
    }

    if (sample_count > 1) {
        textures[3] = MakeHandle(target, GetScaledWidth(), GetScaledHeight(), levels, sample_count,
                                 tuple, DebugName(true, false, sample_count));
    }
}

Surface::Surface(TextureRuntime& runtime_, const VideoCore::SurfaceBase& surface,
                 const VideoCore::Material* mat)
    : SurfaceBase{surface}, driver{&runtime_.GetDriver()}, runtime{&runtime_},
      tuple{runtime_.GetFormatTuple(mat->format)} {
    if (mat && !driver->IsCustomFormatSupported(mat->format)) {
        return;
    }

    glActiveTexture(TEMP_UNIT);
    const GLenum target =
        texture_type == VideoCore::TextureType::CubeMap ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D;

    custom_format = mat->format;
    material = mat;

    textures[0] = MakeHandle(target, mat->width, mat->height, levels, 1, tuple, DebugName(false));
    if (!res_scale.IsNative()) {
        textures[1] = MakeHandle(target, mat->width, mat->height, levels, 1, DEFAULT_TUPLE,
                                 DebugName(true, true));
    }
    const bool has_normal = mat->Map(MapType::Normal);
    if (has_normal) {
        textures[2] =
            MakeHandle(target, mat->width, mat->height, levels, 1, tuple, DebugName(true, true));
    }
    if (sample_count > 1) {
        textures[3] = MakeHandle(target, mat->width, mat->height, sample_count, levels,
                                 DEFAULT_TUPLE, DebugName(true, true, sample_count));
    }
}

Surface::~Surface() = default;

GLuint Surface::Handle(u32 index) const noexcept {
    if (!textures[index].handle) {
        return textures[0].handle;
    }
    return textures[index].handle;
}

GLuint Surface::CopyHandle() noexcept {
    const DebugScope scope(*runtime, Common::Vec4f{}, "Surface::CopyHandle");
    PassStats::Note(PassStats::Pass::Feedback, u64{GetScaledWidth()} * GetScaledHeight());

    if (!copy_texture.handle) {
        copy_texture = MakeHandle(GL_TEXTURE_2D, GetScaledWidth(), GetScaledHeight(), levels, 1,
                                  tuple, DebugName(true));
    }

    for (u32 level = 0; level < levels; level++) {
        const u32 width = GetScaledWidth() >> level;
        const u32 height = GetScaledHeight() >> level;
        glCopyImageSubData(Handle(1), GL_TEXTURE_2D, level, 0, 0, 0, copy_texture.handle,
                           GL_TEXTURE_2D, level, 0, 0, 0, width, height, 1);
    }

    return copy_texture.handle;
}

void Surface::Upload(const VideoCore::BufferTextureCopy& upload,
                     const VideoCore::StagingData& staging) {
    const DebugScope scope(*runtime, Common::Vec4f{}, "Surface::Upload");
    PassStats::Note(PassStats::Pass::Upload, upload.texture_rect.GetArea());

    ASSERT(stride * GetFormatBytesPerPixel(pixel_format) % 4 == 0);

    const u32 unscaled_width = upload.texture_rect.GetWidth();
    const u32 unscaled_height = upload.texture_rect.GetHeight();
    glPixelStorei(GL_UNPACK_ROW_LENGTH, unscaled_width);

    glActiveTexture(TEMP_UNIT);
    glBindTexture(GL_TEXTURE_2D, Handle(0));

    glTexSubImage2D(GL_TEXTURE_2D, upload.texture_level, upload.texture_rect.left,
                    upload.texture_rect.bottom, unscaled_width, unscaled_height, tuple.format,
                    tuple.type, staging.mapped.data());

    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);

    const VideoCore::TextureBlit blit = {
        .src_level = upload.texture_level,
        .dst_level = upload.texture_level,
        .src_rect = upload.texture_rect,
        .dst_rect = Scaling().Rect(upload.texture_rect),
    };
    // The texture filters scale by res_scale on both axes; a half scale image is filled the
    // plain way
    if (!IsUnscaled() &&
        (half_scale_x || half_scale_y || !runtime->blit_helper.Filter(*this, blit))) {
        BlitScale(blit, true);
    }
}

void Surface::UploadCustom(const VideoCore::Material* material, u32 level) {
    const DebugScope scope(*runtime, Common::Vec4f{}, "Surface::UploadCustom");

    const u32 width = material->width;
    const u32 height = material->height;
    const auto color = material->textures[0];
    const Common::Rectangle filter_rect{0U, height, width, 0U};

    glActiveTexture(TEMP_UNIT);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, width);

    const auto upload = [&](u32 index, VideoCore::CustomTexture* texture) {
        glBindTexture(GL_TEXTURE_2D, Handle(index));
        if (VideoCore::IsCustomFormatCompressed(custom_format)) {
            const GLsizei image_size = static_cast<GLsizei>(texture->data.size());
            glCompressedTexSubImage2D(GL_TEXTURE_2D, level, 0, 0, width, height, tuple.format,
                                      image_size, texture->data.data());
        } else {
            glTexSubImage2D(GL_TEXTURE_2D, level, 0, 0, width, height, tuple.format, tuple.type,
                            texture->data.data());
        }
    };

    upload(0, color);

    const VideoCore::TextureBlit blit = {
        .src_rect = filter_rect,
        .dst_rect = filter_rect,
    };
    if (!res_scale.IsNative() && !runtime->blit_helper.Filter(*this, blit)) {
        BlitScale(blit, true);
    }
    for (u32 i = 1; i < VideoCore::MAX_MAPS; i++) {
        const auto texture = material->textures[i];
        if (!texture) {
            continue;
        }
        upload(i + 1, texture);
    }

    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
}

void Surface::Download(const VideoCore::BufferTextureCopy& download,
                       const VideoCore::StagingData& staging, [[maybe_unused]] bool wait) {
    const DebugScope scope(*runtime, Common::Vec4f{}, "Surface::Download");
    PassStats::Note(PassStats::Pass::Download, download.texture_rect.GetArea());

    ASSERT(stride * GetFormatBytesPerPixel(pixel_format) % 4 == 0);

    const u32 unscaled_width = download.texture_rect.GetWidth();
    const u32 unscaled_height = download.texture_rect.GetHeight();
    glPixelStorei(GL_UNPACK_ROW_LENGTH, unscaled_width);

    // Scale down upscaled data (or up, half scale data) before downloading it
    if (!IsUnscaled()) {
        const VideoCore::TextureBlit blit = {
            .src_level = download.texture_level,
            .dst_level = download.texture_level,
            .src_rect = Scaling().Rect(download.texture_rect),
            .dst_rect = download.texture_rect,
        };
        BlitScale(blit, false);
    }

    // Try to download without using an fbo. This should succeed on recent desktop drivers
    if (DownloadWithoutFbo(download, staging)) {
        return;
    }

    OpenGLState state = OpenGLState::GetCurState();
    state.scissor.enabled = false;
    state.draw.read_framebuffer = runtime->read_fbos[FboIndex(type)].handle;
    state.Apply();

    Attach(GL_READ_FRAMEBUFFER, download.texture_level, 0, false);

    // Read the pixel data to the staging buffer
    const auto& tuple = runtime->GetFormatTuple(pixel_format);
    glReadPixels(download.texture_rect.left, download.texture_rect.bottom, unscaled_width,
                 unscaled_height, tuple.format, tuple.type, staging.mapped.data());

    glPixelStorei(GL_PACK_ROW_LENGTH, 0);
}

bool Surface::DownloadWithoutFbo(const VideoCore::BufferTextureCopy& download,
                                 const VideoCore::StagingData& staging) {
    const DebugScope scope(*runtime, Common::Vec4f{}, "Surface::DownloadWithoutFbo");

    if (driver->IsOpenGLES()) {
        return false;
    }

    const auto& tuple = runtime->GetFormatTuple(pixel_format);
    const u32 unscaled_width = download.texture_rect.GetWidth();

    glActiveTexture(TEMP_UNIT);
    glPixelStorei(GL_PACK_ROW_LENGTH, unscaled_width);
    SCOPE_EXIT({ glPixelStorei(GL_PACK_ROW_LENGTH, 0); });

    // Prefer glGetTextureSubImage in most cases since it's the fastest and most convenient option
    const bool is_full_download = download.texture_rect == GetRect();
    const bool has_sub_image = driver->HasArbGetTextureSubImage();
    if (has_sub_image) {
        const GLsizei buf_size = static_cast<GLsizei>(staging.mapped.size());
        glGetTextureSubImage(Handle(0), download.texture_level, download.texture_rect.left,
                             download.texture_rect.bottom, 0, download.texture_rect.GetWidth(),
                             download.texture_rect.GetHeight(), 1, tuple.format, tuple.type,
                             buf_size, staging.mapped.data());
        return true;
    } else if (is_full_download) {
        // This should only trigger for full texture downloads in oldish intel drivers
        // that only support up to 4.3
        OpenGLState state = OpenGLState::GetCurState();
        state.texture_units[0].texture_2d = Handle(0);
        state.texture_units[0].target = GL_TEXTURE_2D;
        state.Apply();

        glGetTexImage(GL_TEXTURE_2D, download.texture_level, tuple.format, tuple.type,
                      staging.mapped.data());

        return true;
    }
    return false;
}

void Surface::Attach(GLenum target, u32 level, u32 layer, u32 handle) {
    const GLuint gl_handle = Handle(handle);
    GLenum textarget = texture_type == TextureType::CubeMap ? GL_TEXTURE_CUBE_MAP_POSITIVE_X + layer
                                                            : GL_TEXTURE_2D;

    if (handle == 3 && sample_count > 1) {
        ASSERT(texture_type == TextureType::Texture2D);
        textarget = GL_TEXTURE_2D_MULTISAMPLE;
    }

    switch (type) {
    case SurfaceType::Color:
    case SurfaceType::Texture:
        glFramebufferTexture2D(target, GL_COLOR_ATTACHMENT0, textarget, gl_handle, level);
        break;
    case SurfaceType::Depth:
        glFramebufferTexture2D(target, GL_DEPTH_ATTACHMENT, textarget, gl_handle, level);
        break;
    case SurfaceType::DepthStencil:
        glFramebufferTexture2D(target, GL_DEPTH_STENCIL_ATTACHMENT, textarget, gl_handle, level);
        break;
    default:
        UNREACHABLE_MSG("Invalid surface type!");
    }
}

void Surface::ScaleUp(Common::ResolutionScale new_scale, u8 new_sample_count) {
    const DebugScope scope(*runtime, Common::Vec4f{},
                           "Surface::ScaleUp (NewScale:{} NewSamples:{})", new_scale,
                           new_sample_count);

    const bool res_scale_modified = res_scale != new_scale;
    if (res_scale_modified && !new_scale.IsNative()) {
        res_scale = new_scale;
        textures[1] = MakeHandle(GL_TEXTURE_2D, GetScaledWidth(), GetScaledHeight(), levels, 1,
                                 tuple, DebugName(true));
        // (A surface that was never given anything has nothing to take along: one that is made
        // to be filled from a scaled surface comes here before its first contents, every frame
        // where a game samples its depth buffer as a texture)
        for (u32 level = 0; level < levels && !given_regions.empty(); level++) {
            const VideoCore::TextureBlit blit = {
                .src_level = level,
                .dst_level = level,
                .src_rect = GetRect(level),
                .dst_rect = GetScaledRect(level),
            };
            BlitScale(blit, true);
        }
    }

    if ((res_scale_modified || sample_count != new_sample_count) && new_sample_count > 1) {
        sample_count = new_sample_count;
        textures[3] = MakeHandle(GL_TEXTURE_2D, GetScaledWidth(), GetScaledHeight(), levels,
                                 sample_count, tuple, DebugName(true));
    }
}

u32 Surface::GetInternalBytesPerPixel() const {
    // RGB8 is converted to RGBA8 on OpenGL ES since it doesn't support BGR8
    if (driver->IsOpenGLES() && pixel_format == VideoCore::PixelFormat::RGB8) {
        return 4;
    }
    return GetFormatBytesPerPixel(pixel_format);
}

void Surface::BlitScale(const VideoCore::TextureBlit& blit, bool up_scale) {
    const DebugScope scope(*runtime, Common::Vec4f{}, "Surface::BlitScale (UpScale:{})", up_scale);
    PassStats::Note(PassStats::Pass::Scale, blit.dst_rect.GetArea());

    const u32 fbo_index = FboIndex(type);

    OpenGLState state = OpenGLState::GetCurState();
    state.scissor.enabled = false;
    state.draw.read_framebuffer = runtime->read_fbos[fbo_index].handle;
    state.draw.draw_framebuffer = runtime->draw_fbos[fbo_index].handle;
    state.Apply();

    Attach(GL_READ_FRAMEBUFFER, blit.src_level, blit.src_layer, !up_scale);
    Attach(GL_DRAW_FRAMEBUFFER, blit.dst_level, blit.dst_layer, up_scale);

    const GLenum buffer_mask = MakeBufferMask(type);
    constexpr GLenum filter = GL_NEAREST;
    glBlitFramebuffer(blit.src_rect.left, blit.src_rect.bottom, blit.src_rect.right,
                      blit.src_rect.top, blit.dst_rect.left, blit.dst_rect.bottom,
                      blit.dst_rect.right, blit.dst_rect.top, buffer_mask, filter);
}

Framebuffer::Framebuffer(TextureRuntime& runtime, const VideoCore::FramebufferParams& params,
                         const Surface* color, const Surface* depth)
    : VideoCore::FramebufferParams{params},
      res_scale{color ? color->res_scale : (depth ? depth->res_scale : Common::ResolutionScale{})},
      scale{color ? color->Scaling() : (depth ? depth->Scaling() : VideoCore::SurfaceScale{})},
      sample_count{color ? color->sample_count : (depth ? depth->sample_count : 1u)} {

    if (shadow_rendering && !color) {
        return;
    }

    if (color) {
        attachments[0] = color->Handle();
    }
    if (depth) {
        attachments[1] = depth->Handle();
    }

    if (sample_count > 1) {
        if (color) {
            attachments[2] = color->Handle(3);
        }
        if (depth) {
            attachments[3] = depth->Handle(3);
        }
    }

    framebuffer.Create();

    OpenGLState state = OpenGLState::GetCurState();
    state.draw.draw_framebuffer = framebuffer.handle;
    state.Apply();

    if (shadow_rendering) {
        glFramebufferParameteri(GL_DRAW_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_WIDTH,
                                color->GetScaledWidth());
        glFramebufferParameteri(GL_DRAW_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_HEIGHT,
                                color->GetScaledHeight());
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0);
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, 0,
                               0);
    } else {
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                               color ? color->Handle() : 0, color_level);
        if (depth) {
            if (depth->pixel_format == PixelFormat::D24S8) {
                glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT,
                                       GL_TEXTURE_2D, depth->Handle(), depth_level);
            } else {
                glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                                       depth->Handle(), depth_level);
                glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_TEXTURE_2D, 0,
                                       0);
            }
        } else {
            glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D,
                                   0, 0);
        }

        if (sample_count > 1) {
            if (color) {
                glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                                       GL_TEXTURE_2D_MULTISAMPLE, color ? color->Handle(3) : 0,
                                       color_level);
            }
            if (depth) {
                if (depth->pixel_format == PixelFormat::D24S8) {
                    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT,
                                           GL_TEXTURE_2D_MULTISAMPLE, depth->Handle(3),
                                           depth_level);
                } else {
                    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                                           GL_TEXTURE_2D_MULTISAMPLE, depth->Handle(3),
                                           depth_level);
                    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_STENCIL_ATTACHMENT,
                                           GL_TEXTURE_2D_MULTISAMPLE, 0, 0);
                }
            }
        }
    }
}

Framebuffer::~Framebuffer() = default;

Sampler::Sampler(TextureRuntime&, VideoCore::SamplerParams params) {
    const GLenum mag_filter = PicaToGL::TextureMagFilterMode(params.mag_filter);
    const GLenum min_filter = PicaToGL::TextureMinFilterMode(params.min_filter, params.mip_filter);
    const GLenum wrap_s = PicaToGL::WrapMode(params.wrap_s);
    const GLenum wrap_t = PicaToGL::WrapMode(params.wrap_t);
    const Common::Vec4f gl_color = PicaToGL::ColorRGBA8(params.border_color);
    const auto lod_min = static_cast<float>(params.lod_min);
    const auto lod_max = static_cast<float>(params.lod_max);

    sampler.Create();

    const GLuint handle = sampler.handle;
    glSamplerParameteri(handle, GL_TEXTURE_MAG_FILTER, mag_filter);
    glSamplerParameteri(handle, GL_TEXTURE_MIN_FILTER, min_filter);

    glSamplerParameteri(handle, GL_TEXTURE_WRAP_S, wrap_s);
    glSamplerParameteri(handle, GL_TEXTURE_WRAP_T, wrap_t);

    glSamplerParameterfv(handle, GL_TEXTURE_BORDER_COLOR, gl_color.AsArray());

    glSamplerParameterf(handle, GL_TEXTURE_MIN_LOD, lod_min);
    glSamplerParameterf(handle, GL_TEXTURE_MAX_LOD, lod_max);
}

Sampler::~Sampler() = default;

bool DebugScope::LabelWanted() {
    static const bool skip_unused = [] {
        const char* env = std::getenv("AZAHAR_GL_INVALIDATE_MEMO");
        return env && env[0] == '1' && env[1] == '\0';
    }();
    return !skip_unused || Settings::values.renderer_debug.GetValue();
}

DebugScope::DebugScope(TextureRuntime& runtime, Common::Vec4f, std::string_view label)
    : local_scope_depth{Settings::values.renderer_debug ? global_scope_depth++ : 0} {
    if (!Settings::values.renderer_debug) {
        return;
    }
    glPushDebugGroup(GL_DEBUG_SOURCE_APPLICATION, local_scope_depth,
                     static_cast<GLsizei>(label.size()), label.data());
}

DebugScope::~DebugScope() {
    if (!Settings::values.renderer_debug) {
        return;
    }
    glPopDebugGroup();
    global_scope_depth--;
}

} // namespace OpenGL
