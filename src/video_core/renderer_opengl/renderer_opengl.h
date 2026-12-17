// Copyright 2014-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <mutex>
#include <array>
#include "video_core/renderer_base.h"
#include "video_core/renderer_opengl/frame_dumper_opengl.h"
#include "video_core/renderer_opengl/gl_driver.h"
#include "video_core/renderer_opengl/gl_rasterizer.h"
#include "video_core/renderer_opengl/gl_resource_manager.h"
#include "video_core/renderer_opengl/gl_state.h"

namespace Layout {
struct FramebufferLayout;
}

namespace Core {
class System;
}

namespace OpenGL {

/// Structure used for storing information about the textures for each 3DS screen
struct TextureInfo {
    OGLTexture resource;
    u32 width;
    u32 height;
    Pica::PixelFormat format;
    GLenum gl_format;
    GLenum gl_type;
};

/// Structure used for storing information about the display target for each 3DS screen
struct ScreenInfo {
    GLuint display_texture;
    Common::Rectangle<float> display_texcoords;
    TextureInfo texture;
    /// PEEL_GL_SKIP_UNCHANGED_PRESENT: the modification tick of the cache surface shown (see
    /// RasterizerOpenGL::AccelerateDisplay), 0 when it was loaded from memory instead
    u64 display_tick{};
};

class RendererOpenGL : public VideoCore::RendererBase {
public:
    explicit RendererOpenGL(Core::System& system, Pica::PicaCore& pica, Frontend::EmuWindow& window,
                            Frontend::EmuWindow* secondary_window);
    ~RendererOpenGL() override;

    [[nodiscard]] VideoCore::RasterizerInterface* Rasterizer() override {
        return &rasterizer;
    }

    void SwapBuffers() override;
    bool ComposesApart() const override;
    void ComposeFrame(u64 vblank) override;
    void PresentComposed() override;
    void TryPresent(int timeout_ms, bool is_secondary) override;
    void PrepareVideoDumping() override;
    void CleanupVideoDumping() override;

private:
    void InitOpenGLObjects();
    void ReloadShader(Settings::StereoRenderOption render_3d);
    void PrepareRendertarget();
    void LimitFramesAheadOfGpu() override;
    void RenderScreenshot();
    void RenderToMailbox(const Layout::FramebufferLayout& layout,
                         std::unique_ptr<Frontend::TextureMailbox>& mailbox, bool flipped);
    void ConfigureFramebufferTexture(TextureInfo& texture,
                                     const Pica::FramebufferConfig& framebuffer,
                                     const Pica::ColorFill& color_fill);
    void DrawScreens(const Layout::FramebufferLayout& layout, bool flipped);
    void ApplySecondLayerOpacity(float opacity = 1.0f);
    void ResetSecondLayerOpacity();
    void DrawBottomScreen(const Layout::FramebufferLayout& layout,
                          const Common::Rectangle<u32>& bottom_screen);
    void DrawTopScreen(const Layout::FramebufferLayout& layout,
                       const Common::Rectangle<u32>& top_screen);
    void DrawSingleScreen(const ScreenInfo& screen_info, float x, float y, float w, float h,
                          Layout::DisplayOrientation orientation);
    void DrawSingleScreenStereo(const ScreenInfo& screen_info_l, const ScreenInfo& screen_info_r,
                                float x, float y, float w, float h,
                                Layout::DisplayOrientation orientation);

    // Loads framebuffer from emulated memory into the display information structure
    void LoadFBToScreenInfo(const Pica::FramebufferConfig& framebuffer, ScreenInfo& screen_info,
                            bool right_eye, const Pica::ColorFill& color_fill);

private:
    Pica::PicaCore& pica;
    Driver driver;
    RasterizerOpenGL rasterizer;
    OpenGLState state;

    // OpenGL object IDs
    OGLVertexArray vertex_array;
    OGLBuffer vertex_buffer;
    /// The screen quads drawn in a frame each keep their own slot of vertex_buffer, rewritten
    /// only when they change: rewriting one 4-vertex buffer for every screen made the driver
    /// copy a buffer the GPU still used (Panfrost). Slot = order within the frame.
    static constexpr std::size_t SCREEN_QUAD_SLOTS = 8;
    std::array<std::array<float, 16>, SCREEN_QUAD_SLOTS> screen_quad_cache{};
    std::array<bool, SCREEN_QUAD_SLOTS> screen_quad_valid{};
    std::size_t screen_quad_next = 0;
    GLint UploadScreenQuad(const void* vertices, std::size_t size);
    OGLProgram shader;
    OGLFramebuffer screenshot_framebuffer;
    std::array<OGLSampler, 2> samplers;

    // Display information for top and bottom screens respectively
    std::array<ScreenInfo, 3> screen_infos;

    // Shader uniform location indices
    GLuint uniform_modelview_matrix;
    GLuint uniform_color_texture;
    GLuint uniform_color_texture_r;

    // Shader uniform for Dolphin compatibility
    GLuint uniform_i_resolution;
    GLuint uniform_o_resolution;
    GLuint uniform_layer;
    GLint uniform_sgsr_area = -1;
    GLint uniform_sgsr_sharpness = -1;
    GLint uniform_sgsr_enabled = -1;

    // Shader attribute input indices
    GLuint attrib_position;
    GLuint attrib_tex_coord;

    FrameDumperOpenGL frame_dumper;
    GLsync previous_game_frame_fence{};

    // Where OpenGL has a thread of its own (VideoCore::GlRenderThread): the images composed
    // there, for the emulation thread to copy into the frontend's framebuffer. Three of them:
    // one being composed, one composed and not yet taken, one being shown.
    struct ThreadFrame {
        OGLTexture texture;
        OGLFramebuffer framebuffer;
        /// Signalled when the host GPU has drawn the image
        GLsync fence{};
        u32 width{};
        u32 height{};
        /// PEEL_GL_SKIP_UNCHANGED_PRESENT: counts the times an image was composed into it
        u64 serial{};
    };
    std::array<ThreadFrame, 3> thread_frames;
    std::mutex thread_frame_mutex;
    int thread_frame_ready{-1};
    /// See PresentComposed: the image that was ready at the last VBlank was left for later
    bool thread_frame_left_last{};
    int thread_frame_shown{-1};
    /// Of the frontend's context, made and used on the emulation thread only (framebuffer
    /// objects are not shared between contexts). Goes with that context.
    GLuint present_read_framebuffer{};

    /// PEEL_GL_SKIP_UNCHANGED_PRESENT (see ComposeFrame): what the image composed last was
    /// made of, and which image it is (render thread)
    struct ComposeKey {
        struct Screen {
            GLuint texture;
            u64 tick;
            float left, top, right, bottom;
            u32 width, height;
            u32 format;
        };
        std::array<Screen, 3> screens;
        u32 width, height;
        bool top_enabled, bottom_enabled, rotated, additional_enabled, additional_is_bottom;
        u32 top[4], bottom[4], additional[4];
        float top_opacity, bottom_opacity;
        int cardboard_top, cardboard_bottom;
        u32 render_3d, filter, mono_eye, swap_screen, swap_eyes, upscaling_bottom, sharpness;
        float scale;
        GLuint shader;
    };
    bool MakeComposeKey(const Layout::FramebufferLayout& layout, ComposeKey& key);
    ComposeKey last_compose_key{};
    bool last_compose_key_valid{};
    int last_compose_index{-1};
    u64 compose_serial{};
    /// (Emulation thread) the image the frontend was handed last and shows, if it does
    int presented_index{-1};
    u64 presented_serial{};
};

} // namespace OpenGL
