#include <cstdlib>
#include <cstring>
// Copyright 2014-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include "common/logging/log.h"
#include "common/microprofile.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/framebuffer_layout.h"
#include "core/memory.h"
#include "video_core/gl_render_thread.h"
#include "video_core/pica/pica_core.h"
#include "video_core/renderer_opengl/gl_pass_stats.h"
#include "video_core/renderer_opengl/gl_present_skip.h"
#include "video_core/renderer_opengl/gl_state.h"
#include "video_core/renderer_opengl/gl_texture_mailbox.h"
#include "video_core/renderer_opengl/post_processing_opengl.h"
#include "video_core/renderer_opengl/renderer_opengl.h"
#include "video_core/renderer_opengl/gl_stream_buffer.h"
#include "video_core/shader/generator/glsl_shader_gen.h"

#include "video_core/host_shaders/opengl_present_anaglyph_frag.h"
#include "video_core/host_shaders/opengl_present_frag.h"
#include "video_core/host_shaders/opengl_present_sgsr1_frag.h"
#include "video_core/host_shaders/opengl_present_interlaced_frag.h"
#include "video_core/host_shaders/opengl_present_vert.h"

namespace OpenGL {

MICROPROFILE_DEFINE(OpenGL_RenderFrame, "OpenGL", "Render Frame", MP_RGB(128, 128, 64));
MICROPROFILE_DEFINE(OpenGL_WaitPresent, "OpenGL", "Wait For Present", MP_RGB(128, 128, 128));

/**
 * Vertex structure that the drawn screen rectangles are composed of.
 */
struct ScreenRectVertex {
    ScreenRectVertex() = default;
    ScreenRectVertex(GLfloat x, GLfloat y, GLfloat u, GLfloat v) {
        position[0] = x;
        position[1] = y;
        tex_coord[0] = u;
        tex_coord[1] = v;
    }

    std::array<GLfloat, 2> position{};
    std::array<GLfloat, 2> tex_coord{};
};

/**
 * Defines a 1:1 pixel ortographic projection matrix with (0,0) on the top-left
 * corner and (width, height) on the lower-bottom.
 *
 * The projection part of the matrix is trivial, hence these operations are represented
 * by a 3x2 matrix.
 *
 * @param flipped Whether the frame should be flipped upside down.
 */
static std::array<GLfloat, 3 * 2> MakeOrthographicMatrix(const float width, const float height,
                                                         bool flipped) {

    std::array<GLfloat, 3 * 2> matrix; // Laid out in column-major order

    // Last matrix row is implicitly assumed to be [0, 0, 1].
    if (flipped) {
        // clang-format off
        matrix[0] = 2.f / width; matrix[2] = 0.f;           matrix[4] = -1.f;
        matrix[1] = 0.f;         matrix[3] = 2.f / height;  matrix[5] = -1.f;
        // clang-format on
    } else {
        // clang-format off
        matrix[0] = 2.f / width; matrix[2] = 0.f;           matrix[4] = -1.f;
        matrix[1] = 0.f;         matrix[3] = -2.f / height; matrix[5] = 1.f;
        // clang-format on
    }

    return matrix;
}

RendererOpenGL::RendererOpenGL(Core::System& system, Pica::PicaCore& pica_,
                               Frontend::EmuWindow& window, Frontend::EmuWindow* secondary_window)
    : VideoCore::RendererBase{system, window, secondary_window}, pica{pica_},
      rasterizer{system.Memory(), pica, system.CustomTexManager(), *this, driver},
      frame_dumper{system, window} {
    const bool has_debug_tool = driver.HasDebugTool();
    window.mailbox = std::make_unique<OGLTextureMailbox>(has_debug_tool);
    if (secondary_window) {
        secondary_window->mailbox = std::make_unique<OGLTextureMailbox>(has_debug_tool);
    }
    frame_dumper.mailbox = std::make_unique<OGLVideoDumpingMailbox>();
    InitOpenGLObjects();
}

RendererOpenGL::~RendererOpenGL() {
    if (previous_game_frame_fence) {
        glDeleteSync(previous_game_frame_fence);
    }
}

void RendererOpenGL::SwapBuffers() {
    system.perf_stats->StartSwap();
    // Maintain the rasterizer's state as a priority
    OpenGLState prev_state = OpenGLState::GetCurState();
    state.Apply();

    render_window.SetupFramebuffer();

    PrepareRendertarget();
    RenderScreenshot();
#ifdef HAVE_LIBRETRO
    DrawScreens(render_window.GetFramebufferLayout(), false);
    render_window.SwapBuffers();
#else

    const bool present_to_screen = !Settings::values.use_skip_duplicate_frames.GetValue() ||
                                   Core::PerfStats::game_frames_updated;

    if (present_to_screen) {
        const auto& main_layout = render_window.GetFramebufferLayout();
        RenderToMailbox(main_layout, render_window.mailbox, false);
    }

#ifdef ANDROID
    // The secondary window always exists on Android. Without a second screen it sits on a
    // hidden display, where drawing every frame would be wasted work.
    if (secondary_window) {
        if (present_to_screen && secondary_window->IsVisible()) {
            const auto& secondary_layout = secondary_window->GetFramebufferLayout();
            RenderToMailbox(secondary_layout, secondary_window->mailbox, false);
        }
        secondary_window->PollEvents();
    }
#else
    if (Settings::values.layout_option.GetValue() == Settings::LayoutOption::SeparateWindows) {
        ASSERT(secondary_window);
        if (present_to_screen) {
            const auto& secondary_layout = secondary_window->GetFramebufferLayout();
            RenderToMailbox(secondary_layout, secondary_window->mailbox, false);
        }
        secondary_window->PollEvents();
    }
#endif

    if (present_to_screen) {
        Core::PerfStats::game_frames_updated = false;
    }

    // The video dumper must receive exactly one frame per swap regardless of the "Skip Presenting
    // Duplicate Frames" setting.
    if (frame_dumper.IsDumping()) {
        try {
            RenderToMailbox(frame_dumper.GetLayout(), frame_dumper.mailbox, true);
        } catch (const OGLTextureMailboxException& exception) {
            LOG_DEBUG(Render_OpenGL, "Frame dumper exception caught: {}", exception.what());
        }
    }
#endif

    // Without the render thread the VBlank ends here (ComposeFrame does it otherwise)
    OGLStreamBuffer::NoteFrame();
    system.perf_stats->EndSwap();
    EndFrame();
    prev_state.Apply();
    rasterizer.TickFrame();
}

bool RendererOpenGL::ComposesApart() const {
    return VideoCore::GlRenderThread::Active();
}

void RendererOpenGL::ComposeFrame(u64 vblank) {
    // Maintain the rasterizer's state as a priority
    OpenGLState prev_state = OpenGLState::GetCurState();
    state.Apply();

    // PEEL_GL_SKIP_UNCHANGED_PRESENT: a shader or background colour change asked for is a
    // change of the image (looked at before RenderScreenshot, which can take it up)
    const bool skip_unchanged = PresentSkip::SkipUnchanged();
    const bool settings_pending = skip_unchanged && (settings.shader_update_requested.load() ||
                                                     settings.bg_color_update_requested.load());

    PrepareRendertarget();
    RenderScreenshot();

    const Layout::FramebufferLayout layout = render_window.GetFramebufferLayout();
    if (skip_unchanged) {
        // The screens are the same surfaces as for the image composed last, none of them
        // written to since (their modification ticks, unique to a surface then, see
        // SurfaceBase), shown the same way, and that image is still kept (ready or shown):
        // composing it again would make the same image. It is left as it is. Whatever else
        // (a screen loaded from memory, a setting asked to change) is composed as before.
        PresentSkip::counts.composes++;
        ComposeKey key;
        const bool keyed = !settings_pending && MakeComposeKey(layout, key);
        bool same = false;
        if (keyed && last_compose_key_valid &&
            std::memcmp(&key, &last_compose_key, sizeof(key)) == 0) {
            std::scoped_lock lock{thread_frame_mutex};
            same = last_compose_index >= 0 && (last_compose_index == thread_frame_ready ||
                                               last_compose_index == thread_frame_shown);
        }
        if (same) {
            PresentSkip::counts.composes_skipped++;
            PresentSkip::counts.compose_px_skipped += u64{layout.width} * layout.height;
            // (The VBlank's other work goes to the GPU now, as after a composed image)
            glFlush();
            state.draw.draw_framebuffer = 0;
            PassStats::EndFrame();
            OGLStreamBuffer::NoteFrame();
            EndGpuFrame();
            prev_state.Apply();
            rasterizer.TickFrame();
            return;
        }
        last_compose_key_valid = keyed;
        if (keyed) {
            last_compose_key = key;
        }
    }
    int index = 0;
    {
        std::scoped_lock lock{thread_frame_mutex};
        while (index == thread_frame_ready || index == thread_frame_shown) {
            index++;
        }
    }
    if (skip_unchanged) {
        last_compose_index = index;
    }
    ThreadFrame& frame = thread_frames[index];
    if (frame.fence) {
        glDeleteSync(frame.fence);
        frame.fence = nullptr;
    }
    if (frame.width != layout.width || frame.height != layout.height || !frame.texture.handle) {
        frame.texture.Release();
        frame.texture.Create();
        frame.texture.Allocate(GL_TEXTURE_2D, 1, GL_RGBA8, layout.width, layout.height);
        frame.framebuffer.Create();
        state.draw.draw_framebuffer = frame.framebuffer.handle;
        state.Apply();
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                               frame.texture.handle, 0);
        frame.width = layout.width;
        frame.height = layout.height;
    }
    state.draw.draw_framebuffer = frame.framebuffer.handle;
    state.Apply();
    PassStats::Note(PassStats::Pass::Compose, u64{layout.width} * layout.height);
    // (All of it is drawn anew: said so, the host GPU need not fetch what the image held)
    glClear(GL_COLOR_BUFFER_BIT);
    DrawScreens(layout, false);
    const GLsync fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    glFlush();
    state.draw.draw_framebuffer = 0;
    {
        std::scoped_lock lock{thread_frame_mutex};
        frame.fence = fence;
        frame.serial = ++compose_serial;
        thread_frame_ready = index;
    }
    PassStats::EndFrame();
    OGLStreamBuffer::NoteFrame();

    EndGpuFrame();
    prev_state.Apply();
    rasterizer.TickFrame();
}

void RendererOpenGL::PresentComposed() {
    if (!VideoCore::GlRenderThread::Active()) {
        return;
    }
    // The emulation thread, with the frontend's context: nothing of the renderer's own is
    // used here but the image, and no state is kept track of (OpenGLState is the worker's)
    {
        std::scoped_lock lock{thread_frame_mutex};
        if (thread_frame_ready >= 0) {
            // AZAHAR_GL_RT_LATE_PRESENT=1: an image the host GPU has not finished is left for
            // the next VBlank and the one before is shown once more, so that a frame that takes
            // the GPU longer than a VBlank does not hold up the emulation as long as the GPU
            // keeps up on the whole. Only once in a row: after that the image is waited for,
            // or the GPU would fall ever further behind. (The fence is looked at with the lock
            // held: the render thread deletes it only after it has made another image the
            // ready one, which takes the lock.)
            static const bool late_present = [] {
                const char* asked = std::getenv("AZAHAR_GL_RT_LATE_PRESENT");
                return asked && asked[0] == '1';
            }();
            const GLsync fence = thread_frames[thread_frame_ready].fence;
            const bool leave = late_present && fence && thread_frame_shown >= 0 &&
                               !thread_frame_left_last &&
                               glClientWaitSync(fence, 0, 0) == GL_TIMEOUT_EXPIRED;
            thread_frame_left_last = leave;
            if (!leave) {
                thread_frame_shown = std::exchange(thread_frame_ready, -1);
            }
        } else {
            thread_frame_left_last = false;
        }
    }
    // PEEL_GL_SKIP_UNCHANGED_PRESENT: the image to show is the one the frontend was handed
    // last and shows (the same image, not composed into since: the render thread composes only
    // into an image neither ready nor shown): the frontend is asked to show it once more
    // instead of being handed a copy of it. Where it cannot, copied as before.
    const bool skip_unchanged = PresentSkip::SkipUnchanged();
    if (skip_unchanged && thread_frame_shown >= 0) {
        PresentSkip::counts.presents++;
        const ThreadFrame& frame = thread_frames[thread_frame_shown];
        if (thread_frame_shown == presented_index && frame.serial == presented_serial) {
            if (PresentSkip::hooks.repeat && PresentSkip::hooks.repeat()) {
                PresentSkip::counts.presents_repeated++;
                PresentSkip::counts.present_px_skipped += u64{frame.width} * frame.height;
                return;
            }
            PresentSkip::counts.repeats_refused++;
        }
    }
    // (Whether the frontend is to show what it is handed now, to know what it shows)
    const bool will_show =
        skip_unchanged && PresentSkip::hooks.will_show && PresentSkip::hooks.will_show();

    render_window.SetupFramebuffer();
    if (thread_frame_shown >= 0) {
        const ThreadFrame& frame = thread_frames[thread_frame_shown];
        if (frame.fence) {
            // Copying from an image the host GPU is still drawing would wait all the same
            glClientWaitSync(frame.fence, GL_SYNC_FLUSH_COMMANDS_BIT, 1'000'000'000);
        }
        if (!present_read_framebuffer) {
            glGenFramebuffers(1, &present_read_framebuffer);
        }
        glBindFramebuffer(GL_READ_FRAMEBUFFER, present_read_framebuffer);
        glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                               frame.texture.handle, 0);
        glDisable(GL_SCISSOR_TEST);
        if (PresentSkip::NoPreload()) {
            // PEEL_GL_NO_PRELOAD_FULL_OVERWRITE: the copy overwrites all the frontend shows of
            // its framebuffer (frame.width x frame.height is the size handed to it); cleared
            // first, all of it, so that a tiler does not load the old contents into its tiles.
            glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            glClear(GL_COLOR_BUFFER_BIT);
            PresentSkip::counts.clears_present++;
            PresentSkip::counts.clear_px += u64{frame.width} * frame.height;
        }
        glBlitFramebuffer(0, 0, frame.width, frame.height, 0, 0, frame.width, frame.height,
                          GL_COLOR_BUFFER_BIT, GL_NEAREST);
        glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, 0, 0);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    } else {
        glClear(GL_COLOR_BUFFER_BIT);
    }
    render_window.SwapBuffers();
    if (skip_unchanged) {
        if (will_show && thread_frame_shown >= 0) {
            presented_index = thread_frame_shown;
            presented_serial = thread_frames[thread_frame_shown].serial;
        } else {
            presented_index = -1;
        }
    }
}

bool RendererOpenGL::MakeComposeKey(const Layout::FramebufferLayout& layout,
                                    ComposeKey& key) {
    // (Compared byte for byte: padding zeroed, and a float that is not bit for bit the same
    // counts as a change)
    std::memset(&key, 0, sizeof(key));
    for (std::size_t i = 0; i < screen_infos.size(); i++) {
        const ScreenInfo& info = screen_infos[i];
        if (info.display_tick == 0) {
            return false; // loaded from memory (or a colour fill): taken as changed
        }
        ComposeKey::Screen& screen = key.screens[i];
        screen.texture = info.display_texture;
        screen.tick = info.display_tick;
        screen.left = info.display_texcoords.left;
        screen.top = info.display_texcoords.top;
        screen.right = info.display_texcoords.right;
        screen.bottom = info.display_texcoords.bottom;
        screen.width = info.texture.width;
        screen.height = info.texture.height;
        screen.format = static_cast<u32>(info.texture.format);
    }
    const auto rect = [](u32* to, const Common::Rectangle<u32>& from) {
        to[0] = from.left;
        to[1] = from.top;
        to[2] = from.right;
        to[3] = from.bottom;
    };
    key.width = layout.width;
    key.height = layout.height;
    key.top_enabled = layout.top_screen_enabled;
    key.bottom_enabled = layout.bottom_screen_enabled;
    key.rotated = layout.is_rotated;
    key.additional_enabled = layout.additional_screen_enabled;
    key.additional_is_bottom = layout.additional_screen_is_bottom;
    rect(key.top, layout.top_screen);
    rect(key.bottom, layout.bottom_screen);
    rect(key.additional, layout.additional_screen);
    key.top_opacity = layout.top_opacity;
    key.bottom_opacity = layout.bottom_opacity;
    key.cardboard_top = static_cast<int>(layout.cardboard.top_screen_right_eye);
    key.cardboard_bottom = static_cast<int>(layout.cardboard.bottom_screen_right_eye);
    key.render_3d = static_cast<u32>(layout.render_3d_mode);
    key.filter = static_cast<u32>(Settings::values.filter_mode.GetValue());
    key.mono_eye = static_cast<u32>(Settings::values.mono_render_option.GetValue());
    key.swap_screen = Settings::values.swap_screen.GetValue();
    key.swap_eyes = Settings::values.swap_eyes_3d.GetValue();
    key.upscaling_bottom = Settings::values.screen_upscaling_bottom.GetValue();
    key.sharpness = static_cast<u32>(Settings::values.screen_upscaling_sharpness.GetValue());
    key.scale = GetResolutionScaleFactor().Factor();
    key.shader = shader.handle;
    return true;
}

void RendererOpenGL::LimitFramesAheadOfGpu() {
    const GLsync game_frame_fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    glFlush();
    if (previous_game_frame_fence) {
        glClientWaitSync(previous_game_frame_fence, 0, GL_TIMEOUT_IGNORED);
        glDeleteSync(previous_game_frame_fence);
    }
    previous_game_frame_fence = game_frame_fence;
}

void RendererOpenGL::RenderScreenshot() {
    if (settings.screenshot_requested.exchange(false)) {
        // Draw this frame to the screenshot framebuffer
        screenshot_framebuffer.Create();
        GLuint old_read_fb = state.draw.read_framebuffer;
        GLuint old_draw_fb = state.draw.draw_framebuffer;
        state.draw.read_framebuffer = state.draw.draw_framebuffer = screenshot_framebuffer.handle;
        state.Apply();

        const Layout::FramebufferLayout layout{settings.screenshot_framebuffer_layout};

        GLuint renderbuffer;
        glGenRenderbuffers(1, &renderbuffer);
        glBindRenderbuffer(GL_RENDERBUFFER, renderbuffer);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_RGB8, layout.width, layout.height);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER,
                                  renderbuffer);

        DrawScreens(layout, false);

        glReadPixels(0, 0, layout.width, layout.height, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV,
                     settings.screenshot_bits);

        screenshot_framebuffer.Release();
        state.draw.read_framebuffer = old_read_fb;
        state.draw.draw_framebuffer = old_draw_fb;
        state.Apply();
        glDeleteRenderbuffers(1, &renderbuffer);

        settings.screenshot_complete_callback(true);
    }
}

void RendererOpenGL::PrepareRendertarget() {
    const auto& framebuffer_config = pica.regs.framebuffer_config;
    const auto& regs_lcd = pica.regs_lcd;
    for (u32 i = 0; i < 3; i++) {
        const u32 fb_id = i == 2 ? 1 : 0;
        const auto& framebuffer = framebuffer_config[fb_id];
        auto& texture = screen_infos[i].texture;

        const auto color_fill = fb_id == 0 ? regs_lcd.color_fill_top : regs_lcd.color_fill_bottom;
        if (color_fill.is_enabled) {
            // Resize the texture to let it be reconfigured
            texture.width = 1;
            texture.height = 1;
        }

        if (texture.width != framebuffer.width || texture.height != framebuffer.height ||
            texture.format != framebuffer.color_format) {
            ConfigureFramebufferTexture(texture, framebuffer, color_fill);
        }
        LoadFBToScreenInfo(framebuffer, screen_infos[i], i == 1, color_fill);
    }
}

void RendererOpenGL::RenderToMailbox(const Layout::FramebufferLayout& layout,
                                     std::unique_ptr<Frontend::TextureMailbox>& mailbox,
                                     bool flipped) {
    Frontend::Frame* frame;
    {
        MICROPROFILE_SCOPE(OpenGL_WaitPresent);

        frame = mailbox->GetRenderFrame();

        // Clean up sync objects before drawing

        // INTEL driver workaround. We can't delete the previous render sync object until we are
        // sure that the presentation is done
        if (frame->present_fence) {
            glClientWaitSync(frame->present_fence, 0, GL_TIMEOUT_IGNORED);
        }

        // delete the draw fence if the frame wasn't presented
        if (frame->render_fence) {
            glDeleteSync(frame->render_fence);
            frame->render_fence = nullptr;
        }

        // wait for the presentation to be done
        if (frame->present_fence) {
            glWaitSync(frame->present_fence, 0, GL_TIMEOUT_IGNORED);
            glDeleteSync(frame->present_fence);
            frame->present_fence = nullptr;
        }
    }

    {
        MICROPROFILE_SCOPE(OpenGL_RenderFrame);
        // Recreate the frame if the size of the window has changed
        if (layout.width != frame->width || layout.height != frame->height) {
            LOG_DEBUG(Render_OpenGL, "Reloading render frame");
            mailbox->ReloadRenderFrame(frame, layout.width, layout.height);
        }

        state.draw.draw_framebuffer = frame->render.handle;
        state.Apply();
        DrawScreens(layout, flipped);
        // Create a fence for the frontend to wait on and swap this frame to OffTex
        frame->render_fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        glFlush();
        mailbox->ReleaseRenderFrame(frame);
    }
}

/**
 * Loads framebuffer from emulated memory into the active OpenGL texture.
 */
void RendererOpenGL::LoadFBToScreenInfo(const Pica::FramebufferConfig& framebuffer,
                                        ScreenInfo& screen_info, bool right_eye,
                                        const Pica::ColorFill& color_fill) {

    if (framebuffer.address_right1 == 0 || framebuffer.address_right2 == 0)
        right_eye = false;

    const PAddr framebuffer_addr =
        framebuffer.active_fb == 0
            ? (!right_eye ? framebuffer.address_left1 : framebuffer.address_right1)
            : (!right_eye ? framebuffer.address_left2 : framebuffer.address_right2);

    LOG_TRACE(Render_OpenGL, "0x{:08x} bytes from 0x{:08x}({}x{}), fmt {:x}",
              framebuffer.stride * framebuffer.height, framebuffer_addr, framebuffer.width.Value(),
              framebuffer.height.Value(), framebuffer.format);

    int bpp = Pica::BytesPerPixel(framebuffer.color_format);
    std::size_t pixel_stride = framebuffer.stride / bpp;

    // OpenGL only supports specifying a stride in units of pixels, not bytes, unfortunately
    ASSERT(pixel_stride * bpp == framebuffer.stride);

    // Ensure no bad interactions with GL_UNPACK_ALIGNMENT, which by default
    // only allows rows to have a memory alignement of 4.
    ASSERT(pixel_stride % 4 == 0);

    if (color_fill.is_enabled ||
        !rasterizer.AccelerateDisplay(framebuffer, framebuffer_addr, static_cast<u32>(pixel_stride),
                                      screen_info)) {
        u32 width = framebuffer.width;
        u32 height = framebuffer.height;
        u8 fill_pixel[3];
        // Reset the screen info's display texture to its own permanent texture
        screen_info.display_texture = screen_info.texture.resource.handle;
        screen_info.display_texcoords = Common::Rectangle<f32>(0.f, 0.f, 1.f, 1.f);
        screen_info.display_tick = 0; // (loaded anew: never the same)

        rasterizer.FlushRegion(framebuffer_addr, framebuffer.stride * framebuffer.height);

        u8* framebuffer_data = system.Memory().GetPhysicalPointer(framebuffer_addr);

        if (color_fill.is_enabled) {
            memcpy(fill_pixel, color_fill.AsVector().AsArray(), sizeof(fill_pixel));
            framebuffer_data = fill_pixel;
            width = 1;
            height = 1;
            pixel_stride = 0;
        }

        state.texture_units[0].texture_2d = screen_info.texture.resource.handle;
        state.Apply();

        glActiveTexture(GL_TEXTURE0);
        glPixelStorei(GL_UNPACK_ROW_LENGTH, (GLint)pixel_stride);

        // Update existing texture
        // TODO: Test what happens on hardware when you change the framebuffer dimensions so that
        //       they differ from the LCD resolution.
        // TODO: Applications could theoretically crash Citra here by specifying too large
        //       framebuffer sizes. We should make sure that this cannot happen.
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, screen_info.texture.gl_format,
                        screen_info.texture.gl_type, framebuffer_data);

        glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);

        state.texture_units[0].texture_2d = 0;
        state.Apply();
    }
}

/**
 * Initializes the OpenGL state and creates persistent objects.
 */
void RendererOpenGL::InitOpenGLObjects() {
    glClearColor(Settings::values.bg_red.GetValue(), Settings::values.bg_green.GetValue(),
                 Settings::values.bg_blue.GetValue(), 1.0f);

    for (std::size_t i = 0; i < samplers.size(); i++) {
        samplers[i].Create();
        glSamplerParameteri(samplers[i].handle, GL_TEXTURE_MIN_FILTER,
                            i == 0 ? GL_NEAREST : GL_LINEAR);
        glSamplerParameteri(samplers[i].handle, GL_TEXTURE_MAG_FILTER,
                            i == 0 ? GL_NEAREST : GL_LINEAR);
        glSamplerParameteri(samplers[i].handle, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glSamplerParameteri(samplers[i].handle, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }

    ReloadShader(Settings::values.render_3d.GetValue());

    // Generate VBO handle for drawing
    vertex_buffer.Create();

    // Generate VAO
    vertex_array.Create();

    state.draw.vertex_array = vertex_array.handle;
    state.draw.vertex_buffer = vertex_buffer.handle;
    state.draw.uniform_buffer = 0;
    state.Apply();

    // Attach vertex data to VAO
    glBufferData(GL_ARRAY_BUFFER, sizeof(ScreenRectVertex) * 4 * SCREEN_QUAD_SLOTS, nullptr,
                 GL_DYNAMIC_DRAW);
    screen_quad_valid.fill(false);
    glVertexAttribPointer(attrib_position, 2, GL_FLOAT, GL_FALSE, sizeof(ScreenRectVertex),
                          (GLvoid*)offsetof(ScreenRectVertex, position));
    glVertexAttribPointer(attrib_tex_coord, 2, GL_FLOAT, GL_FALSE, sizeof(ScreenRectVertex),
                          (GLvoid*)offsetof(ScreenRectVertex, tex_coord));
    glEnableVertexAttribArray(attrib_position);
    glEnableVertexAttribArray(attrib_tex_coord);

    // Allocate textures for each screen
    for (auto& screen_info : screen_infos) {
        screen_info.texture.resource.Create();

        // Allocation of storage is deferred until the first frame, when we
        // know the framebuffer size.

        state.texture_units[0].texture_2d = screen_info.texture.resource.handle;
        state.Apply();

        glActiveTexture(GL_TEXTURE0);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

        screen_info.display_texture = screen_info.texture.resource.handle;
    }

    state.texture_units[0].texture_2d = 0;
    state.Apply();
}

void RendererOpenGL::ReloadShader(Settings::StereoRenderOption render_3d) {
    // Link shaders and get variable locations
    std::string shader_data = fragment_shader_precision_OES;
    if (render_3d == Settings::StereoRenderOption::Anaglyph) {
        if (Settings::values.anaglyph_shader_name.GetValue() == "Dubois (builtin)") {
            shader_data += HostShaders::OPENGL_PRESENT_ANAGLYPH_FRAG;
        } else {
            std::string shader_text = OpenGL::GetPostProcessingShaderCode(
                true, Settings::values.anaglyph_shader_name.GetValue());
            if (shader_text.empty()) {
                // Should probably provide some information that the shader couldn't load
                shader_data += HostShaders::OPENGL_PRESENT_ANAGLYPH_FRAG;
            } else {
                shader_data += shader_text;
            }
        }
    } else if (render_3d == Settings::StereoRenderOption::Interlaced ||
               render_3d == Settings::StereoRenderOption::ReverseInterlaced) {
        shader_data += HostShaders::OPENGL_PRESENT_INTERLACED_FRAG;
    } else {
        if (Settings::values.pp_shader_name.GetValue() == "None (builtin)") {
            const auto upscaling = Settings::values.screen_upscaling.GetValue();
            if (upscaling == Settings::ScreenUpscaling::SGSR1 ||
                upscaling == Settings::ScreenUpscaling::SGSR1Edge) {
                if (upscaling == Settings::ScreenUpscaling::SGSR1Edge) {
                    shader_data += "#define EDGE_DIRECTION\n";
                }
                shader_data += HostShaders::OPENGL_PRESENT_SGSR1_FRAG;
            } else {
                shader_data += HostShaders::OPENGL_PRESENT_FRAG;
            }
        } else {
            std::string shader_text = OpenGL::GetPostProcessingShaderCode(
                false, Settings::values.pp_shader_name.GetValue());
            if (shader_text.empty()) {
                // Should probably provide some information that the shader couldn't load
                shader_data += HostShaders::OPENGL_PRESENT_FRAG;
            } else {
                shader_data += shader_text;
            }
        }
    }
    shader.Create(HostShaders::OPENGL_PRESENT_VERT, shader_data);
    state.draw.shader_program = shader.handle;
    state.Apply();
    uniform_modelview_matrix = glGetUniformLocation(shader.handle, "modelview_matrix");
    uniform_color_texture = glGetUniformLocation(shader.handle, "color_texture");
    if (render_3d == Settings::StereoRenderOption::Anaglyph ||
        render_3d == Settings::StereoRenderOption::Interlaced ||
        render_3d == Settings::StereoRenderOption::ReverseInterlaced) {
        uniform_color_texture_r = glGetUniformLocation(shader.handle, "color_texture_r");
    }
    if (render_3d == Settings::StereoRenderOption::Interlaced ||
        render_3d == Settings::StereoRenderOption::ReverseInterlaced) {
        GLuint uniform_reverse_interlaced =
            glGetUniformLocation(shader.handle, "reverse_interlaced");
        if (render_3d == Settings::StereoRenderOption::ReverseInterlaced)
            glUniform1i(uniform_reverse_interlaced, 1);
        else
            glUniform1i(uniform_reverse_interlaced, 0);
    }
    uniform_i_resolution = glGetUniformLocation(shader.handle, "i_resolution");
    uniform_o_resolution = glGetUniformLocation(shader.handle, "o_resolution");
    uniform_layer = glGetUniformLocation(shader.handle, "layer");
    uniform_sgsr_area = glGetUniformLocation(shader.handle, "screen_area");
    uniform_sgsr_sharpness = glGetUniformLocation(shader.handle, "edge_sharpness");
    uniform_sgsr_enabled = glGetUniformLocation(shader.handle, "sgsr_enabled");
    attrib_position = glGetAttribLocation(shader.handle, "vert_position");
    attrib_tex_coord = glGetAttribLocation(shader.handle, "vert_tex_coord");
}

void RendererOpenGL::ConfigureFramebufferTexture(TextureInfo& texture,
                                                 const Pica::FramebufferConfig& framebuffer,
                                                 const Pica::ColorFill& color_fill) {
    Pica::PixelFormat format = framebuffer.color_format;
    GLint internal_format{};
    u32 width, height;

    texture.format = format;
    width = texture.width = framebuffer.width;
    height = texture.height = framebuffer.height;
    if (color_fill.is_enabled) {
        width = 1;
        height = 1;
        format = Pica::PixelFormat::RGB8;
    }

    switch (format) {
    case Pica::PixelFormat::RGBA8:
        internal_format = GL_RGBA;
        texture.gl_format = GL_RGBA;
        texture.gl_type = driver.IsOpenGLES() ? GL_UNSIGNED_BYTE : GL_UNSIGNED_INT_8_8_8_8;
        break;

    case Pica::PixelFormat::RGB8:
        // This pixel format uses BGR since GL_UNSIGNED_BYTE specifies byte-order, unlike every
        // specific OpenGL type used in this function using native-endian (that is, little-endian
        // mostly everywhere) for words or half-words.
        // TODO: check how those behave on big-endian processors.
        internal_format = GL_RGB;

        // GLES Dosen't support BGR , Use RGB instead
        texture.gl_format = driver.IsOpenGLES() ? GL_RGB : GL_BGR;
        texture.gl_type = GL_UNSIGNED_BYTE;
        break;

    case Pica::PixelFormat::RGB565:
        internal_format = GL_RGB;
        texture.gl_format = GL_RGB;
        texture.gl_type = GL_UNSIGNED_SHORT_5_6_5;
        break;

    case Pica::PixelFormat::RGB5A1:
        internal_format = GL_RGBA;
        texture.gl_format = GL_RGBA;
        texture.gl_type = GL_UNSIGNED_SHORT_5_5_5_1;
        break;

    case Pica::PixelFormat::RGBA4:
        internal_format = GL_RGBA;
        texture.gl_format = GL_RGBA;
        texture.gl_type = GL_UNSIGNED_SHORT_4_4_4_4;
        break;

    default:
        UNIMPLEMENTED();
    }

    state.texture_units[0].texture_2d = texture.resource.handle;
    state.Apply();

    glActiveTexture(GL_TEXTURE0);
    glTexImage2D(GL_TEXTURE_2D, 0, internal_format, width, height, 0, texture.gl_format,
                 texture.gl_type, nullptr);

    state.texture_units[0].texture_2d = 0;
    state.Apply();
}

/**
 * Draws a single texture to the emulator window, rotating the texture to correct for the 3DS's LCD
 * rotation.
 */
GLint RendererOpenGL::UploadScreenQuad(const void* vertices, std::size_t size) {
    static_assert(sizeof(ScreenRectVertex) * 4 == sizeof(float) * 16);
    ASSERT(size == sizeof(float) * 16);
    const std::size_t slot = screen_quad_next++ % SCREEN_QUAD_SLOTS;
    auto& cached = screen_quad_cache[slot];
    if (!screen_quad_valid[slot] || std::memcmp(cached.data(), vertices, size) != 0) {
        glBufferSubData(GL_ARRAY_BUFFER, slot * size, size, vertices);
        std::memcpy(cached.data(), vertices, size);
        screen_quad_valid[slot] = true;
    }
    return static_cast<GLint>(slot * 4);
}

void RendererOpenGL::DrawSingleScreen(const ScreenInfo& screen_info, float x, float y, float w,
                                      float h, Layout::DisplayOrientation orientation) {
    const auto& texcoords = screen_info.display_texcoords;

    std::array<ScreenRectVertex, 4> vertices;
    switch (orientation) {
    case Layout::DisplayOrientation::Landscape:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.bottom, texcoords.left),
            ScreenRectVertex(x + w, y, texcoords.bottom, texcoords.right),
            ScreenRectVertex(x, y + h, texcoords.top, texcoords.left),
            ScreenRectVertex(x + w, y + h, texcoords.top, texcoords.right),
        }};
        break;
    case Layout::DisplayOrientation::Portrait:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.bottom, texcoords.right),
            ScreenRectVertex(x + w, y, texcoords.top, texcoords.right),
            ScreenRectVertex(x, y + h, texcoords.bottom, texcoords.left),
            ScreenRectVertex(x + w, y + h, texcoords.top, texcoords.left),
        }};
        std::swap(h, w);
        break;
    case Layout::DisplayOrientation::LandscapeFlipped:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.top, texcoords.right),
            ScreenRectVertex(x + w, y, texcoords.top, texcoords.left),
            ScreenRectVertex(x, y + h, texcoords.bottom, texcoords.right),
            ScreenRectVertex(x + w, y + h, texcoords.bottom, texcoords.left),
        }};
        break;
    case Layout::DisplayOrientation::PortraitFlipped:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.top, texcoords.left),
            ScreenRectVertex(x + w, y, texcoords.bottom, texcoords.left),
            ScreenRectVertex(x, y + h, texcoords.top, texcoords.right),
            ScreenRectVertex(x + w, y + h, texcoords.bottom, texcoords.right),
        }};
        std::swap(h, w);
        break;
    default:
        LOG_ERROR(Render_OpenGL, "Unknown DisplayOrientation: {}", orientation);
        break;
    }

    const float scale_factor = GetResolutionScaleFactor().Factor();
    const bool sgsr = uniform_sgsr_enabled >= 0 &&
                      (&screen_info != &screen_infos[2] ||
                       Settings::values.screen_upscaling_bottom.GetValue());
    const GLuint sampler = samplers[sgsr ? 1 : Settings::values.filter_mode.GetValue()].handle;
    if (uniform_sgsr_enabled >= 0) {
        glUniform1i(uniform_sgsr_enabled, sgsr);
        glUniform1f(uniform_sgsr_sharpness,
                    Settings::values.screen_upscaling_sharpness.GetValue() / 100.0f);
        glUniform4f(uniform_sgsr_area, std::min(texcoords.top, texcoords.bottom),
                    std::min(texcoords.left, texcoords.right),
                    std::max(texcoords.top, texcoords.bottom),
                    std::max(texcoords.left, texcoords.right));
    }
    glUniform4f(uniform_i_resolution, static_cast<float>(screen_info.texture.width * scale_factor),
                static_cast<float>(screen_info.texture.height * scale_factor),
                1.0f / static_cast<float>(screen_info.texture.width * scale_factor),
                1.0f / static_cast<float>(screen_info.texture.height * scale_factor));
    glUniform4f(uniform_o_resolution, h, w, 1.0f / h, 1.0f / w);
    state.texture_units[0].texture_2d = screen_info.display_texture;
    state.texture_units[0].sampler = sampler;
    state.Apply();

    glDrawArrays(GL_TRIANGLE_STRIP, UploadScreenQuad(vertices.data(), sizeof(vertices)), 4);

    state.texture_units[0].texture_2d = 0;
    state.texture_units[0].sampler = 0;
    state.Apply();
}

/**
 * Draws a single texture to the emulator window, rotating the texture to correct for the 3DS's LCD
 * rotation.
 */
void RendererOpenGL::DrawSingleScreenStereo(const ScreenInfo& screen_info_l,
                                            const ScreenInfo& screen_info_r, float x, float y,
                                            float w, float h,
                                            Layout::DisplayOrientation orientation) {
    const auto& texcoords = screen_info_l.display_texcoords;

    std::array<ScreenRectVertex, 4> vertices;
    switch (orientation) {
    case Layout::DisplayOrientation::Landscape:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.bottom, texcoords.left),
            ScreenRectVertex(x + w, y, texcoords.bottom, texcoords.right),
            ScreenRectVertex(x, y + h, texcoords.top, texcoords.left),
            ScreenRectVertex(x + w, y + h, texcoords.top, texcoords.right),
        }};
        break;
    case Layout::DisplayOrientation::Portrait:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.bottom, texcoords.right),
            ScreenRectVertex(x + w, y, texcoords.top, texcoords.right),
            ScreenRectVertex(x, y + h, texcoords.bottom, texcoords.left),
            ScreenRectVertex(x + w, y + h, texcoords.top, texcoords.left),
        }};
        std::swap(h, w);
        break;
    case Layout::DisplayOrientation::LandscapeFlipped:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.top, texcoords.right),
            ScreenRectVertex(x + w, y, texcoords.top, texcoords.left),
            ScreenRectVertex(x, y + h, texcoords.bottom, texcoords.right),
            ScreenRectVertex(x + w, y + h, texcoords.bottom, texcoords.left),
        }};
        break;
    case Layout::DisplayOrientation::PortraitFlipped:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.top, texcoords.left),
            ScreenRectVertex(x + w, y, texcoords.bottom, texcoords.left),
            ScreenRectVertex(x, y + h, texcoords.top, texcoords.right),
            ScreenRectVertex(x + w, y + h, texcoords.bottom, texcoords.right),
        }};
        std::swap(h, w);
        break;
    default:
        LOG_ERROR(Render_OpenGL, "Unknown DisplayOrientation: {}", orientation);
        break;
    }

    const float scale_factor = GetResolutionScaleFactor().Factor();
    const GLuint sampler = samplers[Settings::values.filter_mode.GetValue()].handle;
    glUniform4f(uniform_i_resolution,
                static_cast<float>(screen_info_l.texture.width * scale_factor),
                static_cast<float>(screen_info_l.texture.height * scale_factor),
                1.0f / static_cast<float>(screen_info_l.texture.width * scale_factor),
                1.0f / static_cast<float>(screen_info_l.texture.height * scale_factor));
    glUniform4f(uniform_o_resolution, h, w, 1.0f / h, 1.0f / w);
    state.texture_units[0].texture_2d = screen_info_l.display_texture;
    state.texture_units[1].texture_2d = screen_info_r.display_texture;
    state.texture_units[0].sampler = sampler;
    state.texture_units[1].sampler = sampler;
    state.Apply();

    glDrawArrays(GL_TRIANGLE_STRIP, UploadScreenQuad(vertices.data(), sizeof(vertices)), 4);

    state.texture_units[0].texture_2d = 0;
    state.texture_units[1].texture_2d = 0;
    state.texture_units[0].sampler = 0;
    state.texture_units[1].sampler = 0;
    state.Apply();
}

/**
 * Draws the emulated screens to the emulator window.
 */
void RendererOpenGL::DrawScreens(const Layout::FramebufferLayout& layout, bool flipped) {
    screen_quad_next = 0;
    if (settings.bg_color_update_requested.exchange(false)) {
        // Update background color before drawing
        glClearColor(Settings::values.bg_red.GetValue(), Settings::values.bg_green.GetValue(),
                     Settings::values.bg_blue.GetValue(), 1.0f);
    }

    if (settings.shader_update_requested.exchange(false)) {
        // Update fragment shader before drawing
        shader.Release();
        // Link shaders and get variable locations
        ReloadShader(layout.render_3d_mode);
    }

    const auto& top_screen = layout.top_screen;
    const auto& bottom_screen = layout.bottom_screen;

    glViewport(0, 0, layout.width, layout.height);
    if (render_window.NeedsClearing()) {
        glClear(GL_COLOR_BUFFER_BIT);
    }

    // Set projection matrix
    std::array<GLfloat, 3 * 2> ortho_matrix =
        MakeOrthographicMatrix((float)layout.width, (float)layout.height, flipped);
    glUniformMatrix3x2fv(uniform_modelview_matrix, 1, GL_FALSE, ortho_matrix.data());

    // Bind texture in Texture Unit 0
    glUniform1i(uniform_color_texture, 0);

    const bool stereo_single_screen =
        layout.render_3d_mode == Settings::StereoRenderOption::Anaglyph ||
        layout.render_3d_mode == Settings::StereoRenderOption::Interlaced ||
        layout.render_3d_mode == Settings::StereoRenderOption::ReverseInterlaced;

    // Bind a second texture for the right eye if in Anaglyph mode
    if (stereo_single_screen) {
        glUniform1i(uniform_color_texture_r, 1);
    }

    glUniform1i(uniform_layer, 0);
    if (!Settings::values.swap_screen.GetValue()) {
        DrawTopScreen(layout, top_screen);
        glUniform1i(uniform_layer, 0);
        ApplySecondLayerOpacity(layout.bottom_opacity);
        DrawBottomScreen(layout, bottom_screen);
    } else {
        DrawBottomScreen(layout, bottom_screen);
        glUniform1i(uniform_layer, 0);
        ApplySecondLayerOpacity(layout.top_opacity);
        DrawTopScreen(layout, top_screen);
    }

    if (layout.additional_screen_enabled) {
        const auto& additional_screen = layout.additional_screen;
        if (!layout.additional_screen_is_bottom) {
            DrawTopScreen(layout, additional_screen);
        } else {
            DrawBottomScreen(layout, additional_screen);
        }
    }
    ResetSecondLayerOpacity();
}

void RendererOpenGL::ApplySecondLayerOpacity(float opacity) {
    state.blend.src_rgb_func = GL_CONSTANT_ALPHA;
    state.blend.src_a_func = GL_CONSTANT_ALPHA;
    state.blend.dst_a_func = GL_ONE_MINUS_CONSTANT_ALPHA;
    state.blend.dst_rgb_func = GL_ONE_MINUS_CONSTANT_ALPHA;
    state.blend.color.alpha = opacity;
}

void RendererOpenGL::ResetSecondLayerOpacity() {
    state.blend.src_rgb_func = GL_ONE;
    state.blend.dst_rgb_func = GL_ZERO;
    state.blend.src_a_func = GL_ONE;
    state.blend.dst_a_func = GL_ZERO;
    state.blend.color.alpha = 0.0f;
}

void RendererOpenGL::DrawTopScreen(const Layout::FramebufferLayout& layout,
                                   const Common::Rectangle<u32>& top_screen) {
    if (!layout.top_screen_enabled) {
        return;
    }
    int leftside, rightside;
    leftside = Settings::values.swap_eyes_3d.GetValue() ? 1 : 0;
    rightside = Settings::values.swap_eyes_3d.GetValue() ? 0 : 1;

    const float top_screen_left = static_cast<float>(top_screen.left);
    const float top_screen_top = static_cast<float>(top_screen.top);
    const float top_screen_width = static_cast<float>(top_screen.GetWidth());
    const float top_screen_height = static_cast<float>(top_screen.GetHeight());

    const auto orientation = layout.is_rotated ? Layout::DisplayOrientation::Landscape
                                               : Layout::DisplayOrientation::Portrait;
    switch (layout.render_3d_mode) {
    case Settings::StereoRenderOption::Off: {
        const int eye = static_cast<int>(Settings::values.mono_render_option.GetValue());
        DrawSingleScreen(screen_infos[eye], top_screen_left, top_screen_top, top_screen_width,
                         top_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::SideBySide: {
        DrawSingleScreen(screen_infos[leftside], top_screen_left / 2, top_screen_top,
                         top_screen_width / 2, top_screen_height, orientation);
        glUniform1i(uniform_layer, 1);
        DrawSingleScreen(screen_infos[rightside],
                         static_cast<float>((top_screen_left / 2) + (layout.width / 2)),
                         top_screen_top, top_screen_width / 2, top_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::SideBySideFull: {
        DrawSingleScreen(screen_infos[leftside], top_screen_left, top_screen_top, top_screen_width,
                         top_screen_height, orientation);
        glUniform1i(uniform_layer, 1);
        DrawSingleScreen(screen_infos[rightside],
                         static_cast<float>(top_screen_left + layout.width / 2), top_screen_top,
                         top_screen_width, top_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::CardboardVR: {
        DrawSingleScreen(screen_infos[leftside], top_screen_left, top_screen_top, top_screen_width,
                         top_screen_height, orientation);
        glUniform1i(uniform_layer, 1);
        DrawSingleScreen(
            screen_infos[rightside],
            static_cast<float>(layout.cardboard.top_screen_right_eye + (layout.width / 2)),
            top_screen_top, top_screen_width, top_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::Anaglyph:
    case Settings::StereoRenderOption::Interlaced:
    case Settings::StereoRenderOption::ReverseInterlaced: {
        DrawSingleScreenStereo(screen_infos[leftside], screen_infos[rightside], top_screen_left,
                               top_screen_top, top_screen_width, top_screen_height, orientation);
        break;
    }
    }
}

void RendererOpenGL::DrawBottomScreen(const Layout::FramebufferLayout& layout,
                                      const Common::Rectangle<u32>& bottom_screen) {
    if (!layout.bottom_screen_enabled) {
        return;
    }

    const float bottom_screen_left = static_cast<float>(bottom_screen.left);
    const float bottom_screen_top = static_cast<float>(bottom_screen.top);
    const float bottom_screen_width = static_cast<float>(bottom_screen.GetWidth());
    const float bottom_screen_height = static_cast<float>(bottom_screen.GetHeight());

    const auto orientation = layout.is_rotated ? Layout::DisplayOrientation::Landscape
                                               : Layout::DisplayOrientation::Portrait;

    switch (layout.render_3d_mode) {
    case Settings::StereoRenderOption::Off: {
        DrawSingleScreen(screen_infos[2], bottom_screen_left, bottom_screen_top,
                         bottom_screen_width, bottom_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::SideBySide: // Bottom screen is identical on both sides
    {

        DrawSingleScreen(screen_infos[2], bottom_screen_left / 2, bottom_screen_top,
                         bottom_screen_width / 2, bottom_screen_height, orientation);
        glUniform1i(uniform_layer, 1);
        DrawSingleScreen(
            screen_infos[2], static_cast<float>((bottom_screen_left / 2) + (layout.width / 2)),
            bottom_screen_top, bottom_screen_width / 2, bottom_screen_height, orientation);

        break;
    }
    case Settings::StereoRenderOption::SideBySideFull: {
        DrawSingleScreen(screen_infos[2], bottom_screen_left, bottom_screen_top,
                         bottom_screen_width, bottom_screen_height, orientation);
        glUniform1i(uniform_layer, 1);
        DrawSingleScreen(screen_infos[2], bottom_screen_left + layout.width / 2, bottom_screen_top,
                         bottom_screen_width, bottom_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::CardboardVR: {
        DrawSingleScreen(screen_infos[2], bottom_screen_left, bottom_screen_top,
                         bottom_screen_width, bottom_screen_height, orientation);
        glUniform1i(uniform_layer, 1);
        DrawSingleScreen(
            screen_infos[2],
            static_cast<float>(layout.cardboard.bottom_screen_right_eye + (layout.width / 2)),
            bottom_screen_top, bottom_screen_width, bottom_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::Anaglyph:
    case Settings::StereoRenderOption::Interlaced:
    case Settings::StereoRenderOption::ReverseInterlaced: {
        DrawSingleScreenStereo(screen_infos[2], screen_infos[2], bottom_screen_left,
                               bottom_screen_top, bottom_screen_width, bottom_screen_height,
                               orientation);
        break;
    }
    }
}

void RendererOpenGL::TryPresent(int timeout_ms, bool is_secondary) {
    const auto& window = is_secondary ? *secondary_window : render_window;
    const auto& layout = window.GetFramebufferLayout();
    auto frame = window.mailbox->TryGetPresentFrame(timeout_ms);
    if (!frame) {
        LOG_DEBUG(Render_OpenGL, "TryGetPresentFrame returned no frame to present");
        return;
    }

    // Clearing before a full overwrite of a fbo can signal to drivers that they can avoid a
    // readback since we won't be doing any blending
    glClear(GL_COLOR_BUFFER_BIT);

    // Recreate the presentation FBO if the color attachment was changed
    if (frame->color_reloaded) {
        LOG_DEBUG(Render_OpenGL, "Reloading present frame");
        window.mailbox->ReloadPresentFrame(frame, layout.width, layout.height);
    }
    glWaitSync(frame->render_fence, 0, GL_TIMEOUT_IGNORED);
    // INTEL workaround.
    // Normally we could just delete the draw fence here, but due to driver bugs, we can just delete
    // it on the emulation thread without too much penalty
    // glDeleteSync(frame.render_sync);
    // frame.render_sync = 0;

    glBindFramebuffer(GL_READ_FRAMEBUFFER, frame->present.handle);
    glBlitFramebuffer(0, 0, frame->width, frame->height, 0, 0, layout.width, layout.height,
                      GL_COLOR_BUFFER_BIT, GL_LINEAR);

    // Delete the fence if we're re-presenting to avoid leaking fences
    if (frame->present_fence) {
        glDeleteSync(frame->present_fence);
    }

    /* insert fence for the main thread to block on */
    frame->present_fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    glFlush();

    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
}

void RendererOpenGL::PrepareVideoDumping() {
    auto* mailbox = static_cast<OGLVideoDumpingMailbox*>(frame_dumper.mailbox.get());
    {
        std::scoped_lock lock{mailbox->swap_chain_lock};
        mailbox->quit = false;
    }
    frame_dumper.StartDumping();
}

void RendererOpenGL::CleanupVideoDumping() {
    frame_dumper.StopDumping();
    auto* mailbox = static_cast<OGLVideoDumpingMailbox*>(frame_dumper.mailbox.get());
    {
        std::scoped_lock lock{mailbox->swap_chain_lock};
        mailbox->quit = true;
    }
    mailbox->free_cv.notify_one();
}

} // namespace OpenGL
