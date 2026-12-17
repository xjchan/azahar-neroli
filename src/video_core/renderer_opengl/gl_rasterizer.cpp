// Copyright 2022-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <cstdlib>
#include <string_view>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include "common/alignment.h"
#include "common/assert.h"
#include "common/literals.h"
#include "common/logging/log.h"
#include "common/math_util.h"
#include "common/microprofile.h"
#include "core/core.h"
#include "core/loader/loader.h"
#include "video_core/frame_liveness.h"
#include "video_core/gl_render_thread.h"
#include "video_core/gpu.h"
#include "video_core/pica/pica_core.h"
#include "video_core/renderer_opengl/gl_pass_stats.h"
#include "video_core/renderer_opengl/gl_present_skip.h"
#include "video_core/renderer_opengl/gl_rasterizer.h"
#include "video_core/renderer_opengl/pica_to_gl.h"
#include "video_core/renderer_opengl/renderer_opengl.h"
#include "video_core/shader/generator/shader_gen.h"
#include "video_core/texture/texture_decode.h"

namespace OpenGL {

namespace {

MICROPROFILE_DEFINE(OpenGL_VAO, "OpenGL", "Vertex Array Setup", MP_RGB(255, 128, 0));
MICROPROFILE_DEFINE(OpenGL_VS, "OpenGL", "Vertex Shader Setup", MP_RGB(192, 128, 128));
MICROPROFILE_DEFINE(OpenGL_GS, "OpenGL", "Geometry Shader Setup", MP_RGB(128, 192, 128));
MICROPROFILE_DEFINE(OpenGL_Drawing, "OpenGL", "Drawing", MP_RGB(128, 128, 192));
MICROPROFILE_DEFINE(OpenGL_Display, "OpenGL", "Display", MP_RGB(128, 128, 192));

using VideoCore::SurfaceType;
using namespace Common::Literals;
using namespace Pica::Shader::Generator;

constexpr std::size_t VERTEX_BUFFER_SIZE = 16_MiB;
constexpr std::size_t INDEX_BUFFER_SIZE = 2_MiB;
constexpr std::size_t UNIFORM_BUFFER_SIZE = 8_MiB;
constexpr std::size_t TEXTURE_BUFFER_SIZE = 2_MiB;

/// PEEL_GL_INDEX_SINGLE_READ (default 1): the indices of a draw are read from the emulated
/// memory once, into a copy of the core's own: the lowest and highest vertex are found in that
/// copy and that copy is what goes to the index buffer. 0: as before (two reads)
bool IndexSingleRead() {
    static const bool on = [] {
        const char* v = std::getenv("PEEL_GL_INDEX_SINGLE_READ");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

/// PEEL_GL_CHECK_INDEX=1 (default off): see RasterizerOpenGL::CheckIndexRead
bool IndexCheckOn() {
    static const bool on = [] {
        const char* v = std::getenv("PEEL_GL_CHECK_INDEX");
        const bool enabled = v != nullptr && v[0] == '1';
        if (enabled) {
            PresentSkip::index_check.on.store(true);
        }
        return enabled;
    }();
    return on;
}

GLenum MakePrimitiveMode(Pica::PipelineRegs::TriangleTopology topology) {
    switch (topology) {
    case Pica::PipelineRegs::TriangleTopology::Shader:
    case Pica::PipelineRegs::TriangleTopology::List:
        return GL_TRIANGLES;
    case Pica::PipelineRegs::TriangleTopology::Fan:
        return GL_TRIANGLE_FAN;
    case Pica::PipelineRegs::TriangleTopology::Strip:
        return GL_TRIANGLE_STRIP;
    default:
        UNREACHABLE();
    }
    return GL_TRIANGLES;
}

GLenum MakeAttributeType(Pica::PipelineRegs::VertexAttributeFormat format) {
    switch (format) {
    case Pica::PipelineRegs::VertexAttributeFormat::BYTE:
        return GL_BYTE;
    case Pica::PipelineRegs::VertexAttributeFormat::UBYTE:
        return GL_UNSIGNED_BYTE;
    case Pica::PipelineRegs::VertexAttributeFormat::SHORT:
        return GL_SHORT;
    case Pica::PipelineRegs::VertexAttributeFormat::FLOAT:
        return GL_FLOAT;
    }
    return GL_UNSIGNED_BYTE;
}

[[nodiscard]] GLsizeiptr TextureBufferSize(const Driver& driver, bool is_lf) {
    // Use the smallest texel size from the texel views
    // which corresponds to GL_RG32F
    GLint max_texel_buffer_size;
    glGetIntegerv(GL_MAX_TEXTURE_BUFFER_SIZE, &max_texel_buffer_size);
    GLsizeiptr candidate = std::min<GLsizeiptr>(max_texel_buffer_size * 8ULL, TEXTURE_BUFFER_SIZE);

    if (driver.HasBug(DriverBug::SlowTextureBufferWithBigSize) && !is_lf) {
        constexpr GLsizeiptr FIXUP_TEXTURE_BUFFER_SIZE = static_cast<GLsizeiptr>(1 << 14); // 16384
        return FIXUP_TEXTURE_BUFFER_SIZE;
    }

    return candidate;
}

} // Anonymous namespace

namespace {

/// Whether fragment shaders are to leave depth and the scissor to the host where they can
/// (AZAHAR_GL_HOST_DEPTH=1), and the one piece of state that is set once for it: the depth of
/// clip space from zero to one, as the console has it. Only with a context of the renderer's
/// own (the render thread), for the frontend does not expect that state in its context.
bool UseSeparablePrograms(const Driver& driver) {
    if (!driver.IsOpenGLES()) {
        return true;
    }
    const char* value = std::getenv("PEEL_GLES_SEPARABLE_SHADERS");
    if (!value || std::strcmp(value, "1") != 0) {
        return false;
    }
    const bool available = GLAD_GL_ES_VERSION_3_1 && glUseProgramStages &&
                           glBindProgramPipeline && glGenProgramPipelines &&
                           VideoCore::GlRenderThread::Active();
    LOG_INFO(Render_OpenGL, "GLES separable shader programs: {}", available);
    return available;
}

bool SetUpHostDepth(const Driver& driver) {
    const char* asked = std::getenv("AZAHAR_GL_HOST_DEPTH");
    if (!asked || asked[0] != '1') {
        return false;
    }
    if (!VideoCore::GlRenderThread::Active() || !driver.IsOpenGLES()) {
        LOG_WARNING(Render_OpenGL, "AZAHAR_GL_HOST_DEPTH needs the render thread and OpenGL ES");
        return false;
    }
    bool has_clip_control = false;
    GLint count = 0;
    glGetIntegerv(GL_NUM_EXTENSIONS, &count);
    for (GLint i = 0; i < count && !has_clip_control; i++) {
        has_clip_control =
            std::strcmp(reinterpret_cast<const char*>(glGetStringi(GL_EXTENSIONS, i)),
                        "GL_EXT_clip_control") == 0;
    }
    using GetProc = void* (*)(const char*);
    using ClipControl = void (*)(GLenum, GLenum);
    ClipControl clip_control = nullptr;
    if (has_clip_control) {
        if (const auto get_proc =
                reinterpret_cast<GetProc>(dlsym(RTLD_DEFAULT, "eglGetProcAddress"))) {
            clip_control = reinterpret_cast<ClipControl>(get_proc("glClipControlEXT"));
        }
    }
    if (!clip_control) {
        LOG_WARNING(Render_OpenGL, "AZAHAR_GL_HOST_DEPTH needs GL_EXT_clip_control");
        return false;
    }
    constexpr GLenum LOWER_LEFT = 0x8CA1;
    constexpr GLenum ZERO_TO_ONE = 0x935F;
    clip_control(LOWER_LEFT, ZERO_TO_ONE);
    LOG_INFO(Render_OpenGL, "Depth range and scissor are the host's, not the shaders'");
    return true;
}

} // Anonymous namespace

RasterizerOpenGL::RasterizerOpenGL(Memory::MemorySystem& memory, Pica::PicaCore& pica,
                                   VideoCore::CustomTexManager& custom_tex_manager,
                                   VideoCore::RendererBase& renderer, Driver& driver_)
    : VideoCore::RasterizerAccelerated{memory, pica}, driver{driver_},
      render_window{renderer.GetRenderWindow()}, runtime{driver, renderer},
      res_cache{memory, custom_tex_manager, runtime, regs, renderer},
      vertex_buffer{driver, GL_ARRAY_BUFFER, VERTEX_BUFFER_SIZE},
      uniform_buffer{driver, GL_UNIFORM_BUFFER, UNIFORM_BUFFER_SIZE},
      index_buffer{driver, GL_ELEMENT_ARRAY_BUFFER, INDEX_BUFFER_SIZE},
      texture_buffer{driver, GL_TEXTURE_BUFFER, TextureBufferSize(driver, false), false,
                     "texbuf-proctex"},
      texture_lf_buffer{driver, GL_TEXTURE_BUFFER, TextureBufferSize(driver, true), false,
                        "texbuf-lighting-fog"} {
    for (auto& a : default_attrib_cache) {
        a.fill(std::numeric_limits<float>::quiet_NaN());
    }
    default_attrib_cache_on = !std::getenv("AZAHAR_NO_ATTRIB_CACHE");
    host_depth_and_scissor = SetUpHostDepth(driver);
    ShaderProgramManager::UseHostDepthAndScissor(host_depth_and_scissor);

    // Clipping plane 0 is always enabled for PICA fixed clip plane z <= 0
    state.clip_distance[0] = true;

    // Generate VAO
    sw_vao.Create();
    hw_vao.Create();

    glGetIntegerv(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &uniform_buffer_alignment);
    uniform_size_aligned_vs_pica =
        Common::AlignUp<std::size_t>(sizeof(VSPicaUniformData), uniform_buffer_alignment);
    uniform_size_aligned_vs =
        Common::AlignUp<std::size_t>(sizeof(VSUniformData), uniform_buffer_alignment);
    uniform_size_aligned_fs =
        Common::AlignUp<std::size_t>(sizeof(FSUniformData), uniform_buffer_alignment);

    // Set vertex attributes for software shader path
    state.draw.vertex_array = sw_vao.handle;
    state.draw.vertex_buffer = vertex_buffer.GetHandle();
    state.Apply();

    glVertexAttribPointer(ATTRIBUTE_POSITION, 4, GL_FLOAT, GL_FALSE, sizeof(HardwareVertex),
                          (GLvoid*)offsetof(HardwareVertex, position));
    glEnableVertexAttribArray(ATTRIBUTE_POSITION);

    glVertexAttribPointer(ATTRIBUTE_COLOR, 4, GL_FLOAT, GL_FALSE, sizeof(HardwareVertex),
                          (GLvoid*)offsetof(HardwareVertex, color));
    glEnableVertexAttribArray(ATTRIBUTE_COLOR);

    glVertexAttribPointer(ATTRIBUTE_TEXCOORD0, 2, GL_FLOAT, GL_FALSE, sizeof(HardwareVertex),
                          (GLvoid*)offsetof(HardwareVertex, tex_coord0));
    glVertexAttribPointer(ATTRIBUTE_TEXCOORD1, 2, GL_FLOAT, GL_FALSE, sizeof(HardwareVertex),
                          (GLvoid*)offsetof(HardwareVertex, tex_coord1));
    glVertexAttribPointer(ATTRIBUTE_TEXCOORD2, 2, GL_FLOAT, GL_FALSE, sizeof(HardwareVertex),
                          (GLvoid*)offsetof(HardwareVertex, tex_coord2));
    glEnableVertexAttribArray(ATTRIBUTE_TEXCOORD0);
    glEnableVertexAttribArray(ATTRIBUTE_TEXCOORD1);
    glEnableVertexAttribArray(ATTRIBUTE_TEXCOORD2);

    glVertexAttribPointer(ATTRIBUTE_TEXCOORD0_W, 1, GL_FLOAT, GL_FALSE, sizeof(HardwareVertex),
                          (GLvoid*)offsetof(HardwareVertex, tex_coord0_w));
    glEnableVertexAttribArray(ATTRIBUTE_TEXCOORD0_W);

    glVertexAttribPointer(ATTRIBUTE_NORMQUAT, 4, GL_FLOAT, GL_FALSE, sizeof(HardwareVertex),
                          (GLvoid*)offsetof(HardwareVertex, normquat));
    glEnableVertexAttribArray(ATTRIBUTE_NORMQUAT);

    glVertexAttribPointer(ATTRIBUTE_VIEW, 3, GL_FLOAT, GL_FALSE, sizeof(HardwareVertex),
                          (GLvoid*)offsetof(HardwareVertex, view));
    glEnableVertexAttribArray(ATTRIBUTE_VIEW);

    // Allocate and bind texture buffer lut textures
    texture_buffer_lut_lf.Create();
    texture_buffer_lut_rg.Create();
    texture_buffer_lut_rgba.Create();
    state.texture_buffer_lut_lf.texture_buffer = texture_buffer_lut_lf.handle;
    state.texture_buffer_lut_rg.texture_buffer = texture_buffer_lut_rg.handle;
    state.texture_buffer_lut_rgba.texture_buffer = texture_buffer_lut_rgba.handle;
    state.Apply();
    glActiveTexture(TextureUnits::TextureBufferLUT_LF.Enum());
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RG32F, texture_lf_buffer.GetHandle());
    glActiveTexture(TextureUnits::TextureBufferLUT_RG.Enum());
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RG32F, texture_buffer.GetHandle());
    glActiveTexture(TextureUnits::TextureBufferLUT_RGBA.Enum());
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA32F, texture_buffer.GetHandle());

    // Bind index buffer for hardware shader path
    state.draw.vertex_array = hw_vao.handle;
    state.Apply();
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, index_buffer.GetHandle());

    glEnable(GL_BLEND);

    if (!driver.IsOpenGLES()) {
        glEnable(GL_MULTISAMPLE);
    }
    if (glMinSampleShading) {
        glEnable(GL_SAMPLE_SHADING);
        glMinSampleShading(1.0f);
    }
}

RasterizerOpenGL::~RasterizerOpenGL() = default;

// Where OpenGL has a thread of its own (VideoCore::GlRenderThread), what another thread asks
// of the rasterizer is done there, and waited for
#define GL_THREAD_HOP(call)                                                                        \
    if (!VideoCore::GlRenderThread::OnRenderThread()) [[unlikely]] {                               \
        VideoCore::GlRenderThread::Run([&] { call; });                                             \
        return;                                                                                    \
    }
#define GL_THREAD_HOP_RESULT(call)                                                                 \
    if (!VideoCore::GlRenderThread::OnRenderThread()) [[unlikely]] {                               \
        bool result = false;                                                                       \
        VideoCore::GlRenderThread::Run([&] { result = call; });                                    \
        return result;                                                                             \
    }

void RasterizerOpenGL::TickFrame() {
    res_cache.TickFrame();
    frame_number++;
    if (target_runs.size() > 32) {
        std::erase_if(target_runs, [this](const auto& entry) {
            return frame_number - entry.second.last > 8;
        });
    }
    if (curr_shader_manager) {
        curr_shader_manager->BeginFrame();
    }
}

void RasterizerOpenGL::LoadDefaultDiskResources(
    const std::atomic_bool& stop_loading, const VideoCore::DiskResourceLoadCallback& callback) {
    GL_THREAD_HOP(LoadDefaultDiskResources(stop_loading, callback));
    // First element in vector is the default one and cannot be removed.
    u64 program_id;
    if (Core::System::GetInstance().GetAppLoader().ReadProgramId(program_id) !=
        Loader::ResultStatus::Success) {
        program_id = 0;
    }

    shader_managers.clear();
    curr_shader_manager = shader_managers.emplace_back(std::make_shared<ShaderProgramManager>(
        render_window, driver, program_id, UseSeparablePrograms(driver)));

    curr_shader_manager->LoadDiskCache(stop_loading, callback, accurate_mul);
}

void RasterizerOpenGL::SwitchDiskResources(u64 title_id) {
    GL_THREAD_HOP(SwitchDiskResources(title_id));
    // NOTE: curr_shader_manager can be null if emulation restarted without calling
    // LoadDefaultDiskResources

    // Check if the current manager is for the specified TID.
    if (curr_shader_manager && curr_shader_manager->GetProgramID() == title_id) {
        return;
    }

    // Search for an existing manager
    size_t new_pos = 0;
    for (new_pos = 0; new_pos < shader_managers.size(); new_pos++) {
        if (shader_managers[new_pos]->GetProgramID() == title_id) {
            break;
        }
    }
    // Manager does not exist, create it and append to the end
    if (new_pos >= shader_managers.size()) {
        new_pos = shader_managers.size();
        auto& new_manager = shader_managers.emplace_back(std::make_shared<ShaderProgramManager>(
            render_window, driver, title_id, UseSeparablePrograms(driver)));

        if (switch_disk_resources_callback) {
            switch_disk_resources_callback(VideoCore::LoadCallbackStage::Prepare, 0, 0, "");
        }

        std::atomic_bool stop_loading;
        new_manager->LoadDiskCache(stop_loading, switch_disk_resources_callback, accurate_mul);

        if (switch_disk_resources_callback) {
            switch_disk_resources_callback(VideoCore::LoadCallbackStage::Complete, 0, 0, "");
        }
    }

    auto is_applet = [](u64 tid) {
        constexpr u32 APPLET_TID_HIGH = 0x00040030;
        return static_cast<u32>(tid >> 32) == APPLET_TID_HIGH;
    };

    bool prev_applet = curr_shader_manager ? is_applet(curr_shader_manager->GetProgramID()) : false;
    bool new_applet = is_applet(shader_managers[new_pos]->GetProgramID());
    curr_shader_manager = shader_managers[new_pos];

    if (prev_applet) {
        // If we came from an applet, clean up all other applets
        for (auto it = shader_managers.begin(); it != shader_managers.end();) {
            if (it == shader_managers.begin() || *it == curr_shader_manager ||
                !is_applet((*it)->GetProgramID())) {
                it++;
                continue;
            }
            it = shader_managers.erase(it);
        }
    }
    if (!new_applet) {
        // If we are going into a non-applet, clean up everything
        for (auto it = shader_managers.begin(); it != shader_managers.end();) {
            if (it == shader_managers.begin() || *it == curr_shader_manager) {
                it++;
                continue;
            }
            it = shader_managers.erase(it);
        }
    }
}

void RasterizerOpenGL::SyncDrawState() {
    SyncDrawUniforms();

    // SyncClipEnabled();
    state.clip_distance[1] = regs.rasterizer.clip_enable != 0;
    // SyncCullMode();
    state.cull.enabled = regs.rasterizer.cull_mode != Pica::RasterizerRegs::CullMode::KeepAll &&
                         regs.rasterizer.cull_mode != Pica::RasterizerRegs::CullMode::KeepAll2;
    if (state.cull.enabled) {
        state.cull.front_face =
            regs.rasterizer.cull_mode == Pica::RasterizerRegs::CullMode::KeepClockWise ? GL_CW
                                                                                       : GL_CCW;
    }
    // If the framebuffer is flipped, vertex shader flips vertex y, so invert culling
    const bool is_flipped = regs.framebuffer.framebuffer.IsFlipped();
    state.cull.mode = is_flipped && state.cull.enabled ? GL_FRONT : GL_BACK;
    // SyncBlendEnabled();
    state.blend.enabled = (regs.framebuffer.output_merger.alphablend_enable == 1);
    // SyncBlendFuncs();
    const bool has_minmax_factor = driver.HasBlendMinMaxFactor();
    state.blend.rgb_equation = PicaToGL::BlendEquation(
        regs.framebuffer.output_merger.alpha_blending.blend_equation_rgb, has_minmax_factor);
    state.blend.a_equation = PicaToGL::BlendEquation(
        regs.framebuffer.output_merger.alpha_blending.blend_equation_a, has_minmax_factor);
    state.blend.src_rgb_func =
        PicaToGL::BlendFunc(regs.framebuffer.output_merger.alpha_blending.factor_source_rgb);
    state.blend.dst_rgb_func =
        PicaToGL::BlendFunc(regs.framebuffer.output_merger.alpha_blending.factor_dest_rgb);
    state.blend.src_a_func =
        PicaToGL::BlendFunc(regs.framebuffer.output_merger.alpha_blending.factor_source_a);
    state.blend.dst_a_func =
        PicaToGL::BlendFunc(regs.framebuffer.output_merger.alpha_blending.factor_dest_a);
    if (!has_minmax_factor) {
        // Blending with min/max equations is emulated in the fragment shader so
        // configure blending to not modify the incoming fragment color.
        emulate_minmax_blend = false;
        if (state.EmulateColorBlend()) {
            emulate_minmax_blend = true;
            state.blend.rgb_equation = GL_FUNC_ADD;
            state.blend.src_rgb_func = GL_ONE;
            state.blend.dst_rgb_func = GL_ZERO;
        }
        if (state.EmulateAlphaBlend()) {
            emulate_minmax_blend = true;
            state.blend.a_equation = GL_FUNC_ADD;
            state.blend.src_a_func = GL_ONE;
            state.blend.dst_a_func = GL_ZERO;
        }
    }
    // SyncBlendColor();
    const auto blend_color = PicaToGL::ColorRGBA8(regs.framebuffer.output_merger.blend_const.raw);
    state.blend.color.red = blend_color[0];
    state.blend.color.green = blend_color[1];
    state.blend.color.blue = blend_color[2];
    state.blend.color.alpha = blend_color[3];
    // SyncLogicOp();
    // SyncColorWriteMask();
    state.logic_op = PicaToGL::LogicOp(regs.framebuffer.output_merger.logic_op);
    if (driver.IsOpenGLES() && !regs.framebuffer.output_merger.alphablend_enable &&
        regs.framebuffer.output_merger.logic_op == Pica::FramebufferRegs::LogicOp::NoOp) {
        // Color output is disabled by logic operation. We use color write mask to skip
        // color but allow depth write.
        state.color_mask = {};
    } else {
        auto is_color_write_enabled = [&](u32 value) {
            return (regs.framebuffer.framebuffer.allow_color_write != 0 && value != 0) ? GL_TRUE
                                                                                       : GL_FALSE;
        };
        state.color_mask.red_enabled =
            is_color_write_enabled(regs.framebuffer.output_merger.red_enable);
        state.color_mask.green_enabled =
            is_color_write_enabled(regs.framebuffer.output_merger.green_enable);
        state.color_mask.blue_enabled =
            is_color_write_enabled(regs.framebuffer.output_merger.blue_enable);
        state.color_mask.alpha_enabled =
            is_color_write_enabled(regs.framebuffer.output_merger.alpha_enable);
    }
    // SyncStencilTest();
    state.stencil.test_enabled =
        regs.framebuffer.output_merger.stencil_test.enable &&
        regs.framebuffer.framebuffer.depth_format == Pica::FramebufferRegs::DepthFormat::D24S8;
    state.stencil.test_func =
        PicaToGL::CompareFunc(regs.framebuffer.output_merger.stencil_test.func);
    state.stencil.test_ref = regs.framebuffer.output_merger.stencil_test.reference_value;
    state.stencil.test_mask = regs.framebuffer.output_merger.stencil_test.input_mask;
    state.stencil.action_stencil_fail =
        PicaToGL::StencilOp(regs.framebuffer.output_merger.stencil_test.action_stencil_fail);
    state.stencil.action_depth_fail =
        PicaToGL::StencilOp(regs.framebuffer.output_merger.stencil_test.action_depth_fail);
    state.stencil.action_depth_pass =
        PicaToGL::StencilOp(regs.framebuffer.output_merger.stencil_test.action_depth_pass);
    // SyncDepthTest();
    state.depth.test_enabled = regs.framebuffer.output_merger.depth_test_enable == 1 ||
                               regs.framebuffer.output_merger.depth_write_enable == 1;
    state.depth.test_func =
        regs.framebuffer.output_merger.depth_test_enable == 1
            ? PicaToGL::CompareFunc(regs.framebuffer.output_merger.depth_test_func)
            : GL_ALWAYS;
    // SyncStencilWriteMask();
    state.stencil.write_mask =
        (regs.framebuffer.framebuffer.allow_depth_stencil_write != 0)
            ? static_cast<GLuint>(regs.framebuffer.output_merger.stencil_test.write_mask)
            : 0;
    // SyncDepthWriteMask();
    state.depth.write_mask = (regs.framebuffer.framebuffer.allow_depth_stencil_write != 0 &&
                              regs.framebuffer.output_merger.depth_write_enable)
                                 ? GL_TRUE
                                 : GL_FALSE;
}

void RasterizerOpenGL::SetupVertexArray(u8* array_ptr, GLintptr buffer_offset,
                                        GLuint vs_input_index_min, GLuint vs_input_index_max) {
    MICROPROFILE_SCOPE(OpenGL_VAO);
    const auto& vertex_attributes = regs.pipeline.vertex_attributes;
    PAddr base_address = vertex_attributes.GetPhysicalBaseAddress();

    state.draw.vertex_array = hw_vao.handle;
    state.draw.vertex_buffer = vertex_buffer.GetHandle();
    state.Apply();

    std::array<bool, 16> enable_attributes{};

    for (const auto& loader : vertex_attributes.attribute_loaders) {
        if (loader.component_count == 0 || loader.byte_count == 0) {
            continue;
        }

        u32 offset = 0;
        for (u32 comp = 0; comp < loader.component_count && comp < 12; ++comp) {
            u32 attribute_index = loader.GetComponent(comp);
            if (attribute_index < 12) {
                if (vertex_attributes.GetNumElements(attribute_index) != 0) {
                    offset = Common::AlignUp(
                        offset, vertex_attributes.GetElementSizeInBytes(attribute_index));

                    u32 input_reg = regs.vs.GetRegisterForAttribute(attribute_index);
                    GLint size = vertex_attributes.GetNumElements(attribute_index);
                    GLenum type = MakeAttributeType(vertex_attributes.GetFormat(attribute_index));
                    GLsizei stride = loader.byte_count;
                    glVertexAttribPointer(input_reg, size, type, GL_FALSE, stride,
                                          reinterpret_cast<GLvoid*>(buffer_offset + offset));
                    enable_attributes[input_reg] = true;

                    offset += vertex_attributes.GetStride(attribute_index);
                }
            } else {
                // Attribute ids 12, 13, 14 and 15 signify 4, 8, 12 and 16-byte paddings,
                // respectively
                offset = Common::AlignUp(offset, 4);
                offset += (attribute_index - 11) * 4;
            }
        }

        const PAddr data_addr =
            base_address + loader.data_offset + (vs_input_index_min * loader.byte_count);

        const u32 vertex_num = vs_input_index_max - vs_input_index_min + 1;
        const u32 data_size = loader.byte_count * vertex_num;

        res_cache.FlushRegion(data_addr, data_size);
        // Through GpuRead, as AnalyzeVertexArray reads the indices: for a page the game keeps
        // writing, from the copy that came with the command (the game may have written the
        // page again since the hand-over), else the memory itself, as before (no copy then)
        if (const u8* const src = memory.GpuRead(data_addr, data_size)) [[likely]] {
            std::memcpy(array_ptr, src, data_size);
        } else {
            std::memset(array_ptr, 0, data_size);
        }

        array_ptr += data_size;
        buffer_offset += data_size;
    }

    for (std::size_t i = 0; i < enable_attributes.size(); ++i) {
        if (enable_attributes[i] != hw_vao_enabled_attributes[i]) {
            if (enable_attributes[i]) {
                glEnableVertexAttribArray(static_cast<GLuint>(i));
            } else {
                glDisableVertexAttribArray(static_cast<GLuint>(i));
            }
            hw_vao_enabled_attributes[i] = enable_attributes[i];
        }

        if (vertex_attributes.IsDefaultAttribute(i)) {
            const u32 reg = regs.vs.GetRegisterForAttribute(i);
            if (!enable_attributes[reg]) {
                const auto& attr = pica.input_default_attributes[i];
                const std::array<float, 4> v{attr.x.ToFloat32(), attr.y.ToFloat32(),
                                             attr.z.ToFloat32(), attr.w.ToFloat32()};
                auto& cached = default_attrib_cache[reg];
                if (!default_attrib_cache_on ||
                    std::memcmp(cached.data(), v.data(), sizeof(v)) != 0) {
                    glVertexAttrib4f(reg, v[0], v[1], v[2], v[3]);
                    cached = v;
                }
            }
        }
    }
}

bool RasterizerOpenGL::SetupVertexShader() {
    MICROPROFILE_SCOPE(OpenGL_VS);
    return curr_shader_manager->UseProgrammableVertexShader(regs, pica.vs_setup, accurate_mul);
}

bool RasterizerOpenGL::SetupGeometryShader() {
    MICROPROFILE_SCOPE(OpenGL_GS);

    if (regs.pipeline.use_gs != Pica::PipelineRegs::UseGS::No) {
        LOG_ERROR(Render_OpenGL, "Accelerate draw doesn't support geometry shader");
        return false;
    }

    // Enable the quaternion fix-up geometry-shader only if we are actually doing per-fragment
    // lighting and care about proper quaternions. Otherwise just use standard vertex+fragment
    // shaders
    if (!driver.HasGeometryShader() && !regs.lighting.disable) {
        // Without geometry shaders the quaternion sign fix-up is skipped. Set
        // AZAHAR_SW_LIT_VERTICES=1 to take the (correct, slower) CPU vertex path instead.
        static const bool sw_lit = std::getenv("AZAHAR_SW_LIT_VERTICES") != nullptr;
        if (sw_lit) {
            return false;
        }
        curr_shader_manager->UseTrivialGeometryShader();
    } else if (regs.lighting.disable) {
        curr_shader_manager->UseTrivialGeometryShader();
    } else {
        curr_shader_manager->UseFixedGeometryShader(regs);
    }

    return true;
}

bool RasterizerOpenGL::AccelerateDrawBatch(bool is_indexed) {
    if (regs.pipeline.use_gs != Pica::PipelineRegs::UseGS::No) {
        if (regs.pipeline.gs_config.mode != Pica::PipelineRegs::GSMode::Point) {
            return false;
        }
        if (regs.pipeline.triangle_topology != Pica::PipelineRegs::TriangleTopology::Shader) {
            return false;
        }
    }

    if (!SetupVertexShader()) {
        return false;
    }

    if (!SetupGeometryShader()) {
        return false;
    }

    return Draw(true, is_indexed);
}

u8* RasterizerOpenGL::IndexScratch(std::size_t size) {
    if (index_scratch_size < size) {
        // (Not cleared: it is written in full before it is read)
        index_scratch_size = Common::AlignUp(size, 4096);
        index_scratch.reset(new u8[index_scratch_size]);
    }
    return index_scratch.get();
}

void RasterizerOpenGL::CheckIndexRead(PAddr addr, const u8* used, u32 size, bool wide,
                                      const VertexArrayInfo& info) {
    auto& c = PresentSkip::index_check;
    const u64 draw = ++index_draws_checked;
    const u8* const again = memory.GpuRead(addr, size);
    bool changed = false;
    u32 first_diff = 0;
    if (again != nullptr && std::memcmp(again, used, size) != 0) {
        changed = true;
        while (again[first_diff] == used[first_diff]) {
            first_diff++;
        }
    }
    // Is every index that goes to the buffer inside the range the draw is given?
    const u32 count = wide ? size / 2 : size;
    u32 lo = 0xFFFF;
    u32 hi = 0;
    for (u32 i = 0; i < count; i++) {
        const u32 v = wide ? reinterpret_cast<const u16*>(used)[i] : used[i];
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    const bool bad = count != 0 && (lo < info.vs_input_index_min || hi > info.vs_input_index_max);
    c.checked.fetch_add(1);
    c.bytes.fetch_add(size);
    c.total_checked.fetch_add(1);
    if (changed) {
        c.changed.fetch_add(1);
    }
    if (bad) {
        c.range_bad.fetch_add(1);
    }
    const u64 total_changed = changed ? c.total_changed.fetch_add(1) + 1 : c.total_changed.load();
    const u64 total_bad = bad ? c.total_range_bad.fetch_add(1) + 1 : c.total_range_bad.load();
    if ((changed || bad) && (total_changed + total_bad <= 40 || draw % 1000 == 0)) {
        const auto idx = [&](const u8* p, u32 i) -> u32 {
            return i < count ? (wide ? reinterpret_cast<const u16*>(p)[i] : p[i]) : 0;
        };
        const u32 last = count != 0 ? count - 1 : 0;
        LOG_WARNING(Render_OpenGL,
                    "index check: draw #{} count {} type {} range used [{},{}] uploaded [{},{}] "
                    "{}{} first {},{},{},{} last {},{},{},{}{}",
                    draw, count, wide ? "u16" : "u8", info.vs_input_index_min,
                    info.vs_input_index_max, lo, hi, changed ? "RE-READ DIFFERS at index " : "",
                    changed ? std::to_string(wide ? first_diff / 2 : first_diff) : std::string{},
                    idx(used, 0), idx(used, 1), idx(used, 2), idx(used, 3), idx(used, last - 3),
                    idx(used, last - 2), idx(used, last - 1), idx(used, last),
                    bad ? " OUTSIDE RANGE" : "");
    }
}

bool RasterizerOpenGL::AccelerateDrawBatchInternal(bool is_indexed) {
    const GLenum primitive_mode = MakePrimitiveMode(regs.pipeline.triangle_topology);
    const bool index_u16 = regs.pipeline.index_array.format != 0;
    const std::size_t index_bytes = is_indexed ? regs.pipeline.num_vertices * (index_u16 ? 2 : 1) : 0;
    const PAddr index_addr = regs.pipeline.vertex_attributes.GetPhysicalBaseAddress() +
                             regs.pipeline.index_array.offset;
    // One read of the indices: they are copied out of the emulated memory here, and both the
    // search for the lowest and highest vertex and the upload use the copy. (Before, the memory
    // was read twice, with the vertex data and the shader wait in between: where the game
    // wrote the page in that time, the range and the uploaded indices did not belong together.)
    const u8* scratch = nullptr;
    if (is_indexed && index_bytes != 0 && index_bytes <= INDEX_BUFFER_SIZE && IndexSingleRead()) {
        FlushRegion(index_addr, static_cast<u32>(index_bytes));
        const u8* const src = memory.GpuRead(index_addr, static_cast<u32>(index_bytes));
        if (src == nullptr) {
            // As AnalyzeVertexArray does: nothing is drawn
            return true;
        }
        u8* const copy = IndexScratch(index_bytes);
        std::memcpy(copy, src, index_bytes);
        scratch = copy;
    }
    const auto vertex_array_info = AnalyzeVertexArray(is_indexed, 1, scratch);

    if (vertex_array_info.Invalid()) {
        // Do not draw anything if the vertex array is invalid.
        return true;
    }

    if (vertex_array_info.vs_input_size > VERTEX_BUFFER_SIZE) {
        LOG_WARNING(Render_OpenGL, "Too large vertex input size {}",
                    vertex_array_info.vs_input_size);
        return false;
    }

    state.draw.vertex_buffer = vertex_buffer.GetHandle();
    state.Apply();

    u8* buffer_ptr;
    GLintptr buffer_offset;
    std::tie(buffer_ptr, buffer_offset, std::ignore) =
        vertex_buffer.Map(vertex_array_info.vs_input_size, 4);
    SetupVertexArray(buffer_ptr, buffer_offset, vertex_array_info.vs_input_index_min,
                     vertex_array_info.vs_input_index_max);
    vertex_buffer.Unmap(vertex_array_info.vs_input_size);

    if (!curr_shader_manager->ApplyTo(state, accurate_mul, draw_may_skip)) {
        // Its program is still being compiled: this draw is left out
        return true;
    }
    state.Apply();
    curr_shader_manager->UploadDirectFSUniforms(fs_data, state);

    if (is_indexed) {
        std::size_t index_buffer_size = regs.pipeline.num_vertices * (index_u16 ? 2 : 1);

        if (index_buffer_size > INDEX_BUFFER_SIZE) {
            LOG_WARNING(Render_OpenGL, "Too large index input size {}", index_buffer_size);
            return false;
        }

        // The indices AnalyzeVertexArray found the lowest and highest vertex in (the same
        // GpuRead): the range the draw is given (glDrawRangeElementsBaseVertex) holds for what
        // is uploaded, also where the game wrote the page again after the hand-over
        const u8* index_data = scratch;
        if (index_data == nullptr) {
            index_data = memory.GpuRead(index_addr, static_cast<u32>(index_buffer_size));
            if (index_data == nullptr) [[unlikely]] {
                return true;
            }
            if (IndexCheckOn()) {
                // (What is checked is what is uploaded: a copy of it, uploaded from there)
                u8* const copy = IndexScratch(index_buffer_size);
                std::memcpy(copy, index_data, index_buffer_size);
                index_data = copy;
            }
        }
        std::tie(buffer_ptr, buffer_offset, std::ignore) = index_buffer.Map(index_buffer_size, 4);
        std::memcpy(buffer_ptr, index_data, index_buffer_size);
        index_buffer.Unmap(index_buffer_size);

        glDrawRangeElementsBaseVertex(primitive_mode, vertex_array_info.vs_input_index_min,
                                      vertex_array_info.vs_input_index_max,
                                      regs.pipeline.num_vertices,
                                      index_u16 ? GL_UNSIGNED_SHORT : GL_UNSIGNED_BYTE,
                                      reinterpret_cast<const void*>(buffer_offset),
                                      -static_cast<GLint>(vertex_array_info.vs_input_index_min));
        if (IndexCheckOn()) [[unlikely]] {
            CheckIndexRead(index_addr, index_data, static_cast<u32>(index_buffer_size), index_u16,
                           vertex_array_info);
        }
    } else {
        glDrawArrays(primitive_mode, 0, regs.pipeline.num_vertices);
    }
    return true;
}

void RasterizerOpenGL::DrawTriangles() {
    if (vertex_batch.empty())
        return;
    Draw(false, false);
}

bool RasterizerOpenGL::Draw(bool accelerate, bool is_indexed) {
    MICROPROFILE_SCOPE(OpenGL_Drawing);
    const DebugScope scope(runtime, Common::Vec4f{}, "RasterizerOpenGL::Draw");

    SyncDrawState();

    const bool shadow_rendering = regs.framebuffer.IsShadowRendering();
    const bool has_stencil = regs.framebuffer.HasStencil();

    const bool write_color_fb = shadow_rendering || state.color_mask.red_enabled == GL_TRUE ||
                                state.color_mask.green_enabled == GL_TRUE ||
                                state.color_mask.blue_enabled == GL_TRUE ||
                                state.color_mask.alpha_enabled == GL_TRUE;

    const bool write_depth_fb =
        (state.depth.test_enabled && state.depth.write_mask == GL_TRUE) ||
        (has_stencil && state.stencil.test_enabled && state.stencil.write_mask != 0);

    const bool using_color_fb =
        regs.framebuffer.framebuffer.GetColorBufferPhysicalAddress() != 0 && write_color_fb;
    const bool using_depth_fb =
        !shadow_rendering && regs.framebuffer.framebuffer.GetDepthBufferPhysicalAddress() != 0 &&
        (write_depth_fb || regs.framebuffer.output_merger.depth_test_enable != 0 ||
         (has_stencil && state.stencil.test_enabled));

    const auto fb_helper = res_cache.GetFramebufferSurfaces(using_color_fb, using_depth_fb);
    const Framebuffer* framebuffer = fb_helper.Framebuffer();
    if (!framebuffer->color_id && framebuffer->shadow_rendering) {
        return true;
    }

    const auto draw_rect = fb_helper.DrawRect();
    if (draw_rect.GetArea() == 0) {
        return true;
    }

    // (AZAHAR_GL_ASYNC_SHADERS=3: a draw is left out for want of its program only if it goes to
    // a target the game draws to frame after frame - a screen, one of its two or three buffers. What is drawn to a target once -
    // a texture the game makes and keeps - is waited for, or it would stay as it came out.)
    draw_may_skip = false;
    if (curr_shader_manager->SkipsDrawsWhenBusy() && framebuffer->color_id) {
        const u32 address = regs.framebuffer.framebuffer.GetColorBufferPhysicalAddress();
        TargetRun& run = target_runs.try_emplace(address, TargetRun{frame_number, frame_number})
                             .first->second;
        // (A screen is one of two or three buffers the game takes turns with: a gap of up to
        // three frames goes on with the run)
        if (frame_number - run.last > 3) {
            run.first = frame_number; // (A new run)
        }
        run.last = frame_number;
        draw_may_skip = run.first != frame_number;
        if (target_runs.size() > 4096) {
            // (Never in a game that has a few targets; keeps a pathological one bounded)
            target_runs.clear();
        }
    }

    // Bind the framebuffer surfaces
    if (shadow_rendering) {
        state.image_shadow_buffer = framebuffer->Attachment(SurfaceType::Color);
    } else {
        state.image_shadow_buffer = res_cache.GetSurface(VideoCore::NULL_SURFACE_ID).Handle();
    }
    state.draw.draw_framebuffer = framebuffer->Handle();

    // Sync the viewport
    // (In whole pixels: glViewport takes no others)
    const auto viewport = fb_helper.Viewport();
    state.viewport.x = static_cast<GLint>(std::lround(viewport.x));
    state.viewport.y = static_cast<GLint>(std::lround(viewport.y));
    state.viewport.width =
        static_cast<GLsizei>(std::lround(viewport.x + viewport.width)) - state.viewport.x;
    state.viewport.height =
        static_cast<GLsizei>(std::lround(viewport.y + viewport.height)) - state.viewport.y;

    // Viewport can have negative offsets or larger dimensions than our framebuffer sub-rect.
    // Enable scissor test to prevent drawing outside of the framebuffer region
    state.scissor.enabled = true;
    state.scissor.x = draw_rect.left;
    state.scissor.y = draw_rect.bottom;
    state.scissor.width = draw_rect.GetWidth();
    state.scissor.height = draw_rect.GetHeight();

    // Update scissor uniforms
    const auto [scissor_x1, scissor_y2, scissor_x2, scissor_y1] = fb_helper.Scissor();
    if (host_depth_and_scissor) {
        if (regs.rasterizer.scissor_test.mode == Pica::RasterizerRegs::ScissorMode::Include) {
            // The same pixels the shader would keep: those from x1, y1 up to x2, y2
            const s32 left = std::max(static_cast<s32>(draw_rect.left), scissor_x1);
            const s32 right =
                std::max(left, std::min(static_cast<s32>(draw_rect.right), scissor_x2));
            const s32 bottom = std::max(static_cast<s32>(draw_rect.bottom), scissor_y1);
            const s32 top = std::max(bottom, std::min(static_cast<s32>(draw_rect.top), scissor_y2));
            state.scissor.x = left;
            state.scissor.y = bottom;
            state.scissor.width = right - left;
            state.scissor.height = top - bottom;
        }
        // With Z-buffering the depth the console would give a fragment is what the host
        // rasterizes, put through a depth range: the shader need not write depth then
        const auto depth_range = Pica::Shader::GetViewportDepthRange(regs.rasterizer);
        const float depth_near = depth_range ? depth_range->min_depth : 0.f;
        const float depth_far = depth_range ? depth_range->max_depth : 1.f;
        if (depth_near != host_depth_near || depth_far != host_depth_far) {
            glDepthRangef(depth_near, depth_far);
            host_depth_near = depth_near;
            host_depth_far = depth_far;
        }
    }
    if (fs_data.scissor_x1 != scissor_x1 || fs_data.scissor_x2 != scissor_x2 ||
        fs_data.scissor_y1 != scissor_y1 || fs_data.scissor_y2 != scissor_y2) {

        fs_data.scissor_x1 = scissor_x1;
        fs_data.scissor_x2 = scissor_x2;
        fs_data.scissor_y1 = scissor_y1;
        fs_data.scissor_y2 = scissor_y2;
        fs_data_dirty = true;
    }

    // Sync and bind the texture surfaces
    SyncTextureUnits(framebuffer);
    state.Apply();

    if (PassStats::mode != 0) [[unlikely]] {
        const VideoCore::SurfaceId target_id =
            framebuffer->color_id ? framebuffer->color_id : framebuffer->depth_id;
        const Surface& target = res_cache.GetSurface(target_id);
        const u32 guest_pixels = target.width * target.height;
        PassStats::Begin(guest_pixels >= 400 * 240   ? PassStats::Pass::DrawTop
                         : guest_pixels >= 320 * 240 ? PassStats::Pass::DrawBottom
                                                     : PassStats::Pass::DrawOther,
                         u64{target.GetScaledWidth()} * target.GetScaledHeight(),
                         framebuffer->Handle(), target.GetScaledWidth(), target.GetScaledHeight());
    }

    // Sync and bind the shader
    curr_shader_manager->UseFragmentShader(regs, user_config);

    // Sync the LUTs within the texture buffer
    SyncAndUploadLUTs();
    SyncAndUploadLUTsLF();

    // Sync the uniform data
    UploadUniforms(accelerate);

    // Draw the vertex batch
    bool succeeded = true;
    if (accelerate) {
        succeeded = AccelerateDrawBatchInternal(is_indexed);
    } else {
        state.draw.vertex_array = sw_vao.handle;
        state.draw.vertex_buffer = vertex_buffer.GetHandle();
        curr_shader_manager->UseTrivialVertexShader();
        curr_shader_manager->UseTrivialGeometryShader();
        // (Without its program, which is still being compiled, the batch is left out)
        const bool has_program = curr_shader_manager->ApplyTo(state, accurate_mul, draw_may_skip);
        state.Apply();
        if (has_program) curr_shader_manager->UploadDirectFSUniforms(fs_data, state);

        std::size_t max_vertices = 3 * (VERTEX_BUFFER_SIZE / (3 * sizeof(HardwareVertex)));
        for (std::size_t base_vertex = has_program ? 0 : vertex_batch.size();
             base_vertex < vertex_batch.size();
             base_vertex += max_vertices) {
            const std::size_t vertices = std::min(max_vertices, vertex_batch.size() - base_vertex);
            const std::size_t vertex_size = vertices * sizeof(HardwareVertex);

            const auto [vbo, offset, _] = vertex_buffer.Map(vertex_size, sizeof(HardwareVertex));
            std::memcpy(vbo, vertex_batch.data() + base_vertex, vertex_size);
            vertex_buffer.Unmap(vertex_size);

            glDrawArrays(GL_TRIANGLES, static_cast<GLint>(offset / sizeof(HardwareVertex)),
                         static_cast<GLsizei>(vertices));
        }
    }

    // Resolve after drawing, slow initial approach to ensure the MSAA and non-MSAA buffers are
    // always in sync
    if (framebuffer->color_id != VideoCore::SurfaceId{}) {
        Surface& color_surface = res_cache.GetSurface(framebuffer->color_id);
        if (color_surface.GetSampleCount() > 1) {
            runtime.ResolveTexture(color_surface, framebuffer->color_level);
        }
    }

    if (framebuffer->depth_id != VideoCore::SurfaceId{}) {
        Surface& depth_surface = res_cache.GetSurface(framebuffer->depth_id);
        if (depth_surface.GetSampleCount() > 1) {
            runtime.ResolveTexture(depth_surface, framebuffer->depth_level);
        }
    }

    vertex_batch.clear();

    if (PassStats::mode == 3) [[unlikely]] {
        const auto& merger = regs.framebuffer.output_merger;
        const auto textures = regs.texturing.GetTextures();
        // Hex digits from the right: textures enabled; lighting, fog, alpha test, blending;
        // depth test, depth write, stencil test, colour write; scissor mode; W-buffering
        const u32 traits =
            (textures[0].enabled ? 1u : 0u) | (textures[1].enabled ? 2u : 0u) |
            (textures[2].enabled ? 4u : 0u) | (regs.lighting.disable ? 0u : 0x10u) |
            (regs.texturing.fog_mode != Pica::TexturingRegs::FogMode::None ? 0x20u : 0u) |
            (merger.alpha_test.enable ? 0x40u : 0u) | (merger.alphablend_enable ? 0x80u : 0u) |
            (merger.depth_test_enable ? 0x100u : 0u) | (write_depth_fb ? 0x200u : 0u) |
            (state.stencil.test_enabled ? 0x400u : 0u) | (write_color_fb ? 0x800u : 0u) |
            (static_cast<u32>(regs.rasterizer.scissor_test.mode.Value()) << 12) |
            (regs.rasterizer.depthmap_enable == Pica::RasterizerRegs::DepthBuffering::WBuffering
                 ? 0x10000u
                 : 0u);
        PassStats::DrawDone(curr_shader_manager->CurrentFragmentShader(),
                            u64{draw_rect.GetWidth()} * draw_rect.GetHeight(), traits);
    }

    if (shadow_rendering) {
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                        GL_TEXTURE_UPDATE_BARRIER_BIT | GL_FRAMEBUFFER_BARRIER_BIT);
    }

    return succeeded;
}

void RasterizerOpenGL::SyncTextureUnits(const Framebuffer* framebuffer) {
    using TextureType = Pica::TexturingRegs::TextureConfig::TextureType;

    // Reset transient draw state
    state.color_buffer.texture_2d = 0;
    user_config = {};

    const auto pica_textures = regs.texturing.GetTextures();
    for (u32 texture_index = 0; texture_index < pica_textures.size(); ++texture_index) {
        const auto& texture = pica_textures[texture_index];

        // If the texture unit is disabled unbind the corresponding gl unit
        if (!texture.enabled) {
            switch (texture.config.type.Value()) {
            case TextureType::TextureCube:
            case TextureType::ShadowCube: {
                state.texture_units[texture_index].texture_2d =
                    res_cache.GetSurface(VideoCore::NULL_SURFACE_CUBE_ID).Handle();
                state.texture_units[texture_index].target = GL_TEXTURE_CUBE_MAP;
                break;
            }
            default: {
                state.texture_units[texture_index].texture_2d =
                    res_cache.GetSurface(VideoCore::NULL_SURFACE_ID).Handle();
                state.texture_units[texture_index].target = GL_TEXTURE_2D;
                break;
            }
            }
            continue;
        }

        // Handle special tex0 configurations
        if (texture_index == 0) {
            switch (texture.config.type.Value()) {
            case TextureType::Shadow2D: {
                Surface& surface = res_cache.GetTextureSurface(texture);
                surface.flags |= VideoCore::SurfaceFlagBits::ShadowSource;
                state.image_shadow_texture_px = surface.Handle();
                continue;
            }
            case TextureType::ShadowCube: {
                BindShadowCube(texture);
                continue;
            }
            case TextureType::TextureCube: {
                BindTextureCube(texture);
                continue;
            }
            default:
                UnbindSpecial();
            }
        }

        // Sync texture unit sampler
        Sampler& sampler = res_cache.GetSampler(texture.config);
        state.texture_units[texture_index].sampler = sampler.Handle();

        // Bind the texture provided by the rasterizer cache
        Surface& surface = res_cache.GetTextureSurface(texture);
        if (!IsFeedbackLoop(texture_index, framebuffer, surface)) {
            BindMaterial(texture_index, surface);
            state.texture_units[texture_index].texture_2d = surface.Handle();
            state.texture_units[texture_index].target = GL_TEXTURE_2D;
        }
    }

    if (emulate_minmax_blend && !driver.HasShaderFramebufferFetch()) {
        state.color_buffer.texture_2d = framebuffer->Attachment(SurfaceType::Color);
    }
}

void RasterizerOpenGL::BindShadowCube(const Pica::TexturingRegs::FullTextureConfig& texture) {
    using CubeFace = Pica::TexturingRegs::CubeFace;
    auto info = Pica::Texture::TextureInfo::FromPicaRegister(texture.config, texture.format);
    constexpr std::array faces = {
        CubeFace::PositiveX, CubeFace::NegativeX, CubeFace::PositiveY,
        CubeFace::NegativeY, CubeFace::PositiveZ, CubeFace::NegativeZ,
    };

    for (CubeFace face : faces) {
        const u32 binding = static_cast<u32>(face);
        info.physical_address = regs.texturing.GetCubePhysicalAddress(face);

        VideoCore::SurfaceId surface_id = res_cache.GetTextureSurface(info);
        Surface& surface = res_cache.GetSurface(surface_id);
        surface.flags |= VideoCore::SurfaceFlagBits::ShadowSource;
        state.image_shadow_texture[binding] = surface.Handle();
    }
}

void RasterizerOpenGL::BindTextureCube(const Pica::TexturingRegs::FullTextureConfig& texture) {
    using CubeFace = Pica::TexturingRegs::CubeFace;
    const VideoCore::TextureCubeConfig config = {
        .px = regs.texturing.GetCubePhysicalAddress(CubeFace::PositiveX),
        .nx = regs.texturing.GetCubePhysicalAddress(CubeFace::NegativeX),
        .py = regs.texturing.GetCubePhysicalAddress(CubeFace::PositiveY),
        .ny = regs.texturing.GetCubePhysicalAddress(CubeFace::NegativeY),
        .pz = regs.texturing.GetCubePhysicalAddress(CubeFace::PositiveZ),
        .nz = regs.texturing.GetCubePhysicalAddress(CubeFace::NegativeZ),
        .width = texture.config.width,
        .levels = texture.config.lod.max_level + 1,
        .format = texture.format,
    };

    Surface& surface = res_cache.GetTextureCube(config);
    Sampler& sampler = res_cache.GetSampler(texture.config);
    state.texture_units[0].target = GL_TEXTURE_CUBE_MAP;
    state.texture_units[0].texture_2d = surface.Handle();
    state.texture_units[0].sampler = sampler.Handle();
}

void RasterizerOpenGL::BindMaterial(u32 texture_index, Surface& surface) {
    if (!surface.IsCustom()) {
        return;
    }

    const GLuint sampler = state.texture_units[texture_index].sampler;
    if (surface.HasNormalMap()) {
        if (regs.lighting.disable) {
            LOG_WARNING(Render_OpenGL, "Custom normal map used but scene has no light enabled");
        }
        glActiveTexture(TextureUnits::TextureNormalMap.Enum());
        glBindTexture(GL_TEXTURE_2D, surface.Handle(2));
        glBindSampler(TextureUnits::TextureNormalMap.id, sampler);
        user_config.use_custom_normal.Assign(1);
    }
}

bool RasterizerOpenGL::IsFeedbackLoop(u32 texture_index, const Framebuffer* framebuffer,
                                      Surface& surface) {
    const GLuint color_attachment = framebuffer->Attachment(SurfaceType::Color);
    const bool is_feedback_loop = color_attachment == surface.Handle();
    if (!is_feedback_loop) {
        return false;
    }

    state.texture_units[texture_index].texture_2d = surface.CopyHandle();
    return true;
}

void RasterizerOpenGL::UnbindSpecial() {
    state.texture_units[0].texture_2d = 0;
    state.texture_units[0].target = GL_TEXTURE_2D;
    state.image_shadow_texture_px = 0;
    state.image_shadow_texture_nx = 0;
    state.image_shadow_texture_py = 0;
    state.image_shadow_texture_ny = 0;
    state.image_shadow_texture_pz = 0;
    state.image_shadow_texture_nz = 0;
    state.image_shadow_buffer = 0;
}

void RasterizerOpenGL::FlushAll() {
    GL_THREAD_HOP(FlushAll());
    res_cache.FlushAll();
}

bool RasterizerOpenGL::NothingToDoFromOtherThread(PAddr addr, u32 size, bool invalidate) {
    // Another thread asks, which has waited for this one to have nothing to do (as it must
    // before it uses the rasterizer at all): the cache can be looked at from there, and
    // mostly that is all there is to do. Only what touches the host GPU has to come here.
    if (VideoCore::GlRenderThread::OnRenderThread() || !thread_fast_path ||
        Core::System::GetInstance().GPU().HasPendingWork()) {
        return false;
    }
    if (res_cache.HoldsNewer(addr, size)) {
        return false;
    }
    if (invalidate && res_cache.AnySurfaceIn(addr, size)) {
        return false;
    }
    thread_calls_spared.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void RasterizerOpenGL::FlushRegion(PAddr addr, u32 size) {
    if (!VideoCore::GlRenderThread::OnRenderThread() && thread_fast_path &&
        !Core::System::GetInstance().GPU().HasPendingWork()) {
        // The game reads a page a surface has marked. Where the host GPU holds nothing newer
        // on it the page is free to be read from now on (as the Vulkan rasterizer has it):
        // without that every read of such a page waits for the thread that decodes.
        res_cache.NoteCpuRead(addr, size);
    }
    if (NothingToDoFromOtherThread(addr, size, false)) {
        VideoCore::FrameLiveness::NoteGuestRead(addr, size);
        return;
    }
    GL_THREAD_HOP(FlushRegion(addr, size));
    res_cache.FlushRegion(addr, size);
}

void RasterizerOpenGL::InvalidateRegion(PAddr addr, u32 size) {
    if (NothingToDoFromOtherThread(addr, size, true)) {
        return;
    }
    GL_THREAD_HOP(InvalidateRegion(addr, size));
    res_cache.InvalidateRegion(addr, size);
}

void RasterizerOpenGL::FlushAndInvalidateRegion(PAddr addr, u32 size) {
    if (NothingToDoFromOtherThread(addr, size, true)) {
        VideoCore::FrameLiveness::NoteGuestRead(addr, size);
        return;
    }
    GL_THREAD_HOP(FlushAndInvalidateRegion(addr, size));
    res_cache.FlushRegion(addr, size);
    res_cache.InvalidateRegion(addr, size);
}

void RasterizerOpenGL::ClearAll(bool flush) {
    GL_THREAD_HOP(ClearAll(flush));
    res_cache.ClearAll(flush);
}

bool RasterizerOpenGL::AccelerateDisplayTransfer(const Pica::DisplayTransferConfig& config) {
    GL_THREAD_HOP_RESULT(AccelerateDisplayTransfer(config));
    static const bool filter_tiled_downscales = [] {
        const char* value = std::getenv("PEEL_NATIVE_TEXTURE_DOWNSCALE");
        return !value || std::string_view{value} != "0";
    }();
    return res_cache.AccelerateDisplayTransfer(config, filter_tiled_downscales);
}

bool RasterizerOpenGL::AccelerateTextureCopy(const Pica::DisplayTransferConfig& config) {
    GL_THREAD_HOP_RESULT(AccelerateTextureCopy(config));
    return res_cache.AccelerateTextureCopy(config);
}

bool RasterizerOpenGL::AccelerateFill(const Pica::MemoryFillConfig& config) {
    GL_THREAD_HOP_RESULT(AccelerateFill(config));
    return res_cache.AccelerateFill(config);
}

bool RasterizerOpenGL::AccelerateDisplay(const Pica::FramebufferConfig& config,
                                         PAddr framebuffer_addr, u32 pixel_stride,
                                         ScreenInfo& screen_info) {
    if (framebuffer_addr == 0) {
        return false;
    }
    MICROPROFILE_SCOPE(OpenGL_Display);

    VideoCore::SurfaceParams src_params;
    src_params.addr = framebuffer_addr;
    src_params.width = std::min(config.width.Value(), pixel_stride);
    src_params.height = config.height;
    src_params.stride = pixel_stride;
    src_params.is_tiled = false;
    src_params.pixel_format = VideoCore::PixelFormatFromGPUPixelFormat(config.color_format);
    src_params.UpdateParams();

    const auto [src_surface_id, src_rect] =
        res_cache.GetSurfaceSubRect(src_params, VideoCore::ScaleMatch::Ignore, true);
    if (!src_surface_id) {
        return false;
    }

    const DebugScope scope{runtime,
                           Common::Vec4f{0.f, 1.f, 1.f, 1.f},
                           "RasterizerOpenGL::AccelerateDisplay ({}x{} {} at {:#X})",
                           src_params.width,
                           src_params.height,
                           VideoCore::PixelFormatAsString(src_params.pixel_format),
                           src_params.addr};

    const Surface& src_surface = res_cache.GetSurface(src_surface_id);
    const u32 scaled_width = src_surface.GetScaledWidth();
    const u32 scaled_height = src_surface.GetScaledHeight();

    screen_info.display_texcoords = Common::Rectangle<float>(
        (float)src_rect.bottom / (float)scaled_height, (float)src_rect.left / (float)scaled_width,
        (float)src_rect.top / (float)scaled_height, (float)src_rect.right / (float)scaled_width);

    screen_info.display_texture = src_surface.Handle();
    screen_info.display_tick = src_surface.ModificationTick();

    return true;
}

void RasterizerOpenGL::SyncAndUploadLUTsLF() {
    constexpr std::size_t max_size =
        sizeof(Common::Vec2f) * 256 * Pica::LightingRegs::NumLightingSampler +
        sizeof(Common::Vec2f) * 128; // fog

    if (!pica.lighting.lut_dirty && !pica.fog.lut_dirty) {
        return;
    }

    std::size_t bytes_used = 0;
    glBindBuffer(GL_TEXTURE_BUFFER, texture_lf_buffer.GetHandle());
    const auto [buffer, offset, invalidate] =
        texture_lf_buffer.Map(max_size, sizeof(Common::Vec4f));

    if (invalidate) {
        pica.lighting.lut_dirty = pica.lighting.LutAllDirty;
        pica.fog.lut_dirty = true;
    }

    // Sync the lighting luts
    while (pica.lighting.lut_dirty) {
        const u32 index = std::countr_zero(pica.lighting.lut_dirty);
        pica.lighting.lut_dirty &= ~(1 << index);

        Common::Vec2f* new_data = reinterpret_cast<Common::Vec2f*>(buffer + bytes_used);
        const auto& source_lut = pica.lighting.luts[index];
        for (u32 i = 0; i < source_lut.size(); i++) {
            new_data[i] = {source_lut[i].ToFloat(), source_lut[i].DiffToFloat()};
        }
        constexpr u32 distance_base = static_cast<u32>(Pica::LightingRegs::LightingSampler::DistanceAttenuation);
        if (index >= distance_base) {
            // At coordinate 1 the shader samples bin 255 with interpolation delta 1.
            const auto& last = source_lut.back();
            float zero_from = 2.f;
            if (last.ToFloat() + last.DiffToFloat() == 0.f) {
                std::size_t first = source_lut.size();
                while (first && source_lut[first - 1].ToFloat() == 0.f &&
                       source_lut[first - 1].DiffToFloat() == 0.f) {
                    --first;
                }
                zero_from = static_cast<float>(first) / source_lut.size();
            }
            fs_data.light_src[index - distance_base].dist_zero_from = zero_from;
        }
        fs_data.lighting_lut_offset[index / 4][index % 4] =
            static_cast<int>((offset + bytes_used) / sizeof(Common::Vec2f));
        fs_data_dirty = true;
        bytes_used += source_lut.size() * sizeof(Common::Vec2f);
    }

    // Sync the fog lut
    if (pica.fog.lut_dirty) {
        Common::Vec2f* new_data = reinterpret_cast<Common::Vec2f*>(buffer + bytes_used);
        for (u32 i = 0; i < pica.fog.lut.size(); i++) {
            new_data[i] = {pica.fog.lut[i].ToFloat(), pica.fog.lut[i].DiffToFloat()};
        }
        fs_data.fog_lut_offset = static_cast<int>((offset + bytes_used) / sizeof(Common::Vec2f));
        fs_data_dirty = true;
        bytes_used += pica.fog.lut.size() * sizeof(Common::Vec2f);
        pica.fog.lut_dirty = false;
    }

    texture_lf_buffer.Unmap(bytes_used);
}

void RasterizerOpenGL::SyncAndUploadLUTs() {
    constexpr std::size_t max_size =
        sizeof(Common::Vec2f) * 128 * 3 + // proctex: noise + color + alpha
        sizeof(Common::Vec4f) * 256 +     // proctex
        sizeof(Common::Vec4f) * 256;      // proctex diff

    if (!pica.proctex.table_dirty) {
        return;
    }

    std::size_t bytes_used = 0;
    glBindBuffer(GL_TEXTURE_BUFFER, texture_buffer.GetHandle());
    const auto [buffer, offset, invalidate] = texture_buffer.Map(max_size, sizeof(Common::Vec4f));

    if (invalidate) {
        pica.proctex.table_dirty = pica.proctex.TableAllDirty;
    }

    // helper function for SyncProcTexNoiseLUT/ColorMap/AlphaMap
    const auto sync_proc_tex_value_lut = [&](const auto& lut, GLint& lut_offset) {
        Common::Vec2f* new_data = reinterpret_cast<Common::Vec2f*>(buffer + bytes_used);
        for (u32 i = 0; i < lut.size(); i++) {
            new_data[i] = {lut[i].ToFloat(), lut[i].DiffToFloat()};
        }
        lut_offset = static_cast<int>((offset + bytes_used) / sizeof(Common::Vec2f));
        fs_data_dirty = true;
        bytes_used += lut.size() * sizeof(Common::Vec2f);
    };

    // Sync the proctex noise lut
    if (pica.proctex.noise_lut_dirty) {
        sync_proc_tex_value_lut(pica.proctex.noise_table, fs_data.proctex_noise_lut_offset);
    }

    // Sync the proctex color map
    if (pica.proctex.color_map_dirty) {
        sync_proc_tex_value_lut(pica.proctex.color_map_table, fs_data.proctex_color_map_offset);
    }

    // Sync the proctex alpha map
    if (pica.proctex.alpha_map_dirty) {
        sync_proc_tex_value_lut(pica.proctex.alpha_map_table, fs_data.proctex_alpha_map_offset);
    }

    // Sync the proctex lut
    if (pica.proctex.color_lut_dirty) {
        Common::Vec4f* new_data = reinterpret_cast<Common::Vec4f*>(buffer + bytes_used);
        for (u32 i = 0; i < pica.proctex.color_table.size(); i++) {
            new_data[i] = pica.proctex.color_table[i].ToVector() / 255.0f;
        }
        fs_data.proctex_lut_offset =
            static_cast<int>((offset + bytes_used) / sizeof(Common::Vec4f));
        fs_data_dirty = true;
        bytes_used += pica.proctex.color_table.size() * sizeof(Common::Vec4f);
    }

    // Sync the proctex difference lut
    if (pica.proctex.color_diff_lut_dirty) {
        Common::Vec4f* new_data = reinterpret_cast<Common::Vec4f*>(buffer + bytes_used);
        for (u32 i = 0; i < pica.proctex.color_diff_table.size(); i++) {
            new_data[i] = pica.proctex.color_diff_table[i].ToVector() / 255.0f;
        }
        fs_data.proctex_diff_lut_offset =
            static_cast<int>((offset + bytes_used) / sizeof(Common::Vec4f));
        fs_data_dirty = true;
        bytes_used += pica.proctex.color_diff_table.size() * sizeof(Common::Vec4f);
    }

    pica.proctex.table_dirty = 0;

    texture_buffer.Unmap(bytes_used);
}

void RasterizerOpenGL::UploadUniforms(bool accelerate_draw) {
    // glBindBufferRange also changes the generic buffer binding point, so we sync the state
    // first.
    state.draw.uniform_buffer = uniform_buffer.GetHandle();
    state.Apply();

    const bool sync_vs_pica = accelerate_draw && pica.vs_setup.uniforms_dirty;
    if (!sync_vs_pica && !vs_data_dirty && !fs_data_dirty) {
        return;
    }

    std::size_t uniform_size =
        uniform_size_aligned_vs_pica + uniform_size_aligned_vs + uniform_size_aligned_fs;
    std::size_t used_bytes = 0;

    const auto [uniforms, offset, invalidate] =
        uniform_buffer.Map(uniform_size, uniform_buffer_alignment);

    if (vs_data_dirty || invalidate) {
        std::memcpy(uniforms + used_bytes, &vs_data, sizeof(vs_data));
        glBindBufferRange(GL_UNIFORM_BUFFER, UniformBindings::VSData, uniform_buffer.GetHandle(),
                          offset + used_bytes, sizeof(vs_data));
        vs_data_dirty = false;
        used_bytes += uniform_size_aligned_vs;
    }

    if (fs_data_dirty || invalidate) {
        std::memcpy(uniforms + used_bytes, &fs_data, sizeof(fs_data));
        glBindBufferRange(GL_UNIFORM_BUFFER, UniformBindings::FSData, uniform_buffer.GetHandle(),
                          offset + used_bytes, sizeof(fs_data));
        fs_data_dirty = false;
        used_bytes += uniform_size_aligned_fs;
    }

    if (sync_vs_pica || invalidate) {
        VSPicaUniformData vs_uniforms;
        vs_uniforms.SetFromRegs(pica.vs_setup);
        std::memcpy(uniforms + used_bytes, &vs_uniforms, sizeof(vs_uniforms));
        glBindBufferRange(GL_UNIFORM_BUFFER, UniformBindings::VSPicaData,
                          uniform_buffer.GetHandle(), offset + used_bytes, sizeof(vs_uniforms));
        pica.vs_setup.uniforms_dirty = false;
        used_bytes += uniform_size_aligned_vs_pica;
    }

    uniform_buffer.Unmap(used_bytes);
}

bool RasterizerOpenGL::DoIdleWork(bool may_take_long) {
    return curr_shader_manager && curr_shader_manager->DoIdleWork(may_take_long);
}

} // namespace OpenGL
