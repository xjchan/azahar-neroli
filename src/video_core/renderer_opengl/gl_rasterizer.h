// Copyright 2022-2025 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <atomic>
#include <cstdlib>
#include <memory>
#include <unordered_map>
#include "video_core/rasterizer_accelerated.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/renderer_opengl/gl_shader_manager.h"
#include "video_core/renderer_opengl/gl_state.h"
#include "video_core/renderer_opengl/gl_stream_buffer.h"
#include "video_core/renderer_opengl/gl_texture_runtime.h"

namespace VideoCore {
class RendererBase;
}

namespace VideoCore {
class CustomTexManager;
}

namespace Pica {
struct DisplayTransferConfig;
struct MemoryFillConfig;
struct FramebufferConfig;
} // namespace Pica

namespace OpenGL {

struct ScreenInfo;

class Driver;
class ShaderProgramManager;

class RasterizerOpenGL : public VideoCore::RasterizerAccelerated {
public:
    explicit RasterizerOpenGL(Memory::MemorySystem& memory, Pica::PicaCore& pica,
                              VideoCore::CustomTexManager& custom_tex_manager,
                              VideoCore::RendererBase& renderer, Driver& driver);
    ~RasterizerOpenGL() override;

    void TickFrame();
    void LoadDefaultDiskResources(const std::atomic_bool& stop_loading,
                                  const VideoCore::DiskResourceLoadCallback& callback) override;
    void SwitchDiskResources(u64 title_id) override;

    void DrawTriangles() override;
    void FlushAll() override;
    void FlushRegion(PAddr addr, u32 size) override;
    void InvalidateRegion(PAddr addr, u32 size) override;
    void FlushAndInvalidateRegion(PAddr addr, u32 size) override;
    void ClearAll(bool flush) override;
    bool AccelerateDisplayTransfer(const Pica::DisplayTransferConfig& config) override;
    bool AccelerateTextureCopy(const Pica::DisplayTransferConfig& config) override;
    bool AccelerateFill(const Pica::MemoryFillConfig& config) override;
    bool AccelerateDisplay(const Pica::FramebufferConfig& config, PAddr framebuffer_addr,
                           u32 pixel_stride, ScreenInfo& screen_info);
    bool AccelerateDrawBatch(bool is_indexed) override;

    /// For the log: calls from another thread that found nothing to do for the thread
    /// OpenGL is used on, since this was last asked
    u32 TakeThreadCallsSpared() {
        return thread_calls_spared.exchange(0, std::memory_order_relaxed);
    }

private:
    /// Whether a flush or an invalidation asked for by another thread than the one OpenGL
    /// is used on has nothing to do there
    bool NothingToDoFromOtherThread(PAddr addr, u32 size, bool invalidate);
    std::atomic<u32> thread_calls_spared{};
    bool thread_fast_path{std::getenv("AZAHAR_GL_RT_NOFAST") == nullptr};
    /// AZAHAR_GL_HOST_DEPTH=1, see ShaderProgramManager::UseHostDepthAndScissor
    bool host_depth_and_scissor{};
    float host_depth_near{0.f};
    float host_depth_far{1.f};

    /// Syncs pipeline state from PICA registers
    void SyncDrawState();

    /// Syncs and uploads the lighting, fog and proctex LUTs
    void SyncAndUploadLUTs();
    void SyncAndUploadLUTsLF();

    /// Syncs all enabled PICA texture units
    void SyncTextureUnits(const Framebuffer* framebuffer);

    /// Binds the PICA shadow cube required for shadow mapping
    void BindShadowCube(const Pica::TexturingRegs::FullTextureConfig& texture);

    /// Binds a texture cube to texture unit 0
    void BindTextureCube(const Pica::TexturingRegs::FullTextureConfig& texture);

    /// Makes a temporary copy of the framebuffer if a feedback loop is detected
    bool IsFeedbackLoop(u32 texture_index, const Framebuffer* framebuffer, Surface& surface);

    /// Unbinds all special texture unit 0 texture configurations
    void UnbindSpecial();

    /// Binds the custom material referenced by surface if it exists.
    void BindMaterial(u32 texture_index, Surface& surface);

    /// Upload the uniform blocks to the uniform buffer object
    void UploadUniforms(bool accelerate_draw);

    /// Generic draw function for DrawTriangles and AccelerateDrawBatch
    bool Draw(bool accelerate, bool is_indexed);

    /// Internal implementation for AccelerateDrawBatch
    bool AccelerateDrawBatchInternal(bool is_indexed);

    /// Setup vertex array for AccelerateDrawBatch
    void SetupVertexArray(u8* array_ptr, GLintptr buffer_offset, GLuint vs_input_index_min,
                          GLuint vs_input_index_max);

    /// Setup vertex shader for AccelerateDrawBatch
    bool SetupVertexShader();

    /// Setup geometry shader for AccelerateDrawBatch
    bool SetupGeometryShader();

private:
    Driver& driver;
    OpenGLState state;
    Frontend::EmuWindow& render_window;
    std::vector<std::shared_ptr<ShaderProgramManager>> shader_managers;

public:
    bool DoIdleWork(bool may_take_long) override;

private:
    std::shared_ptr<ShaderProgramManager> curr_shader_manager{};
    /// The draw in hand goes to a target that is drawn to in frame after frame (see
    /// ShaderProgramManager::ApplyTo)
    bool draw_may_skip{};
    /// The indices of an indexed draw as they were read (one read: AccelerateDrawBatchInternal)
    std::unique_ptr<u8[]> index_scratch;
    std::size_t index_scratch_size{};
    u64 index_draws_checked{};
    u8* IndexScratch(std::size_t size);
    /// PEEL_GL_CHECK_INDEX=1: reads the indices of the draw again and compares
    void CheckIndexRead(PAddr addr, const u8* used, u32 size, bool wide,
                        const VertexArrayInfo& info);
    u32 frame_number{};
    /// The frames a color buffer (by address) was drawn to without a gap: from the first, to the last
    struct TargetRun {
        u32 first;
        u32 last;
    };
    std::unordered_map<u32, TargetRun> target_runs;
    TextureRuntime runtime;
    RasterizerCache res_cache;

    OGLVertexArray sw_vao; // VAO for software shader draw
    OGLVertexArray hw_vao; // VAO for hardware shader / accelerate draw
    std::array<bool, 16> hw_vao_enabled_attributes{};
    /// Last values given to glVertexAttrib4f per input register (generic attribute values are
    /// context state, so only a change needs the call). NaN-initialised so the first call happens.
    std::array<std::array<float, 4>, 16> default_attrib_cache;
    bool default_attrib_cache_on = true;

    OGLStreamBuffer vertex_buffer;
    OGLStreamBuffer uniform_buffer;
    OGLStreamBuffer index_buffer;
    OGLStreamBuffer texture_buffer;
    OGLStreamBuffer texture_lf_buffer;
    GLint uniform_buffer_alignment;
    std::size_t uniform_size_aligned_vs_pica;
    std::size_t uniform_size_aligned_vs;
    std::size_t uniform_size_aligned_fs;

    OGLTexture texture_buffer_lut_lf;
    OGLTexture texture_buffer_lut_rg;
    OGLTexture texture_buffer_lut_rgba;
    bool emulate_minmax_blend{};
};

} // namespace OpenGL
