// Copyright 2022-2025 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <memory>
#include "video_core/rasterizer_interface.h"

namespace Frontend {
class EmuWindow;
}

namespace Pica {
struct RegsInternal;
struct ShaderSetup;
} // namespace Pica

namespace Pica::Shader {
union UserConfig;
}

namespace Pica::Shader::Generator { struct FSUniformData; }

namespace OpenGL {

class Driver;
class OpenGLState;

enum UniformBindings {
    VSPicaData = 0,
    VSData = 1,
    FSData = 2,
};

/// A class that manage different shader stages and configures them with given config data.
class ShaderProgramManager {
public:
    ShaderProgramManager(Frontend::EmuWindow& emu_window, const Driver& driver, u64 title_id,
                         bool separable);
    ~ShaderProgramManager();

    void LoadDiskCache(const std::atomic_bool& stop_loading,
                       const VideoCore::DiskResourceLoadCallback& callback, bool accurate_mul);

    bool UseProgrammableVertexShader(const Pica::RegsInternal& config, Pica::ShaderSetup& setup,
                                     bool accurate_mul);

    void UseTrivialVertexShader();

    void UseFixedGeometryShader(const Pica::RegsInternal& regs);

    void UseTrivialGeometryShader();

    void UseFragmentShader(const Pica::RegsInternal& config, const Pica::Shader::UserConfig& user);

    /// Has fragment shaders leave to the host what it can do itself before it runs them: depth
    /// through the depth range of the viewport where that can express it, and a scissor that
    /// keeps the inside of a rectangle through the scissor test. The caller has set the depth
    /// of clip space to run from zero to one and sets the depth range and the scissor rectangle
    /// of each draw to match (see RasterizerOpenGL::Draw). Asked for before any manager is made.
    static void UseHostDepthAndScissor(bool use);
    [[nodiscard]] static bool UsesHostDepthAndScissor();

    /// False if the program of the shaders in use is not there yet (see
    /// AZAHAR_GL_ASYNC_SHADERS): the draw is then to be left out
    /// may_skip: the draw goes to a screen-sized target, so with AZAHAR_GL_ASYNC_SHADERS=3 it may
    /// be left out once the wait of this frame is used up (anything else is always waited for)
    [[nodiscard]] bool ApplyTo(OpenGLState& state, bool accurate_mul, bool may_skip = false);

    /// With AZAHAR_GL_ASYNC_SHADERS=3: true (draws to screen-sized targets may be left out)
    [[nodiscard]] bool SkipsDrawsWhenBusy() const;

    /// A frame has been shown: the wait that mode 3 allows a frame starts again
    void BeginFrame();

    /// Tells the fragment shader in use from others (for measurements)
    u64 CurrentFragmentShader() const;
    void UploadDirectFSUniforms(const Pica::Shader::Generator::FSUniformData& data,
                                const OpenGLState& state);

    u64 GetProgramID() const;

    /// See VideoCore::RasterizerInterface::DoIdleWork: makes one of the programs that the
    /// sessions before this one drew with last, and lets go of programs when memory is short
    bool DoIdleWork(bool may_take_long);

private:
    Frontend::EmuWindow& emu_window;
    const Driver& driver;
    bool strict_context_required;
    class Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace OpenGL
