// Copyright 2022-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include "video_core/shader/generator/shader_uniforms.h"
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#include <set>
#include <span>
#include <thread>
#include <unordered_map>
#include <variant>
#include "common/frame_trace.h"
#include "common/file_util.h"
#include "common/common_paths.h"
#include "common/hash.h"
#include "common/settings.h"
#include "core/frontend/emu_window.h"
#include "video_core/gl_render_thread.h"
#include "video_core/pica/shader_setup.h"
#include "video_core/renderer_opengl/gl_driver.h"
#include "video_core/renderer_opengl/gl_resource_manager.h"
#include "video_core/renderer_opengl/gl_shader_disk_cache.h"
#include "video_core/renderer_opengl/gl_shader_manager.h"
#include "video_core/renderer_opengl/gl_shader_util.h"
#include "video_core/renderer_opengl/gl_state.h"
#include "video_core/renderer_opengl/gl_vars.h"
#include "video_core/shader/generator/glsl_fs_shader_gen.h"
#include "video_core/shader/generator/glsl_shader_gen.h"
#include "video_core/shader/generator/profile.h"

using namespace Pica::Shader::Generator;
using Pica::Shader::FSConfig;

namespace OpenGL {

static bool host_depth_and_scissor = false;
/// AZAHAR_GL_HALF_COMBINERS=1, see Pica::Shader::Profile::gl_half_combiners
static const bool half_combiners = [] {
    const char* asked = std::getenv("AZAHAR_GL_HALF_COMBINERS");
    return asked && asked[0] == '1';
}();

/// The configuration of the fragment shader for a state of the registers: nothing but the
/// registers decide it, so that what the disk cache holds for them is the same shader.
static FSConfig MakeFSConfig(const Pica::RegsInternal& regs, bool fold_black_tev) {
    FSConfig config{regs};
    if (fold_black_tev) {
        using Stage = Pica::TexturingRegs::TevStageConfig;
        const auto stages = regs.texturing.GetTevStages();
        for (std::size_t i = 0; i < stages.size(); ++i) {
            const auto& stage = stages[i];
            if (stage.color_op != Stage::Operation::Modulate ||
                (stage.const_color & 0x00ffffff) != 0) {
                continue;
            }
            const auto is_constant_rgb = [](Stage::Source source, Stage::ColorModifier modifier) {
                return source == Stage::Source::Constant && modifier == Stage::ColorModifier::SourceColor;
            };
            if (!is_constant_rgb(stage.color_source1, stage.color_modifier1) &&
                !is_constant_rgb(stage.color_source2, stage.color_modifier2)) {
                continue;
            }
            // RGB multiplied by black is the stage constant. Preserve the independent alpha
            // operation, scale, and buffer update. The driver can drop unused lighting inputs.
            Stage folded = config.texture.tev_stages[i];
            folded.color_op.Assign(Stage::Operation::Replace);
            folded.color_source1.Assign(Stage::Source::Constant);
            folded.color_modifier1.Assign(Stage::ColorModifier::SourceColor);
            auto& raw = config.texture.tev_stages[i];
            raw.sources_raw = folded.sources_raw;
            raw.modifiers_raw = folded.modifiers_raw;
            raw.ops_raw = folded.ops_raw;
        }
    }
    if (!host_depth_and_scissor) {
        return config;
    }
    if (Pica::Shader::GetViewportDepthRange(regs.rasterizer)) {
        config.framebuffer.depth_from_viewport.Assign(1);
    }
    // A shader that tests the scissor can drop fragments, and with such a shader a GPU tests
    // depth only after it has shaded: every hidden fragment is shaded in full first
    if (config.framebuffer.scissor_test_mode == Pica::RasterizerRegs::ScissorMode::Include) {
        config.framebuffer.scissor_test_mode.Assign(Pica::RasterizerRegs::ScissorMode::Disabled);
    }
    // A draw that writes no colour, and whose alpha test drops nothing by it, needs none of
    // the lighting and the combiners (as RasterizerOpenGL::SyncDrawState masks the colour)
    const auto& framebuffer = regs.framebuffer;
    const auto& merger = framebuffer.output_merger;
    const bool masked_by_logic_op =
        !merger.alphablend_enable && merger.logic_op == Pica::FramebufferRegs::LogicOp::NoOp;
    const bool writes_color =
        !masked_by_logic_op && framebuffer.framebuffer.allow_color_write != 0 &&
        (merger.red_enable != 0 || merger.green_enable != 0 || merger.blue_enable != 0 ||
         merger.alpha_enable != 0);
    if (!writes_color && !framebuffer.IsShadowRendering() &&
        (merger.alpha_test.enable == 0 ||
         merger.alpha_test.func == Pica::FramebufferRegs::CompareFunc::Always)) {
        config.KeepDepthOnly();
    }
    return config;
}

/// Other fragment shaders for the same registers than without: a disk cache of its own
static bool InlineBranches() {
    static const bool enabled = [] {
        const char* value = std::getenv("AZAHAR_GL_INLINE_BRANCHES");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

static bool UseLightBounds(const Driver& driver) {
    static const bool enabled = [] {
        const char* value = std::getenv("PEEL_GL_LIGHT_BOUNDS");
        return !value || std::strcmp(value, "0") != 0;
    }();
    return enabled && driver.IsOpenGLES();
}

static bool FoldBlackTev(const Driver& driver) {
    static const bool enabled = [] {
        const char* value = std::getenv("PEEL_GL_FOLD_BLACK_TEV");
        return !value || std::strcmp(value, "0") != 0;
    }();
    return enabled && driver.IsOpenGLES();
}

// Fragment uniform data as ordinary uniforms (GLES only), so the driver can push the words it
// uses into fast uniform registers. Off unless PEEL_GL_DIRECT_FS_UNIFORMS=1 (until measured on
// the device); otherwise the UBO path, exactly as before.
static bool DirectFSUniforms(const Driver& driver) {
    static const bool enabled = [] {
        const char* value = std::getenv("PEEL_GL_DIRECT_FS_UNIFORMS");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled && driver.IsOpenGLES();
}

static std::string DiskCacheFileSuffix(const Driver& driver) {
    return fmt::format("{}{}{}{}{}{}", host_depth_and_scissor ? "-hostdepth" : "",
                       half_combiners && driver.IsOpenGLES() ? "-half" : "",
                       InlineBranches() ? "-inline" : "", UseLightBounds(driver) ? "-lightbounds" : "",
                       FoldBlackTev(driver) ? "-blacktev" : "",
                       DirectFSUniforms(driver) ? "-directfs3" : "");
}

static u64 GetUniqueIdentifier(const Pica::RegsInternal& regs, const ProgramCode& code) {
    std::size_t hash = 0;
    u64 regs_uid =
        Common::ComputeHash64(regs.reg_array.data(), Pica::RegsInternal::NUM_REGS * sizeof(u32));
    hash = Common::HashCombine(hash, regs_uid);

    if (code.size() > 0) {
        u64 code_uid = Common::ComputeHash64(code.data(), code.size() * sizeof(u32));
        hash = Common::HashCombine(hash, code_uid);
    }

    return hash;
}

static OGLProgram GeneratePrecompiledProgram(const ShaderDiskCacheDump& dump,
                                             const std::set<GLenum>& supported_formats,
                                             bool separable) {

    if (supported_formats.find(dump.binary_format) == supported_formats.end()) {
        LOG_INFO(Render_OpenGL, "Precompiled cache entry with unsupported format - removing");
        return {};
    }

    auto shader = OGLProgram();
    shader.handle = glCreateProgram();
    if (separable) {
        glProgramParameteri(shader.handle, GL_PROGRAM_SEPARABLE, GL_TRUE);
    }
    glProgramBinary(shader.handle, dump.binary_format, dump.binary.data(),
                    static_cast<GLsizei>(dump.binary.size()));

    GLint link_status{};
    glGetProgramiv(shader.handle, GL_LINK_STATUS, &link_status);
    if (link_status == GL_FALSE) {
        LOG_INFO(Render_OpenGL, "Precompiled cache rejected by the driver - removing");
        return {};
    }

    return shader;
}

static std::set<GLenum> GetSupportedFormats() {
    std::set<GLenum> supported_formats;

    GLint num_formats{};
    glGetIntegerv(GL_NUM_PROGRAM_BINARY_FORMATS, &num_formats);

    std::vector<GLint> formats(num_formats);
    glGetIntegerv(GL_PROGRAM_BINARY_FORMATS, formats.data());

    for (const GLint format : formats)
        supported_formats.insert(static_cast<GLenum>(format));
    return supported_formats;
}

static std::tuple<PicaVSConfig, Pica::ShaderSetup> BuildVSConfigFromRaw(
    const ShaderDiskCacheRaw& raw, const Driver& driver, bool accurate_mul) {
    Pica::ProgramCode program_code{};
    Pica::SwizzleData swizzle_data{};
    std::copy_n(raw.GetProgramCode().begin(), Pica::MAX_PROGRAM_CODE_LENGTH, program_code.begin());
    std::copy_n(raw.GetProgramCode().begin() + Pica::MAX_PROGRAM_CODE_LENGTH,
                Pica::MAX_SWIZZLE_DATA_LENGTH, swizzle_data.begin());
    Pica::ShaderSetup setup;
    setup.UpdateProgramCode(program_code);
    setup.UpdateSwizzleData(swizzle_data);

    return {PicaVSConfig{raw.GetRawShaderConfig(), setup}, setup};
}

/**
 * An object representing a shader program staging. It can be either a shader object or a program
 * object, depending on whether separable program is used.
 */
class OGLShaderStage {
public:
    explicit OGLShaderStage(bool separable) {
        if (separable) {
            shader_or_program = OGLProgram();
        } else {
            shader_or_program = OGLShader();
        }
    }

    void Create(const char* source, GLenum type) {
        if (shader_or_program.index() == 0) {
            std::get<OGLShader>(shader_or_program).Create(source, type);
        } else {
            const Common::FrameTrace::Scope stage_trace{Common::FrameTrace::Cat::ProgLink};
            OGLShader shader;
            shader.Create(source, type);
            OGLProgram& program = std::get<OGLProgram>(shader_or_program);
            program.Create(true, std::array{shader.handle});
        }
    }

    GLuint GetHandle() const {
        if (shader_or_program.index() == 0) {
            return std::get<OGLShader>(shader_or_program).handle;
        } else {
            return std::get<OGLProgram>(shader_or_program).handle;
        }
    }

    void Inject(OGLProgram&& program) {
        shader_or_program = std::move(program);
    }

private:
    std::variant<OGLShader, OGLProgram> shader_or_program;
};

// GLES stage programs have a separate, append-only cache. Load a binary only when
// its generated source is needed, rather than compiling every historical raw shader
// at boot. The existing writer preserves complete records after an interrupted append.
class GLESStageBinaryCache {
public:
    GLESStageBinaryCache(u64 title_id, const Driver& driver)
        : disk(title_id, false, DiskCacheFileSuffix(driver) + "-glessso1") {}

    ~GLESStageBinaryCache() {
        LOG_INFO(Render_OpenGL, "GLES stage cache: {} binary loads, {} compilations, {} rejected",
                 loaded, compiled, rejected);
    }

    void Load() {
        // Establish the normal cache enable/title checks. This namespace contains
        // no raw shaders: source identity includes all code-generation options.
        disk.LoadTransferable();
        auto [metadata, images] = disk.LoadPrecompiled(false);
        binaries = std::move(images);
        formats = GetSupportedFormats();
    }

    void Create(OGLShaderStage& stage, const std::string& source, GLenum type) {
        const u64 key = Common::HashCombine(
            Common::ComputeHash64(source.data(), source.size()), static_cast<u64>(type));
        if (const auto found = binaries.find(key); found != binaries.end()) {
            auto program = GeneratePrecompiledProgram(found->second, formats, true);
            if (program.handle != 0) {
                stage.Inject(std::move(program));
                ++loaded;
                return;
            }
            binaries.erase(found);
            ++rejected;
        }
        stage.Create(source.c_str(), type);
        ++compiled;
        const GLuint handle = stage.GetHandle();
        GLint linked = GL_FALSE;
        glGetProgramiv(handle, GL_LINK_STATUS, &linked);
        if (linked != GL_TRUE) {
            return;
        }
        GLint length = 0;
        glGetProgramiv(handle, GL_PROGRAM_BINARY_LENGTH, &length);
        if (length <= 0) {
            return;
        }
        ShaderDiskCacheDump image;
        image.binary.resize(static_cast<std::size_t>(length));
        GLsizei written = 0;
        glGetProgramBinary(handle, length, &written, &image.binary_format, image.binary.data());
        if (written <= 0 || written > length) {
            return;
        }
        image.binary.resize(static_cast<std::size_t>(written));
        disk.SaveDumpBinaryToFile(key, image.binary_format, image.binary, false);
        binaries.insert_or_assign(key, std::move(image));
    }

private:
    ShaderDiskCache disk;
    ShaderDumpsMap binaries;
    std::set<GLenum> formats;
    u64 loaded{};
    u64 compiled{};
    u64 rejected{};
};

class TrivialVertexShader {
public:
    explicit TrivialVertexShader(const Driver& driver, bool separable) : program(separable) {
        const auto code =
            GLSL::GenerateTrivialVertexShader(driver.HasClipCullDistance(), separable);
        source_hash = Common::ComputeHash64(code.data(), code.size());
        program.Create(code.c_str(), GL_VERTEX_SHADER);
    }
    u64 source_hash{};
    GLuint Get() const {
        return program.GetHandle();
    }

private:
    OGLShaderStage program;
};

template <typename KeyConfigType, auto CodeGenerator, GLenum ShaderType>
class ShaderCache {
public:
    explicit ShaderCache(bool separable_, GLESStageBinaryCache* cache = nullptr)
        : separable{separable_}, binary_cache{cache} {}
    ~ShaderCache() = default;

    template <typename... Args>
    std::tuple<u64, GLuint, std::optional<std::string>> Get(const KeyConfigType& config,
                                                            Args&&... args) {
        auto [iter, new_shader] = shaders.try_emplace(config.Hash(), separable);
        OGLShaderStage& cached_shader = iter->second;
        std::optional<std::string> result{};
        if (new_shader) {
            result = CodeGenerator(config, args...);
            if (binary_cache) {
                binary_cache->Create(cached_shader, *result, ShaderType);
            } else {
                cached_shader.Create(result->c_str(), ShaderType);
            }
        }
        return {iter->first, cached_shader.GetHandle(), std::move(result)};
    }

    void Inject(const KeyConfigType& key, OGLProgram&& program) {
        OGLShaderStage stage{separable};
        stage.Inject(std::move(program));
        shaders.emplace(key.Hash(), std::move(stage));
    }

    void Inject(const KeyConfigType& key, OGLShaderStage&& stage) {
        shaders.emplace(key.Hash(), std::move(stage));
    }

private:
    bool separable;
    GLESStageBinaryCache* binary_cache{};
    std::unordered_map<u64, OGLShaderStage> shaders;
};

// This is a cache designed for shaders translated from PICA shaders. The first cache matches the
// config structure like a normal cache does. On cache miss, the second cache matches the generated
// GLSL code. The configuration is like this because there might be leftover code in the PICA shader
// program buffer from the previous shader, which is hashed into the config, resulting several
// different config values from the same shader program.
template <typename KeyConfigType, typename ExtraConfigType,
          std::string (*CodeGenerator)(const Pica::ShaderSetup&, const KeyConfigType&,
                                       const ExtraConfigType&),
          GLenum ShaderType>
class ShaderDoubleCache {
public:
    explicit ShaderDoubleCache(bool _separable, GLESStageBinaryCache* cache = nullptr)
        : separable{_separable}, binary_cache{cache} {}
    std::tuple<u64, GLuint, std::optional<std::string>> Get(const KeyConfigType& key,
                                                            const ExtraConfigType& extra,
                                                            const Pica::ShaderSetup& setup) {
        std::optional<std::string> result{};
        const size_t key_hash = key.Hash();
        auto map_it = shader_map.find(key_hash);
        if (map_it == shader_map.end()) {
            auto program = Common::HashableString(CodeGenerator(setup, key, extra));
            if (program.empty()) {
                shader_map[key_hash] = nullptr;
                return {0, 0, std::nullopt};
            }

            auto [iter, new_shader] =
                shader_cache.try_emplace(program.Hash(), separable);
            OGLShaderStage& cached_shader = iter->second;
            if (new_shader) {
                result = std::move(program);
                if (binary_cache) {
                    binary_cache->Create(cached_shader, *result, ShaderType);
                } else {
                    cached_shader.Create((*result).c_str(), ShaderType);
                }
            }
            shader_map[key_hash] = &cached_shader;
            return {key_hash, cached_shader.GetHandle(), std::move(result)};
        }

        if (map_it->second == nullptr) {
            return {0, 0, std::nullopt};
        }

        return {key_hash, map_it->second->GetHandle(), std::nullopt};
    }

    void Inject(const KeyConfigType& key, std::string decomp, OGLProgram&& program) {
        OGLShaderStage stage{separable};
        stage.Inject(std::move(program));
        auto decomp_hash = Common::HashableString(std::move(decomp));
        const auto iter = shader_cache.emplace(decomp_hash.Hash(), std::move(stage)).first;
        OGLShaderStage& cached_shader = iter->second;
        shader_map.insert_or_assign(key.Hash(), &cached_shader);
    }

    void Inject(const KeyConfigType& key, std::string decomp, OGLShaderStage&& stage) {
        auto decomp_hash = Common::HashableString(std::move(decomp));
        const auto iter = shader_cache.emplace(decomp_hash.Hash(), std::move(stage)).first;
        OGLShaderStage& cached_shader = iter->second;
        shader_map.insert_or_assign(key.Hash(), &cached_shader);
    }

private:
    bool separable;
    GLESStageBinaryCache* binary_cache{};
    std::unordered_map<u64, OGLShaderStage*> shader_map;
    std::unordered_map<u64, OGLShaderStage> shader_cache;
};

using ProgrammableVertexShaders =
    ShaderDoubleCache<PicaVSConfig, ExtraVSConfig, &GLSL::GenerateVertexShader, GL_VERTEX_SHADER>;

using FixedGeometryShaders =
    ShaderCache<PicaFixedGSConfig, &GLSL::GenerateFixedGeometryShader, GL_GEOMETRY_SHADER>;

using FragmentShaders = ShaderCache<FSConfig, &GLSL::GenerateFragmentShader, GL_FRAGMENT_SHADER>;

/// AZAHAR_GL_ASYNC_SHADERS: 1 has programs compiled on a thread of their own and leaves out
/// the draws that need one that is not there yet; 2 does the same and waits for the program
/// instead (for comparing: everything is drawn). 3 waits as 2 does, but at most
/// AZAHAR_GL_ASYNC_BUDGET_MS (default 40) in a frame and only for draws that go to a
/// screen-sized target (what is drawn to anything else is waited for as long as it takes), and
/// compiles on AZAHAR_GL_ASYNC_WORKERS (default 2, at most 3) threads: a scene seen for the first
/// time shows its objects as their programs come in, instead of standing still until all are
/// made. Only where OpenGL has a thread of its own.
static int AsyncShadersWanted() {
    static const int wanted = [] {
        const char* const value = std::getenv("AZAHAR_GL_ASYNC_SHADERS");
        return value != nullptr && (value[0] == '1' || value[0] == '2' || value[0] == '3')
                   ? value[0] - '0'
                   : 0;
    }();
    return wanted;
}

static u32 AsyncEnvNumber(const char* name, u32 fallback, u32 lowest, u32 highest) {
    const char* const value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return fallback;
    }
    return std::clamp(static_cast<u32>(std::strtoul(value, nullptr, 10)), lowest, highest);
}

/// Memory the system has to spare in kB (~0 if it cannot be told)
static u32 AsyncMemAvailableKb() {
    u32 available = ~0u;
    if (std::FILE* const file = std::fopen("/proc/meminfo", "r")) {
        char line[128];
        while (std::fgets(line, sizeof(line), file) != nullptr) {
            if (std::strncmp(line, "MemAvailable:", 13) == 0) {
                available = static_cast<u32>(std::strtoul(line + 13, nullptr, 10));
                break;
            }
        }
        std::fclose(file);
    }
    return available;
}

/// Compiles and links programs on a thread and a context of its own, one at a time, and hands
/// back their binaries: the context that draws loads those, which is all it ever holds of a
/// program. No object is shared between the two contexts. What the compiler leaves behind in
/// the allocator is given back to the system when the thread runs out of work.
/// With more than one worker (mode 3) the threads, each with a context of its own, take jobs
/// from the same queue; a third one works only while the system has memory to spare.
class AsyncCompiler {
public:
    using Source = std::shared_ptr<const std::string>;
    struct Result {
        u64 unique_identifier{};
        GLenum binary_format{};
        std::vector<u8> binary;
        bool accurate_mul{};
        double milliseconds{};
    };

    explicit AsyncCompiler(u32 workers = 1, u32 third_worker_floor_kb = 0)
        : max_workers(std::max(1u, workers)), third_worker_floor_kb(third_worker_floor_kb) {}

    ~AsyncCompiler() {
        {
            std::scoped_lock lock{mutex};
            quit = true;
        }
        wake.notify_all();
        for (std::thread& thread : threads) {
            if (thread.joinable()) {
                thread.join();
            }
        }
    }

    void Queue(u64 unique_identifier, Source vs, Source fs, bool accurate_mul) {
        {
            std::scoped_lock lock{mutex};
            jobs.push_back({unique_identifier, std::move(vs), std::move(fs), accurate_mul});
            // (A thread more while there are more jobs than threads at work or waiting)
            if (threads.size() < max_workers &&
                (threads.empty() || jobs.size() + busy > threads.size()) &&
                (threads.size() < 2 || AsyncMemAvailableKb() > third_worker_floor_kb)) {
                const u32 index = static_cast<u32>(threads.size());
                threads.emplace_back([this, index] { Loop(index); });
            }
        }
        wake.notify_all();
    }

    [[nodiscard]] bool HasResults() const {
        return has_results.load(std::memory_order_relaxed);
    }

    std::vector<Result> TakeResults() {
        std::vector<Result> taken;
        {
            std::scoped_lock lock{mutex};
            taken.swap(results);
            has_results.store(false, std::memory_order_relaxed);
        }
        // (The threads wait while too many lie here)
        wake.notify_all();
        return taken;
    }

    /// Returns when the program has been handed back (it is among the results then), or, with a
    /// limit, when that has passed: true if the program is there. Without a limit the program
    /// goes to the front of the queue. A thread waited for is never held back by results that
    /// nobody has taken.
    bool WaitFor(u64 unique_identifier,
                 std::chrono::microseconds limit = std::chrono::microseconds::max()) {
        std::unique_lock lock{mutex};
        const auto handed_back_now = [&] {
            return std::any_of(results.begin(), results.end(), [&](const Result& result) {
                return result.unique_identifier == unique_identifier;
            });
        };
        if (handed_back_now()) {
            return true;
        }
        if (limit == std::chrono::microseconds::max()) {
            const auto it = std::find_if(jobs.begin(), jobs.end(), [&](const Job& job) {
                return job.unique_identifier == unique_identifier;
            });
            if (it != jobs.end() && it != jobs.begin()) {
                std::rotate(jobs.begin(), it, it + 1);
            }
        }
        waiters++;
        wake.notify_all();
        bool there = true;
        if (limit == std::chrono::microseconds::max()) {
            handed_back.wait(lock, handed_back_now);
        } else {
            there = handed_back.wait_for(lock, limit, handed_back_now);
        }
        waiters--;
        return there;
    }

private:
    struct Job {
        u64 unique_identifier{};
        Source vs;
        Source fs;
        bool accurate_mul{};
    };
    static constexpr std::size_t MOST_RESULTS = 8;

    void Loop(u32 index) {
        void* const context = VideoCore::GlRenderThread::MakeLoneContextCurrent();
        if (!context) {
            LOG_ERROR(Render_OpenGL, "Compiler thread: without a context, no program is made");
        }
        bool worked = false;
        for (;;) {
            Job job;
            {
                std::unique_lock lock{mutex};
                if (jobs.empty() && worked && busy == 0) {
                    worked = false;
                    lock.unlock();
#if defined(__GLIBC__)
                    // The compiler's working memory, hundreds of times what a program keeps
                    malloc_trim(0);
#endif
                    lock.lock();
                }
                wake.wait(lock, [this, index] {
                    return quit || (!jobs.empty() &&
                                    (results.size() < MOST_RESULTS || waiters > 0) &&
                                    (index < 2 || AsyncMemAvailableKb() > third_worker_floor_kb));
                });
                if (quit) {
                    break;
                }
                job = std::move(jobs.front());
                jobs.pop_front();
                busy++;
            }
            worked = true;
            Result result{.unique_identifier = job.unique_identifier,
                          .accurate_mul = job.accurate_mul};
            const auto start = std::chrono::steady_clock::now();
            if (context) {
                Compile(job, result);
            }
            result.milliseconds =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                    .count();
            {
                std::scoped_lock lock{mutex};
                results.push_back(std::move(result));
                has_results.store(true, std::memory_order_relaxed);
                busy--;
            }
            handed_back.notify_all();
        }
        VideoCore::GlRenderThread::DestroyLoneContext(context);
    }

    static void Compile(const Job& job, Result& result) {
        // CAND3_TEST_HOOK
        const GLuint vs = LoadShader(*job.vs, GL_VERTEX_SHADER, "");
        const GLuint fs = LoadShader(*job.fs, GL_FRAGMENT_SHADER, "");
        const GLuint program = LoadProgram(false, std::array{vs, GLuint{0}, fs}, "");
        GLint linked = GL_FALSE;
        glGetProgramiv(program, GL_LINK_STATUS, &linked);
        if (linked == GL_TRUE) {
            GLint length = 0;
            glGetProgramiv(program, GL_PROGRAM_BINARY_LENGTH, &length);
            result.binary.resize(static_cast<std::size_t>(std::max(length, 0)));
            GLsizei written = 0;
            glGetProgramBinary(program, length, &written, &result.binary_format,
                               result.binary.data());
            result.binary.resize(static_cast<std::size_t>(std::max(written, 0)));
        }
        glDeleteProgram(program);
        glDeleteShader(vs);
        glDeleteShader(fs);
        // (Nothing of this context is ever drawn with; what it queued goes now)
        glFlush();
    }

    const u32 max_workers;
    const u32 third_worker_floor_kb;
    std::mutex mutex;
    std::condition_variable wake;
    std::condition_variable handed_back;
    std::deque<Job> jobs;
    std::vector<Result> results;
    std::atomic<bool> has_results{false};
    bool quit{};
    u32 busy{};
    u32 waiters{};
    std::vector<std::thread> threads;
};

class ShaderProgramManager::Impl {
public:
    explicit Impl(const Driver& driver, u64 title_id, bool separable)
        : separable(separable),
          stage_binary_cache(separable && driver.IsOpenGLES()
                                 ? std::make_unique<GLESStageBinaryCache>(title_id, driver)
                                 : nullptr),
          programmable_vertex_shaders(separable, stage_binary_cache.get()),
          trivial_vertex_shader(driver, separable), fixed_geometry_shaders(separable),
          fragment_shaders(separable, stage_binary_cache.get()),
          disk_cache(title_id, separable, DiskCacheFileSuffix(driver)) {
        stage_sources.emplace(trivial_vertex_shader.Get(), trivial_vertex_shader.source_hash);
        if (separable) {
            pipeline.Create();
        }
        usage_path = FileUtil::SanitizePath(
            FileUtil::GetUserPath(FileUtil::UserPath::ShaderDir) + DIR_SEP "opengl" DIR_SEP
            "precompiled" DIR_SEP "conventional" DIR_SEP +
            fmt::format("{:016X}{}.use", title_id, DiskCacheFileSuffix(driver)));
        if (AsyncShadersWanted() != 0 && !separable && !driver.HasGeometryShader() &&
            VideoCore::GlRenderThread::Active()) {
            async_mode = AsyncShadersWanted();
            async_trivial_vs = std::make_shared<const std::string>(
                GLSL::GenerateTrivialVertexShader(driver.HasClipCullDistance(), separable));
            if (async_mode == 3) {
                async_budget_us = AsyncEnvNumber("AZAHAR_GL_ASYNC_BUDGET_MS", 40, 0, 1000) * 1000;
                const u32 workers = AsyncEnvNumber("AZAHAR_GL_ASYNC_WORKERS", 2, 1, 3);
                async_compiler = std::make_unique<AsyncCompiler>(
                    workers, AsyncEnvNumber("AZAHAR_GL_ASYNC_WORKER3_FLOOR_MB", 200, 0, 100000) *
                                 1024);
                LOG_INFO(Render_OpenGL,
                         "Programs are compiled on {} threads of their own; a frame waits for "
                         "them {} ms at most, only draws to screen-sized targets are left out",
                         workers, async_budget_us / 1000);
            } else {
                async_compiler = std::make_unique<AsyncCompiler>();
                LOG_INFO(Render_OpenGL, "Programs are compiled on a thread of their own{}",
                         async_mode == 2 ? ", and waited for"
                                         : "; draws without one are left out");
            }
        }
        const bool gl_half_combiners = half_combiners && driver.IsOpenGLES();
        profile = Pica::Shader::Profile{
            .has_separable_shaders = separable,
            .has_clip_planes = driver.HasClipCullDistance(),
            .has_geometry_shader = driver.HasGeometryShader(),
            .has_custom_border_color = true,
            .has_fragment_shader_interlock = driver.HasArbFragmentShaderInterlock(),
            // TODO: This extension requires GLSL 450 / OpenGL 4.5 context.
            .has_fragment_shader_barycentric = false,
            .has_blend_minmax_factor = driver.HasBlendMinMaxFactor(),
            .has_minus_one_to_one_range = !host_depth_and_scissor,
            .has_logic_op = !driver.IsOpenGLES(),
            .has_gl_ext_framebuffer_fetch = driver.HasExtFramebufferFetch(),
            .has_gl_arm_framebuffer_fetch = driver.HasArmShaderFramebufferFetch(),
            .has_gl_nv_fragment_shader_interlock = driver.HasNvFragmentShaderInterlock(),
            .has_gl_intel_fragment_shader_ordering = driver.HasIntelFragmentShaderOrdering(),
            // TODO: This extension requires GLSL 450 / OpenGL 4.5 context.
            .has_gl_nv_fragment_shader_barycentric = false,
            .gl_half_combiners = gl_half_combiners,
            .gl_light_bounds = UseLightBounds(driver),
            .gl_direct_fs_uniforms = DirectFSUniforms(driver),
            .is_vulkan = false,
        };
    }

    struct ShaderTuple {
        std::size_t vs_hash = 0;
        std::size_t gs_hash = 0;
        std::size_t fs_hash = 0;

        GLuint vs = 0;
        GLuint gs = 0;
        GLuint fs = 0;

        bool operator==(const ShaderTuple& rhs) const {
            return std::tie(vs, gs, fs) == std::tie(rhs.vs, rhs.gs, rhs.fs);
        }

        bool operator!=(const ShaderTuple& rhs) const {
            return std::tie(vs, gs, fs) != std::tie(rhs.vs, rhs.gs, rhs.fs);
        }

        std::size_t GetConfigHash() const {
            return Common::ComputeHash64(this, sizeof(std::size_t) * 3);
        }
    };

    static_assert(offsetof(ShaderTuple, vs_hash) == 0, "ShaderTuple layout changed!");
    static_assert(offsetof(ShaderTuple, fs_hash) == sizeof(std::size_t) * 2,
                  "ShaderTuple layout changed!");

    std::unordered_map<GLuint, u64> stage_sources;
    bool separable;
    Pica::Shader::Profile profile{};
    ShaderTuple current;

    /// PEEL_GL_DIRECT_FS_UNIFORMS: the location of peel_fs_raw in each program drawn with,
    /// valid while OGLProgram::Deletions() stays at fs_raw_deletions
    std::unordered_map<GLuint, GLint> fs_raw_locations;
    u32 fs_raw_deletions = 0;

    std::unique_ptr<GLESStageBinaryCache> stage_binary_cache;
    ProgrammableVertexShaders programmable_vertex_shaders;
    TrivialVertexShader trivial_vertex_shader;

    FixedGeometryShaders fixed_geometry_shaders;

    FragmentShaders fragment_shaders;
    OGLPipeline pipeline;
    std::array<GLuint, 3> pipeline_stages{};
    ShaderDiskCache disk_cache;

    // The programs (of shaders that are not separable). A program costs the driver some
    // 150 KiB, and the disk cache holds one for every pair of shaders the game ever drew
    // with: made all at once when the game starts, as they used to be, they took 100 MiB
    // after an hour of Pokemon Ultra Moon and more with every scene seen. So what is kept of
    // each is its binary, as the driver gave it (some 8 KiB); a program is made of it when a
    // draw wants it, and deleted again when more than `program_cap` are there and it has
    // not been drawn with for a while (AZAHAR_GL_PROGRAM_CAP, 0 for no limit).
    struct LiveProgram {
        OGLProgram program;
        u64 used{};
        /// Whether it has been drawn with in this session (not only made ahead)
        bool drawn{};
        /// Made ahead as the how-manieth: the later, the longer ago it was last drawn with
        u32 ahead_rank{};
    };
    std::unordered_map<u64, LiveProgram> program_cache;
    std::unordered_map<u64, ShaderDiskCacheDump> program_binaries;
    u64 program_tick = 0;
    u32 programs_live = 0;
    u32 program_cap = [] {
        const char* const value = std::getenv("AZAHAR_GL_PROGRAM_CAP");
        if (value != nullptr && value[0] != '\0') {
            return static_cast<u32>(std::strtoul(value, nullptr, 10));
        }
        return VideoCore::GlRenderThread::Active() ? 64u : 0u;
    }();
    /// A program drawn with less than this many draws ago is not deleted
    static constexpr u64 PROGRAM_IN_USE = 4096;

    // More programs than `program_cap` are kept while the system has memory to spare
    // (AZAHAR_GL_PROGRAM_MEM_MB: as long as MemAvailable stays above this many MiB; 0 or
    // unset: never more than the limit), up to AZAHAR_GL_PROGRAM_CAP_MAX of them (1024).
    // Making a program of its binary holds the draw up for some 13 ms on a Mali-G52, and a
    // scene that comes up wants dozens at once, so every program that is still there is a
    // stall less; what one costs is memory, 0.2 to 0.4 MiB.
    const u32 mem_floor_kb = [] {
        const char* const value = std::getenv("AZAHAR_GL_PROGRAM_MEM_MB");
        return value != nullptr ? static_cast<u32>(std::strtoul(value, nullptr, 10)) * 1024 : 0u;
    }();
    const u32 program_cap_max = [] {
        const char* const value = std::getenv("AZAHAR_GL_PROGRAM_CAP_MAX");
        return value != nullptr && value[0] != '\0'
                   ? static_cast<u32>(std::strtoul(value, nullptr, 10))
                   : 1024u;
    }();
    static u32 MemAvailableKb() {
        static std::chrono::steady_clock::time_point read_at{};
        static u32 available = ~0u;
        const auto now = std::chrono::steady_clock::now();
        if (available != ~0u && now - read_at < std::chrono::milliseconds{200}) {
            return available;
        }
        read_at = now;
        available = ~0u;
        if (std::FILE* const file = std::fopen("/proc/meminfo", "r")) {
            char line[128];
            while (std::fgets(line, sizeof(line), file) != nullptr) {
                if (std::strncmp(line, "MemAvailable:", 13) == 0) {
                    available = static_cast<u32>(std::strtoul(line + 13, nullptr, 10));
                    break;
                }
            }
            std::fclose(file);
        }
        return available;
    }
    /// Whether one more program than the limit may be there
    bool HasMemoryToSpare() const {
        return mem_floor_kb != 0 && programs_live < program_cap_max &&
               MemAvailableKb() > mem_floor_kb;
    }

    // Which programs to have ready. The file beside the disk cache (<title>.use) lists the
    // programs by when they were last drawn with, the latest first, each with the other
    // identifiers its pair of shaders went by. At the start of a session they are made in
    // that order while the thread that draws has nothing else to do (the title's start-up),
    // as many as may be there: what the game shows next is mostly what it showed last.
    // AZAHAR_GL_PROGRAM_PRELOAD=0 makes none.
    std::string usage_path;
    std::vector<u64> known_order;
    // Different legacy config keys can contain exactly the same driver binary.
    std::unordered_map<u64, u64> identical_binaries;
    std::unordered_map<u64, u64> alias_of;

    u64 BinaryOwner(u64 id) const {
        const auto found = identical_binaries.find(id);
        return found == identical_binaries.end() ? id : found->second;
    }

    std::unordered_map<u64, u64> deleted_used;
    std::deque<u64> ahead_queue;
    u32 ahead_made = 0;
    u32 ahead_asked = 0;
    double ahead_ms = 0.0;
    bool usage_dirty = false;
    std::chrono::steady_clock::time_point usage_saved_at = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point memory_checked_at = std::chrono::steady_clock::now();

    void LoadUsage() {
        const char* const wanted = std::getenv("AZAHAR_GL_PROGRAM_PRELOAD");
        const bool make_ahead = wanted == nullptr || wanted[0] != '0';
        std::FILE* const file = std::fopen(usage_path.c_str(), "r");
        if (file == nullptr) {
            QueueUnlistedPrograms(make_ahead);
            return;
        }
        char line[4096];
        if (std::fgets(line, sizeof(line), file) == nullptr ||
            std::strncmp(line, "AZUSE1", 6) != 0) {
            std::fclose(file);
            QueueUnlistedPrograms(make_ahead);
            return;
        }
        while (std::fgets(line, sizeof(line), file) != nullptr) {
            char* at = line;
            char* end = nullptr;
            const u64 owner = BinaryOwner(std::strtoull(at, &end, 16));
            if (end == at) {
                continue;
            }
            known_order.push_back(owner);
            for (at = end;; at = end) {
                const u64 alias = std::strtoull(at, &end, 16);
                if (end == at) {
                    break;
                }
                alias_of.insert_or_assign(alias, owner);
            }
        }
        std::fclose(file);
        QueueUnlistedPrograms(make_ahead);
        LOG_INFO(Render_OpenGL,
                 "Programs of earlier sessions: {} known by when they were last used, {} of "
                 "them to be made ahead, {} other identifiers",
                 known_order.size(), ahead_queue.size(), alias_of.size());
    }

    void QueueUnlistedPrograms(bool make_ahead) {
        if (make_ahead) {
            std::unordered_set<u64> queued;
            for (const u64 id : known_order) {
                if (program_binaries.contains(id) && queued.insert(id).second) {
                    ahead_queue.push_back(id);
                }
            }
            for (const auto& [id, binary] : program_binaries) {
                if (!queued.contains(id)) {
                    ahead_queue.push_back(id);
                }
            }
        }
        ahead_asked = static_cast<u32>(ahead_queue.size());
    }

    void SaveUsage() {
        if (!usage_dirty || usage_path.empty()) {
            return;
        }
        usage_saved_at = std::chrono::steady_clock::now();
        // Those of this session by their last draw, then those of the sessions before
        std::vector<std::pair<u64, u64>> used;
        for (const auto& [unique_identifier, live] : program_cache) {
            if (live.drawn) {
                used.emplace_back(live.used, unique_identifier);
            }
        }
        for (const auto& [unique_identifier, tick] : deleted_used) {
            const auto live = program_cache.find(unique_identifier);
            if (live == program_cache.end() || !live->second.drawn) {
                used.emplace_back(tick, unique_identifier);
            }
        }
        std::sort(used.begin(), used.end(), std::greater<>{});
        std::vector<u64> order;
        std::unordered_set<u64> listed;
        for (const auto& [tick, unique_identifier] : used) {
            if (listed.insert(unique_identifier).second) {
                order.push_back(unique_identifier);
            }
        }
        for (const u64 unique_identifier : known_order) {
            if (listed.insert(unique_identifier).second) {
                order.push_back(unique_identifier);
            }
        }
        std::unordered_map<u64, std::vector<u64>> aliases;
        for (const auto& [alias, owner] : alias_of) {
            aliases[owner].push_back(alias);
            if (listed.insert(owner).second) {
                order.push_back(owner);
            }
        }
        static constexpr std::size_t MOST_LISTED = 8192;
        if (order.size() > MOST_LISTED) {
            order.resize(MOST_LISTED);
        }
        const std::string beside = usage_path + ".new";
        std::FILE* const file = std::fopen(beside.c_str(), "w");
        if (file == nullptr) {
            return;
        }
        std::fputs("AZUSE1\n", file);
        for (const u64 owner : order) {
            std::fprintf(file, "%016llx", static_cast<unsigned long long>(owner));
            if (const auto found = aliases.find(owner); found != aliases.end()) {
                std::size_t written = 0;
                for (const u64 alias : found->second) {
                    // (A line is read into 4096 bytes)
                    if (++written > 200) {
                        break;
                    }
                    std::fprintf(file, " %016llx", static_cast<unsigned long long>(alias));
                }
            }
            std::fputc('\n', file);
        }
        const bool good = std::ferror(file) == 0;
        if (std::fclose(file) == 0 && good) {
            usage_dirty = std::rename(beside.c_str(), usage_path.c_str()) != 0;
        }
    }

    ~Impl() {
        SaveUsage();
    }

    /// A program of the binary kept for this identifier; 0 if there is none or the driver
    /// refuses it (it is forgotten then)
    GLuint MakeOfBinary(u64 unique_identifier) {
        const auto found = program_binaries.find(unique_identifier);
        if (found == program_binaries.end()) {
            return 0;
        }
        const Common::FrameTrace::ProfileRegion profile;
        const GLuint handle = glCreateProgram();
        glProgramBinary(handle, found->second.binary_format, found->second.binary.data(),
                        static_cast<GLsizei>(found->second.binary.size()));
        GLint linked = GL_FALSE;
        glGetProgramiv(handle, GL_LINK_STATUS, &linked);
        if (linked == GL_FALSE) {
            // From another driver: made anew from the shaders, and written again
            LOG_INFO(Render_OpenGL, "Program binary {:016x} rejected by the driver",
                     unique_identifier);
            glDeleteProgram(handle);
            program_binaries.erase(found);
            return 0;
        }
        return handle;
    }

    /// Makes the next of the programs to be made ahead. False when none was made.
    bool MakeOneAhead() {
        while (!ahead_queue.empty()) {
            if (program_cap != 0 && programs_live >= program_cap && !HasMemoryToSpare()) {
                // No room for the rest, which were used longer ago than these
                ahead_queue.clear();
                break;
            }
            const u64 unique_identifier = ahead_queue.front();
            ahead_queue.pop_front();
            if (const auto live = program_cache.find(unique_identifier);
                live != program_cache.end() && live->second.program.handle != 0) {
                continue;
            }
            const Common::FrameTrace::Scope frame_trace{Common::FrameTrace::Cat::ProgPreload};
            const auto start = std::chrono::steady_clock::now();
            const GLuint handle = MakeOfBinary(unique_identifier);
            if (handle == 0) {
                continue;
            }
            LiveProgram& live = program_cache[unique_identifier];
            live.program.handle = handle;
            live.ahead_rank = ahead_made++;
            programs_live++;
            ahead_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - start)
                            .count();
            if (ahead_queue.empty()) {
                break;
            }
            return true;
        }
        if (ahead_asked != 0) {
            LOG_INFO(Render_OpenGL,
                     "Programs made ahead: {} of {} in {:.0f} ms; {} there, MemAvailable {} MiB",
                     ahead_made, ahead_asked, ahead_ms, programs_live, MemAvailableKb() / 1024);
            ahead_asked = 0;
            return true;
        }
        return false;
    }

    bool DoIdleWork(bool may_take_long) {
        if (may_take_long) {
            return MakeOneAhead();
        }
        const auto now = std::chrono::steady_clock::now();
        if (now - memory_checked_at >= std::chrono::seconds{1}) {
            memory_checked_at = now;
            // (Clearly short of memory: not only as many go as come, see
            // DeleteUnusedPrograms)
            if (mem_floor_kb != 0 && program_cap != 0 && programs_live > program_cap &&
                MemAvailableKb() + 16 * 1024 < mem_floor_kb) {
                DeleteUnusedPrograms(true);
            }
            if (usage_dirty && now - usage_saved_at >= std::chrono::seconds{30}) {
                SaveUsage();
            }
        }
        return false;
    }
    u32 program_loads = 0;
    u32 program_deleted = 0;
    double program_load_ms = 0.0;
    /// For the log: how many different programs a stretch of draws uses
    static constexpr u64 PROGRAM_WINDOW = 65536;
    u64 program_window_start = 0;
    u32 program_window_used = 0;

    /// The program of this identifier, made of its binary if it is not there; 0 if there is
    /// neither
    GLuint FindProgram(u64 unique_identifier) {
        LiveProgram& live = program_cache[unique_identifier];
        if (live.program.handle == 0) {
            const auto found = program_binaries.find(unique_identifier);
            if (found == program_binaries.end()) {
                return 0;
            }
            const Common::FrameTrace::Scope frame_trace{Common::FrameTrace::Cat::ProgBinary};
            const auto start = std::chrono::steady_clock::now();
            const GLuint handle = MakeOfBinary(unique_identifier);
            if (handle == 0) {
                return 0;
            }
            live.program.handle = handle;
            // (In use from here on: it used to be marked only after DeleteUnusedPrograms,
            // which then took the program just made for the one unused the longest and
            // deleted it. The draw found none, compiled it from its shaders, and added the
            // binary to the disk cache once more.)
            live.used = ++program_tick;
            live.drawn = true;
            programs_live++;
            program_loads++;
            program_load_ms += std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - start)
                                   .count();
            usage_dirty = true;
            DeleteUnusedPrograms(false);
            if (live.used > program_window_start) {
                program_window_used++;
            }
        }
        if (live.used <= program_window_start || !live.drawn) {
            program_window_used++;
            usage_dirty = true;
        }
        live.drawn = true;
        live.used = ++program_tick;
        if (program_tick - program_window_start >= PROGRAM_WINDOW) {
            LOG_INFO(Render_OpenGL,
                     "Programs: {} drawn with in the last {} draws, {} there of {} known; {} "
                     "made of their binaries in {:.1f} ms, {} deleted; {} pairs of shaders "
                     "({} vertex and {} fragment shaders), MemAvailable {} MiB",
                     program_window_used, PROGRAM_WINDOW, programs_live, program_binaries.size(),
                     program_loads, program_load_ms, program_deleted, program_of_shaders.size(),
                     [this] {
                         std::unordered_set<u64> names;
                         for (const auto& pair : program_of_shaders) {
                             names.insert(pair.first.vs);
                         }
                         return names.size();
                     }(),
                     [this] {
                         std::unordered_set<u64> names;
                         for (const auto& pair : program_of_shaders) {
                             names.insert(pair.first.fs);
                         }
                         return names.size();
                     }(),
                     MemAvailableKb() / 1024);
            program_window_start = program_tick;
            program_window_used = 0;
            program_loads = 0;
            program_load_ms = 0.0;
            program_deleted = 0;
        }
        return live.program.handle;
    }

    /// Which program a pair of shaders is drawn with. A vertex shader goes by the hash of all
    /// of the emulated shader memory, and what the game leaves there beside the shader it
    /// runs gives the same shader many identifiers: a third of Pokemon Ultra Moon's programs
    /// were copies of others. The first identifier seen with a pair that has a program or a
    /// binary stands for the pair; `shaders` tells the pair, `own_identifier` is the one of
    /// the draw (which is what the disk cache goes by).
    ///
    /// The shaders are told apart by all three of them, compared as they are. They used to
    /// go by Common::HashCombine of the vertex and the fragment shader's names, which for
    /// names as small as OpenGL's are gives the same number to many pairs (vertex shader 1
    /// with fragment shader 63, and 2 with 2): a draw then got the program of other shaders,
    /// one without its textures, say. AZAHAR_GL_PROGRAM_KEY_CHECK=1 logs the pairs that
    /// would have been taken for one another.
    struct ShaderNames {
        u64 vs{};
        u64 gs{};
        u64 fs{};
        bool operator==(const ShaderNames&) const = default;
    };
    struct ShaderNamesHash {
        std::size_t operator()(const ShaderNames& names) const noexcept {
            // (Spread before they are combined: the names are small numbers or pointers)
            u64 hash = names.vs * 0x9E3779B97F4A7C15ull;
            hash = (hash ^ (hash >> 29) ^ names.gs) * 0xBF58476D1CE4E5B9ull;
            hash = (hash ^ (hash >> 32) ^ names.fs) * 0x94D049BB133111EBull;
            return static_cast<std::size_t>(hash ^ (hash >> 31));
        }
    };
    struct ProgramIdentity {
        u64 source;
        u64 owner;
    };

    ProgramIdentity& ProgramOfShaders(const ShaderNames& shaders, u64 own_identifier, bool accurate_mul) {
        auto [it, is_new] = program_of_shaders.try_emplace(shaders);
        auto& identity = it->second;
        if (is_new) {
            // Driver object names are session-local. Use the emitted stage text for new
            // binaries, and learn a source alias when an existing config-keyed dump matches.
            const auto source_id = [&](u64 name) -> u64 {
                if (!name) {
                    return 0;
                }
                if (async_mode) {
                    const auto& source = *reinterpret_cast<const std::string*>(name);
                    return Common::ComputeHash64(source.data(), source.size());
                }
                return stage_sources.at(static_cast<GLuint>(name));
            };
            const std::array<u64, 6> key{0x415A474C53524331ULL, source_id(shaders.vs),
                source_id(shaders.gs), source_id(shaders.fs), accurate_mul,
                GLES ? (GLAD_GL_ES_VERSION_3_2 ? 320u : 310u) : 430u};
            const u64 stable = identity.source = Common::ComputeStructHash64(key);
            const auto resolve = [&](u64 id) {
                id = BinaryOwner(id);
                if (HasProgram(id)) {
                    return id;
                }
                const auto alias = alias_of.find(id);
                return alias != alias_of.end() && HasProgram(alias->second) ? alias->second : id;
            };
            identity.owner = resolve(stable);
            if (!HasProgram(identity.owner)) {
                const auto legacy = resolve(own_identifier);
                if (HasProgram(legacy)) {
                    identity.owner = legacy;
                    alias_of[stable] = legacy;
                    usage_dirty = true;
                }
            }
        }
        if (is_new && program_key_check) {
            const u64 old_key = Common::HashCombine(shaders.vs, shaders.fs);
            const auto [other, first] = program_old_keys.try_emplace(old_key, shaders);
            if (!first && !(other->second == shaders)) {
                LOG_WARNING(Render_OpenGL,
                            "Program key check: shaders vs {:x} fs {:x} have the old key {:x} "
                            "of vs {:x} fs {:x} and would have been drawn with their program",
                            shaders.vs, shaders.fs, old_key, other->second.vs,
                            other->second.fs);
            }
        }
        // Only propagate legacy config aliases to legacy owners. New binaries
        // are always identified by the exact generated text on a future draw.
        if (identity.owner != own_identifier && identity.owner != identity.source) {
            if (const auto [alias, added] = alias_of.try_emplace(own_identifier, identity.owner);
                added || alias->second != identity.owner) {
                alias->second = identity.owner;
                usage_dirty = true;
            }
        }
        return identity;
    }
    bool HasProgram(u64 unique_identifier) const {
        if (program_binaries.contains(unique_identifier)) {
            return true;
        }
        const auto live = program_cache.find(unique_identifier);
        return live != program_cache.end() && live->second.program.handle != 0;
    }
    std::unordered_map<ShaderNames, ProgramIdentity, ShaderNamesHash> program_of_shaders;
    std::unordered_map<u64, ShaderNames> program_old_keys;
    const bool program_key_check = [] {
        const char* const value = std::getenv("AZAHAR_GL_PROGRAM_KEY_CHECK");
        return value != nullptr && value[0] == '1';
    }();

    /// A program that was just made, and its binary
    void KeepProgram(u64 unique_identifier, OGLProgram&& program, GLenum binary_format,
                     std::vector<u8>&& binary) {
        if (!binary.empty()) {
            program_binaries.insert_or_assign(
                unique_identifier, ShaderDiskCacheDump{binary_format, std::move(binary)});
        }
        LiveProgram& live = program_cache[unique_identifier];
        if (live.program.handle == 0) {
            programs_live++;
        }
        live.program = std::move(program);
        live.used = ++program_tick;
        live.drawn = true;
        usage_dirty = true;
        DeleteUnusedPrograms(false);
    }

    void DeleteUnusedPrograms(bool short_of_memory) {
        if (program_cap == 0 || programs_live <= program_cap) {
            return;
        }
        std::size_t wanted;
        if (mem_floor_kb != 0) {
            // More than the limit while there is memory to spare. When there is not: two go
            // for the one that came, so that the number comes down slowly; a quarter of
            // what is over the limit when the system is clearly short (DoIdleWork).
            if (!short_of_memory && HasMemoryToSpare()) {
                return;
            }
            const std::size_t over = programs_live - program_cap;
            if (short_of_memory) {
                // As many as make up for what is missing, at a quarter of a megabyte each
                const u32 available = MemAvailableKb();
                const std::size_t missing_kb = available < mem_floor_kb ? mem_floor_kb - available : 0;
                wanted = std::min<std::size_t>(over, std::max<std::size_t>(missing_kb / 256, 8));
            } else {
                wanted = std::min<std::size_t>(over, 2);
            }
        } else {
            // Down to three quarters of the limit
            wanted = programs_live - program_cap * 3 / 4;
        }
        // The longest unused first, and before all of them those that were made ahead and
        // never drawn with, the ones last made first; never one without a binary to make it
        // of again, or one that is being drawn with
        std::vector<std::pair<u64, u64>> candidates;
        for (const auto& [unique_identifier, live] : program_cache) {
            if (live.program.handle == 0 || !program_binaries.contains(unique_identifier)) {
                continue;
            }
            if (!live.drawn) {
                candidates.emplace_back(u64{0xFFFFFFFFu} - live.ahead_rank, unique_identifier);
            } else if (live.used + PROGRAM_IN_USE < program_tick) {
                candidates.emplace_back((u64{1} << 32) + live.used, unique_identifier);
            }
        }
        const std::size_t count = std::min(wanted, candidates.size());
        std::partial_sort(candidates.begin(), candidates.begin() + count, candidates.end());
        for (std::size_t i = 0; i < count; i++) {
            const auto live = program_cache.find(candidates[i].second);
            if (live->second.drawn) {
                deleted_used.insert_or_assign(live->first, live->second.used);
            }
            program_cache.erase(live);
            programs_live--;
        }
        program_deleted += static_cast<u32>(count);
    }


    // With programs compiled on a thread of their own (async_mode != 0): no shader object is
    // made here, the sources are kept and go to that thread with the first draw that needs
    // them together. By the hashes the caches above go by, so that the disk cache is the same.
    int async_mode = 0;
    std::unique_ptr<AsyncCompiler> async_compiler;
    AsyncCompiler::Source async_trivial_vs;
    AsyncCompiler::Source async_current_vs;
    AsyncCompiler::Source async_current_fs;
    std::unordered_map<u64, AsyncCompiler::Source> async_vs_by_key;
    std::unordered_map<u64, AsyncCompiler::Source> async_vs_by_source;
    std::unordered_map<u64, AsyncCompiler::Source> async_fs_by_key;
    std::unordered_set<u64> async_pending;
    std::unordered_set<u64> async_failed;
    u32 async_made = 0;
    u32 async_draws_left_out = 0;
    double async_compile_ms = 0.0;
    double async_longest_ms = 0.0;
    double async_load_ms = 0.0;
    std::chrono::steady_clock::time_point async_burst_start{};
    // Mode 3: what a frame may wait, what it has waited, when it began (steady clock, ns)
    u32 async_budget_us = 0;
    std::atomic<u64> async_wait_spent_us{0};
    std::atomic<s64> async_frame_start_ns{0};
    double async_waited_ms = 0.0;
    double async_longest_wait_ms = 0.0;
    u32 async_waits = 0;
    u32 async_full_waits = 0;

    static s64 SteadyNs() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    /// Mode 3: waits for the program as long as the frame's wait allows; true if it is there
    bool WaitWithinBudget(u64 unique_identifier) {
        // (Should no frame be shown for a while, the wait is given again)
        const s64 now = SteadyNs();
        if (now - async_frame_start_ns.load(std::memory_order_relaxed) > 250'000'000) {
            async_wait_spent_us.store(0, std::memory_order_relaxed);
            async_frame_start_ns.store(now, std::memory_order_relaxed);
        }
        const u64 spent = async_wait_spent_us.load(std::memory_order_relaxed);
        if (spent >= async_budget_us) {
            return false;
        }
        const auto start = std::chrono::steady_clock::now();
        const bool there = async_compiler->WaitFor(
            unique_identifier, std::chrono::microseconds{async_budget_us - spent});
        const auto waited = std::chrono::steady_clock::now() - start;
        async_wait_spent_us.fetch_add(
            static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(waited).count()),
            std::memory_order_relaxed);
        const double ms = std::chrono::duration<double, std::milli>(waited).count();
        async_waited_ms += ms;
        async_longest_wait_ms = std::max(async_longest_wait_ms, ms);
        async_waits++;
        return there;
    }

    void BeginFrame() {
        async_wait_spent_us.store(0, std::memory_order_relaxed);
        async_frame_start_ns.store(SteadyNs(), std::memory_order_relaxed);
    }

    /// Makes programs of the binaries the compiler thread has handed back
    void TakeCompiled() {
        for (AsyncCompiler::Result& result : async_compiler->TakeResults()) {
            const u64 unique_identifier = result.unique_identifier;
            async_pending.erase(unique_identifier);
            async_compile_ms += result.milliseconds;
            async_longest_ms = std::max(async_longest_ms, result.milliseconds);
            const auto start = std::chrono::steady_clock::now();
            OGLProgram program;
            if (!result.binary.empty()) {
                program.handle = glCreateProgram();
                glProgramBinary(program.handle, result.binary_format, result.binary.data(),
                                static_cast<GLsizei>(result.binary.size()));
                GLint linked = GL_FALSE;
                glGetProgramiv(program.handle, GL_LINK_STATUS, &linked);
                if (linked == GL_FALSE) {
                    program.Release();
                }
            }
            async_load_ms += std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
            if (program.handle == 0) {
                LOG_ERROR(Render_OpenGL, "Program {:016x} could not be made: its draws are "
                                         "left out",
                          unique_identifier);
                async_failed.insert(unique_identifier);
                continue;
            }
            disk_cache.SaveDumpBinaryToFile(unique_identifier, result.binary_format, result.binary,
                                            result.accurate_mul);
            KeepProgram(unique_identifier, std::move(program), result.binary_format,
                        std::move(result.binary));
            async_made++;
        }
        if (async_pending.empty() && async_made != 0) {
            LOG_INFO(Render_OpenGL,
                     "Compiler thread: {} programs in {:.0f} ms ({:.0f} ms of compiling, {:.0f} "
                     "the longest; {:.1f} ms to load them here), {} draws left out meanwhile{}",
                     async_made,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                               async_burst_start)
                         .count(),
                     async_compile_ms, async_longest_ms, async_load_ms, async_draws_left_out,
                     async_mode == 3
                         ? fmt::format("; waited {} times for a screen draw ({:.0f} ms in all, {:.0f} the "
                                       "longest) and {} times in full for another",
                                       async_waits, async_waited_ms, async_longest_wait_ms,
                                       async_full_waits)
                         : std::string{});
            async_waited_ms = 0.0;
            async_longest_wait_ms = 0.0;
            async_waits = 0;
            async_full_waits = 0;
            async_made = 0;
            async_draws_left_out = 0;
            async_compile_ms = 0.0;
            async_longest_ms = 0.0;
            async_load_ms = 0.0;
        }
    }

    /// The program of the current sources, if it is there
    bool ApplyAsync(OpenGLState& state, bool accurate_mul, bool may_skip) {
        if (async_compiler->HasResults()) {
            TakeCompiled();
        }
        if (!async_current_vs || !async_current_fs) {
            return false;
        }
        auto& identity = ProgramOfShaders(
            ShaderNames{.vs = reinterpret_cast<std::uintptr_t>(async_current_vs.get()),
                        .gs = 0,
                        .fs = reinterpret_cast<std::uintptr_t>(async_current_fs.get())},
            current.GetConfigHash(), accurate_mul);
        GLuint handle = FindProgram(identity.owner);
        if (handle == 0) {
            const u64 unique_identifier = identity.owner = identity.source;
            if (async_failed.contains(unique_identifier)) {
                return false;
            }
            if (async_pending.insert(unique_identifier).second) {
                if (async_pending.size() == 1 && async_made == 0) {
                    async_burst_start = std::chrono::steady_clock::now();
                }
                async_compiler->Queue(unique_identifier, async_current_vs, async_current_fs,
                                      accurate_mul);
            }
            if (async_mode == 2 || (async_mode == 3 && !may_skip)) {
                async_full_waits++;
                async_compiler->WaitFor(unique_identifier);
                TakeCompiled();
            } else if (async_mode == 3) {
                // A draw to a screen-sized target waits as long as the frame has left; what it
                // lacks then it does without (it is drawn again in the next frame)
                if (WaitWithinBudget(unique_identifier)) {
                    TakeCompiled();
                }
            }
            handle = FindProgram(unique_identifier);
            if (handle == 0) {
                async_draws_left_out++;
                return false;
            }
        }
        state.draw.shader_program = handle;
        return true;
    }

    Pica::Shader::Generator::ExtraVSConfig CalcExtraConfig(
        const Pica::Shader::Generator::PicaVSConfig& config, bool accurate_mul) {
        auto res = ExtraVSConfig();

        // Enable the geometry-shader only if we are actually doing per-fragment lighting
        // and care about proper quaternions. Otherwise just use standard vertex+fragment shaders.
        const bool use_geometry_shader =
            profile.has_geometry_shader && !config.state.lighting_disable;

        res.use_clip_planes = profile.has_clip_planes;
        res.use_geometry_shader = use_geometry_shader;
        res.sanitize_mul = accurate_mul;
        res.separable_shader = separable;
        res.inline_branches = InlineBranches();
        res.load_flags.fill(AttribLoadFlags::Float);

        return res;
    }
};

ShaderProgramManager::ShaderProgramManager(Frontend::EmuWindow& emu_window_, const Driver& driver_,
                                           u64 title_id, bool separable)
    : emu_window{emu_window_}, driver{driver_},
      strict_context_required{emu_window.StrictContextRequired()},
      impl{std::make_unique<Impl>(driver_, title_id, separable)} {}

ShaderProgramManager::~ShaderProgramManager() = default;

bool ShaderProgramManager::UseProgrammableVertexShader(const Pica::RegsInternal& regs,
                                                       Pica::ShaderSetup& setup,
                                                       bool accurate_mul) {

    PicaVSConfig config{regs, setup};
    ExtraVSConfig extra = impl->CalcExtraConfig(config, accurate_mul);

    if (impl->async_mode != 0) {
        const u64 key_hash = config.Hash();
        auto found = impl->async_vs_by_key.find(key_hash);
        if (found == impl->async_vs_by_key.end()) {
            std::string code = GLSL::GenerateVertexShader(setup, config, extra);
            AsyncCompiler::Source source;
            if (!code.empty()) {
                const u64 source_hash = Common::ComputeHash64(code.data(), code.size());
                auto [known, is_new] = impl->async_vs_by_source.try_emplace(source_hash);
                if (is_new) {
                    // (The generator reserves megabytes for it)
                    code.shrink_to_fit();
                    known->second = std::make_shared<const std::string>(std::move(code));
                    const auto& program_code = setup.GetProgramCode();
                    const auto& swizzle_data = setup.GetSwizzleData();
                    ProgramCode new_program_code{program_code.begin(), program_code.end()};
                    new_program_code.insert(new_program_code.end(), swizzle_data.begin(),
                                            swizzle_data.end());
                    const u64 unique_identifier = GetUniqueIdentifier(regs, new_program_code);
                    const ShaderDiskCacheRaw raw{unique_identifier, ProgramType::VS, regs,
                                                 std::move(new_program_code)};
                    impl->disk_cache.SaveRaw(raw);
                }
                source = known->second;
            }
            found = impl->async_vs_by_key.emplace(key_hash, std::move(source)).first;
        }
        if (!found->second) {
            return false;
        }
        impl->async_current_vs = found->second;
        impl->current.vs = 0;
        impl->current.vs_hash = key_hash;
        return true;
    }

    auto [hash, handle, result] = impl->programmable_vertex_shaders.Get(config, extra, setup);
    if (handle == 0)
        return false;
    impl->current.vs = handle;
    impl->current.vs_hash = hash;

    // Save VS to the disk cache if its a new shader
    if (result && !impl->stage_binary_cache) {
        impl->stage_sources[handle] = Common::ComputeHash64(result->data(), result->size());
        auto& disk_cache = impl->disk_cache;
        const auto& program_code = setup.GetProgramCode();
        const auto& swizzle_data = setup.GetSwizzleData();
        ProgramCode new_program_code{program_code.begin(), program_code.end()};
        new_program_code.insert(new_program_code.end(), swizzle_data.begin(), swizzle_data.end());
        const u64 unique_identifier = GetUniqueIdentifier(regs, new_program_code);
        const ShaderDiskCacheRaw raw{unique_identifier, ProgramType::VS, regs,
                                     std::move(new_program_code)};
        disk_cache.SaveRaw(raw);
        // (Kept in memory for the file of separable shaders; without those it never gets
        // there, and every source generated stayed in memory for nothing)
        if (impl->separable) {
            disk_cache.SaveDecompiled(unique_identifier, *result, accurate_mul);
        }
    }
    return true;
}

void ShaderProgramManager::UseTrivialVertexShader() {
    if (impl->async_mode != 0) {
        impl->async_current_vs = impl->async_trivial_vs;
        impl->current.vs = 0;
        impl->current.vs_hash = 0;
        return;
    }
    impl->current.vs = impl->trivial_vertex_shader.Get();
    impl->current.vs_hash = 0;
}

void ShaderProgramManager::UseFixedGeometryShader(const Pica::RegsInternal& regs) {
    PicaFixedGSConfig gs_config(regs);
    ExtraFixedGSConfig extra{
        .use_clip_planes = driver.HasClipCullDistance(),
        .separable_shader = impl->separable,
    };

    auto [hash, handle, source] = impl->fixed_geometry_shaders.Get(gs_config, extra);
    if (source) {
        impl->stage_sources[handle] = Common::ComputeHash64(source->data(), source->size());
    }
    impl->current.gs = handle;
    impl->current.gs_hash = hash;
}

void ShaderProgramManager::UseTrivialGeometryShader() {
    impl->current.gs = 0;
    impl->current.gs_hash = 0;
}

void ShaderProgramManager::UseHostDepthAndScissor(bool use) {
    host_depth_and_scissor = use;
}

bool ShaderProgramManager::UsesHostDepthAndScissor() {
    return host_depth_and_scissor;
}

void ShaderProgramManager::UseFragmentShader(const Pica::RegsInternal& regs,
                                             const Pica::Shader::UserConfig& user) {
    const FSConfig fs_config = MakeFSConfig(regs, FoldBlackTev(driver));
    if (impl->async_mode != 0) {
        const u64 key_hash = fs_config.Hash();
        auto found = impl->async_fs_by_key.find(key_hash);
        if (found == impl->async_fs_by_key.end()) {
            std::string code = GLSL::GenerateFragmentShader(fs_config, user, impl->profile);
            // (The generator reserves megabytes for it)
            code.shrink_to_fit();
            found = impl->async_fs_by_key
                        .emplace(key_hash, std::make_shared<const std::string>(std::move(code)))
                        .first;
            const u64 unique_identifier = GetUniqueIdentifier(regs, {});
            const ShaderDiskCacheRaw raw{unique_identifier, ProgramType::FS, regs, {}};
            impl->disk_cache.SaveRaw(raw);
        }
        impl->async_current_fs = found->second;
        impl->current.fs = 0;
        impl->current.fs_hash = key_hash;
        return;
    }
    auto [hash, handle, result] = impl->fragment_shaders.Get(fs_config, user, impl->profile);
    impl->current.fs = handle;
    impl->current.fs_hash = hash;
    // Save FS to the disk cache if its a new shader
    if (result && !impl->stage_binary_cache) {
        impl->stage_sources[handle] = Common::ComputeHash64(result->data(), result->size());
        auto& disk_cache = impl->disk_cache;
        u64 unique_identifier = GetUniqueIdentifier(regs, {});
        ShaderDiskCacheRaw raw{unique_identifier, ProgramType::FS, regs, {}};
        disk_cache.SaveRaw(raw);
        if (impl->separable) {
            disk_cache.SaveDecompiled(unique_identifier, *result, false);
        }
    }
}

u64 ShaderProgramManager::CurrentFragmentShader() const {
    return impl->current.fs_hash;
}

bool ShaderProgramManager::SkipsDrawsWhenBusy() const {
    return impl->async_mode == 3;
}

void ShaderProgramManager::BeginFrame() {
    if (impl->async_mode == 3) {
        impl->BeginFrame();
    }
}

bool ShaderProgramManager::ApplyTo(OpenGLState& state, bool accurate_mul, bool may_skip) {
    if (impl->async_mode != 0) {
        return impl->ApplyAsync(state, accurate_mul, may_skip);
    }
    if (impl->separable) {
        if (driver.HasBug(DriverBug::ShaderStageChangeFreeze)) {
            glUseProgramStages(
                impl->pipeline.handle,
                GL_VERTEX_SHADER_BIT | GL_GEOMETRY_SHADER_BIT | GL_FRAGMENT_SHADER_BIT, 0);
            impl->pipeline_stages = {};
        }

        const auto bind_stage = [&](std::size_t index, GLenum bit, GLuint program) {
            if (impl->pipeline_stages[index] != program) {
                glUseProgramStages(impl->pipeline.handle, bit, program);
                impl->pipeline_stages[index] = program;
            }
        };
        bind_stage(0, GL_VERTEX_SHADER_BIT, impl->current.vs);
        if (driver.HasGeometryShader()) {
            bind_stage(1, GL_GEOMETRY_SHADER_BIT, impl->current.gs);
        }
        bind_stage(2, GL_FRAGMENT_SHADER_BIT, impl->current.fs);
        state.draw.shader_program = 0;
        state.draw.program_pipeline = impl->pipeline.handle;
    } else {
        const u64 own_identifier = impl->current.GetConfigHash();
        auto& identity = impl->ProgramOfShaders(
            Impl::ShaderNames{.vs = impl->current.vs,
                              .gs = impl->current.gs,
                              .fs = impl->current.fs},
            own_identifier, accurate_mul);
        GLuint handle = impl->FindProgram(identity.owner);
        if (handle == 0) {
            const u64 unique_identifier = identity.owner = identity.source;
            const Common::FrameTrace::Scope frame_trace{Common::FrameTrace::Cat::ProgLink};
            const Common::FrameTrace::ProfileRegion profile;
            OGLProgram program;
            program.Create(false,
                           std::array{impl->current.vs, impl->current.gs, impl->current.fs});
            handle = program.handle;
            GLint binary_length{};
            glGetProgramiv(handle, GL_PROGRAM_BINARY_LENGTH, &binary_length);
            GLenum binary_format{};
            std::vector<u8> binary(static_cast<std::size_t>(std::max(binary_length, 0)));
            GLsizei written = 0;
            if (binary_length > 0) {
                glGetProgramBinary(handle, binary_length, &written, &binary_format, binary.data());
            }
            binary.resize(static_cast<std::size_t>(
                std::clamp(written, 0, std::max(0, binary_length))));
            impl->disk_cache.SaveDumpBinaryToFile(unique_identifier, binary_format, binary,
                                                  accurate_mul);
            impl->KeepProgram(unique_identifier, std::move(program), binary_format,
                              std::move(binary));
        }
        state.draw.shader_program = handle;
    }
    return true;
}

void ShaderProgramManager::UploadDirectFSUniforms(
    const Pica::Shader::Generator::FSUniformData& data, const OpenGLState& state) {
    if (!impl->profile.gl_direct_fs_uniforms) return;
    const GLuint program = state.draw.shader_program ? state.draw.shader_program : impl->current.fs;
    if (!program) return;
    // The location of each program is looked up once (a string lookup in the driver). A
    // deleted program's handle may come back for a new one, so whenever any program has been
    // deleted since, all that is kept is dropped (programs are deleted seldom: evictions).
    const u32 deletions = OGLProgram::Deletions();
    if (deletions != impl->fs_raw_deletions) {
        impl->fs_raw_locations.clear();
        impl->fs_raw_deletions = deletions;
    }
    auto [found, is_new] = impl->fs_raw_locations.try_emplace(program, -1);
    if (is_new) {
        found->second = glGetUniformLocation(program, "peel_fs_raw[0]");
    }
    const GLint location = found->second;
    if (location < 0) return; // A depth-only shader can eliminate the entire block.
    static_assert(sizeof(data) % 16 == 0);
    glProgramUniform4uiv(program, location, static_cast<GLsizei>(sizeof(data) / 16),
                         reinterpret_cast<const GLuint*>(&data));
}

u64 ShaderProgramManager::GetProgramID() const {
    return impl->disk_cache.GetProgramID();
}

bool ShaderProgramManager::DoIdleWork(bool may_take_long) {
    return impl->DoIdleWork(may_take_long);
}

void ShaderProgramManager::LoadDiskCache(const std::atomic_bool& stop_loading,
                                         const VideoCore::DiskResourceLoadCallback& callback,
                                         bool accurate_mul) {
    if (impl->stage_binary_cache) {
        impl->stage_binary_cache->Load();
        return;
    }
    auto& disk_cache = impl->disk_cache;
    const auto transferable = disk_cache.LoadTransferable();
    if (!transferable && impl->separable) {
        return;
    }
    const std::vector<ShaderDiskCacheRaw> empty_raws;
    const auto& raws = transferable ? *transferable : empty_raws;

    // Load uncompressed precompiled file for non-separable shaders.
    // Precompiled file for separable shaders is compressed.
    auto [decompiled, dumps] = disk_cache.LoadPrecompiled(impl->separable);

    if (stop_loading) {
        return;
    }

    std::set<GLenum> supported_formats = GetSupportedFormats();

    // Track if precompiled cache was altered during loading to know if we have to serialize the
    // virtual precompiled cache file back to the hard drive
    bool precompiled_cache_altered = false;

    std::mutex mutex;
    std::atomic_bool compilation_failed = false;
    if (callback) {
        callback(VideoCore::LoadCallbackStage::Decompile, 0, raws.size(), "");
    }
    std::vector<std::size_t> load_raws_index;
    // Loads both decompiled and precompiled shaders from the cache. If either one is missing for
    const auto LoadPrecompiledShader = [&](std::size_t begin, std::size_t end,
                                           std::span<const ShaderDiskCacheRaw> raw_cache,
                                           const ShaderDecompiledMap& decompiled_map,
                                           const ShaderDumpsMap& dump_map) {
        for (std::size_t i = begin; i < end; ++i) {
            if (stop_loading || compilation_failed) {
                return;
            }
            const auto& raw{raw_cache[i]};
            const u64 unique_identifier{raw.GetUniqueIdentifier()};

            const u64 calculated_hash =
                GetUniqueIdentifier(raw.GetRawShaderConfig(), raw.GetProgramCode());
            if (unique_identifier != calculated_hash) {
                LOG_ERROR(Render_OpenGL,
                          "Invalid hash in entry={:016x} (obtained hash={:016x}) - removing "
                          "shader cache",
                          raw.GetUniqueIdentifier(), calculated_hash);
                disk_cache.InvalidateAll();
                return;
            }

            const auto dump{dump_map.find(unique_identifier)};
            const auto decomp{decompiled_map.find(unique_identifier)};

            OGLProgram shader;

            if (dump != dump_map.end() && decomp != decompiled_map.end()) {
                // Only load the vertex shader if its sanitize_mul setting matches
                if (raw.GetProgramType() == ProgramType::VS &&
                    decomp->second.sanitize_mul != accurate_mul) {
                    continue;
                }

                // If the shader is dumped, attempt to load it
                shader =
                    GeneratePrecompiledProgram(dump->second, supported_formats, impl->separable);
                if (shader.handle == 0) {
                    // If any shader failed, stop trying to compile, delete the cache, and start
                    // loading from raws
                    compilation_failed = true;
                    return;
                }
                // we have both the binary shader and the decompiled, so inject it into the
                // cache
                if (raw.GetProgramType() == ProgramType::VS) {
                    auto [conf, setup] = BuildVSConfigFromRaw(raw, driver, accurate_mul);
                    std::scoped_lock lock(mutex);
                    impl->programmable_vertex_shaders.Inject(conf, decomp->second.code,
                                                             std::move(shader));
                } else if (raw.GetProgramType() == ProgramType::FS) {
                    // TODO: Support UserConfig in disk shader cache
                    const FSConfig conf = MakeFSConfig(raw.GetRawShaderConfig(), FoldBlackTev(driver));
                    std::scoped_lock lock(mutex);
                    impl->fragment_shaders.Inject(conf, std::move(shader));
                } else {
                    // Unsupported shader type got stored somehow so nuke the cache

                    LOG_CRITICAL(Frontend, "failed to load raw ProgramType {}",
                                 raw.GetProgramType());
                    compilation_failed = true;
                    return;
                }
            } else {
                // Since precompiled didn't have the dump, we'll load them in the next phase
                std::scoped_lock lock(mutex);
                load_raws_index.push_back(i);
            }
            if (callback) {
                callback(VideoCore::LoadCallbackStage::Decompile, i, raw_cache.size(), "");
            }
        }
    };

    const auto LoadPrecompiledProgram = [&](const ShaderDecompiledMap& decompiled_map,
                                            ShaderDumpsMap& dump_map) {
        std::size_t i{0};
        std::unordered_map<u64, u64> by_content;
        for (auto& dump : dump_map) {
            if (stop_loading) {
                break;
            }
            const u64 unique_identifier{dump.first};
            const auto decomp{decompiled_map.find(unique_identifier)};

            // Only load the program if its sanitize_mul setting matches
            if (decomp == decompiled_map.end() || decomp->second.sanitize_mul != accurate_mul) {
                continue;
            }

            // Its binary is kept: the program is made of it when a draw wants it (see
            // Impl::FindProgram), and made anew of its shaders if the driver refuses it then
            auto& image = dump.second;
            if (image.binary.empty() || !supported_formats.contains(image.binary_format)) {
                continue;
            }
            const u64 hash = Common::ComputeHash64(image.binary.data(), image.binary.size());
            const auto [owner, first] = by_content.try_emplace(hash, unique_identifier);
            bool identical = false;
            if (!first) {
                const auto& previous = impl->program_binaries.at(owner->second);
                identical = previous.binary_format == image.binary_format &&
                            previous.binary == image.binary;
            }
            if (identical) {
                impl->identical_binaries.emplace(unique_identifier, owner->second);
            } else {
                impl->program_binaries.emplace(unique_identifier, std::move(image));
            }
            if (callback) {
                callback(VideoCore::LoadCallbackStage::Decompile, ++i, dump_map.size(), "");
            }
        }
    };

    if (impl->separable) {
        LoadPrecompiledShader(0, raws.size(), raws, decompiled, dumps);
    } else {
        LoadPrecompiledProgram(decompiled, dumps);
        impl->LoadUsage();
    }

    bool load_all_raws = false;
    if (compilation_failed) {
        // Invalidate the precompiled cache if a shader dumped shader was rejected
        impl->program_cache.clear();
        impl->program_binaries.clear();
        impl->program_of_shaders.clear();
        impl->programs_live = 0;
        disk_cache.InvalidatePrecompiled();
        dumps.clear();
        precompiled_cache_altered = true;
        load_all_raws = true;
    }
    // TODO(SachinV): Skip loading raws until we implement a proper way to link non-seperable
    // shaders.
    if (!impl->separable) {
        return;
    }

    const std::size_t load_raws_size = load_all_raws ? raws.size() : load_raws_index.size();

    if (callback) {
        callback(VideoCore::LoadCallbackStage::Build, 0, load_raws_size, "Shader");
    }

    compilation_failed = false;

    std::size_t built_shaders = 0; // It doesn't have be atomic since it's used behind a mutex
    const auto LoadRawSepareble = [&](std::size_t begin, std::size_t end,
                                      Frontend::GraphicsContext* context = nullptr) {
        const auto scope = context->Acquire();
        for (std::size_t i = begin; i < end; ++i) {
            if (stop_loading || compilation_failed) {
                return;
            }

            const std::size_t raws_index = load_all_raws ? i : load_raws_index[i];
            const auto& raw{raws[raws_index]};
            const u64 unique_identifier{raw.GetUniqueIdentifier()};

            bool sanitize_mul = false;
            GLuint handle{0};
            std::string code;
            // Otherwise decompile and build the shader at boot and save the result to the
            // precompiled file
            if (raw.GetProgramType() == ProgramType::VS) {
                auto [conf, setup] = BuildVSConfigFromRaw(raw, driver, accurate_mul);
                ExtraVSConfig extra = impl->CalcExtraConfig(conf, accurate_mul);
                code = GLSL::GenerateVertexShader(setup, conf, extra);
                OGLShaderStage stage{impl->separable};
                stage.Create(code.c_str(), GL_VERTEX_SHADER);
                handle = stage.GetHandle();
                sanitize_mul = accurate_mul;
                std::scoped_lock lock(mutex);
                impl->programmable_vertex_shaders.Inject(conf, code, std::move(stage));
            } else if (raw.GetProgramType() == ProgramType::FS) {
                // TODO: Support UserConfig in disk shader cache
                const FSConfig fs_config = MakeFSConfig(raw.GetRawShaderConfig(), FoldBlackTev(driver));
                code = GLSL::GenerateFragmentShader(fs_config, {}, impl->profile);
                OGLShaderStage stage{impl->separable};
                stage.Create(code.c_str(), GL_FRAGMENT_SHADER);
                handle = stage.GetHandle();
                std::scoped_lock lock(mutex);
                impl->fragment_shaders.Inject(fs_config, std::move(stage));
            } else {
                // Unsupported shader type got stored somehow so nuke the cache
                LOG_ERROR(Frontend, "failed to load raw ProgramType {}", raw.GetProgramType());
                compilation_failed = true;
                return;
            }
            if (handle == 0) {
                LOG_ERROR(Frontend, "compilation from raw failed {:x} {:x}",
                          raw.GetProgramCode().at(0), raw.GetProgramCode().at(1));
                compilation_failed = true;
                return;
            }

            std::scoped_lock lock(mutex);
            // If this is a new separable shader, add it the precompiled cache
            if (!code.empty()) {
                disk_cache.SaveDecompiled(unique_identifier, code, sanitize_mul);
                disk_cache.SaveDump(unique_identifier, handle);
                precompiled_cache_altered = true;
            }

            if (callback) {
                callback(VideoCore::LoadCallbackStage::Build, ++built_shaders, load_raws_size,
                         "Shader");
            }
        }
    };

    if (!strict_context_required) {
        const std::size_t num_workers{std::max(1U, std::thread::hardware_concurrency())};
        const std::size_t bucket_size{load_raws_size / num_workers};
        std::vector<std::unique_ptr<Frontend::GraphicsContext>> contexts(num_workers);
        std::vector<std::thread> threads(num_workers);

        emu_window.SaveContext();
        for (std::size_t i = 0; i < num_workers; ++i) {
            const bool is_last_worker = i + 1 == num_workers;
            const std::size_t start{bucket_size * i};
            const std::size_t end{is_last_worker ? load_raws_size : start + bucket_size};

            // On some platforms the shared context has to be created from the GUI thread
            contexts[i] = emu_window.CreateSharedContext();
            // Release the context, so it can be immediately used by the spawned thread
            contexts[i]->DoneCurrent();
            threads[i] = std::thread(LoadRawSepareble, start, end, contexts[i].get());
        }
        for (auto& thread : threads) {
            thread.join();
        }
        emu_window.RestoreContext();
    } else {
        const auto dummy_context{std::make_unique<Frontend::GraphicsContext>()};
        LoadRawSepareble(0, load_raws_size, dummy_context.get());
    }

    if (compilation_failed) {
        disk_cache.InvalidateAll();
    }

    if (precompiled_cache_altered) {
        disk_cache.SaveVirtualPrecompiledFile();
    }
}

} // namespace OpenGL
