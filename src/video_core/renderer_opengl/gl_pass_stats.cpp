// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <array>
#include <chrono>
#include <cstdlib>
#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>
#include <fmt/format.h>
#include <glad/glad.h>
#include "common/logging/log.h"
#include "video_core/renderer_opengl/gl_pass_stats.h"

namespace OpenGL::PassStats {

namespace {

constexpr std::size_t COUNT = static_cast<std::size_t>(Pass::Count);
constexpr std::array<const char*, COUNT> NAMES = {
    "none",        "draw-top", "draw-bottom", "draw-other", "blit",  "copy",   "scale",
    "reinterpret", "feedback", "upload",      "download",   "clear", "compose"};
constexpr u32 REPORT_FRAMES = 600;

struct Sum {
    u64 calls{};
    u64 runs{};
    u64 pixels{};
    double ms{};
};

struct Target {
    u32 width{};
    u32 height{};
    u64 draws{};
    u64 runs{};
};

struct ShaderSum {
    u64 draws{};
    u64 pixels{};
    double ms{};
    u32 traits{};
};

std::array<Sum, COUNT> sums;
std::unordered_map<u64, ShaderSum> shaders;
std::array<Target, 12> targets;
Pass current = Pass::None;
u32 current_target = 0;
u32 frames = 0;

int ReadMode() {
    const char* env = std::getenv("AZAHAR_GL_PASS_STATS");
    return env ? std::atoi(env) : 0;
}

void Close() {
    if (mode < 2 || current == Pass::None) {
        return;
    }
    if (mode == 3) {
        // Draws are waited for one by one, and what else there is must not count as theirs
        glFinish();
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    glFinish();
    sums[static_cast<std::size_t>(current)].ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

} // Anonymous namespace

int mode = ReadMode();

void Begin(Pass pass, u64 pixels, u32 target, u32 width, u32 height) {
    Sum& sum = sums[static_cast<std::size_t>(pass)];
    sum.calls++;
    sum.pixels += pixels;
    const bool new_run = pass != current || target != current_target;
    if (pass != current) {
        Close();
        current = pass;
    }
    if (new_run) {
        sum.runs++;
        current_target = target;
    }
    if (width != 0) {
        for (Target& entry : targets) {
            if (entry.width == 0) {
                entry.width = width;
                entry.height = height;
            }
            if (entry.width == width && entry.height == height) {
                entry.draws++;
                entry.runs += new_run;
                break;
            }
        }
    }
}

void DrawDone(u64 shader, u64 pixels, u32 traits) {
    const auto start = std::chrono::steady_clock::now();
    glFinish();
    ShaderSum& sum = shaders[shader];
    sum.draws++;
    sum.pixels += pixels;
    sum.traits = traits;
    sum.ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

void EndFrame() {
    if (mode == 0) {
        return;
    }
    Close();
    current = Pass::None;
    current_target = 0;
    if (++frames < REPORT_FRAMES) {
        return;
    }
    const double n = frames;
    std::string text;
    double total = 0.0;
    for (std::size_t i = 1; i < COUNT; i++) {
        const Sum& sum = sums[i];
        if (sum.calls == 0) {
            continue;
        }
        total += sum.ms;
        text += fmt::format(" {} {:.2f} calls {:.2f} runs {:.0f} kpx {:.3f} ms;", NAMES[i],
                            sum.calls / n, sum.runs / n, sum.pixels / n / 1000.0, sum.ms / n);
    }
    std::string sizes;
    for (const Target& entry : targets) {
        if (entry.width != 0) {
            sizes += fmt::format(" {}x{} {:.2f} draws {:.2f} runs;", entry.width, entry.height,
                                 entry.draws / n, entry.runs / n);
        }
    }
    LOG_INFO(Render_OpenGL, "Passes a vblank:{} waited {:.3f} ms in all. Targets drawn to:{}",
             text, total / n, sizes);
    if (mode == 3) {
        std::vector<std::pair<u64, ShaderSum>> order(shaders.begin(), shaders.end());
        std::sort(order.begin(), order.end(),
                  [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
        double all = 0.0;
        for (const auto& [shader, sum] : order) {
            all += sum.ms;
        }
        std::string list;
        for (std::size_t i = 0; i < order.size() && i < 12; i++) {
            const ShaderSum& sum = order[i].second;
            list += fmt::format(" [{:016X} traits {:05X}: {:.2f} draws, {:.3f} ms, {:.0f} kpx a "
                                "draw, {:.1f} ns a pixel]",
                                order[i].first, sum.traits, sum.draws / n, sum.ms / n,
                                sum.pixels / 1000.0 / sum.draws, sum.ms * 1e6 / sum.pixels);
        }
        LOG_INFO(Render_OpenGL, "Draws a vblank by fragment shader, {} shaders, {:.3f} ms:{}",
                 order.size(), all / n, list);
        shaders.clear();
    }
    sums = {};
    targets = {};
    frames = 0;
}

} // namespace OpenGL::PassStats
