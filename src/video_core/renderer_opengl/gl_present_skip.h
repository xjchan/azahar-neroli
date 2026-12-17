// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <atomic>
#include <cstdlib>
#include "common/common_types.h"

/// Two switches, both off unless asked for, for work the host GPU does on the images shown:
///
/// PEEL_GL_SKIP_UNCHANGED_PRESENT=1: where OpenGL has a thread of its own, a VBlank whose
/// screens are what the image composed last was made of (the same surfaces, not written to
/// since, the same LCD settings, layout and display settings) is not composed again, and where
/// the image to show is the one the frontend was given last, the frontend is told to show it
/// once more (libretro: video_cb with no data, a "dupe") instead of being given a copy of it.
/// When in doubt, composed and copied as before.
///
/// PEEL_GL_NO_PRELOAD_FULL_OVERWRITE=1: a blit that overwrites all of its destination (the
/// copy into the frontend's framebuffer, a blit into all of a surface) first clears it,
/// without a scissor, so that a tiler (Panfrost) does not load what the destination held into
/// its tiles before overwriting all of it.
namespace OpenGL::PresentSkip {

inline bool EnvOn(const char* name) {
    const char* asked = std::getenv(name);
    return asked && asked[0] == '1';
}

inline bool SkipUnchanged() {
    static const bool on = EnvOn("PEEL_GL_SKIP_UNCHANGED_PRESENT");
    return on;
}

inline bool NoPreload() {
    static const bool on = EnvOn("PEEL_GL_NO_PRELOAD_FULL_OVERWRITE");
    return on;
}

/// What the frontend can be asked, set by it (libretro: EmuWindow_LibRetro). Called on the
/// emulation thread, from PresentComposed.
struct FrontendHooks {
    /// Whether what is handed over now is shown (not during a savestate's drain loop)
    bool (*will_show)() = nullptr;
    /// Has the frontend show what it was given last once more. False where it cannot be done
    /// (the frontend cannot, a cursor is drawn over the image, nothing would be shown): then
    /// the image is copied over as before.
    bool (*repeat)() = nullptr;
};
inline FrontendHooks hooks{};

/// Counts for PEEL_GL_STREAM_STATS (taken and reset every 300 VBlanks)
struct Counts {
    std::atomic<u64> composes{};          ///< ComposeFrame calls (render thread)
    std::atomic<u64> composes_skipped{};  ///< of them, not drawn: nothing changed
    std::atomic<u64> compose_px_skipped{};
    std::atomic<u64> presents{};          ///< PresentComposed calls with an image to show
    std::atomic<u64> presents_repeated{}; ///< of them, a dupe instead of a copy
    std::atomic<u64> repeats_refused{};   ///< same image, but the frontend would not repeat
    std::atomic<u64> present_px_skipped{};
    std::atomic<u64> clears_present{};    ///< full clears before the copy to the frontend
    std::atomic<u64> clears_blit{};       ///< full clears before a blit into all of a surface
    std::atomic<u64> clear_px{};          ///< pixels of them (tile loads avoided on a tiler)
};
inline Counts counts{};

/// PEEL_GL_CHECK_INDEX=1: what the re-read of the indices of a draw found (see
/// RasterizerOpenGL::CheckIndexRead). Counted since the last stats line.
struct IndexCheck {
    std::atomic<bool> on{};
    std::atomic<u64> checked{};     ///< indexed draws looked at
    std::atomic<u64> changed{};     ///< of them, the guest indices differ on the second read
    std::atomic<u64> range_bad{};   ///< of them, the uploaded indices lie outside [min,max]
    std::atomic<u64> bytes{};       ///< index bytes of the draws looked at
    std::atomic<u64> total_checked{};
    std::atomic<u64> total_changed{};
    std::atomic<u64> total_range_bad{};
};
inline IndexCheck index_check{};

} // namespace OpenGL::PresentSkip
