// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include "common/common_types.h"

/// For measurements (AZAHAR_GL_PASS_STATS): what the renderer has the host GPU do in a VBlank,
/// by kind. 1 counts and adds up pixels, which costs next to nothing. 2 also waits for the host
/// GPU (glFinish) wherever the kind of work changes and puts the wait down to the kind that
/// ended: on a GPU that draws in tiles this splits render passes that would have been one, so
/// the times are an upper bound and the run is slower than without. 3 waits after every draw
/// instead and adds the waits up by fragment shader, to find the draws that cost the most: each
/// draw is a render pass of its own then, which loads and stores what it touches, so these
/// times are further above what the draws cost together and only good to compare draws by.
namespace OpenGL::PassStats {

enum class Pass : u8 {
    None,
    DrawTop,     ///< Draws to a target of the size of a top screen image or larger
    DrawBottom,  ///< Draws to a target of the size of a bottom screen image
    DrawOther,   ///< Draws to smaller targets
    Blit,        ///< TextureRuntime::BlitTextures
    Copy,        ///< TextureRuntime::CopyTextures
    Scale,       ///< Surface::BlitScale, between the image at the console's size and the scaled
    Reinterpret, ///< A change of format with a shader
    Feedback,    ///< Surface::CopyHandle, a copy of a target that is also drawn from
    Upload,
    Download,
    Clear,
    Compose,     ///< The screens to the image the frontend gets
    Count,
};

extern int mode;

void Begin(Pass pass, u64 pixels, u32 target = 0, u32 width = 0, u32 height = 0);
void EndFrame();
/// After a draw (mode 3): `shader` tells fragment shaders apart, `pixels` is the area the draw
/// is confined to and `traits` whatever the caller wants shown with the shader
void DrawDone(u64 shader, u64 pixels, u32 traits);

inline void Note(Pass pass, u64 pixels) {
    if (mode != 0) [[unlikely]] {
        Begin(pass, pixels);
    }
}

} // namespace OpenGL::PassStats
