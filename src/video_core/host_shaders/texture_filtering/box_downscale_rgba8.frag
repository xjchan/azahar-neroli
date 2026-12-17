// SPDX-License-Identifier: GPL-2.0-or-later

//? #version 430 core

precision highp float;
precision highp int;

layout(binding = 0) uniform highp sampler2D source;
layout(location = 2) uniform ivec4 source_rect; // lower corner and host extent
layout(location = 3) uniform ivec4 destination_rect; // lower corner and guest output extent
layout(location = 4) uniform int source_level;
layout(location = 5) uniform int flip_y;
layout(location = 0) out vec4 color;

void main() {
    ivec2 dst = ivec2(gl_FragCoord.xy) - destination_rect.xy;
    if (flip_y != 0) {
        dst.y = destination_rect.w - 1 - dst.y;
    }

    // Pick the centre sample of each of the four guest texels, even at fractional scale.
    ivec2 divisor = destination_rect.zw * 4;
    ivec2 first = source_rect.xy + ((4 * dst + 1) * source_rect.zw) / divisor;
    ivec2 last = source_rect.xy + ((4 * dst + 3) * source_rect.zw) / divisor;
    vec4 sum = round(texelFetch(source, first, source_level) * 255.0)
             + round(texelFetch(source, ivec2(last.x, first.y), source_level) * 255.0)
             + round(texelFetch(source, ivec2(first.x, last.y), source_level) * 255.0)
             + round(texelFetch(source, last, source_level) * 255.0);
    color = floor(sum * 0.25) / 255.0;
}
