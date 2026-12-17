// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// Vulkan rendering under an OpenGL (ES) libretro frontend.
//
// The core creates its own Vulkan instance/device and stands in for the frontend's
// retro_hw_render_interface_vulkan, so the libretro Vulkan glue (libretro_vk.cpp) and the
// Vulkan renderer run unchanged. The finished output image is copied (on the renderer's own
// scheduler, so in order with the frame) into a linear image exported as a dma-buf, which is
// imported into the frontend's GL context as an EGLImage texture and blitted into the
// frontend's framebuffer.
//
// For devices whose Vulkan driver cannot present on their display, or whose frontend has no
// Vulkan driver (RG DS Plus: PanVK renders, RetroArch there is GL/KMS only).
// Turned on with AZAHAR_VK_BRIDGE=1 (and a Vulkan loader + ICD the process can find).

#pragma once

#include <cstdint>

struct retro_hw_render_interface_vulkan;

namespace LibRetro::VkBridge {

/// Whether the bridge was asked for (AZAHAR_VK_BRIDGE=1). Decided once.
bool Requested();

/// Whether the bridge's Vulkan device exists (after Init succeeded).
bool Active();

/// Creates the Vulkan instance and device (once). Needs no GL context.
bool Init();

/// The stand-in frontend interface, valid after Init.
const retro_hw_render_interface_vulkan* Interface();

/// Picks the next shared image for a frame of this size (made on first use or size change)
/// and returns it as a VkImage (cast to uint64_t), or 0 on failure. The caller copies the
/// frame into it (layout TRANSFER_DST, then GENERAL) and waits for the copy to finish before
/// PresentToGL.
uint64_t AcquireCopyTarget(uint32_t width, uint32_t height);

/// A binary semaphore (VkSemaphore as uint64_t) to signal when the copy is done, exportable
/// as a sync_fd, or 0 if the driver or EGL can't do that (then the caller waits on the CPU).
uint64_t CopyDoneSemaphore();

/// After the submission signalling CopyDoneSemaphore() has reached the queue: export it as a
/// sync_fd for PresentToGL to wait on (on the GPU). False if that failed (caller waits on the
/// CPU instead).
bool ExportCopyDone();

/// With the frontend's GL context current: draw the last acquired shared image into the
/// frontend's framebuffer (after the copy, on the GPU, when ExportCopyDone succeeded).
void PresentToGL();

/// The frontend's GL context is going away: drop the GL objects (the Vulkan side stays).
void ReleaseGL();

} // namespace LibRetro::VkBridge
