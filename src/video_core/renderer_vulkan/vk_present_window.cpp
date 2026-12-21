// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include "common/hitch_tracker.h"
#include "common/microprofile.h"
#include "common/settings.h"
#include "common/thread.h"
#include "common/trace_markers.h"
#include "core/frontend/emu_window.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_platform.h"
#include "video_core/renderer_vulkan/vk_present_window.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_swapchain.h"
#include "vk_platform.h"

#include <vk_mem_alloc.h>

MICROPROFILE_DEFINE(Vulkan_WaitPresent, "Vulkan", "Wait For Present", MP_RGB(128, 128, 128));

namespace Vulkan {

namespace {

bool CanBlitToSwapchain(const vk::PhysicalDevice& physical_device, vk::Format format) {
    const vk::FormatProperties props{physical_device.getFormatProperties(format)};
    return static_cast<bool>(props.optimalTilingFeatures & vk::FormatFeatureFlagBits::eBlitDst);
}

[[nodiscard]] vk::ImageSubresourceLayers MakeImageSubresourceLayers() {
    return vk::ImageSubresourceLayers{
        .aspectMask = vk::ImageAspectFlagBits::eColor,
        .mipLevel = 0,
        .baseArrayLayer = 0,
        .layerCount = 1,
    };
}

[[nodiscard]] vk::ImageBlit MakeImageBlit(s32 frame_width, s32 frame_height, s32 swapchain_width,
                                          s32 swapchain_height) {
    return vk::ImageBlit{
        .srcSubresource = MakeImageSubresourceLayers(),
        .srcOffsets =
            std::array{
                vk::Offset3D{
                    .x = 0,
                    .y = 0,
                    .z = 0,
                },
                vk::Offset3D{
                    .x = frame_width,
                    .y = frame_height,
                    .z = 1,
                },
            },
        .dstSubresource = MakeImageSubresourceLayers(),
        .dstOffsets =
            std::array{
                vk::Offset3D{
                    .x = 0,
                    .y = 0,
                    .z = 0,
                },
                vk::Offset3D{
                    .x = swapchain_width,
                    .y = swapchain_height,
                    .z = 1,
                },
            },
    };
}

[[nodiscard]] vk::ImageCopy MakeImageCopy(u32 frame_width, u32 frame_height, u32 swapchain_width,
                                          u32 swapchain_height) {
    return vk::ImageCopy{
        .srcSubresource = MakeImageSubresourceLayers(),
        .srcOffset =
            vk::Offset3D{
                .x = 0,
                .y = 0,
                .z = 0,
            },
        .dstSubresource = MakeImageSubresourceLayers(),
        .dstOffset =
            vk::Offset3D{
                .x = 0,
                .y = 0,
                .z = 0,
            },
        .extent =
            vk::Extent3D{
                .width = std::min(frame_width, swapchain_width),
                .height = std::min(frame_height, swapchain_height),
                .depth = 1,
            },
    };
}

} // Anonymous namespace

PresentWindow::PresentWindow(Frontend::EmuWindow& emu_window_, const Instance& instance_,
                             Scheduler& scheduler_, bool low_refresh_rate_)
    : emu_window{emu_window_}, instance{instance_}, scheduler{scheduler_},
      low_refresh_rate{low_refresh_rate_},
      surface{CreateSurface(instance.GetInstance(), emu_window)}, next_surface{surface},
      swapchain{instance, emu_window.GetFramebufferLayout().width,
                emu_window.GetFramebufferLayout().height, surface, low_refresh_rate_},
      graphics_queue{instance.GetGraphicsQueue()},
      present_renderpass{CreateRenderpass(vk::AttachmentLoadOp::eClear,
                                          vk::ImageLayout::eTransferSrcOptimal)},
      present_renderpass_uncleared{CreateRenderpass(vk::AttachmentLoadOp::eDontCare,
                                                    vk::ImageLayout::eTransferSrcOptimal)},
      direct_renderpass{
          CreateRenderpass(vk::AttachmentLoadOp::eClear, vk::ImageLayout::ePresentSrcKHR)},
      direct_renderpass_uncleared{
          CreateRenderpass(vk::AttachmentLoadOp::eDontCare, vk::ImageLayout::ePresentSrcKHR)},
      vsync_enabled{Settings::values.use_vsync.GetValue()},
      blit_supported{
          CanBlitToSwapchain(instance.GetPhysicalDevice(), swapchain.GetSurfaceFormat().format)},
      use_present_thread{Settings::values.async_presentation.GetValue()},
      is_main_window{!emu_window.isSecondary()},
      legacy_present_mode{
          (Common::TraceMarkers::Experiments() & Common::TraceMarkers::LegacyPresentMode) != 0},
      last_render_surface{emu_window.GetWindowInfo().render_surface}, copy_meter{instance} {
#ifdef ANDROID
    draws_into_swapchain =
        use_present_thread &&
        (Common::TraceMarkers::Experiments4() & Common::TraceMarkers::LegacyPresentCopy) == 0;
#endif
    UpdateDisplay();
    if (draws_into_swapchain) {
        MakeImageFrames();
        present_thread =
            std::jthread([this](std::stop_token token) { DirectPresentThread(token); });
        return;
    }

    const u32 num_images = swapchain.GetImageCount();
    const vk::Device device = instance.GetDevice();

    const vk::CommandPoolCreateInfo pool_info = {
        .flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer |
                 vk::CommandPoolCreateFlagBits::eTransient,
        .queueFamilyIndex = instance.GetGraphicsQueueFamilyIndex(),
    };
    command_pool = device.createCommandPool(pool_info);

    const vk::CommandBufferAllocateInfo alloc_info = {
        .commandPool = command_pool,
        .level = vk::CommandBufferLevel::ePrimary,
        .commandBufferCount = num_images,
    };
    const std::vector command_buffers = device.allocateCommandBuffers(alloc_info);

    swap_chain.resize(num_images);
    for (u32 i = 0; i < num_images; i++) {
        Frame& frame = swap_chain[i];
        frame.cmdbuf = command_buffers[i];
        frame.render_ready = device.createSemaphore({});
        frame.present_done = device.createFence({.flags = vk::FenceCreateFlagBits::eSignaled});
        free_queue.push(&frame);
    }

    if (instance.HasDebuggingToolAttached()) {
        for (u32 i = 0; i < num_images; ++i) {
            SetObjectName(device, swap_chain[i].cmdbuf, "Swapchain Command Buffer {}", i);
            SetObjectName(device, swap_chain[i].render_ready,
                          "Swapchain Semaphore: render_ready {}", i);
            SetObjectName(device, swap_chain[i].present_done, "Swapchain Fence: present_done {}",
                          i);
        }
    }

    if (use_present_thread) {
        present_thread = std::jthread([this](std::stop_token token) { PresentThread(token); });
    }
}

PresentWindow::~PresentWindow() {
    scheduler.Finish();
    const vk::Device device = instance.GetDevice();
    if (draws_into_swapchain) {
        // It may be after an image, or wait for a surface that does not come any more
        present_thread.request_stop();
        present_thread.join();
        {
            std::scoped_lock lock{scheduler.submit_mutex, scheduler.present_mutex};
            device.waitIdle();
        }
        DestroyImageFrames();
    }
    // If the window is destroyed before the next_surface is
    // consumed, make sure to destroy it here to prevent a
    // resource leak.
    if (next_surface && next_surface != surface) {
        instance.GetInstance().destroySurfaceKHR(next_surface);
        next_surface = vk::SurfaceKHR{};
    }
    device.destroyRenderPass(present_renderpass);
    device.destroyRenderPass(present_renderpass_uncleared);
    device.destroyRenderPass(direct_renderpass);
    device.destroyRenderPass(direct_renderpass_uncleared);
    if (draws_into_swapchain) {
        return;
    }
    device.destroyCommandPool(command_pool);
    for (auto& frame : swap_chain) {
        device.destroyImageView(frame.image_view);
        device.destroyFramebuffer(frame.framebuffer);
        device.destroySemaphore(frame.render_ready);
        device.destroyFence(frame.present_done);
        vmaDestroyImage(instance.GetAllocator(), frame.image, frame.allocation);
    }
}

void PresentWindow::RecreateFrame(Frame* frame, u32 width, u32 height) {
    vk::Device device = instance.GetDevice();
    if (frame->framebuffer) {
        device.destroyFramebuffer(frame->framebuffer);
    }
    if (frame->image_view) {
        device.destroyImageView(frame->image_view);
    }
    if (frame->image) {
        vmaDestroyImage(instance.GetAllocator(), frame->image, frame->allocation);
    }

    const vk::Format format = swapchain.GetSurfaceFormat().format;
    const vk::ImageCreateInfo image_info = {
        .imageType = vk::ImageType::e2D,
        .format = format,
        .extent = {width, height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = vk::SampleCountFlagBits::e1,
        .usage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eTransferSrc,
    };

    const VmaAllocationCreateInfo alloc_info = {
        .flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        .requiredFlags = 0,
        .preferredFlags = 0,
        .pool = VK_NULL_HANDLE,
        .pUserData = nullptr,
    };

    VkImage unsafe_image{};
    VkImageCreateInfo unsafe_image_info = static_cast<VkImageCreateInfo>(image_info);

    VkResult result = vmaCreateImage(instance.GetAllocator(), &unsafe_image_info, &alloc_info,
                                     &unsafe_image, &frame->allocation, nullptr);
    if (result != VK_SUCCESS) [[unlikely]] {
        LOG_CRITICAL(Render_Vulkan, "Failed allocating texture with error {}", result);
        UNREACHABLE();
    }
    frame->image = vk::Image{unsafe_image};

    const vk::ImageViewCreateInfo view_info = {
        .image = frame->image,
        .viewType = vk::ImageViewType::e2D,
        .format = format,
        .subresourceRange{
            .aspectMask = vk::ImageAspectFlagBits::eColor,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
    };
    frame->image_view = device.createImageView(view_info);

    const vk::FramebufferCreateInfo framebuffer_info = {
        .renderPass = present_renderpass,
        .attachmentCount = 1,
        .pAttachments = &frame->image_view,
        .width = width,
        .height = height,
        .layers = 1,
    };
    frame->framebuffer = instance.GetDevice().createFramebuffer(framebuffer_info);
    frame->renderpass = present_renderpass;
    frame->renderpass_uncleared = present_renderpass_uncleared;

    frame->width = width;
    frame->height = height;
}

void PresentWindow::MakeImageFrames() {
    const vk::Device device = instance.GetDevice();
    const vk::Format format = swapchain.GetSurfaceFormat().format;
    const vk::Extent2D extent = swapchain.GetExtent();
    const auto images = swapchain.Images();
    swap_chain.assign(images.size(), Frame{});
    for (u32 i = 0; i < images.size(); i++) {
        Frame& frame = swap_chain[i];
        frame.width = extent.width;
        frame.height = extent.height;
        frame.image = images[i];
        frame.image_index = i;
        frame.rotation = swapchain.GetPreRotation();
        frame.renderpass = direct_renderpass;
        frame.renderpass_uncleared = direct_renderpass_uncleared;
        frame.render_ready = device.createSemaphore({});
        const vk::ImageViewCreateInfo view_info = {
            .image = frame.image,
            .viewType = vk::ImageViewType::e2D,
            .format = format,
            .subresourceRange{
                .aspectMask = vk::ImageAspectFlagBits::eColor,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
        };
        frame.image_view = device.createImageView(view_info);
        const vk::FramebufferCreateInfo framebuffer_info = {
            .renderPass = direct_renderpass,
            .attachmentCount = 1,
            .pAttachments = &frame.image_view,
            .width = extent.width,
            .height = extent.height,
            .layers = 1,
        };
        frame.framebuffer = device.createFramebuffer(framebuffer_info);
    }
    // One more than images: the one whose turn it is was then waited for long ago
    acquire_semaphores.resize(images.size() + 1);
    for (vk::Semaphore& semaphore : acquire_semaphores) {
        semaphore = device.createSemaphore({});
    }
    acquire_ticks.assign(acquire_semaphores.size(), 0);
    next_acquire_slot = 0;
}

void PresentWindow::DestroyImageFrames() {
    const vk::Device device = instance.GetDevice();
    for (Frame& frame : swap_chain) {
        device.destroyFramebuffer(frame.framebuffer);
        device.destroyImageView(frame.image_view);
        device.destroySemaphore(frame.render_ready);
    }
    swap_chain.clear();
    for (const vk::Semaphore semaphore : acquire_semaphores) {
        device.destroySemaphore(semaphore);
    }
    acquire_semaphores.clear();
}

Frame* PresentWindow::GetRenderFrame() {
    MICROPROFILE_SCOPE(Vulkan_WaitPresent);
    // Blocks when all presentation frames are queued or still being presented.
    CITRA_TRACE_SCOPE("Vulkan::WaitPresentFrame");
    CITRA_HITCH_SCOPE(PresentQueue);

    if (draws_into_swapchain) {
        std::unique_lock lock{queue_mutex};
        if (!wants_images || free_queue.empty()) {
            wants_images = true;
            waits_for_image = free_queue.empty();
            frame_cv.notify_all();
        }
        free_cv.wait(lock, [this] { return !free_queue.empty() || surface_lost; });
        waits_for_image = false;
        if (free_queue.empty()) {
            return nullptr;
        }
        Frame* frame = free_queue.front();
        free_queue.pop();
        images_drawn_into++;
        return frame;
    }

    // Wait for free presentation frames
    std::unique_lock lock{free_mutex};
    free_cv.wait(lock, [this] { return !free_queue.empty(); });

    // Take the frame from the queue
    Frame* frame = free_queue.front();
    free_queue.pop();

    vk::Device device = instance.GetDevice();
    vk::Result result{};

    const auto wait = [&]() {
        result = device.waitForFences(frame->present_done, false, std::numeric_limits<u64>::max());
        return result;
    };

    // Wait for the presentation to be finished so all frame resources are free
    while (wait() != vk::Result::eSuccess) {
        // Retry if the waiting times out
        if (result == vk::Result::eTimeout) {
            continue;
        }

        // eErrorInitializationFailed occurs on Mali GPU drivers due to them
        // using the ppoll() syscall which isn't correctly restarted after a signal,
        // we need to manually retry waiting in that case
        if (result == vk::Result::eErrorInitializationFailed) {
            continue;
        }
    }

    device.resetFences(frame->present_done);
    return frame;
}

void PresentWindow::UpdateDisplay() {
    pre_rotation.store(swapchain.GetPreRotation(), std::memory_order_relaxed);
    if (!is_main_window) {
        return;
    }
    const bool timed = instance.IsDisplayTimingSupported();
    // A time for each image only works out when every image is shown, in order
    const bool paced = timed && swapchain.IsFifo();
    pacer.SetDisplay(swapchain.GetRefreshPeriod(), paced);
    can_pace = paced;
    Common::Hitches::SetDisplayTiming(timed, swapchain.GetRefreshPeriod(),
                                      swapchain.GetPresentModeName());
}

void PresentWindow::Present(Frame* frame, u64 vblank) {
    const auto layout = GetFramebufferLayout();
    frame->width = layout.width;
    frame->height = layout.height;
    const auto now = std::chrono::steady_clock::now();
    frame->game_frame = Common::Hitches::CurrentGameFrame();
    frame->submitted = now;
    frame->present_id = 0;
    frame->desired_time = 0;
    if (is_main_window) {
        if (++next_present_id == 0) {
            next_present_id = 1;
        }
        frame->present_id = next_present_id;

        // At another speed than the normal one there is no pace to keep
        if (can_pace && Settings::GetFrameLimit() == 100.0) {
            frame->desired_time = pacer.Schedule(frame->present_id, vblank, now);
        } else {
            pacer.Reset();
        }
        if (Common::Hitches::IsEnabled()) {
            const VideoCore::FramePacer::Status status = pacer.GetStatus();
            Common::Hitches::SetPacing(Common::Hitches::Pacing{
                .active = status.active,
                .locked = status.locked,
                .overloaded = status.overloaded,
                .speed = status.speed,
                .lead_ms = status.lead_ms,
                .target_ms = status.target_ms,
                .work_ms = status.work_ms,
                .ready_ms = status.ready_ms,
                .slips = status.slips,
                .misses = status.misses,
            });
        }
    }

    if (draws_into_swapchain) {
        frame->tick = scheduler.CurrentTick() - 1;
    }
    if (!use_present_thread) {
        scheduler.WaitWorker();
        CopyToSwapchain(frame);
        free_queue.push(frame);
        return;
    }

    scheduler.Record([this, frame](vk::CommandBuffer) {
        std::unique_lock lock{queue_mutex};
        present_queue.push(frame);
        if (draws_into_swapchain) {
            images_drawn_into--;
            frame_cv.notify_all();
        } else {
            frame_cv.notify_one();
        }
    });
    // On to the render thread now. Left in the batch that is being recorded, the frame would
    // be passed on only when the next frame's drawing sends that batch: 5 to 15 ms of delay
    // on the way to the screen for nothing.
    scheduler.DispatchWork();
}

void PresentWindow::WaitPresent() {
    if (!use_present_thread) {
        return;
    }
    if (draws_into_swapchain) {
        std::unique_lock lock{queue_mutex};
        frame_cv.wait(lock, [this] { return present_queue.empty() && !is_showing; });
        return;
    }

    // Wait for the present queue to be empty
    {
        std::unique_lock queue_lock{queue_mutex};
        frame_cv.wait(queue_lock, [this] { return present_queue.empty(); });
    }

    // The above condition will be satisfied when the last frame is taken from the queue.
    // To ensure that frame has been presented as well take hold of the swapchain
    // mutex.
    std::scoped_lock swapchain_lock{swapchain_mutex};
}

void PresentWindow::PresentThread(std::stop_token token) {
    Common::SetCurrentThreadName("VulkanPresent");
    while (!token.stop_requested()) {
        std::unique_lock lock{queue_mutex};

        // Wait for presentation frames
        Common::CondvarWait(frame_cv, lock, token, [this] { return !present_queue.empty(); });
        if (token.stop_requested()) {
            return;
        }

        // Take the frame and notify anyone waiting
        Frame* frame = present_queue.front();
        present_queue.pop();
        frame_cv.notify_one();

        // By exchanging the lock ownership we take the swapchain lock
        // before the queue lock goes out of scope. This way the swapchain
        // lock in WaitPresent is guaranteed to occur after here.
        std::exchange(lock, std::unique_lock{swapchain_mutex});

        CopyToSwapchain(frame);

        // Free the frame for reuse
        std::scoped_lock fl{free_mutex};
        free_queue.push(frame);
        free_cv.notify_one();
    }
}

void PresentWindow::DirectPresentThread(std::stop_token token) {
    Common::SetCurrentThreadName("VulkanPresent");
    // While the display has none to spare it is asked again a little later, and not waited for: a frame
    // that gets ready meanwhile is to be shown at once. Held up here it would come to the display
    // together with the one after it, which then takes its place.
    static constexpr std::chrono::milliseconds SHORTEST_PAUSE{2};
    static constexpr std::chrono::milliseconds LONGEST_PAUSE{64};
    static constexpr std::chrono::milliseconds PATIENCE{20};
    std::chrono::milliseconds pause{0};
    while (!token.stop_requested()) {
        Frame* frame = nullptr;
        bool nothing_else_to_do = false;
        {
            std::unique_lock lock{queue_mutex};
            const auto has_frame = [this] { return !present_queue.empty(); };
            const auto wants_image = [this] {
                return wants_images && images_held < IMAGES_AHEAD;
            };
            if (pause.count() != 0 && !has_frame()) {
                frame_cv.wait_for(lock, pause, [&] {
                    return has_frame() || token.stop_requested() ||
                           (waits_for_image && images_drawn_into == 0);
                });
            } else {
                Common::CondvarWait(frame_cv, lock, token,
                                    [&] { return has_frame() || wants_image(); });
            }
            if (token.stop_requested()) {
                return;
            }
            if (has_frame()) {
                frame = present_queue.front();
                present_queue.pop();
                is_showing = true;
            } else if (!wants_image()) {
                pause = std::chrono::milliseconds{0};
                continue;
            }
            // (Whoever draws waits for an image, and there is no frame on its way here)
            nothing_else_to_do = waits_for_image && images_drawn_into == 0;
        }
        if (!frame) {
            const bool got_one =
                AcquireAhead(nothing_else_to_do ? PATIENCE : std::chrono::milliseconds{0}, token);
            pause = got_one ? std::chrono::milliseconds{0}
                            : std::clamp(pause * 2, SHORTEST_PAUSE, LONGEST_PAUSE);
            if (nothing_else_to_do) {
                pause = std::chrono::milliseconds{0};
            }
            continue;
        }
        pause = std::chrono::milliseconds{0};

        acquire_ticks[frame->acquire_slot] = frame->tick;
        if (!swapchain.NeedsRecreation()) {
            Show(frame);
        }
        {
            std::scoped_lock lock{queue_mutex};
            is_showing = false;
            images_held--;
        }
        frame_cv.notify_all();
        if (IsOutdated()) {
            RemakeImages(false, token);
        }
    }
}

bool PresentWindow::IsOutdated() {
    const bool legacy_mode =
        (Common::TraceMarkers::Experiments() & Common::TraceMarkers::LegacyPresentMode) != 0;
    return std::exchange(legacy_present_mode, legacy_mode) != legacy_mode ||
           swapchain.IsOutputOutdated();
}

bool PresentWindow::AcquireAhead(std::chrono::nanoseconds patience, std::stop_token token) {
    MasterSemaphore* const gpu = scheduler.GetMasterSemaphore();
    if (!gpu->IsFree(acquire_ticks[next_acquire_slot])) {
        if (patience.count() == 0) {
            return false;
        }
        gpu->Wait(acquire_ticks[next_acquire_slot]);
    }
    const vk::Semaphore semaphore = acquire_semaphores[next_acquire_slot];
    const std::optional<u32> image = swapchain.Acquire(semaphore, patience);
    if (!image) {
        if (swapchain.NeedsRecreation()) {
            RemakeImages(true, token);
        }
        return false;
    }
    Frame& frame = swap_chain[*image];
    frame.image_acquired = semaphore;
    frame.acquire_slot = next_acquire_slot;
    next_acquire_slot = (next_acquire_slot + 1) % static_cast<u32>(acquire_semaphores.size());
    {
        std::scoped_lock lock{queue_mutex};
        free_queue.push(&frame);
        images_held++;
    }
    free_cv.notify_one();
    return true;
}

bool PresentWindow::RemakeImages(bool new_surface, std::stop_token token) {
    do {
        if (new_surface) {
            {
                std::scoped_lock lock{queue_mutex};
                surface_lost = true;
            }
            free_cv.notify_all();
#ifdef ANDROID
            std::unique_lock lock{recreate_surface_mutex};
            Common::CondvarWait(recreate_surface_cv, lock, token,
                                [this] { return surface != next_surface; });
            if (token.stop_requested()) {
                return false;
            }
            surface = next_surface;
#endif
        }
        {
            // What was drawn into the images there were is not shown any more. Whoever draws into
            // one gets to its end first.
            std::unique_lock lock{queue_mutex};
            Common::CondvarWait(frame_cv, lock, token,
                                [this] { return images_drawn_into == 0; });
            if (token.stop_requested()) {
                return false;
            }
            free_queue = {};
            present_queue = {};
            images_held = 0;
        }
        frame_cv.notify_all();
        {
            std::scoped_lock lock{scheduler.submit_mutex, scheduler.present_mutex};
            graphics_queue.waitIdle();
            if (instance.HasSeparatePresentQueue()) {
                instance.GetPresentQueue().waitIdle();
            }
            DestroyImageFrames();
            swapchain.Create(emu_window.GetFramebufferLayout().width,
                             emu_window.GetFramebufferLayout().height, surface, low_refresh_rate);
            if (!swapchain.NeedsRecreation()) {
                MakeImageFrames();
            }
        }
        // (The surface may have gone again meanwhile)
        new_surface = true;
    } while (swapchain.NeedsRecreation());
    UpdateDisplay();
    {
        std::scoped_lock lock{queue_mutex};
        surface_lost = false;
    }
    return true;
}

void PresentWindow::Show(Frame* frame) {
    CITRA_TRACE_SCOPE("Vulkan::Show");
    {
        std::scoped_lock surface_lock{recreate_surface_mutex};
        Common::Hitches::NotePresentQueued(frame->present_id, frame->game_frame, frame->submitted,
                                           frame->desired_time);
        if (is_main_window) {
            pacer.NoteQueued(frame->present_id, std::chrono::steady_clock::now());
        }
        // Handing the image to the display blocks until the display has taken the one before it.
        // On a queue of its own that holds up nobody (see CopyToSwapchain).
        const bool own_queue = instance.HasSeparatePresentQueue();
        std::scoped_lock queue_lock{own_queue ? scheduler.present_mutex : scheduler.submit_mutex};
        swapchain.Present(frame->image_index, frame->render_ready, frame->present_id,
                          frame->desired_time);
    }
    if (frame->present_id != 0) {
        std::scoped_lock surface_lock{recreate_surface_mutex};
        for (const vk::PastPresentationTimingGOOGLE& timing : swapchain.TakePresentTimings()) {
            pacer.NoteDisplayed(timing.presentID, timing.actualPresentTime,
                                static_cast<s64>(timing.presentMargin));
            Common::Hitches::NotePresentShown(timing.presentID, timing.actualPresentTime,
                                              timing.presentMargin);
        }
    }
}

void PresentWindow::NotifySurfaceChanged() {
#ifdef ANDROID
    std::scoped_lock lock{recreate_surface_mutex};

    // surfaceChanged() may notify us that a surface has changed
    // for the same surface multiple times. If that is the case
    // skip creating the surface again as that would cause a
    // vulkan ErrorNativeWindowInUseKHR.
    void* const render_surface = emu_window.GetWindowInfo().render_surface;
    if (render_surface == last_render_surface) {
        return;
    }
    last_render_surface = render_surface;

    // If an earlier notification produced a surface that CopyToSwapchain() has not consumed yet,
    // release it rather than just overwritting its handle and causing a leak.
    if (next_surface && next_surface != surface) {
        instance.GetInstance().destroySurfaceKHR(next_surface);
        next_surface = vk::SurfaceKHR{};
    }

    next_surface = CreateSurface(instance.GetInstance(), emu_window);
    recreate_surface_cv.notify_one();
#endif
}

void PresentWindow::CopyToSwapchain(Frame* frame) {
    CITRA_TRACE_SCOPE("Vulkan::CopyToSwapchain");
    const auto recreate_swapchain = [&]([[maybe_unused]] bool new_surface = true) {
#ifdef ANDROID
        if (new_surface) {
            std::unique_lock lock{recreate_surface_mutex};
            recreate_surface_cv.wait(lock, [this]() { return surface != next_surface; });
            surface = next_surface;
        }
#endif
        std::scoped_lock submit_lock{scheduler.submit_mutex};
        graphics_queue.waitIdle();
        swapchain.Create(frame->width, frame->height, surface, low_refresh_rate);
        UpdateDisplay();
    };

    const bool legacy_mode =
        (Common::TraceMarkers::Experiments() & Common::TraceMarkers::LegacyPresentMode) != 0;
    if (legacy_mode != legacy_present_mode) [[unlikely]] {
        legacy_present_mode = legacy_mode;
        recreate_swapchain(false);
    }
#ifdef ANDROID
    if (swapchain.IsOutputOutdated()) [[unlikely]] {
        recreate_swapchain(false);
    }
#endif

#ifndef ANDROID
    const bool use_vsync = Settings::values.use_vsync.GetValue();
    const bool size_changed =
        swapchain.GetWidth() != frame->width || swapchain.GetHeight() != frame->height;
    const bool vsync_changed = vsync_enabled != use_vsync;
    if (vsync_changed || size_changed) [[unlikely]] {
        vsync_enabled = use_vsync;
        recreate_swapchain();
    }
#endif

    while (!swapchain.AcquireNextImage()) {
        recreate_swapchain();
    }

    const vk::Image swapchain_image = swapchain.Image();

    const vk::CommandBufferBeginInfo begin_info = {
        .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
    };
    const vk::CommandBuffer cmdbuf = frame->cmdbuf;
    cmdbuf.begin(begin_info);

    copy_meter.Begin(cmdbuf);
    const vk::Extent2D extent = swapchain.GetExtent();
    const std::array pre_barriers{
        vk::ImageMemoryBarrier{
            .srcAccessMask = vk::AccessFlagBits::eNone,
            .dstAccessMask = vk::AccessFlagBits::eTransferWrite,
            .oldLayout = vk::ImageLayout::eUndefined,
            .newLayout = vk::ImageLayout::eTransferDstOptimal,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = swapchain_image,
            .subresourceRange{
                .aspectMask = vk::ImageAspectFlagBits::eColor,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = VK_REMAINING_ARRAY_LAYERS,
            },
        },
        vk::ImageMemoryBarrier{
            .srcAccessMask = vk::AccessFlagBits::eColorAttachmentWrite,
            .dstAccessMask = vk::AccessFlagBits::eTransferRead,
            .oldLayout = vk::ImageLayout::eTransferSrcOptimal,
            .newLayout = vk::ImageLayout::eTransferSrcOptimal,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = frame->image,
            .subresourceRange{
                .aspectMask = vk::ImageAspectFlagBits::eColor,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = VK_REMAINING_ARRAY_LAYERS,
            },
        },
    };
    const vk::ImageMemoryBarrier post_barrier{
        .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
        .dstAccessMask = vk::AccessFlagBits::eMemoryRead,
        .oldLayout = vk::ImageLayout::eTransferDstOptimal,
        .newLayout = vk::ImageLayout::ePresentSrcKHR,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = swapchain_image,
        .subresourceRange{
            .aspectMask = vk::ImageAspectFlagBits::eColor,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = VK_REMAINING_ARRAY_LAYERS,
        },
    };

    cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eColorAttachmentOutput,
                           vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
                           {}, {}, pre_barriers);

    if (blit_supported) {
        cmdbuf.blitImage(frame->image, vk::ImageLayout::eTransferSrcOptimal, swapchain_image,
                         vk::ImageLayout::eTransferDstOptimal,
                         MakeImageBlit(frame->width, frame->height, extent.width, extent.height),
                         Settings::values.filter_mode.GetValue() ? vk::Filter::eLinear
                                                                 : vk::Filter::eNearest);
    } else {
        cmdbuf.copyImage(frame->image, vk::ImageLayout::eTransferSrcOptimal, swapchain_image,
                         vk::ImageLayout::eTransferDstOptimal,
                         MakeImageCopy(frame->width, frame->height, extent.width, extent.height));
    }

    cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                           vk::PipelineStageFlagBits::eAllCommands,
                           vk::DependencyFlagBits::eByRegion, {}, {}, post_barrier);
    copy_meter.End(cmdbuf, 0);

    cmdbuf.end();

    static constexpr std::array<vk::PipelineStageFlags, 2> wait_stage_masks = {
        vk::PipelineStageFlagBits::eColorAttachmentOutput,
        vk::PipelineStageFlagBits::eAllGraphics,
    };

    const vk::Semaphore present_ready = swapchain.GetPresentReadySemaphore();
    const vk::Semaphore image_acquired = swapchain.GetImageAcquiredSemaphore();
    const std::array wait_semaphores = {image_acquired, frame->render_ready};

    vk::SubmitInfo submit_info = {
        .waitSemaphoreCount = static_cast<u32>(wait_semaphores.size()),
        .pWaitSemaphores = wait_semaphores.data(),
        .pWaitDstStageMask = wait_stage_masks.data(),
        .commandBufferCount = 1u,
        .pCommandBuffers = &cmdbuf,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &present_ready,
    };

    // Handing the image to the display blocks until the display has taken the one before it,
    // which with a busy GPU is most of the time. On a queue of its own that holds up nobody:
    // the render thread goes on submitting the next frame meanwhile.
    const bool own_queue =
        instance.HasSeparatePresentQueue() &&
        (Common::TraceMarkers::Experiments() & Common::TraceMarkers::LegacyFrameHandoff) == 0;
    {
        std::unique_lock submit_lock{scheduler.submit_mutex, std::defer_lock};
        std::unique_lock surface_lock{recreate_surface_mutex, std::defer_lock};
        std::lock(submit_lock, surface_lock);

        try {
            graphics_queue.submit(submit_info, frame->present_done);
        } catch (vk::DeviceLostError& err) {
            LOG_CRITICAL(Render_Vulkan, "Device lost during present submit: {}", err.what());
            UNREACHABLE();
        }

        Common::Hitches::NotePresentQueued(frame->present_id, frame->game_frame, frame->submitted,
                                           frame->desired_time);
        if (is_main_window) {
            pacer.NoteQueued(frame->present_id, std::chrono::steady_clock::now());
        }
        if (own_queue) {
            submit_lock.unlock();
            // Another window may be presenting on that queue
            std::scoped_lock present_lock{scheduler.present_mutex};
            swapchain.Present(frame->present_id, frame->desired_time);
        } else {
            swapchain.Present(frame->present_id, frame->desired_time);
        }
    }

    if (frame->present_id != 0) {
        // Asking the display can take a while: not something to hold up submissions for
        std::scoped_lock surface_lock{recreate_surface_mutex};
        for (const vk::PastPresentationTimingGOOGLE& timing : swapchain.TakePresentTimings()) {
            pacer.NoteDisplayed(timing.presentID, timing.actualPresentTime,
                                static_cast<s64>(timing.presentMargin));
            Common::Hitches::NotePresentShown(timing.presentID, timing.actualPresentTime,
                                              timing.presentMargin);
        }
    }
}

vk::RenderPass PresentWindow::CreateRenderpass(vk::AttachmentLoadOp load_op,
                                               vk::ImageLayout final_layout) {
    const vk::AttachmentReference color_ref = {
        .attachment = 0,
        .layout = final_layout == vk::ImageLayout::ePresentSrcKHR
                      ? vk::ImageLayout::eColorAttachmentOptimal
                      : vk::ImageLayout::eGeneral,
    };

    const vk::SubpassDescription subpass = {
        .pipelineBindPoint = vk::PipelineBindPoint::eGraphics,
        .inputAttachmentCount = 0,
        .pInputAttachments = nullptr,
        .colorAttachmentCount = 1u,
        .pColorAttachments = &color_ref,
        .pResolveAttachments = 0,
        .pDepthStencilAttachment = nullptr,
    };

    const vk::AttachmentDescription color_attachment = {
        .format = swapchain.GetSurfaceFormat().format,
        .loadOp = load_op,
        .storeOp = vk::AttachmentStoreOp::eStore,
        .stencilLoadOp = vk::AttachmentLoadOp::eDontCare,
        .stencilStoreOp = vk::AttachmentStoreOp::eDontCare,
        .initialLayout = vk::ImageLayout::eUndefined,
        .finalLayout = final_layout,
    };

    // An image of the swapchain is the one to draw into from when its semaphore was waited for, which
    // is at this stage
    const vk::SubpassDependency from_acquire = {
        .srcSubpass = VK_SUBPASS_EXTERNAL,
        .dstSubpass = 0,
        .srcStageMask = vk::PipelineStageFlagBits::eColorAttachmentOutput,
        .dstStageMask = vk::PipelineStageFlagBits::eColorAttachmentOutput,
        .srcAccessMask = vk::AccessFlagBits::eNone,
        .dstAccessMask = vk::AccessFlagBits::eColorAttachmentWrite |
                         vk::AccessFlagBits::eColorAttachmentRead,
    };
    const bool direct = final_layout == vk::ImageLayout::ePresentSrcKHR;

    const vk::RenderPassCreateInfo renderpass_info = {
        .attachmentCount = 1,
        .pAttachments = &color_attachment,
        .subpassCount = 1,
        .pSubpasses = &subpass,
        .dependencyCount = direct ? 1u : 0u,
        .pDependencies = direct ? &from_acquire : nullptr,
    };

    return instance.GetDevice().createRenderPass(renderpass_info);
}

} // namespace Vulkan
