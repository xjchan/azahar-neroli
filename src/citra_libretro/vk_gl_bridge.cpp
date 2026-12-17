// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <array>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>
#include <dlfcn.h>
#include <unistd.h>

#include <glad/glad.h>

#include "citra_libretro/environment.h"
#include "citra_libretro/libretro_vk.h"
#include "citra_libretro/vk_gl_bridge.h"
#include "common/logging/log.h"

namespace LibRetro::VkBridge {
namespace {

// EGL, looked up at run time (the frontend has libEGL loaded; no EGL headers needed here).
using EGLDisplay = void*;
using EGLImage = void*;
using EGLint = int32_t;
using EGLBoolean = unsigned;
constexpr EGLint EGL_NONE_ = 0x3038;
constexpr EGLint EGL_WIDTH_ = 0x3057;
constexpr EGLint EGL_HEIGHT_ = 0x3056;
constexpr unsigned EGL_LINUX_DMA_BUF_EXT_ = 0x3270;
constexpr EGLint EGL_LINUX_DRM_FOURCC_EXT_ = 0x3271;
constexpr EGLint EGL_DMA_BUF_PLANE0_FD_EXT_ = 0x3272;
constexpr EGLint EGL_DMA_BUF_PLANE0_OFFSET_EXT_ = 0x3273;
constexpr EGLint EGL_DMA_BUF_PLANE0_PITCH_EXT_ = 0x3274;
constexpr EGLint EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT_ = 0x3443;
constexpr EGLint EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT_ = 0x3444;
constexpr EGLint DRM_FORMAT_ABGR8888_ = 0x34324241; // 'AB24' = R8G8B8A8 in memory order
using PFN_eglGetProcAddress_ = void* (*)(const char*);
using PFN_eglGetCurrentDisplay_ = EGLDisplay (*)();
using PFN_eglCreateImageKHR_ = EGLImage (*)(EGLDisplay, void*, unsigned, void*, const EGLint*);
using PFN_eglDestroyImageKHR_ = EGLBoolean (*)(EGLDisplay, EGLImage);
using PFN_glEGLImageTargetTexture2DOES_ = void (*)(GLenum, void*);
using EGLSync = void*;
constexpr unsigned EGL_SYNC_NATIVE_FENCE_ANDROID_ = 0x3144;
constexpr EGLint EGL_SYNC_NATIVE_FENCE_FD_ANDROID_ = 0x3145;
using PFN_eglCreateSyncKHR_ = EGLSync (*)(EGLDisplay, unsigned, const EGLint*);
using PFN_eglWaitSyncKHR_ = EGLint (*)(EGLDisplay, EGLSync, EGLint);
using PFN_eglDestroySyncKHR_ = EGLBoolean (*)(EGLDisplay, EGLSync);

constexpr size_t SLOTS = 3;

struct Slot {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    int fd = -1;
    uint32_t width = 0, height = 0;
    VkDeviceSize offset = 0, pitch = 0;
    uint32_t generation = 0; // bumps when the Vulkan image is remade
    // GL side, in the frontend's context
    EGLImage egl_image = nullptr;
    GLuint texture = 0;
    GLuint fbo = 0;
    uint32_t gl_generation = 0;
};

struct State {
    bool init_tried = false;
    bool active = false;
    void* libvulkan = nullptr;
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFN_vkGetDeviceProcAddr gdpa = nullptr;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    VkPhysicalDeviceMemoryProperties mem_props{};

    PFN_vkCreateImage CreateImage = nullptr;
    PFN_vkDestroyImage DestroyImage = nullptr;
    PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements = nullptr;
    PFN_vkAllocateMemory AllocateMemory = nullptr;
    PFN_vkFreeMemory FreeMemory = nullptr;
    PFN_vkBindImageMemory BindImageMemory = nullptr;
    PFN_vkGetImageSubresourceLayout GetImageSubresourceLayout = nullptr;
    PFN_vkGetMemoryFdKHR GetMemoryFdKHR = nullptr;
    PFN_vkDeviceWaitIdle DeviceWaitIdle = nullptr;

    retro_hw_render_interface_vulkan intf{};
    std::mutex queue_mutex;
    uint32_t sync_index = 0;

    std::array<Slot, SLOTS> slots{};
    size_t next_slot = 0;
    Slot* pending = nullptr;

    PFN_eglGetCurrentDisplay_ eglGetCurrentDisplay = nullptr;
    PFN_eglCreateImageKHR_ eglCreateImageKHR = nullptr;
    PFN_eglDestroyImageKHR_ eglDestroyImageKHR = nullptr;
    PFN_glEGLImageTargetTexture2DOES_ glEGLImageTargetTexture2DOES = nullptr;
    PFN_eglCreateSyncKHR_ eglCreateSyncKHR = nullptr;
    PFN_eglWaitSyncKHR_ eglWaitSyncKHR = nullptr;
    PFN_eglDestroySyncKHR_ eglDestroySyncKHR = nullptr;
    EGLDisplay egl_display = nullptr;
    bool gl_failed = false;

    // copy done -> GL, as a sync_fd
    VkSemaphore copy_done = VK_NULL_HANDLE;
    PFN_vkGetSemaphoreFdKHR GetSemaphoreFdKHR = nullptr;
    int pending_fd = -1;
};

State& S() {
    static State s;
    return s;
}

// ---- stand-in frontend interface -------------------------------------------------------------

void IntfSetImage(void*, const retro_vulkan_image*, uint32_t, const VkSemaphore*, uint32_t) {}
uint32_t IntfGetSyncIndex(void*) {
    return S().sync_index;
}
uint32_t IntfGetSyncIndexMask(void*) {
    return 0b111;
}
void IntfSetCommandBuffers(void*, uint32_t, const VkCommandBuffer*) {}
void IntfWaitSyncIndex(void*) {}
void IntfLockQueue(void*) {
    S().queue_mutex.lock();
}
void IntfUnlockQueue(void*) {
    S().queue_mutex.unlock();
}
void IntfSetSignalSemaphore(void*, VkSemaphore) {}

template <typename T>
T Dev(const char* name) {
    return reinterpret_cast<T>(S().gdpa(S().device, name));
}

void DestroySlotVk(Slot& slot) {
    State& s = S();
    if (slot.fd >= 0) {
        close(slot.fd);
        slot.fd = -1;
    }
    if (slot.image) {
        s.DestroyImage(s.device, slot.image, nullptr);
        slot.image = VK_NULL_HANDLE;
    }
    if (slot.memory) {
        s.FreeMemory(s.device, slot.memory, nullptr);
        slot.memory = VK_NULL_HANDLE;
    }
    slot.width = slot.height = 0;
}

bool CreateSlotVk(Slot& slot, uint32_t width, uint32_t height) {
    State& s = S();
    VkExternalMemoryImageCreateInfo ext_info{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
    ext_info.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.pNext = &ext_info;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = VK_FORMAT_R8G8B8A8_UNORM;
    ci.extent = {width, height, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_LINEAR;
    ci.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (s.CreateImage(s.device, &ci, nullptr, &slot.image) != VK_SUCCESS) {
        LOG_ERROR(Render_Vulkan, "VkBridge: vkCreateImage failed");
        return false;
    }
    VkMemoryRequirements req{};
    s.GetImageMemoryRequirements(s.device, slot.image, &req);
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < s.mem_props.memoryTypeCount; i++) {
        if (!(req.memoryTypeBits & (1u << i)))
            continue;
        if (type == UINT32_MAX ||
            (s.mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            type = i;
            if (s.mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                break;
        }
    }
    VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    dedicated.image = slot.image;
    VkExportMemoryAllocateInfo export_info{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    export_info.pNext = &dedicated;
    export_info.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &export_info;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    if (type == UINT32_MAX || s.AllocateMemory(s.device, &ai, nullptr, &slot.memory) != VK_SUCCESS ||
        s.BindImageMemory(s.device, slot.image, slot.memory, 0) != VK_SUCCESS) {
        LOG_ERROR(Render_Vulkan, "VkBridge: memory for the shared image failed");
        DestroySlotVk(slot);
        return false;
    }
    VkMemoryGetFdInfoKHR fd_info{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    fd_info.memory = slot.memory;
    fd_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    if (s.GetMemoryFdKHR(s.device, &fd_info, &slot.fd) != VK_SUCCESS || slot.fd < 0) {
        LOG_ERROR(Render_Vulkan, "VkBridge: vkGetMemoryFdKHR failed");
        DestroySlotVk(slot);
        return false;
    }
    VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
    VkSubresourceLayout layout{};
    s.GetImageSubresourceLayout(s.device, slot.image, &sub, &layout);
    slot.offset = layout.offset;
    slot.pitch = layout.rowPitch;
    slot.width = width;
    slot.height = height;
    slot.generation++;
    LOG_INFO(Render_Vulkan, "VkBridge: shared image {}x{} pitch {} offset {} fd {}", width, height,
             slot.pitch, slot.offset, slot.fd);
    return true;
}

void DestroySlotGL(Slot& slot) {
    State& s = S();
    if (slot.fbo) {
        glDeleteFramebuffers(1, &slot.fbo);
        slot.fbo = 0;
    }
    if (slot.texture) {
        glDeleteTextures(1, &slot.texture);
        slot.texture = 0;
    }
    if (slot.egl_image && s.eglDestroyImageKHR) {
        s.eglDestroyImageKHR(s.egl_display, slot.egl_image);
    }
    slot.egl_image = nullptr;
    slot.gl_generation = 0;
}

bool LoadEGL() {
    State& s = S();
    if (s.eglCreateImageKHR)
        return true;
    auto gpa = reinterpret_cast<PFN_eglGetProcAddress_>(dlsym(RTLD_DEFAULT, "eglGetProcAddress"));
    if (!gpa) {
        LOG_ERROR(Render_Vulkan, "VkBridge: eglGetProcAddress not found");
        return false;
    }
    s.eglGetCurrentDisplay =
        reinterpret_cast<PFN_eglGetCurrentDisplay_>(dlsym(RTLD_DEFAULT, "eglGetCurrentDisplay"));
    if (!s.eglGetCurrentDisplay)
        s.eglGetCurrentDisplay = reinterpret_cast<PFN_eglGetCurrentDisplay_>(gpa("eglGetCurrentDisplay"));
    s.eglCreateImageKHR = reinterpret_cast<PFN_eglCreateImageKHR_>(gpa("eglCreateImageKHR"));
    s.eglDestroyImageKHR = reinterpret_cast<PFN_eglDestroyImageKHR_>(gpa("eglDestroyImageKHR"));
    s.glEGLImageTargetTexture2DOES =
        reinterpret_cast<PFN_glEGLImageTargetTexture2DOES_>(gpa("glEGLImageTargetTexture2DOES"));
    s.eglCreateSyncKHR = reinterpret_cast<PFN_eglCreateSyncKHR_>(gpa("eglCreateSyncKHR"));
    s.eglWaitSyncKHR = reinterpret_cast<PFN_eglWaitSyncKHR_>(gpa("eglWaitSyncKHR"));
    s.eglDestroySyncKHR = reinterpret_cast<PFN_eglDestroySyncKHR_>(gpa("eglDestroySyncKHR"));
    if (!s.eglGetCurrentDisplay || !s.eglCreateImageKHR || !s.eglDestroyImageKHR ||
        !s.glEGLImageTargetTexture2DOES) {
        LOG_ERROR(Render_Vulkan, "VkBridge: EGL dma-buf import functions missing");
        s.eglCreateImageKHR = nullptr;
        return false;
    }
    return true;
}

bool ImportSlotGL(Slot& slot) {
    State& s = S();
    if (slot.gl_generation == slot.generation && slot.fbo)
        return true;
    DestroySlotGL(slot);
    if (!LoadEGL())
        return false;
    s.egl_display = s.eglGetCurrentDisplay();
    const EGLint attribs[] = {
        EGL_WIDTH_,
        static_cast<EGLint>(slot.width),
        EGL_HEIGHT_,
        static_cast<EGLint>(slot.height),
        EGL_LINUX_DRM_FOURCC_EXT_,
        DRM_FORMAT_ABGR8888_,
        EGL_DMA_BUF_PLANE0_FD_EXT_,
        slot.fd,
        EGL_DMA_BUF_PLANE0_OFFSET_EXT_,
        static_cast<EGLint>(slot.offset),
        EGL_DMA_BUF_PLANE0_PITCH_EXT_,
        static_cast<EGLint>(slot.pitch),
        EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT_,
        0, // DRM_FORMAT_MOD_LINEAR
        EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT_,
        0,
        EGL_NONE_,
    };
    slot.egl_image =
        s.eglCreateImageKHR(s.egl_display, nullptr, EGL_LINUX_DMA_BUF_EXT_, nullptr, attribs);
    if (!slot.egl_image) {
        LOG_ERROR(Render_Vulkan, "VkBridge: eglCreateImageKHR(dma-buf) failed");
        return false;
    }
    GLint prev_tex = 0;
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &prev_tex);
    glGenTextures(1, &slot.texture);
    glBindTexture(GL_TEXTURE_2D, slot.texture);
    s.glEGLImageTargetTexture2DOES(GL_TEXTURE_2D, slot.egl_image);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(prev_tex));

    GLint prev_read = 0;
    glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &prev_read);
    glGenFramebuffers(1, &slot.fbo);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, slot.fbo);
    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, slot.texture,
                           0);
    const GLenum status = glCheckFramebufferStatus(GL_READ_FRAMEBUFFER);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, static_cast<GLuint>(prev_read));
    if (status != GL_FRAMEBUFFER_COMPLETE) {
        LOG_ERROR(Render_Vulkan, "VkBridge: shared image framebuffer incomplete ({:#x})", status);
        DestroySlotGL(slot);
        return false;
    }
    slot.gl_generation = slot.generation;
    return true;
}

} // namespace

bool Requested() {
    static const bool requested = [] {
        const char* v = std::getenv("AZAHAR_VK_BRIDGE");
        return v && v[0] == '1';
    }();
    return requested;
}

bool Active() {
    return S().active;
}

const retro_hw_render_interface_vulkan* Interface() {
    return S().active ? &S().intf : nullptr;
}

bool Init() {
    State& s = S();
    if (s.init_tried)
        return s.active;
    s.init_tried = true;

    s.libvulkan = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!s.libvulkan) {
        LOG_CRITICAL(Render_Vulkan, "VkBridge: cannot load libvulkan.so.1: {}", dlerror());
        return false;
    }
    s.gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        dlsym(s.libvulkan, "vkGetInstanceProcAddr"));
    if (!s.gipa)
        return false;

    auto vkCreateInstance =
        reinterpret_cast<PFN_vkCreateInstance>(s.gipa(VK_NULL_HANDLE, "vkCreateInstance"));
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = GetVulkanApplicationInfo();
    if (!vkCreateInstance || vkCreateInstance(&ici, nullptr, &s.instance) != VK_SUCCESS) {
        LOG_CRITICAL(Render_Vulkan, "VkBridge: vkCreateInstance failed");
        return false;
    }
    auto vkEnumeratePhysicalDevices = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
        s.gipa(s.instance, "vkEnumeratePhysicalDevices"));
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(s.instance, &count, nullptr);
    if (count == 0) {
        LOG_CRITICAL(Render_Vulkan, "VkBridge: no Vulkan device");
        return false;
    }
    std::vector<VkPhysicalDevice> gpus(count);
    vkEnumeratePhysicalDevices(s.instance, &count, gpus.data());
    s.gpu = gpus[0];
    reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        s.gipa(s.instance, "vkGetPhysicalDeviceMemoryProperties"))(s.gpu, &s.mem_props);

    const char* required[] = {
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
    };
    retro_vulkan_context ctx{};
    if (!CreateVulkanDevice(&ctx, s.instance, s.gpu, VK_NULL_HANDLE, s.gipa, required,
                            static_cast<unsigned>(std::size(required)), nullptr, 0, nullptr)) {
        LOG_CRITICAL(Render_Vulkan, "VkBridge: device creation failed");
        return false;
    }
    s.device = ctx.device;
    s.queue = ctx.queue;
    s.queue_family = ctx.queue_family_index;
    s.gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(s.gipa(s.instance, "vkGetDeviceProcAddr"));

    s.CreateImage = Dev<PFN_vkCreateImage>("vkCreateImage");
    s.DestroyImage = Dev<PFN_vkDestroyImage>("vkDestroyImage");
    s.GetImageMemoryRequirements =
        Dev<PFN_vkGetImageMemoryRequirements>("vkGetImageMemoryRequirements");
    s.AllocateMemory = Dev<PFN_vkAllocateMemory>("vkAllocateMemory");
    s.FreeMemory = Dev<PFN_vkFreeMemory>("vkFreeMemory");
    s.BindImageMemory = Dev<PFN_vkBindImageMemory>("vkBindImageMemory");
    s.GetImageSubresourceLayout = Dev<PFN_vkGetImageSubresourceLayout>("vkGetImageSubresourceLayout");
    s.GetMemoryFdKHR = Dev<PFN_vkGetMemoryFdKHR>("vkGetMemoryFdKHR");
    s.DeviceWaitIdle = Dev<PFN_vkDeviceWaitIdle>("vkDeviceWaitIdle");
    if (!s.GetMemoryFdKHR) {
        LOG_CRITICAL(Render_Vulkan, "VkBridge: vkGetMemoryFdKHR missing");
        return false;
    }

    // Copy-done semaphore exported as a sync_fd, waited on by GL on the GPU. Without it (or
    // with AZAHAR_VK_BRIDGE_CPUWAIT=1) the copy is waited for on the CPU.
    s.GetSemaphoreFdKHR = Dev<PFN_vkGetSemaphoreFdKHR>("vkGetSemaphoreFdKHR");
    auto props_fn = reinterpret_cast<PFN_vkGetPhysicalDeviceExternalSemaphoreProperties>(
        s.gipa(s.instance, "vkGetPhysicalDeviceExternalSemaphoreProperties"));
    VkPhysicalDeviceExternalSemaphoreInfo sem_info{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO};
    sem_info.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    VkExternalSemaphoreProperties sem_props{VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};
    if (props_fn)
        props_fn(s.gpu, &sem_info, &sem_props);
    const bool cpu_wait = std::getenv("AZAHAR_VK_BRIDGE_CPUWAIT") != nullptr;
    const bool egl_ok = LoadEGL();
    LOG_INFO(Render_Vulkan,
             "VkBridge: sync_fd check: getfd {} egl {} createsync {} waitsync {} features {:#x}",
             s.GetSemaphoreFdKHR != nullptr, egl_ok, s.eglCreateSyncKHR != nullptr,
             s.eglWaitSyncKHR != nullptr, sem_props.externalSemaphoreFeatures);
    if (!cpu_wait && s.GetSemaphoreFdKHR && LoadEGL() && s.eglCreateSyncKHR &&
        s.eglWaitSyncKHR && s.eglDestroySyncKHR &&
        (sem_props.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT)) {
        VkExportSemaphoreCreateInfo export_info{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
        export_info.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        sci.pNext = &export_info;
        if (Dev<PFN_vkCreateSemaphore>("vkCreateSemaphore")(s.device, &sci, nullptr,
                                                             &s.copy_done) != VK_SUCCESS) {
            s.copy_done = VK_NULL_HANDLE;
        }
    }
    LOG_INFO(Render_Vulkan, "VkBridge: copy handoff by {}",
             s.copy_done ? "sync_fd (GPU wait)" : "CPU wait");

    auto& i = s.intf;
    i.interface_type = RETRO_HW_RENDER_INTERFACE_VULKAN;
    i.interface_version = RETRO_HW_RENDER_INTERFACE_VULKAN_VERSION;
    i.handle = &s;
    i.instance = s.instance;
    i.gpu = s.gpu;
    i.device = s.device;
    i.get_device_proc_addr = s.gdpa;
    i.get_instance_proc_addr = s.gipa;
    i.queue = s.queue;
    i.queue_index = s.queue_family;
    i.set_image = IntfSetImage;
    i.get_sync_index = IntfGetSyncIndex;
    i.get_sync_index_mask = IntfGetSyncIndexMask;
    i.set_command_buffers = IntfSetCommandBuffers;
    i.wait_sync_index = IntfWaitSyncIndex;
    i.lock_queue = IntfLockQueue;
    i.unlock_queue = IntfUnlockQueue;
    i.set_signal_semaphore = IntfSetSignalSemaphore;

    s.active = true;
    LOG_INFO(Render_Vulkan, "VkBridge: Vulkan device ready (queue family {})", s.queue_family);
    return true;
}

uint64_t AcquireCopyTarget(uint32_t width, uint32_t height) {
    State& s = S();
    if (!s.active || width == 0 || height == 0)
        return 0;
    Slot& slot = s.slots[s.next_slot];
    s.next_slot = (s.next_slot + 1) % SLOTS;
    s.sync_index = (s.sync_index + 1) % 3;
    if (slot.width != width || slot.height != height) {
        // Nothing reads the old image on the Vulkan side (the previous copy was waited for);
        // the GL import is remade lazily from the new generation.
        DestroySlotVk(slot);
        if (!CreateSlotVk(slot, width, height)) {
            s.pending = nullptr;
            return 0;
        }
    }
    s.pending = &slot;
    return reinterpret_cast<uint64_t>(slot.image);
}

uint64_t CopyDoneSemaphore() {
    return reinterpret_cast<uint64_t>(S().copy_done);
}

bool ExportCopyDone() {
    State& s = S();
    if (!s.copy_done)
        return false;
    if (s.pending_fd >= 0) { // never drawn (no PresentToGL since): drop it
        close(s.pending_fd);
        s.pending_fd = -1;
    }
    VkSemaphoreGetFdInfoKHR info{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
    info.semaphore = s.copy_done;
    info.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    int fd = -1;
    if (s.GetSemaphoreFdKHR(s.device, &info, &fd) != VK_SUCCESS) {
        LOG_ERROR(Render_Vulkan, "VkBridge: sync_fd export failed, waiting on the CPU from now");
        s.copy_done = VK_NULL_HANDLE; // (leaked on purpose: its state is unknown)
        return false;
    }
    // fd -1 means "already signalled"
    s.pending_fd = fd;
    return true;
}

void PresentToGL() {
    State& s = S();
    Slot* slot = s.pending;
    if (!s.active || !slot || s.gl_failed)
        return;
    if (!ImportSlotGL(*slot)) {
        s.gl_failed = true; // don't retry every frame
        return;
    }
    if (s.pending_fd >= 0) {
        const EGLint attribs[] = {EGL_SYNC_NATIVE_FENCE_FD_ANDROID_, s.pending_fd, EGL_NONE_};
        EGLSync sync =
            s.eglCreateSyncKHR(s.egl_display, EGL_SYNC_NATIVE_FENCE_ANDROID_, attribs);
        if (sync) {
            // EGL owns the fd now; GL commands after this wait for the copy on the GPU
            s.eglWaitSyncKHR(s.egl_display, sync, 0);
            s.eglDestroySyncKHR(s.egl_display, sync);
        } else {
            LOG_ERROR(Render_Vulkan, "VkBridge: eglCreateSyncKHR(native fence) failed");
            close(s.pending_fd);
        }
        s.pending_fd = -1;
    }
    const GLboolean scissor = glIsEnabled(GL_SCISSOR_TEST);
    GLint prev_read = 0, prev_draw = 0;
    glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &prev_read);
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prev_draw);
    if (scissor)
        glDisable(GL_SCISSOR_TEST);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, slot->fbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, static_cast<GLuint>(LibRetro::GetFramebuffer()));
    const GLint w = static_cast<GLint>(slot->width), h = static_cast<GLint>(slot->height);
    // Vulkan row 0 is the top; the frontend wants GL's bottom-left origin.
    glBlitFramebuffer(0, 0, w, h, 0, h, w, 0, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, static_cast<GLuint>(prev_read));
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, static_cast<GLuint>(prev_draw));
    if (scissor)
        glEnable(GL_SCISSOR_TEST);
}

void ReleaseGL() {
    State& s = S();
    for (auto& slot : s.slots)
        DestroySlotGL(slot);
    s.gl_failed = false;
}

} // namespace LibRetro::VkBridge
