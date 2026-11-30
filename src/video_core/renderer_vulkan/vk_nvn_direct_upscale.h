// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#ifdef LICHII_NVN_DIRECT

#include <chrono>
#include <memory>

#include "video_core/nvn_direct/nvn_direct.h"
#include "video_core/renderer_vulkan/vk_upscale_recorder.h"

namespace Vulkan {

class Device;
class Fsr4Upscaler;
class MemoryAllocator;
class Scheduler;
class StreamlineDlssUpscaler;

/// NVN2 direct mode: the replay's OP_DLSS through the normal renderer's NVIDIA DLSS (Streamline)
/// or AMD FSR 4 (nvn_direct_device::upscale). Both record straight into the replay's command
/// buffer, not through the Scheduler (it has one owner, the GPU thread: see NvnDirectAstc).
class NvnDirectUpscale final : public UpscaleRecorder {
public:
    explicit NvnDirectUpscale(const Device& device, Scheduler& scheduler,
                              MemoryAllocator& memory_allocator);
    ~NvnDirectUpscale() override;

    /// nvn_direct_device::upscale.
    static VkImageView Upscale(void* context, VkCommandBuffer cmdbuf,
                               const nvn_direct_upscale_desc* desc, const char** name);

    void Record(std::function<void(vk::CommandBuffer)> command) override;
    void Finish() override;
    /// The replay invalidates its own state after the call (vka_dlss.c).
    void InvalidateState() override {}

private:
    VkImageView Run(VkCommandBuffer cmdbuf, const nvn_direct_upscale_desc& desc,
                    const char** name);

    const Device& device;
    Scheduler& scheduler;
    MemoryAllocator& memory_allocator;
    VkCommandBuffer recording{}; ///< The replay's command buffer during Run
#ifdef EGLANTINE_STREAMLINE
    std::unique_ptr<StreamlineDlssUpscaler> dlss;
    bool dlss_tried{};
    bool dlss_why_logged{};
#endif
    std::unique_ptr<Fsr4Upscaler> fsr4;
    bool fsr4_tried{};
    std::chrono::steady_clock::time_point last_fsr4{};
};

} // namespace Vulkan

#endif
