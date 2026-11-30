// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <functional>

#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

/// Where an upscaler (DLSS, FSR 4) records its commands when not through Lichii's Scheduler:
/// NVN2 direct mode, whose replay has command buffers of its own (vk_nvn_direct_upscale.cpp).
class UpscaleRecorder {
public:
    virtual ~UpscaleRecorder() = default;
    /// Records outside any render pass.
    virtual void Record(std::function<void(vk::CommandBuffer)> command) = 0;
    /// Waits until the GPU is done with everything recorded so far.
    virtual void Finish() = 0;
    /// The recorded commands replaced the bound pipeline, descriptors and push constants.
    virtual void InvalidateState() = 0;
};

} // namespace Vulkan
