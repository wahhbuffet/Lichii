// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#ifdef LICHII_NVN_DIRECT

#include <algorithm>
#include <mutex>

#include "common/logging.h"
#include "video_core/renderer_vulkan/vk_fsr4_upscaler.h"
#include "video_core/renderer_vulkan/vk_nvn_direct_upscale.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/vulkan_common/vulkan_device.h"
#ifdef EGLANTINE_STREAMLINE
#include "video_core/renderer_vulkan/vk_streamline_dlss.h"
#include "video_core/vulkan_common/streamline.h"
#endif

namespace Vulkan {
namespace {

bool HasStencil(VkFormat format) {
    return format == VK_FORMAT_D16_UNORM_S8_UINT || format == VK_FORMAT_D24_UNORM_S8_UINT ||
           format == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

VkImageSubresourceRange Range(const nvn_direct_upscale_image& image, VkImageAspectFlags aspect) {
    return {aspect, image.level, 1, image.layer, 1};
}

/// The image's size when it is larger than the render size (the scene in its top left), else 0.
VkExtent2D LargerSize(const nvn_direct_upscale_image& image, const nvn_direct_upscale_desc& d) {
    return image.width > d.render_w || image.height > d.render_h
               ? VkExtent2D{image.width, image.height}
               : VkExtent2D{};
}

} // Anonymous namespace

NvnDirectUpscale::NvnDirectUpscale(const Device& device_, Scheduler& scheduler_,
                                   MemoryAllocator& memory_allocator_)
    : device{device_}, scheduler{scheduler_}, memory_allocator{memory_allocator_} {}

NvnDirectUpscale::~NvnDirectUpscale() = default;

VkImageView NvnDirectUpscale::Upscale(void* context, VkCommandBuffer cmdbuf,
                                      const nvn_direct_upscale_desc* desc, const char** name) {
    return static_cast<NvnDirectUpscale*>(context)->Run(cmdbuf, *desc, name);
}

void NvnDirectUpscale::Record(std::function<void(vk::CommandBuffer)> command) {
    command(vk::CommandBuffer(recording, device.GetDispatchLoader()));
}

void NvnDirectUpscale::Finish() {
    // shortcut: waits for submitted work only; a replay command buffer recorded but not yet
    // submitted that used an old image is not covered (images are remade only on a size change).
    std::scoped_lock lock{scheduler.submit_mutex};
    void(device.GetLogical().WaitIdle());
}

VkImageView NvnDirectUpscale::Run(VkCommandBuffer cmdbuf, const nvn_direct_upscale_desc& d,
                                  const char** name) {
    recording = cmdbuf;
    const VkExtent2D render_size{d.render_w, d.render_h};
    const VkExtent2D upscale_size{d.upscale_w, d.upscale_h};
    const VkImageAspectFlags depth_aspects =
        VK_IMAGE_ASPECT_DEPTH_BIT | (HasStencil(d.depth.format) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
    VkImageView output{};
    try {
#ifdef EGLANTINE_STREAMLINE
        if ((d.allow & 1) && !dlss_why_logged && (!Streamline::IsDlssAvailable() ||
                                                  !Streamline::DlssWanted())) {
            dlss_why_logged = true;
            LOG_INFO(Render_Vulkan, "NVN direct: no NVIDIA DLSS: {}",
                     !Streamline::DlssWanted()
                         ? "the NVIDIA DLSS setting is off"
                         : "Streamline did not start (the log above says why)");
        }
        if (!output && (d.allow & 1) && Streamline::IsDlssAvailable() &&
            Streamline::DlssWanted()) {
            if (!dlss && !dlss_tried) {
                dlss_tried = true;
                try {
                    dlss = std::make_unique<StreamlineDlssUpscaler>(device, scheduler,
                                                                    memory_allocator, this);
                    LOG_INFO(Render_Vulkan, "NVN direct: NVIDIA DLSS for the game's DLSS");
                } catch (const vk::Exception& exception) {
                    LOG_WARNING(Render_Vulkan, "NVN direct: NVIDIA DLSS can't start ({})",
                                exception.what());
                }
            }
            const auto image = [](const nvn_direct_upscale_image& i, VkImageAspectFlags aspect,
                                  VkImageAspectFlags barrier_aspect) {
                return StreamlineDlssUpscaler::Image{i.view, i.image, i.format, Range(i, aspect),
                                                     barrier_aspect};
            };
            // Duskbloods (the one direct-mode game): linear HDR colour, reversed depth.
            const StreamlineDlssUpscaler::Inputs in{
                .color = image(d.color, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_COLOR_BIT),
                .depth = image(d.depth, VK_IMAGE_ASPECT_DEPTH_BIT, depth_aspects),
                .motion_vectors =
                    image(d.motion, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_COLOR_BIT),
                .render_size = render_size,
                .upscale_size = upscale_size,
                .jitter = {d.jitter[0], d.jitter[1]},
                .motion_vector_scale = {d.mv_scale[0], d.mv_scale[1]},
                .reset = d.reset != 0,
                .depth_inverted = true,
                .hdr = true,
                .depth_size = LargerSize(d.depth, d),
                .color_size = LargerSize(d.color, d),
                .motion_size = LargerSize(d.motion, d),
                .camera = std::nullopt,
            };
            // The recorder runs the evaluation at once: Failed() after Upscale is this frame's.
            if (dlss && !dlss->Failed() && dlss->Upscale(in) && !dlss->Failed()) {
                output = dlss->OutputView();
                *name = "NVIDIA DLSS";
            }
        }
#endif
        if (!output && (d.allow & 2) && Fsr4Upscaler::IsWanted(device)) {
            if (!fsr4 && !fsr4_tried) {
                fsr4_tried = true;
                try {
                    fsr4 = std::make_unique<Fsr4Upscaler>(device, scheduler, memory_allocator,
                                                          this);
                    LOG_INFO(Render_Vulkan, "NVN direct: AMD FSR 4 for the game's DLSS");
                } catch (const vk::Exception& exception) {
                    LOG_WARNING(Render_Vulkan, "NVN direct: AMD FSR 4 can't start ({})",
                                exception.what());
                }
            }
            const auto image = [](const nvn_direct_upscale_image& i, VkImageAspectFlags aspect,
                                  VkImageAspectFlags barrier_aspect) {
                return Fsr4Upscaler::Image{i.image, i.format, Range(i, aspect), barrier_aspect};
            };
            const auto now = std::chrono::steady_clock::now();
            const float frame_ms =
                last_fsr4.time_since_epoch().count() == 0
                    ? 16.6f
                    : std::clamp(
                          std::chrono::duration<float, std::milli>(now - last_fsr4).count(),
                          1.0f, 100.0f);
            last_fsr4 = now;
            // shortcut: no camera field of view from the game (1 rad assumed); FSR 4 uses it
            // with near/far for its depth heuristics.
            const Fsr4Upscaler::Inputs in{
                .color = image(d.color, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_COLOR_BIT),
                .depth = image(d.depth, VK_IMAGE_ASPECT_DEPTH_BIT, depth_aspects),
                .motion_vectors =
                    image(d.motion, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_COLOR_BIT),
                .reactive = std::nullopt,
                .render_size = render_size,
                .upscale_size = upscale_size,
                .frame_time_ms = frame_ms,
                .reset = d.reset != 0,
                .sharpen = false,
                .sharpness = 0.0f,
                .vertical_fov = 1.0f,
                .jitter = {d.jitter[0], d.jitter[1]},
                .motion_vector_scale = {d.mv_scale[0], d.mv_scale[1]},
                .hdr = true,
                .depth_inverted = true,
            };
            if (fsr4 && !fsr4->Failed() && fsr4->Upscale(in) && !fsr4->Failed()) {
                output = fsr4->OutputView();
                *name = "AMD FSR 4";
            }
        }
    } catch (const vk::Exception& exception) {
        LOG_ERROR(Render_Vulkan, "NVN direct: DLSS / FSR 4 failed ({}); using FSR 3.1",
                  exception.what());
        output = VK_NULL_HANDLE;
    }
    if (output) {
        // The replay's draw samples the output next (vka_dlss.c).
        const VkMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        };
        vk::CommandBuffer(cmdbuf, device.GetDispatchLoader())
            .PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, barrier);
    }
    recording = VK_NULL_HANDLE;
    return output;
}

} // namespace Vulkan

#endif
