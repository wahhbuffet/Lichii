// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <iterator>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#ifdef _WIN32
// [longframe]: thread CPU times, process page faults, thread snapshots and names.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <tlhelp32.h>
#include <psapi.h>
#include <intrin.h>
#endif
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "common/logging.h"
#include "common/memory_detect.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/device_memory.h"
#include "core/hle/kernel/k_hardware_timer.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/nx2_thread_stats.h"
#include "core/hle/kernel/svc.h"
#include "core/arm/debug.h"
#include "core/arm/symbols.h"
#include "core/hle/kernel/k_process.h"
#include "core/memory.h"
#include "core/nvn_direct_choice.h"
#include "core/nvn_hook.h"
#include "core/hle/service/nx2_image_layout.h"
#include "core/hle/service/nx2_native_image_lookup.h"
#include "core/hle/service/nx2_present.h"
#include "video_core/framebuffer_config.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/A64/config.h"
#ifdef LICHII_NVN_DIRECT
#include "video_core/nvn_direct/nvn_direct.h"
#endif

namespace Core::NvnHook {
namespace {

using Dynarmic::A64::BlockEntryHook;

constexpr u32 MaxSlots = 4096;
/// What the game gets for nvnDeviceGetProcAddress (not exported: games get it from
/// nvnBootstrapLoader): a lookup like nvnBootstrapLoader's.
constexpr u32 LookupSlot = 0;
/// Where a guest call the hook makes after an NVN call returns (CallGuest).
constexpr u32 GuestCallReturnSlot = 1;
constexpr u32 FirstNameSlot = 2;

struct Slot {
    /// The front end's slot (-1: no implementation, the stub answers 0) and whether the call
    /// leaves the JIT first (it may block: HaltedCallSvc).
    s32 front = -1;
    bool halts{};
};

/// The calls that may block. They run from the kernel (RunHaltedCall), not inside the JIT's
/// callback: a kernel wait or signal there would switch fibers under a live Jit::Run.
constexpr std::array HaltingCalls{
    std::string_view{"nvnQueueSubmitCommands"}, std::string_view{"nvnQueuePresentTexture"},
    std::string_view{"nvnQueueFinish"},         std::string_view{"nvnSyncWait"},
    std::string_view{"nvnWindowAcquireTexture"}, std::string_view{"nvnQueueAcquireTexture"},
    std::string_view{"nvnMemoryPoolFinalize"},  std::string_view{"nvnTextureReadTexels"},
    std::string_view{"nvnTextureReadTexelsStrided"},
};

/// A direct present in the layer's frame history (ListFrameHistory): its frame number (the
/// numbering of GetLatestFrameNumber, from 1) and its guest ticks when the game queued it and when
/// it was shown (0 while it is not yet).
struct PresentedFrame {
    u64 number{};
    u64 queued_tick{};
    u64 shown_tick{};
};

/// How many presents nn::vi's layer history keeps: the SDK's ListFrameHistory answers this for a
/// null buffer.
constexpr size_t FrameHistorySize = 8;

struct State {
    u64 program_id{}; ///< DirectProgramId()
    std::map<u64, std::string> modules; ///< by base
    bool replay_started{};
    bool direct_ready{}; ///< nvn_direct_init ran
    bool first_image{};
    std::atomic<u64> halted_calls{};
    std::optional<Service::Nx2PresentBookkeeping> present;
    u64 presents{};

    Kernel::KProcess* process{};
    /// Lichii's guest memory (its memfd and backing views, for the replay's pool imports)
    Common::HostMemory* host_memory{};
    u64 synthetic_base{};
    /// nvnBootstrapLoader, every module's export: Luigi's Mansion 3 (Switch 1) exports it from a
    /// subsdk (nnSdkEn) and from nnSdk.
    std::vector<u64> bootstrap_entries;
    int sdk_major{-1}; ///< NintendoSDK major of the game's sdk (-1 unknown)
    u64 private0_address{};
    u64 private0_size{};

    std::array<Slot, MaxSlots> slots{};
    std::array<std::atomic<u64>, MaxSlots> stub_calls{};
    std::atomic<u32> slot_count{FirstNameSlot};

    std::mutex mutex; ///< slots' creation, lookups
    std::unordered_map<std::string, u32> slot_by_name;

    /// nn::vi::ListFrameHistory and nn::vi::GetLatestFrameNumber in the game's SDK (0: none),
    /// answered from the direct presents (ListFrameHistory, GetLatestFrameNumber)
    u64 list_frame_history{};
    u64 get_latest_frame_number{};
    std::mutex frames_mutex;
    std::array<PresentedFrame, FrameHistorySize> frames{}; ///< by number % FrameHistorySize
    u64 latest_frame{};
    bool frame_history_logged{};
};

/// EDEN_NX2_NVN_DIRECT=0/1 overrides the nvn_direct_renderer setting for a launch.
std::optional<bool> DirectOverride() {
    const char* const value = std::getenv("EDEN_NX2_NVN_DIRECT");
    if (value == nullptr || (std::strcmp(value, "0") != 0 && std::strcmp(value, "1") != 0)) {
        return std::nullopt;
    }
    return value[0] == '1';
}

/// Whether this boot asks for the direct renderer (it may still fall back: Install).
bool DirectAsked() {
    return DirectOverride().value_or(Settings::values.nvn_direct_renderer.GetValue());
}

/// The boot's state, from Install to Uninstall (none unless the boot runs the direct renderer).
std::unique_ptr<State> g_state;
/// The direct renderer failed to start on the device in this process (DirectFailed).
bool g_replay_failed{};
bool g_not_reset{}; ///< an earlier boot's direct renderer state could not be reset (Uninstall)
bool g_relaunched{}; ///< this process was started for a game by a relaunch (MarkRelaunched)
RendererChoice g_choice{RendererChoice::SettingOff};

State* Get() {
    return g_state.get();
}

u64 SyntheticAddress(const State& state, u32 slot) {
    return state.synthetic_base + u64{slot} * 4;
}

bool IsBootstrap(const State& state, u64 address) {
    return std::ranges::find(state.bootstrap_entries, address) != state.bootstrap_entries.end();
}

BlockEntryHook HookOf(u64 pc) {
    const State* const state_pointer = Get();
    if (state_pointer == nullptr) {
        return BlockEntryHook::None;
    }
    const State& state = *state_pointer;
    if (IsBootstrap(state, pc)) {
        // nvnBootstrapLoader is answered here and the driver's never runs.
        return BlockEntryHook::Thunk;
    }
    if (pc != 0 && (pc == state.list_frame_history || pc == state.get_latest_frame_number)) {
        return BlockEntryHook::Thunk;
    }
    if (pc >= state.synthetic_base && (pc & 3) == 0 && state.synthetic_base != 0 &&
        (pc - state.synthetic_base) / 4 < state.slot_count.load(std::memory_order_acquire)) {
        return BlockEntryHook::Thunk;
    }
    return BlockEntryHook::None;
}

/// The game's inline NVN encoding stays off: its commands come through the proc table (the driver
/// sets nvnPrivate0 to 1 only once its lookup ran, which it never does now; written at each lookup).
void ClearPrivate0(const State& state, Core::Memory::Memory& memory) {
    if (state.private0_address == 0) {
        return;
    }
    switch (state.private0_size) {
    case 1:
        memory.Write8(state.private0_address, 0);
        break;
    case 2:
        memory.Write16(state.private0_address, 0);
        break;
    case 8:
        memory.Write64(state.private0_address, 0);
        break;
    default:
        memory.Write32(state.private0_address, 0);
        break;
    }
}

/// The NintendoSDK major [begin, end) was built with, from its version string
/// ("NintendoSdk_nnSdk-7_3_2-Release", a variant name such as "Generic_" may precede the version):
/// -1 when it has none. Read as upstream's loader.c dm_sdk_major does, but a prerelease SDK 0.x
/// (Breath of the Wild 1.6.0: "nnSdk-0_12_14") is 0, not unknown.
int SdkMajor(Core::Memory::Memory& memory, u64 begin, u64 end) {
    constexpr std::string_view Tag{"_nnSdk-"};
    constexpr std::string_view Sdk{"nintendosdk"};
    std::string bytes;
    for (u64 address = begin; address < end; address += Core::Memory::LICHII_PAGESIZE) {
        const u8* const page = memory.GetPointerSilent(Common::ProcessAddress{address});
        if (page == nullptr) {
            break;
        }
        bytes.append(reinterpret_cast<const char*>(page), Core::Memory::LICHII_PAGESIZE);
    }
    for (size_t at = bytes.find(Tag); at != std::string::npos; at = bytes.find(Tag, at + 1)) {
        if (at < Sdk.size() ||
            !std::ranges::equal(std::string_view{bytes}.substr(at - Sdk.size(), Sdk.size()), Sdk,
                                [](char a, char b) { return std::tolower(a) == b; })) {
            continue;
        }
        size_t version = at + Tag.size();
        while (version < bytes.size() && std::isalpha(static_cast<unsigned char>(bytes[version]))) {
            ++version;
        }
        if (version > at + Tag.size() && version < bytes.size() && bytes[version] == '_') {
            ++version;
        }
        if (version < bytes.size() && std::isdigit(static_cast<unsigned char>(bytes[version]))) {
            return std::atoi(bytes.c_str() + version);
        }
    }
    return -1;
}

bool ReadGuest(Core::Memory::Memory& memory, u64 address, void* out, size_t size) {
    auto* bytes = static_cast<u8*>(out);
    while (size != 0) {
        const size_t chunk = std::min<size_t>(size, 0x1000 - (address & 0xfff));
        const u8* const pointer = memory.GetPointerSilent(Common::ProcessAddress{address});
        if (pointer == nullptr) {
            return false;
        }
        std::memcpy(bytes, pointer, chunk);
        bytes += chunk;
        address += chunk;
        size -= chunk;
    }
    return true;
}

#ifdef LICHII_NVN_DIRECT
/// The answers of NVN2's own nvnDeviceGetInteger that are constants in its code, given to the front
/// end as device integers (dm_sdk_nvn2_item), read from the module at `base` that holds the driver
/// as upstream's loader.c nvn2_find_switch reads them. Its API and GPU code versions move with the
/// SDK and games check them: Ocarina of Time (SDK 22.2.8) requires API 231.40 (main+0x346c118)
/// and otherwise makes no graphics system. The driver's switch over the items loads w0 with the
/// major first, then jumps through a byte table: mov w0, #231 / adr (the cases) / adrp + add (the
/// table) / ldrb / br, with cmp wN, #<last item> before it; a constant case is mov w0, #v; b.
/// Returns how many items it found.
u32 ReadNvn2Constants(Kernel::KProcess& process, u64 base) {
    Kernel::KMemoryInfo info{};
    Kernel::Svc::PageInfo page{};
    if (process.GetPageTable()
            .QueryInfo(std::addressof(info), std::addressof(page), base)
            .IsError()) {
        return 0;
    }
    const u64 text_end = info.GetSvcMemoryInfo().base_address + info.GetSvcMemoryInfo().size;
    const u64 end = GetInteger(Core::GetModuleEnd(&process, base)) + 1;
    std::vector<u32> words((end - base) / 4);
    if (text_end <= base || !ReadGuest(process.GetMemory(), base, words.data(), words.size() * 4)) {
        return 0;
    }
    const auto* const bytes = reinterpret_cast<const u8*>(words.data());
    const s64 text_size = static_cast<s64>(text_end - base);
    const s64 size = static_cast<s64>(words.size() * 4);
    // adr and adrp's signed 21-bit immediate
    const auto immediate = [](u32 word) {
        const s64 value = ((word >> 3) & 0x1ffffc) | ((word >> 29) & 3);
        return (value & 0x100000) != 0 ? value - 0x200000 : value;
    };
    for (s64 p = 8; p + 9 < text_size / 4; ++p) {
        if (words[p] != 0x52801ce0) { // mov w0, #231
            continue;
        }
        s64 table = -1, cases = -1, last = -1;
        bool ldrb = false, br = false;
        for (s64 q = p - 8; q <= p + 8; ++q) {
            const u32 word = words[q];
            if ((word & 0xffc0001f) == 0x7100001f) { // cmp wN, #imm
                last = (word >> 10) & 0xfff;
            } else if ((word & 0x9f000000) == 0x90000000 &&
                       (words[q + 1] & 0xffc00000) == 0x91000000) { // adrp + add
                table = ((q * 4) & ~s64{0xfff}) + immediate(word) * 4096 +
                        ((words[q + 1] >> 10) & 0xfff);
            } else if ((word & 0x9f000000) == 0x10000000) { // adr
                cases = q * 4 + immediate(word);
            } else if ((word & 0xffe0fc00) == 0x38606800) { // ldrb wK, [xT, xI]
                ldrb = true;
            } else if ((word & 0xfffffc1f) == 0xd61f0000) { // br
                br = true;
            }
        }
        if (last <= 1 || !ldrb || !br || table < text_size || table + last >= size || cases < 0 ||
            cases % 4 != 0 || cases + 255 * 4 + 8 > text_size) {
            continue;
        }
        u32 found = 0;
        for (s64 item = 0; item <= last; ++item) {
            const s64 at = cases / 4 + bytes[table + item];
            if ((words[at] & 0xffe0001f) == 0x52800000 &&     // mov w0, #imm16
                (words[at + 1] & 0xfc000000) == 0x14000000) { // b
                nvn_direct_set_device_integer(static_cast<unsigned>(item),
                                              static_cast<int>((words[at] >> 5) & 0xffff));
                ++found;
            }
        }
        return found;
    }
    return 0;
}
#endif

/// At Install: a slot per name the front end knows (upstream's names.txt) and, for NVN2, the
/// device integers that are constants in the driver's code.
void InstallDirect(State& state) {
#ifdef LICHII_NVN_DIRECT
    for (int front = 0; front < nvn_direct_name_count(); ++front) {
        const std::string name = nvn_direct_name(front);
        const u32 slot = state.slot_count.load(std::memory_order_relaxed);
        state.slots[slot] = {.front = front,
                             .halts = std::ranges::find(HaltingCalls, name) != HaltingCalls.end()};
        if (state.slots[slot].halts && nvn_direct_float_args(front)) {
            LOG_CRITICAL(Core, "NVN direct: {} takes floats, which a halted call loses", name);
        }
        state.slot_by_name.emplace(name, slot);
        state.slot_count.store(slot + 1, std::memory_order_release);
    }
    // NVN2 is compiled into the module that exports nvnBootstrapLoader.
    u32 constants = 0;
    if (state.process->IsSwitch2()) {
        for (const u64 entry : state.bootstrap_entries) {
            constants = ReadNvn2Constants(*state.process,
                                          std::prev(state.modules.upper_bound(entry))->first);
            if (constants != 0) {
                break;
            }
        }
        if (constants == 0) {
            LOG_WARNING(Core, "NVN direct: NVN2's nvnDeviceGetInteger switch is not in the game's "
                              "driver: the device answers the newest versions known");
        }
    }
    LOG_INFO(Core,
             "NVN direct: the game's NVN driver is replaced: {} names in the front end, {} device "
             "integers from its code",
             state.slot_count.load() - FirstNameSlot, constants);
#endif
}

#ifdef LICHII_NVN_DIRECT
/// Direct mode: the slot answering `name` (a stub slot for a name the front end lacks).
u32 DirectSlotOf(State& state, const std::string& name) {
    if (name == "nvnDeviceGetProcAddress") {
        return LookupSlot;
    }
    if (const auto it = state.slot_by_name.find(name); it != state.slot_by_name.end()) {
        return it->second;
    }
    const u32 slot = state.slot_count.load(std::memory_order_relaxed);
    if (slot == MaxSlots) {
        return MaxSlots;
    }
    state.slots[slot] = {};
    state.slot_by_name.emplace(name, slot);
    state.slot_count.store(slot + 1, std::memory_order_release);
    LOG_WARNING(Core, "NVN direct: the game asks for {}, which the front end lacks: a stub", name);
    return slot;
}

/// nvn_direct_memory.map_view: the pages behind guest [address, address + size)
/// mapped once more at a range of their own, for the replay to import: each run of pages that lie
/// one after the other in the backing memory is one mapping of it (HostMemory::MapBackingView);
/// pages the guest has not mapped are zero pages of the view.
void* MapPoolView(void* context, u64 address, u64 size, u64* unmapped) {
    State& state = *static_cast<State*>(context);
    auto& memory = state.process->GetMemory();
    const u8* const backing_base = state.host_memory->BackingBasePointer();
    constexpr u64 PageSize = Core::Memory::LICHII_PAGESIZE;
    std::vector<Common::HostMemory::BackingRun> runs;
    for (u64 offset = 0; offset < size; offset += PageSize) {
        const u8* const backing = memory.GetPointerSilent(address + offset);
        if (backing == nullptr) {
            *unmapped += PageSize;
            continue;
        }
        if (backing < backing_base ||
            static_cast<size_t>(backing - backing_base) >= state.host_memory->BackingSize()) {
            LOG_ERROR(Core, "NVN direct: view of guest {:#x}+{:#x}: page {:#x} is outside the "
                      "backing memory", address, size, address + offset);
            return nullptr;
        }
        const size_t host_offset = static_cast<size_t>(backing - backing_base);
        if (!runs.empty() && runs.back().view_offset + runs.back().length == offset &&
            runs.back().host_offset + runs.back().length == host_offset) {
            runs.back().length += PageSize;
            continue;
        }
        runs.push_back({.view_offset = offset, .host_offset = host_offset, .length = PageSize});
    }
    u8* const view = state.host_memory->MapBackingView(size, runs);
    if (view == nullptr) {
        LOG_ERROR(Core, "NVN direct: no view of guest {:#x}+{:#x} ({} runs)", address, size,
                  runs.size());
    }
    return view;
}

/// nvn_direct_memory.unmap_view: takes down a view MapPoolView made.
void UnmapPoolView(void* context, void* view, u64 size) {
    static_cast<State*>(context)->host_memory->UnmapBackingView(static_cast<u8*>(view), size);
}

/// nvn_direct_memory.track_pages: arms or disarms the write tracking of pool pages by guest
/// address: rasterizer-cached pages, which stay readable in direct mode (Core::Memory); a write
/// to one reaches OnDirectCpuWrite. The pools stay out of the SMMU: with them mapped there MKW
/// stalls.
int TrackPages(void* context, u64 address, u64 size, int armed) {
    return static_cast<State*>(context)->process->GetMemory().RasterizerMarkRegionCached(
        address, size, armed != 0);
}

/// nvn_direct_memory.backing: the backing memory of a guest page (never write-protected).
void* Backing(void* context, u64 address) {
    State& state = *static_cast<State*>(context);
    return state.process->GetMemory().GetPointerSilent(address);
}

/// nvn_direct_memory's native_image: nx2:gsv's images.
int NativeImage(void*, u64 handle, u64* address, u64* size) {
    auto& lookup = Service::g_nx2_native_image_lookup;
    std::scoped_lock lock{lookup.mutex};
    if (!lookup.range || handle > UINT32_MAX) {
        return 0;
    }
    const auto range = lookup.range(static_cast<u32>(handle));
    if (!range) {
        return 0;
    }
    *address = range->first;
    *size = range->second;
    return 1;
}

#ifdef _WIN32
/// nvn_direct_memory's alias calls: HostMemory's alias regions.
void* AliasReserve(void* context, u64 size) {
    return static_cast<State*>(context)->host_memory->ReserveAliasRegion(size);
}
int AliasMap(void* context, void* address, u64 backing_offset, u64 size) {
    return static_cast<State*>(context)->host_memory->MapAlias(static_cast<u8*>(address),
                                                               backing_offset, size);
}
void AliasUnmap(void* context, void* address, u64 size) {
    static_cast<State*>(context)->host_memory->UnmapAlias(static_cast<u8*>(address), size);
}
void AliasRelease(void* context, void* region) {
    static_cast<State*>(context)->host_memory->ReleaseAliasRegion(static_cast<u8*>(region));
}
#endif

/// The guest's x0-x7 and the low halves of v0-v7.
/// DM_NVN_ARGS_ALL=1 (live, read every present; default off): read all of x0-x7 and v0-v7 for every NVN call, as before
/// nvn_direct_arg_regs (A/B of the cost: ~181k calls a frame, each register a call into the JIT).
std::atomic<bool> g_args_all{};
extern "C" int vka_env_str(const char* key, char* out, size_t n);

/// The guest's argument registers an NVN function takes (nx of x0-x7, nv of v0-v7); the rest stay 0.
void ReadArguments(Dynarmic::A64::Jit& jit, std::array<u64, 8>& x, std::array<u64, 8>& v, int nx, int nv) {
    if (g_args_all.load(std::memory_order_relaxed)) nx = nv = 8;
    for (int i = 0; i < nx; ++i) x[i] = jit.GetRegister(i);
    for (int i = 0; i < nv; ++i) v[i] = jit.GetVector(i)[0];
}

/// The slot of a call that halted the JIT (HaltedCallSvc), on the host thread that runs it: the
/// kernel runs it (RunHaltedCall) right after the JIT returns, on the same host thread.
thread_local u32 t_halted_slot = MaxSlots;
thread_local u64 t_halted_lr = 0;

/// nn::vi::ListFrameHistory(FrameInfo* out, int count, const Layer*) of the game's SDK, answered
/// from the direct presents (port of seedds/nxnative's dm/gfx/hle_vi.c). The SDK's version reads
/// the history its layer's native window keeps as the NVN driver presents to it, which a replaced
/// driver never does: Unreal's Switch RHI (Orbitals' Viewport Thread, main+0x1540460) learns its
/// flips only from it, so with no frames listed its frame-end sync waited for ever right after the
/// Unreal logo. A 40-byte FrameInfo per present, newest first: status (2 shown, 1 queued), frame
/// number, queued tick and shown tick twice. A null buffer asks for the history's size.
int ListFrameHistory(State& state, Core::Memory::Memory& memory, u64 out, s32 count) {
    if (out == 0 || count <= 0) {
        return static_cast<int>(FrameHistorySize);
    }
    std::array<std::array<u64, 5>, FrameHistorySize> infos{};
    int listed = 0;
    {
        std::scoped_lock lock{state.frames_mutex};
        for (u64 number = state.latest_frame;
             number > 0 && state.latest_frame - number < FrameHistorySize && listed < count;
             --number) {
            const PresentedFrame& frame = state.frames[number % FrameHistorySize];
            if (frame.number != number) {
                continue;
            }
            infos[listed++] = {frame.shown_tick != 0 ? 2U : 1U, number, frame.queued_tick,
                               frame.shown_tick, frame.shown_tick};
        }
        if (listed != 0 && !std::exchange(state.frame_history_logged, true)) {
            LOG_INFO(Core, "NVN direct: nn::vi::ListFrameHistory answered from the direct "
                           "presents ({} of the last {}, up to frame {})",
                     listed, FrameHistorySize, state.latest_frame);
        }
    }
    memory.WriteBlock(out, infos.data(), listed * sizeof(infos[0]));
    return listed;
}

/// nn::vi::GetLatestFrameNumber(u64* out, const Layer*): the frames presented so far, numbered as
/// ListFrameHistory lists them.
void GetLatestFrameNumber(State& state, Core::Memory::Memory& memory, u64 out) {
    u64 latest;
    {
        std::scoped_lock lock{state.frames_mutex};
        latest = state.latest_frame;
    }
    memory.Write64(out, latest);
}

/// Runs the guest call an NVN call owes the game (nvn_direct_guest_call_take) as the call returns:
/// the JIT goes on at the guest function, on the calling guest thread, with the call's x0 and the
/// return address (lr) its caller expects pushed on the guest's stack, and returns to
/// GuestCallReturnSlot, which pops them and returns to the caller as the NVN call would have. The
/// guest function may make NVN calls and block like any guest code. The caller sees the call's
/// x0 but not its v0: the calls that owe one (command recording) return no float.
void CallGuest(State& state, Dynarmic::A64::Jit& jit, Core::Memory::Memory& memory,
               const nvn_direct_guest_call& call, u64 result, u64 lr) {
    const u64 sp = jit.GetSP() - 16;
    memory.Write64(sp, result);
    memory.Write64(sp + 8, lr);
    jit.SetSP(sp);
    for (size_t i = 0; i < std::size(call.x); ++i) {
        jit.SetRegister(i, call.x[i]);
    }
    jit.SetRegister(30, SyntheticAddress(state, GuestCallReturnSlot));
    jit.SetRegister(16, call.function);
}

/// GuestCallReturnSlot: the guest function CallGuest ran returned.
void ReturnFromGuestCall(Dynarmic::A64::Jit& jit, Core::Memory::Memory& memory) {
    const u64 sp = jit.GetSP();
    const u64 lr = memory.Read64(sp + 8);
    jit.SetRegister(0, memory.Read64(sp));
    jit.SetSP(sp + 16);
    jit.SetRegister(30, lr);
    jit.SetRegister(16, lr);
}

/// DM_NVN_GAMEWAIT=1 (diagnostics): where the presenting thread's frame goes, every 300 presents:
/// NVN calls run from the JIT (all threads), halted calls and their waits by kind, and the
/// present's waits (the replay worker's fill, the previous composite, the vblank pacing).
struct GameWait {
    enum Kind { Sync, Finish, Acquire, Other, Kinds };
    bool on = [] { const char* e = std::getenv("DM_NVN_GAMEWAIT"); return e && *e == '1'; }();
    std::atomic<u64> call_ns{}, calls{}, halt_ns[Kinds]{}, block_ns[Kinds]{}, halts[Kinds]{};
    u64 take_ns{}, composite_ns{}, pace_ns{}, first_ns{};
    static u64 Now() {
        return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now().time_since_epoch())
                                    .count());
    }
    static Kind KindOf(std::string_view name) {
        return name == "nvnSyncWait"      ? Sync
               : name == "nvnQueueFinish" ? Finish
               : name == "nvnWindowAcquireTexture" || name == "nvnQueueAcquireTexture" ? Acquire
                                                                                     : Other;
    }
    void Log(u64 present) {
        const u64 now = Now();
        if (!first_ns || present % 300 != 0) {
            if (!first_ns) first_ns = now;
            return;
        }
        const double n = 300.0, ms = 1e6 * n;
        auto x = [](std::atomic<u64>& a) { return a.exchange(0, std::memory_order_relaxed); };
        const u64 c = x(calls), cn = x(call_ns);
        static constexpr const char* names[Kinds]{"sync wait", "queue finish", "acquire",
                                                  "other (submit, present...)"};
        std::string halted;
        for (int k = 0; k < Kinds; ++k) {
            const u64 h = x(halts[k]), hn = x(halt_ns[k]), bn = x(block_ns[k]);
            halted += fmt::format("; {} {:.1f}/frame {:.2f} ms (blocked {:.2f})", names[k], h / n,
                                  hn / ms, bn / ms);
        }
        LOG_INFO(Core,
                 "NVN direct: game wait up to present {}: {:.2f} ms a frame; NVN calls from the "
                 "JIT {:.0f}/frame {:.2f} ms (all threads){}; present: fill wait {:.2f}, composite "
                 "wait {:.2f}, pacing {:.2f} ms",
                 present, (now - first_ns) / ms, c / n, cn / ms, halted, take_ns / ms,
                 composite_ns / ms, pace_ns / ms);
        take_ns = composite_ns = pace_ns = 0;
        first_ns = now;
    }
};
GameWait g_game_wait;
/// DM_NVN_CALLDIFF=1 (default off, needs DM_VK_PRESENT_STATS=1): NVN calls counted per slot, so a [longframe] line names the
/// functions whose call counts differ from the present before.
const bool g_calldiff = [] { const char* e = std::getenv("DM_NVN_CALLDIFF"); return e && *e == '1'; }();
/// DM_NVN_FTRACE=1 (default off): one [ftrace] line every present: its interval, the present path's fill / composite / pacing waits (a few clock
/// reads a present, unlike DM_NVN_GAMEWAIT's per call) and, with EDEN_NX2_GUEST_THREAD_STATS=1, the guest threads' times (worktrace_corr.py).
const bool g_ftrace = [] { const char* e = std::getenv("DM_NVN_FTRACE"); return e && *e == '1'; }();
std::array<std::atomic<u32>, MaxSlots> g_calldiff_n{};
std::array<std::atomic<u64>, MaxSlots> g_calldiff_halt_ns{}; ///< RunHaltedCall's wall ns per slot (the present's own PresentDirect left out)
std::atomic<u64> g_calldiff_present_ns{}; ///< PresentDirect's
extern "C" void nvn_dirty_stats(uint64_t* faults, uint64_t* preps);
extern "C" void nvn_dirty_times(uint64_t* written_ns, uint64_t* protect_ns, uint64_t* track_ns);
#ifdef _WIN32
/// DM_NVN_CALLDIFF: first-chance access violations (every handler's, counted before them), by 1 GiB of the address and of the code.
struct AvCount {
    static constexpr int N = 64;
    std::array<std::atomic<u64>, N> key{}, n{}; // key: (data GiB << 24 | code GiB) + 1
    std::atomic<u64> total{}, writes{}, lost{};
    static LONG CALLBACK Handler(EXCEPTION_POINTERS* e) {
        if (e->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION) return EXCEPTION_CONTINUE_SEARCH;
        AvCount& c = Get();
        c.total.fetch_add(1, std::memory_order_relaxed);
        if (e->ExceptionRecord->ExceptionInformation[0] == 1) c.writes.fetch_add(1, std::memory_order_relaxed);
        const u64 k = ((e->ExceptionRecord->ExceptionInformation[1] >> 30) << 24 | (u64(e->ContextRecord->Rip) >> 30 & 0xFFFFFF)) + 1;
        for (int i = 0; i < N; ++i) {
            const int j = int((k * 0x9E3779B97F4A7C15ull >> 58) + i) % N;
            u64 cur = c.key[j].load(std::memory_order_relaxed);
            if (cur == 0 && c.key[j].compare_exchange_strong(cur, k)) cur = k;
            if (cur == k) { c.n[j].fetch_add(1, std::memory_order_relaxed); return EXCEPTION_CONTINUE_SEARCH; }
        }
        c.lost.fetch_add(1, std::memory_order_relaxed);
        return EXCEPTION_CONTINUE_SEARCH;
    }
    static AvCount& Get() { static AvCount c; return c; }
    std::array<u64, N> last{}; u64 last_total{}, last_writes{};
    /// Since the last call: the count, writes, and the 4 largest (data GiB, code GiB) buckets.
    std::string Delta() {
        std::vector<std::pair<u64, int>> d;
        for (int i = 0; i < N; ++i) { const u64 v = n[i].load(std::memory_order_relaxed); if (v != last[i]) d.emplace_back(v - last[i], i); last[i] = v; }
        std::sort(d.rbegin(), d.rend());
        const u64 t = total.load(), w = writes.load();
        std::string out = fmt::format("access violations {} ({} writes)", t - last_total, w - last_writes);
        last_total = t; last_writes = w;
        for (size_t i = 0; i < d.size() && i < 4; ++i) {
            const u64 k = key[d[i].second].load() - 1;
            out += fmt::format(", {} at data {:#x} code {:#x}", d[i].first, (k >> 24) << 30, (k & 0xFFFFFF) << 30);
        }
        return out;
    }
};
#endif

/// Direct mode's block entries. Returns whether the JIT halts for the call (HaltedCallSvc).
bool DirectEntry(State& state, u64 pc, Dynarmic::A64::Jit& jit, Core::Memory::Memory& memory) {
    const u64 lr = jit.GetRegister(30);
    if (pc == state.list_frame_history || pc == state.get_latest_frame_number) {
        if (pc == state.list_frame_history) {
            jit.SetRegister(0, static_cast<u64>(ListFrameHistory(
                                   state, memory, jit.GetRegister(0),
                                   static_cast<s32>(jit.GetRegister(1)))));
        } else {
            GetLatestFrameNumber(state, memory, jit.GetRegister(0));
            jit.SetRegister(0, 0); // ResultSuccess
        }
        jit.SetRegister(16, lr);
        return false;
    }
    const bool bootstrap = IsBootstrap(state, pc);
    const u32 slot = bootstrap ? MaxSlots : static_cast<u32>((pc - state.synthetic_base) / 4);
    if (bootstrap || slot == LookupSlot) {
        // nvnBootstrapLoader(name) or nvnDeviceGetProcAddress(device, name): the name's
        // synthetic address, without the driver.
        const std::string name = memory.ReadCString(jit.GetRegister(bootstrap ? 0 : 1), 128);
        std::scoped_lock lock{state.mutex};
        if (!state.direct_ready) {
            auto& page_table = state.process->GetPageTable();
            const nvn_direct_memory views{.map_view = MapPoolView,
                                          .unmap_view = UnmapPoolView,
                                          .track_pages = TrackPages,
                                          .backing = Backing,
                                          .native_image = NativeImage,
                                          .context = &state,
                                          .backing_fd = state.host_memory->BackingFd(),
                                          .backing_base = state.host_memory->BackingBasePointer(),
#ifdef _WIN32
                                          .alias_reserve = AliasReserve,
                                          .alias_map = AliasMap,
                                          .alias_unmap = AliasUnmap,
                                          .alias_release = AliasRelease,
#endif
            };
            nvn_direct_init(page_table.GetImpl().fastmem_arena,
                            u64{1} << page_table.GetAddressSpaceWidth(), &views,
                            state.process->IsSwitch2(), state.sdk_major);
            state.direct_ready = true;
        }
        const u32 found = DirectSlotOf(state, name);
        jit.SetRegister(0, found == MaxSlots ? 0 : SyntheticAddress(state, found));
        ClearPrivate0(state, memory);
        jit.SetRegister(16, lr);
        return false;
    }
    if (slot == GuestCallReturnSlot) {
        ReturnFromGuestCall(jit, memory);
        return false;
    }
    if (g_calldiff) g_calldiff_n[slot].fetch_add(1, std::memory_order_relaxed);
    const Slot& target = state.slots[slot];
    jit.SetRegister(16, lr);
    if (target.front < 0 || !nvn_direct_implemented(target.front)) {
        if (state.stub_calls[slot].fetch_add(1, std::memory_order_relaxed) == 0) {
            std::scoped_lock lock{state.mutex};
            for (const auto& [name, index] : state.slot_by_name) {
                if (index == slot) {
                    LOG_WARNING(Core, "NVN direct: {} has no implementation: answered 0", name);
                }
            }
        }
        jit.SetRegister(0, 0);
        return false;
    }
    if (target.halts) {
        t_halted_slot = slot;
        t_halted_lr = lr;
        return true;
    }
    std::array<u64, 8> x{}, v{};
    int nx, nv;
    nvn_direct_arg_regs(target.front, &nx, &nv);
    ReadArguments(jit, x, v, nx, nv);
    u64 v0 = 0;
    const u64 t0 = g_game_wait.on ? GameWait::Now() : 0;
    const u64 result = nvn_direct_call(target.front, x.data(), v.data(), jit.GetSP(), lr, &v0);
    jit.SetRegister(0, result);
    if (g_game_wait.on) {
        g_game_wait.call_ns.fetch_add(GameWait::Now() - t0, std::memory_order_relaxed);
        g_game_wait.calls.fetch_add(1, std::memory_order_relaxed);
    }
    if (nvn_direct_float_args(target.front)) {
        jit.SetVector(0, {v0, 0});
    }
    if (nvn_direct_guest_call call; nvn_direct_guest_call_take(&call)) {
        CallGuest(state, jit, memory, call, result, lr);
    }
    return false;
}
#endif

} // namespace

bool DirectMode() {
    return Get() != nullptr;
}

u64 DirectProgramId() {
    const State* const state = Get();
    return state != nullptr ? state->program_id : 0;
}

#ifdef _WIN32
std::array<std::atomic<HANDLE>, 8> g_core_host_threads{}; // DM_NVN_FTRACE: guest cores' host threads
#endif
void RegisterGuestCoreThread(std::size_t core) {
#ifdef _WIN32
    HANDLE h{};
    if (core < g_core_host_threads.size() &&
        DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &h, THREAD_QUERY_LIMITED_INFORMATION, FALSE, 0))
        g_core_host_threads[core].store(h);
#else
    (void)core;
#endif
}

void StopDirect() {
#ifdef LICHII_NVN_DIRECT
    if (const auto* state = Get(); state && state->replay_started) {
        nvn_direct_stop();
    }
#endif
}

void TraceStartup(std::string_view phase) {
#ifdef LICHII_NVN_DIRECT
    static const bool enabled = [] {
        const char* value = std::getenv("EDEN_NX2_NVN_STARTUP_TRACE");
        return value && std::strcmp(value, "1") == 0;
    }();
    if (!enabled || !DirectAsked()) {
        return;
    }
    const auto memory = Common::GetProcessMemoryUsage();
    const auto physical = Common::GetAvailablePhysicalMemory();
    constexpr auto mib = [](u64 bytes) { return bytes >> 20; };
    const auto commit_room = memory.system_commit_limit != 0
                                 ? fmt::to_string(mib(memory.system_commit_limit -
                                                      std::min(memory.system_commit,
                                                               memory.system_commit_limit)))
                                 : "unavailable";
#ifdef _WIN32
    constexpr auto process_counter = "private commit";
#else
    constexpr auto process_counter = "data size";
#endif
    LOG_INFO(Core,
             "NVN startup memory ({}): process {} {} MiB, working set {} MiB, "
             "system commit headroom {} MiB, available physical RAM {} MiB",
             phase, process_counter, memory.commit ? fmt::to_string(mib(memory.commit)) : "unavailable",
             memory.working_set ? fmt::to_string(mib(memory.working_set)) : "unavailable",
             commit_room, physical ? fmt::to_string(mib(physical)) : "unavailable");
#else
    (void)phase;
#endif
}

namespace {

/// The NVN driver's exports in the process's modules, the game's SDK and the synthetic
/// addresses' range.
void ScanModules(Core::System& system, Kernel::KProcess& process, State& state) {
    auto& memory = process.GetMemory();
    const auto modules = Core::FindModules(&process);
    for (const auto& [base, module] : modules) {
        state.modules.emplace(base, module);
        const auto symbols = Core::Symbols::GetSymbols(base, memory, true);
        const auto find = [&](std::string_view name) -> std::pair<u64, u64> {
            const auto it = symbols.find(name);
            if (it == symbols.end() || it->second.first == 0) {
                return {0, 0};
            }
            return {base + it->second.first, it->second.second};
        };
        if (const auto [address, size] = find("nvnBootstrapLoader"); address != 0) {
            state.bootstrap_entries.push_back(address);
            if (state.sdk_major < 0) {
                state.sdk_major =
                    SdkMajor(memory, base, GetInteger(Core::GetModuleEnd(&process, base)));
            }
            LOG_INFO(Core, "NVN hook: nvnBootstrapLoader in module {} at {:#x}: {:#x}", module,
                     base, address);
        }
        if (const auto [address, size] = find("nvnPrivate0"); address != 0) {
            state.private0_address = address;
            state.private0_size = size;
        }
        if (const auto [address, size] =
                find("_ZN2nn2vi16ListFrameHistoryEPNS0_9FrameInfoEiPKNS0_5LayerE");
            address != 0) {
            state.list_frame_history = address;
        }
        if (const auto [address, size] = find("_ZN2nn2vi20GetLatestFrameNumberEPmPKNS0_5LayerE");
            address != 0) {
            state.get_latest_frame_number = address;
        }
    }
    // Older SDKs ship the driver as a module of its own (Breath of the Wild 1.6.0: "nvn", which
    // exports nvnBootstrapLoader); the version string is then in nnSdk's module.
    for (auto it = modules.begin(); state.sdk_major < 0 && !state.bootstrap_entries.empty() &&
                                    it != modules.end();
         ++it) {
        state.sdk_major =
            SdkMajor(memory, it->first, GetInteger(Core::GetModuleEnd(&process, it->first)));
    }
    // The synthetic addresses: in the first unmapped range from 64 KiB that holds every slot.
    // Nothing is ever mapped executable there, and the JIT reads no guest code for them.
    auto& page_table = process.GetPageTable();
    for (u64 address = 0x10000;;) {
        Kernel::KMemoryInfo info{};
        Kernel::Svc::PageInfo page{};
        if (page_table.QueryInfo(std::addressof(info), std::addressof(page), address).IsError()) {
            break;
        }
        const auto svc = info.GetSvcMemoryInfo();
        const u64 end = svc.base_address + svc.size;
        if (svc.state == Kernel::Svc::MemoryState::Free && end - address >= u64{MaxSlots} * 4) {
            state.synthetic_base = address;
            break;
        }
        if (end <= address) {
            break;
        }
        address = end;
    }
    state.process = &process;
    state.host_memory = &system.DeviceMemory().buffer;
    state.program_id = process.GetProgramId();
}

} // namespace

void Install(Core::System& system, Kernel::KProcess& process) {
#ifdef LICHII_NVN_DIRECT
    constexpr bool built = true;
#else
    constexpr bool built = false;
#endif
    g_state.reset();
    const bool asked = DirectAsked();
    // The hook's block entries are A64 only (ArmDynarmic64): a 32-bit game gets no state.
    std::unique_ptr<State> state_owner =
        built && asked && process.Is64Bit() ? std::make_unique<State>() : nullptr;
    if (state_owner != nullptr) {
        ScanModules(system, process, *state_owner);
    }
    g_choice = ChooseRenderer({
        .built = built,
        .override_ = DirectOverride(),
        .setting = Settings::values.nvn_direct_renderer.GetValue(),
        .vulkan = Settings::values.renderer_backend.GetValue() == Settings::RendererBackend::Vulkan,
        .is_64bit = process.Is64Bit(),
        .has_nvn = state_owner != nullptr && !state_owner->bootstrap_entries.empty(),
        .fastmem = process.GetPageTable().GetImpl().fastmem_arena != nullptr,
        .replay_failed = g_replay_failed,
        .not_reset = g_not_reset,
    });
    if (state_owner == nullptr || !IsDirect(g_choice)) {
        if (built || IsFallback(g_choice)) {
            LOG_INFO(Core, "Renderer: GPU emulation ({})", Describe(g_choice));
        }
        return;
    }
    LOG_INFO(Core, "Renderer request: NVN direct renderer ({})", Describe(g_choice));
    State& state = *state_owner;
    // The Duskbloods: one Vulkan queue for every NVN queue (DM_VK_QUEUES=1) unless the variable is
    // set. With several, parts on the other queues read the VRAM vertex cache's new copies (made in
    // upload batches on the host queue) before they were filled: cloth flickered and scenery went
    // black for a frame (2026-11-30). Other games keep every queue (Mario Kart World's queues wait
    // for each other's events).
    if (state.program_id == 0x0400D1D02399A000ULL && std::getenv("DM_VK_QUEUES") == nullptr) {
#ifdef _WIN32
        _putenv_s("DM_VK_QUEUES", "1");
#else
        setenv("DM_VK_QUEUES", "1", 0);
#endif
        LOG_INFO(Core, "NVN direct renderer: one Vulkan queue for The Duskbloods (DM_VK_QUEUES=1)");
    }
    InstallDirect(state);
    LOG_INFO(Core,
             "NVN hook: {} nvnBootstrapLoader exports (SDK {}), nvnPrivate0 {:#x} ({} bytes), "
             "synthetic addresses from {:#x}",
             state.bootstrap_entries.size(), state.sdk_major, state.private0_address,
             state.private0_size, state.synthetic_base);
    g_state = std::move(state_owner);
}

void DirectStarted() {
    Get()->replay_started = true;
    LOG_INFO(Core, "Renderer: NVN direct renderer ({})", Describe(g_choice));
    TraceStartup("replay started");
}

void DirectFailed() {
    g_replay_failed = true;
    g_choice = RendererChoice::ReplayFailed;
    LOG_WARNING(Core, "Renderer: GPU emulation ({})", Describe(g_choice));
    TraceStartup("replay refused");
    // The game has not run yet: without a state its NVN driver runs, on GPU emulation.
    g_state.reset();
}

void Uninstall() {
    g_state.reset();
#ifdef LICHII_NVN_DIRECT
    // The front end and the replay as before the first boot (their threads were joined and their
    // objects destroyed with the renderer): the next boot starts them again. When they cannot be
    // reset, later boots fall back to GPU emulation.
    if (IsDirect(g_choice) && !nvn_direct_reset()) {
        g_not_reset = true;
    }
#endif
}

RendererChoice Choice() {
    return g_choice;
}

bool DirectRequested() {
#ifdef LICHII_NVN_DIRECT
    return DirectAsked() &&
           Settings::values.renderer_backend.GetValue() == Settings::RendererBackend::Vulkan;
#else
    return false;
#endif
}

void MarkRelaunched() {
    g_relaunched = true;
}

bool DirectNeedsFreshProcess() {
#ifdef LICHII_NVN_DIRECT
    return NeedsFreshProcess({
        .direct_asked = DirectAsked(),
        .vulkan = Settings::values.renderer_backend.GetValue() == Settings::RendererBackend::Vulkan,
        .replay_failed = g_replay_failed,
        .not_reset = g_not_reset,
        .relaunched = g_relaunched,
    });
#else
    return false;
#endif
}

Dynarmic::A64::BlockEntryHook (*BlockEntryHookFunction())(u64 pc) {
    // Asked for when the process's JIT is made, before Install decides: HookOf answers nothing
    // while the boot has no state.
    return DirectAsked() ? &HookOf : nullptr;
}

bool OnBlockEntry(u64 pc, Dynarmic::A64::Jit& jit, Core::Memory::Memory& memory,
                  Kernel::KProcess* process) {
    State& state = *Get();
    if (process != state.process) {
        return false;
    }
#ifdef LICHII_NVN_DIRECT
    return DirectEntry(state, pc, jit, memory);
#else
    return false;
#endif
}

#ifdef LICHII_NVN_DIRECT
extern "C" uint64_t nvn_direct_present_gaps(void);
namespace {
/// Lichii: DM_VK_PRESENT_STATS (or DM_NVN_GAMEWAIT): every 300 presents, the spread of the intervals between the frames handed to Lichii (min/max/stddev ms), the presents that
/// showed nothing new (the previous frame stays: shown twice) and the frames the take skipped (a ticket jumped).
#ifdef _WIN32
u64 Ft(const FILETIME& f) { return (u64{f.dwHighDateTime} << 32) | f.dwLowDateTime; } // 100 ns units
/// [longframe]: a hitch is over before anyone can look, so a low-priority thread keeps the last ~64
/// per-thread CPU samples (20 ms apart) and a hitch asks which threads were busy over its span.
struct ThreadSampler {
    struct Sample { u64 t_ns; std::unordered_map<DWORD, u64> cpu; };
    std::mutex m;
    std::array<Sample, 64> ring{};
    size_t head{}, count{};
    std::unordered_map<DWORD, std::string> names;
    ThreadSampler() { std::thread([this] { Run(); }).detach(); } // object is leaked (see Get): never dangles
    static ThreadSampler& Get() { static auto* s = new ThreadSampler; return *s; }
    void Run() {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
        std::unordered_map<DWORD, HANDLE> h; // cached handles, closed when the thread is gone
        for (;; Sleep(20)) {
            const HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            if (snap == INVALID_HANDLE_VALUE) continue;
            Sample s{GameWait::Now(), {}};
            THREADENTRY32 e{sizeof e};
            for (bool ok = Thread32First(snap, &e); ok; ok = Thread32Next(snap, &e)) {
                if (e.th32OwnerProcessID != GetCurrentProcessId()) continue;
                HANDLE& th = h[e.th32ThreadID];
                if (!th) {
                    th = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, e.th32ThreadID);
                    PWSTR w = nullptr;
                    if (th && SUCCEEDED(GetThreadDescription(th, &w)) && w) {
                        char buf[96]{};
                        WideCharToMultiByte(CP_UTF8, 0, w, -1, buf, sizeof buf - 1, nullptr, nullptr);
                        std::lock_guard l(m); names[e.th32ThreadID] = buf;
                    }
                    if (w) LocalFree(w);
                }
                FILETIME c, x, k, u;
                if (th && GetThreadTimes(th, &c, &x, &k, &u)) s.cpu[e.th32ThreadID] = Ft(k) + Ft(u);
            }
            CloseHandle(snap);
            for (auto it = h.begin(); it != h.end();) {
                if (s.cpu.count(it->first)) { ++it; continue; }
                if (it->second) CloseHandle(it->second);
                { std::lock_guard l(m); names.erase(it->first); }
                it = h.erase(it);
            }
            std::lock_guard l(m);
            ring[head] = std::move(s); head = (head + 1) % ring.size(); count = (std::min)(count + 1, ring.size());
        }
    }
    /// Top 5 threads by CPU ms over [t0, t1] (steady ns), from the samples that bracket it.
    std::string Top(u64 t0, u64 t1) {
        std::lock_guard l(m);
        const Sample *lo = nullptr, *hi = nullptr;
        for (size_t i = 0; i < count; ++i) { // oldest to newest
            const Sample& s = ring[(head + ring.size() - count + i) % ring.size()];
            if (s.t_ns <= t0 || !lo) lo = &s;
            if (!hi && s.t_ns >= t1) hi = &s;
        }
        if (!hi && count) hi = &ring[(head + ring.size() - 1) % ring.size()];
        std::vector<std::pair<u64, DWORD>> d;
        if (lo && hi && lo != hi)
            for (const auto& [tid, v] : hi->cpu) {
                const auto p = lo->cpu.find(tid);
                d.emplace_back(v - (p != lo->cpu.end() ? p->second : 0), tid);
            }
        std::sort(d.rbegin(), d.rend());
        std::string out;
        for (size_t i = 0; i < d.size() && i < 5; ++i)
            out += fmt::format("{}{} '{}' {:.1f} ms", i ? "; " : "", d[i].second, names[d[i].second], d[i].first / 1e4);
        return out.empty() ? "no samples" : out;
    }
};
#endif
struct ShowStats {
    std::chrono::steady_clock::time_point last{};
    double n{}, sum{}, sq{}, mn{1e9}, mx{};
    u64 repeats{}, base_gaps{};
    u64 idx{}, prev[4]{}, p_pf{}; // [longframe]: previous present's totals
    std::array<u32, MaxSlots> cd_tot{}, cd_prev{}, cd_seen{}; // DM_NVN_CALLDIFF: totals at the last present, that present's calls, presents with a call
    std::array<u64, MaxSlots> cd_htot{}, cd_hprev{}; u64 cd_ptot{}, cd_pprev{}; // DM_NVN_CALLDIFF: halted-call ns, as cd_tot / cd_prev
    u64 cd_flt{}, cd_wns{}; // DM_NVN_CALLDIFF: tracked-page faults and their handling ns at the last present
    void Shown() {
        const auto now = std::chrono::steady_clock::now();
        // [longframe]: DM_VK_HITCH_MS (default 100, 0 = off) is the interval that gets a line.
        static const double hitch_ms = [] { const char* e = std::getenv("DM_VK_HITCH_MS"); return e ? std::atof(e) : 100.0; }();
        // [longframe]: the cheap per-present reads; the NVN/wait buckets are only counted with DM_NVN_GAMEWAIT=1.
        const u64 cur[4]{g_game_wait.call_ns.load(std::memory_order_relaxed), g_game_wait.take_ns, g_game_wait.composite_ns, g_game_wait.pace_ns};
        u64 pf = 0;
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS pmc{sizeof pmc};
        if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) pf = pmc.PageFaultCount;
        // the sampler snapshots every system thread each 20 ms: only when DM_VK_HITCH_MS is set explicitly
        static const bool sampler = hitch_ms > 0 && std::getenv("DM_VK_HITCH_MS");
        if (sampler) ThreadSampler::Get(); // starts the sampler on the first present
#endif
        ++idx;
        if (last.time_since_epoch().count()) {
            const double ms = std::chrono::duration<double, std::milli>(now - last).count();
            n += 1; sum += ms; sq += ms * ms; mn = (std::min)(mn, ms); mx = (std::max)(mx, ms);
            if (hitch_ms > 0 && ms >= hitch_ms) { // [longframe]: where a long frame's time went
                std::string b = "buckets n/a"; // n/a when off or reset by GameWait::Log
                if (g_game_wait.on && cur[0] >= prev[0] && cur[1] >= prev[1] && cur[2] >= prev[2] && cur[3] >= prev[3]) {
                    const double d[4]{(cur[0] - prev[0]) / 1e6, (cur[1] - prev[1]) / 1e6, (cur[2] - prev[2]) / 1e6, (cur[3] - prev[3]) / 1e6};
                    b = fmt::format("NVN calls {:.1f}, fill {:.1f}, composite wait {:.1f}, pacing {:.1f}, rest {:.1f} ms", d[0], d[1], d[2], d[3], ms - d[0] - d[1] - d[2] - d[3]);
                }
                std::string host;
#ifdef _WIN32
                host = fmt::format("; page faults {}", pf - p_pf); // no per-thread CPU: the guest thread moves between host threads
#endif
                LOG_INFO(Core, "[longframe] present {} interval {:.1f} ms: {}{}", idx, ms, b, host);
                if (g_calldiff) LOG_INFO(Core, "[longframe] calls vs the present before: {}", CallDiff());
#ifdef _WIN32
                const auto ns = [](auto t) { return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count()); };
                if (sampler) LOG_INFO(Core, "[longframe] threads: {}", ThreadSampler::Get().Top(ns(last), ns(now)));
#endif
            } else if (g_calldiff && idx % 32 == 16) { // a baseline: ordinary presents' lines (two a 64-present cycle: one is off a spike)
                LOG_INFO(Core, "[normalframe] present {} interval {:.1f} ms; page faults {}; calls vs the present before: {}", idx, ms, pf - p_pf, CallDiff());
            }
        }
        if (g_calldiff)
            for (u32 i = 0; i < MaxSlots; ++i) {
                const u32 t = g_calldiff_n[i].load(std::memory_order_relaxed);
                cd_prev[i] = t - cd_tot[i]; cd_tot[i] = t;
                if (cd_prev[i]) ++cd_seen[i];
                const u64 h = g_calldiff_halt_ns[i].load(std::memory_order_relaxed);
                cd_hprev[i] = h - cd_htot[i]; cd_htot[i] = h;
            }
        if (g_calldiff) { const u64 p = g_calldiff_present_ns.load(std::memory_order_relaxed); cd_pprev = p - cd_ptot; cd_ptot = p; }
        if (g_calldiff) { u64 f, pr, w, pt, tk; nvn_dirty_stats(&f, &pr); nvn_dirty_times(&w, &pt, &tk); cd_flt = f; cd_wns = w; }
#ifdef _WIN32
        if (g_calldiff) {
            static const bool av_on = [] { return AddVectoredExceptionHandler(1, AvCount::Handler) != nullptr; }(); (void)av_on;
            AvCount::Get().Delta(); // (the window is one present)
        }
#endif
        if (g_calldiff && Kernel::Nx2ThreadStats::g_enabled) Kernel::Nx2ThreadStats::FrameDelta();
        std::string host_cpu; // the guest cores' host threads: ms of CPU (cycles over the TSC's rate this present) each
#ifdef _WIN32
        if (g_ftrace) {
            static std::array<u64, 8> cyc_prev{}; static u64 tsc_prev{};
            const u64 tsc = __rdtsc();
            const double ms_total = std::chrono::duration<double, std::milli>(now - last).count();
            for (size_t c = 0; c < 6; ++c) {
                ULONG64 cyc = 0;
                if (HANDLE h = g_core_host_threads[c].load(); h && QueryThreadCycleTime(h, &cyc)) {
                    if (tsc_prev && tsc > tsc_prev) host_cpu += fmt::format(" c{} {:.2f}", c, double(cyc - cyc_prev[c]) / double(tsc - tsc_prev) * ms_total);
                    cyc_prev[c] = cyc;
                }
            }
            tsc_prev = tsc;
        }
#endif
        if (g_ftrace && last.time_since_epoch().count())
            LOG_INFO(Core, "[ftrace] {} {:.2f} fill {:.2f} composite {:.2f} pace {:.2f} pf {} host cpu{}{}", idx, std::chrono::duration<double, std::milli>(now - last).count(),
                     (cur[1] - prev[1]) / 1e6, (cur[2] - prev[2]) / 1e6, (cur[3] - prev[3]) / 1e6, pf - p_pf, host_cpu,
                     Kernel::Nx2ThreadStats::g_enabled ? "; " + Kernel::Nx2ThreadStats::FrameDelta() : std::string{});
        std::copy(cur, cur + 4, prev); p_pf = pf;
        last = now;
    }
    /// This present's NVN calls against the present before's (cd_prev, not yet updated): every function called in either that is
    /// called in under 5 % of presents, or called in one and not the other; then the tracked-page faults since the last present.
    std::string CallDiff() {
        std::vector<std::tuple<u32, u32, u32, u32>> d; // presents seen, slot, now, before
        u64 total = 0, total_prev = 0;
        for (u32 i = 0; i < MaxSlots; ++i) {
            const u32 now = g_calldiff_n[i].load(std::memory_order_relaxed) - cd_tot[i], before = cd_prev[i];
            total += now; total_prev += before;
            if ((now || before) && (u64{cd_seen[i]} * 20 < idx || (now == 0) != (before == 0))) d.emplace_back(cd_seen[i], i, now, before);
        }
        std::sort(d.begin(), d.end());
        std::map<u32, std::string> names;
        if (State* st = Get()) {
            std::scoped_lock lock{st->mutex};
            for (const auto& [name, slot] : st->slot_by_name) names[slot] = name;
        }
        u64 f, pr, w, pt, tk; nvn_dirty_stats(&f, &pr); nvn_dirty_times(&w, &pt, &tk);
        std::string out = fmt::format("{} calls (before {}), tracked faults {} handled {:.2f} ms", total, total_prev, f - cd_flt, (w - cd_wns) / 1e6);
        { // halted calls by wall time (the present's PresentDirect is the previous present's: it runs after Shown)
            std::vector<std::tuple<u64, u32, u64>> h;
            for (u32 i = 0; i < MaxSlots; ++i) {
                const u64 now = g_calldiff_halt_ns[i].load(std::memory_order_relaxed) - cd_htot[i];
                if (now || cd_hprev[i]) h.emplace_back(now, i, cd_hprev[i]);
            }
            std::sort(h.rbegin(), h.rend());
            out += fmt::format("; halted calls (ms, before):");
            for (size_t k = 0; k < h.size() && k < 6; ++k) {
                const auto& [now, i, before] = h[k];
                out += fmt::format(" {} {:.2f} ({:.2f}) x{}", names.count(i) ? names[i] : fmt::format("slot {}", i), now / 1e6, before / 1e6,
                                   g_calldiff_n[i].load(std::memory_order_relaxed) - cd_tot[i]);
            }
            out += fmt::format("; last PresentDirect {:.2f} ms (before {:.2f})", (g_calldiff_present_ns.load() - cd_ptot) / 1e6, cd_pprev / 1e6);
        }
#ifdef _WIN32
        out += "; " + AvCount::Get().Delta();
#endif
        if (Kernel::Nx2ThreadStats::g_enabled) out += "; " + Kernel::Nx2ThreadStats::FrameDelta();
        for (size_t k = 0; k < d.size() && k < 60; ++k) {
            const auto& [seen, i, now, before] = d[k];
            out += fmt::format("; {} {} ({}) in {} of {}", names.count(i) ? names[i] : fmt::format("slot {}", i), now, before, seen, idx);
        }
        return out;
    }
    void Log(u64 own) {
        if (own % 300 != 0) return;
        const double mean = n > 0 ? sum / n : 0, sd = n > 0 ? std::sqrt((std::max)(0.0, sq / n - mean * mean)) : 0;
        const u64 gaps = nvn_direct_present_gaps();
        LOG_INFO(Core, "NVN direct: shown-frame interval over {} presents: min {:.2f} max {:.2f} mean {:.2f} sd {:.2f} ms, repeated {}, skipped {}", static_cast<u64>(n), n > 0 ? mn : 0.0, mx, mean, sd, repeats, gaps - base_gaps);
        n = sum = sq = mx = 0; mn = 1e9; repeats = 0; base_gaps = gaps;
    }
};
/// Every 600 presents: the halted calls and the stub census (names called without an
/// implementation).
void LogStubCensus(State& state, u64 present) {
    if (present % 600 != 0) {
        return;
    }
    std::string census;
    std::scoped_lock lock{state.mutex};
    for (const auto& [name, slot] : state.slot_by_name) {
        if (const u64 calls = state.stub_calls[slot].load(std::memory_order_relaxed); calls) {
            census += fmt::format(" {}={}", name, calls);
        }
    }
    LOG_INFO(Core, "NVN direct: present {}: halted calls {}, stubs called:{}", present,
             state.halted_calls.load(), census.empty() ? " none" : census);
}

/// Direct mode's present (nvnQueuePresentTexture): the replay's image goes to
/// Lichii's presenter as a layer whose address names the frame (AccelerateDisplay finds it), and
/// the present's bookkeeping is nx2:vi2's (Service::Nx2PresentBookkeeping): counts, capture,
/// speed limiter, perf stats, pacing to the vblank, and as nx2:vi2's Composite the display
/// HDR-change check.
void PresentDirect(Core::System& system, State& state) {
    Service::Nx2NotifyHdrChange(system.Kernel());
    { char b[8]; g_args_all.store(vka_env_str("DM_NVN_ARGS_ALL", b, sizeof b) && b[0] == '1', std::memory_order_relaxed); }
    if (!state.present) {
        state.present.emplace(system);
    }
    auto& present = *state.present;
    const u64 own = ++state.presents;
    const u64 number = present.Count(Kernel::GetCurrentThread(system.Kernel()));
    {
        std::scoped_lock lock{state.frames_mutex};
        state.frames[own % FrameHistorySize] = {.number = own,
                                                .queued_tick = system.CoreTiming().GetClockTicks()};
        state.latest_frame = own;
    }
    nvn_direct_frame frame{};
    u64 t = g_game_wait.on || g_ftrace ? GameWait::Now() : 0;
    const bool acquired = nvn_direct_present_take(&frame) != 0;
    // Lichii: DM_NVN_PRESENT_PACE_FIRST=1 (default off): with DM_VK_PRESENT_LAG the frame shown is the one before, and its composite was requested here at the call of present N,
    // when the game's CPU time of frame N (variable) decides which vblank shows it, so the shown cadence follows that jitter although the pacer's deadlines are even. 1 requests
    // it after PaceToVblank (the deadline, even by construction), so a frame is shown at the vblank after its present's pacing slot.
    static const bool pace_first = [] { const char* e = std::getenv("DM_NVN_PRESENT_PACE_FIRST"); return e && *e == '1'; }();
    static const bool stats_on = [] { const char* e = std::getenv("DM_VK_PRESENT_STATS"); return (e && *e == '1') || g_game_wait.on || g_ftrace; }();
    static ShowStats stats;
    std::vector<Tegra::FramebufferConfig> layers;
    auto lap = [&t](u64& into) {
        if (g_game_wait.on || g_ftrace) {
            const u64 now = GameWait::Now();
            into += now - t;
            t = now;
        }
    };
    lap(g_game_wait.take_ns);
    if (own <= 4 || own % 600 == 0) {
        LOG_INFO(Core, "NVN direct: present #{} ({}x{} VkFormat {}, {})", own, frame.width,
                 frame.height, static_cast<int>(frame.format),
                 acquired ? "image acquired" : "no image");
    }
    if (acquired) {
        if (!std::exchange(state.first_image, true)) {
            LOG_INFO(Core, "NVN direct: first replay image acquired at guest present #{}", own);
            TraceStartup("first replay image");
        }
        // The game's present waits for the previous frame's composite (as many images as the
        // window has are in flight between the replay and Lichii's presenter).
        system.GPU().WaitForComposite();
        lap(g_game_wait.composite_ns);
        u32 crop_width = frame.crop[2] > 0 ? static_cast<u32>(frame.crop[2]) : frame.width;
        u32 crop_height = frame.crop[3] > 0 ? static_cast<u32>(frame.crop[3]) : frame.height;
        if (frame.crop[2] <= 0 && !Settings::IsDockedMode()) {
            // As nx2:vi2: a handheld frame is the top-left 1920x1080 of the image.
            crop_width = (std::min)(crop_width, 1920U);
            crop_height = (std::min)(crop_height, 1080U);
        }
        // As nx2:vi2, the presenter converts by the image's format and colour space: Mario Kart
        // World told HDR presents PQ in RGB10A2.
        const auto image_format =
            frame.format == VK_FORMAT_R16G16B16A16_SFLOAT ? Service::Nx2NativeImageFormat::Rgba16Float
            : frame.format == VK_FORMAT_A2B10G10R10_UNORM_PACK32
                ? Service::Nx2NativeImageFormat::Rgb10A2
                : Service::Nx2NativeImageFormat::Rgba8;
        layers = {Tegra::FramebufferConfig{
            .address = NVN_DIRECT_FRAME_TAG | frame.id,
            .width = frame.width,
            .height = frame.height,
            .stride = frame.width,
            .pixel_format = image_format == Service::Nx2NativeImageFormat::Rgba16Float
                                ? Service::android::PixelFormat::RgbaFp16
                            : image_format == Service::Nx2NativeImageFormat::Rgb10A2
                                ? Service::android::PixelFormat::Rgba1010102
                                : Service::android::PixelFormat::Rgba8888,
            .transform_flags = Service::android::BufferTransformFlags::Unset,
            .crop_rect = {frame.crop[0], frame.crop[1],
                          frame.crop[0] + static_cast<int>(crop_width),
                          frame.crop[1] + static_cast<int>(crop_height)},
            .blending = Tegra::BlendMode::Opaque,
            .color_space = Service::Nx2NativeImageColorSpace(image_format,
                                                             Service::g_nx2_told_hdr.load()),
        }};
        if (!pace_first) {
            if (stats_on) stats.Shown();
            system.GPU().RequestComposite(std::move(layers), {});
        }
    } else if (stats_on) {
        ++stats.repeats;
    }
    present.Finish(own);
    lap(g_game_wait.take_ns); // (Finish and the composite request: counted with the fill wait)
    present.PaceToVblank((frame.interval << 16) | 60, system.ApplicationProcess(), own, nullptr);
    lap(g_game_wait.pace_ns);
    {
        // Shown once paced to its vblank, as nx2:vi2's present records its timestamp recorder.
        std::scoped_lock lock{state.frames_mutex};
        state.frames[own % FrameHistorySize].shown_tick = system.CoreTiming().GetClockTicks();
    }
    if (pace_first && acquired) {
        if (stats_on) stats.Shown();
        system.GPU().RequestComposite(std::move(layers), {});
    }
    if (stats_on) stats.Log(own);
    if (g_game_wait.on) {
        g_game_wait.Log(own);
    }
    LogStubCensus(state, number);
}
} // namespace
#endif

void OnDirectCpuWrite(u64 address, u64 size) {
#ifdef LICHII_NVN_DIRECT
    nvn_direct_cpu_written(address, size);
#else
    (void)address;
    (void)size;
#endif
}

bool OnGuestUnmap(const Common::PageTable& page_table, u64 address, u64 size) {
#ifdef LICHII_NVN_DIRECT
    const State* const state = Get();
    if (state != nullptr && state->direct_ready &&
        &page_table == &state->process->GetPageTable().GetImpl()) {
        nvn_direct_guest_unmap(address, size);
        return true;
    }
#else
    (void)page_table;
    (void)address;
    (void)size;
#endif
    return false;
}

void OnGuestUnmapDone() {
#ifdef LICHII_NVN_DIRECT
    nvn_direct_guest_unmap_done();
#endif
}

void RunHaltedCall(Core::System& system, std::array<u64, 8>& args) {
#ifdef LICHII_NVN_DIRECT
    State& state = *Get();
    const u32 slot = std::exchange(t_halted_slot, MaxSlots);
    if (slot == MaxSlots) {
        LOG_CRITICAL(Core, "NVN direct: a halted call without its slot");
        return;
    }
    state.halted_calls.fetch_add(1, std::memory_order_relaxed);
    const Slot& target = state.slots[slot];
    // A wait for the replay's GPU (SyncWait, QueueFinish) or for a composite still reading the
    // image a window acquire hands out sleeps in the guest kernel until it would not wait: a host
    // wait here held the guest core, so the game's other threads there stopped (one of them may
    // be the one whose submission the GPU waits for).
    const bool sync_wait = std::string_view{nvn_direct_name(target.front)} == "nvnSyncWait";
    const GameWait::Kind kind = GameWait::KindOf(nvn_direct_name(target.front));
    const u64 halt_t0 = g_game_wait.on ? GameWait::Now() : 0;
    const auto cd_t0 = g_calldiff ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto cd_ns = [&] { return u64(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - cd_t0).count()); };
    bool waited = false;
    if (nvn_direct_call_blocks(target.front, args.data())) {
        auto& kernel = system.Kernel();
        const s64 start = kernel.HardwareTimer().GetTick();
        const u64 timeout = sync_wait ? args[1] : ~u64{0};
        s64 slice = 50'000;
        while (nvn_direct_call_blocks(target.front, args.data())) {
            const s64 now = kernel.HardwareTimer().GetTick();
            if (timeout != ~u64{0} && static_cast<u64>(now - start) >= timeout) {
                break;
            }
            static_cast<void>(Kernel::GetCurrentThread(kernel).Sleep(kernel, now + slice));
            slice = (std::min)(slice * 2, s64{1'000'000});
        }
        waited = true;
        if (g_game_wait.on) {
            g_game_wait.block_ns[kind].fetch_add(GameWait::Now() - halt_t0,
                                                 std::memory_order_relaxed);
        }
        if (sync_wait) {
            args[1] = 0; // (answered from the state now, without a host wait)
        }
    }
    // No halting call takes or returns floats (checked at the first one), and none of HaltingCalls
    // takes arguments on the stack (sp 0).
    const std::array<u64, 8> v{};
    u64 v0 = 0;
    args[0] = nvn_direct_call(target.front, args.data(), v.data(), 0, t_halted_lr, &v0);
    if (sync_wait && waited && args[0] == 0) {
        args[0] = 1; // NVN_SYNC_WAIT_RESULT_CONDITION_SATISFIED: it was signalled while waiting
    }
    if (g_game_wait.on) { // (the present's own waits are counted in PresentDirect)
        g_game_wait.halt_ns[kind].fetch_add(GameWait::Now() - halt_t0, std::memory_order_relaxed);
        g_game_wait.halts[kind].fetch_add(1, std::memory_order_relaxed);
    }
    if (g_calldiff) g_calldiff_halt_ns[slot].fetch_add(cd_ns(), std::memory_order_relaxed);
    if (std::string_view{nvn_direct_name(target.front)} != "nvnQueuePresentTexture") {
        return;
    }
    const auto pd_t0 = std::chrono::steady_clock::now();
    PresentDirect(system, state);
    if (g_calldiff) g_calldiff_present_ns.fetch_add(u64(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - pd_t0).count()), std::memory_order_relaxed);
#else
    (void)system;
    (void)args;
#endif
}

} // namespace Core::NvnHook
