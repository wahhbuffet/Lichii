// From Banana Native (github.com/hugorosario/BananaNative, Android port of github.com/seedds/nxnative by seedds), MIT: see LICENSE in src/video_core/nvn_direct/bananative.
// Draws and dispatches of the Vulkan replay: nvn_mtl.m's draw path on Vulkan. vka_exec.c walks the records; state records land in the queue's vka_dstate (vka_state_op),
// and each draw resolves its program to shaders (vka_shader.c), opens the dynamic-rendering pass of the bound targets if none is open, takes a pipeline keyed on the state
// Vulkan cannot set dynamically here (vka_pso.c), writes set 0 from the binding records (vka_bind.c's walker: push descriptors when they fit, else a set from the submission
// slot's pool), sets the dynamic state and draws. The pass stays open across draws and closes at anything else (vka_rp_end), followed by a full barrier.
// What is not here yet, each logged once: SINT attachments and integer vertex formats (no variants), transform feedback, DrawTexture, line loops and quads through indirect draws,
// texel buffers, viewport swizzles other than a y flip without VK_NV_viewport_swizzle
#if defined(__ANDROID__)
#include "vka.h"
#include "nvn_direct_front.h"
#include "nvn_direct.h"   // Lichii: the render scale's push constants
#include "../nvn/nvn_mtl.h"
#include "../nvn/nvn_dirty.h"
#include "../../host/plat/plat.h"
#include <math.h>
#include <stdio.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

static VkCommandBuffer g_cb; static unsigned g_slot; static int g_prof, g_dyn_filter = 1, g_pass_keep = 1, g_vb_filter = 1;   // g_prof: DM_VK_PROF
uint64_t vka_n_rp;   // render passes the draws opened (vka_exec.c replay statistics)
static uint64_t g_draws, g_skipped, g_dispatches;
uint64_t vka_skip_line[2048];   // x86-64: skipped draws by the line that skipped them
// Lichii: the draws skipped since the last call, by the vka_draw.c line that skipped them (the replay thread writes, this reads: approximate)
void vka_skip_report(void) {
    static uint64_t last[2048]; char b[512]; size_t o = 0; uint64_t all = 0;
    for (int i = 0; i < 2048; i++) { uint64_t d = vka_skip_line[i] - last[i]; last[i] += d; all += d;
        if (d && o < sizeof b - 32) o += (size_t)snprintf(b + o, sizeof b - o, " line %d: %llu", i, (unsigned long long)d); }
    VLOG("draws skipped since the last report: %llu%s", (unsigned long long)all, o ? b : "");
}
// Render-target sizes (whether a game's dynamic resolution shrinks its scene targets or viewports): passes at least 640 wide by render area, first viewport and whether they
// have depth, since the last report (every 1800 presents, nvn_present.c)
enum { NRTS = 64 };
static struct { uint32_t w, h, vw, vh, depth; uint64_t n; } g_rts[NRTS];
static uint64_t g_rts_other;
static void rts_note(uint32_t w, uint32_t h, const vka_dstate *d, int depth) {
    if (w < 640) return;
    const uint32_t vw = d->has_vp ? (uint32_t)fabsf(d->vp[0][2]) : 0, vh = d->has_vp ? (uint32_t)fabsf(d->vp[0][3]) : 0;
    for (int i = 0; i < NRTS; i++) {
        if (!g_rts[i].n) { g_rts[i].w = w; g_rts[i].h = h; g_rts[i].vw = vw; g_rts[i].vh = vh; g_rts[i].depth = (uint32_t)depth; g_rts[i].n = 1; return; }
        if (g_rts[i].w == w && g_rts[i].h == h && g_rts[i].vw == vw && g_rts[i].vh == vh && g_rts[i].depth == (uint32_t)depth) { g_rts[i].n++; return; }
    }
    g_rts_other++;
}
void vka_rt_size_report(void) {
    char b[700]; size_t o = 0;
    for (int t = 0; t < 10; t++) {
        int best = -1; for (int i = 0; i < NRTS; i++) if (g_rts[i].n && (best < 0 || g_rts[i].n > g_rts[best].n)) best = i;
        if (best < 0) break;
        if (o < sizeof b) o += (size_t)snprintf(b + o, sizeof b - o, " %ux%u vp %ux%u%s x%llu;", g_rts[best].w, g_rts[best].h, g_rts[best].vw, g_rts[best].vh, g_rts[best].depth ? " +depth" : "", (unsigned long long)g_rts[best].n);
        g_rts[best].n = 0;
    }
    VLOG("render passes >= 640 wide since the last report (area, first viewport):%s others %llu", o ? b : " none;", (unsigned long long)g_rts_other);
    memset(g_rts, 0, sizeof g_rts); g_rts_other = 0;
}
static uint32_t g_claim_words;   // the draw's claim words (an upper bound of its primitives): 0 = its geometry shader takes no claim
#define SKIP(...) do { g_skipped++, vka_skip_line[__LINE__ & 2047]++; static _Atomic int n_; if (atomic_fetch_add(&n_, 1) < 4) VRED(__VA_ARGS__); return; } while (0)

// Whether draws and dispatches run. Without placed guest memory (an emulator's driver) the GPU sees no memory pool, so a game's draws would read nothing and only cost:
// pipeline compiles there take minutes each. Off there by default, on with placed memory; DM_VK_DRAW=0 / 1 overrides, the selftest turns them on for its own memory
static int g_force_draws;
void vka_draw_force(int on) { g_force_draws = on; }
static int draws_on(void) {
    int env = VKA_ENV("DM_VK_DRAW", -1); if (env > 0) env = 1;
    int on = g_force_draws || (env >= 0 ? env : V.placed || V.host_import);   // Lichii: or imported pools (vka_mem.c)
    if (!on) VRED_ONCE("draws and dispatches are off (%s): their records are skipped; events, counters and fences still signal", env == 0 ? "DM_VK_DRAW=0" : "no placed guest memory, so the GPU would see no pool; DM_VK_DRAW=1 turns them on");
    return on;
}

// ---------- State ----------
// DM_VK_DRV_GEN: a process-wide counter, so a stamp is never reused (not after a reset, not by another queue's state: the driver-segment memo g_dm is shared)
static uint64_t g_dgen;
#define DGEN(st) (d->gen[st] = ++g_dgen)
#define DGEN_ALL() do { for (int st_ = 0; st_ < VKA_NSTAGE; st_++) DGEN(st_); } while (0)
void vka_dstate_reset(vka_dstate *d) {   // NVN's defaults (nvn_mtl.m state_reset)
    memset(d, 0, sizeof *d); d->inited = 1; DGEN_ALL();
    for (int i = 0; i < 8; i++) d->blend[i] = (blend_st){i, NVN_BLEND_FUNC_ONE, NVN_BLEND_FUNC_ZERO, NVN_BLEND_FUNC_ONE, NVN_BLEND_FUNC_ZERO, NVN_BLEND_EQUATION_ADD, NVN_BLEND_EQUATION_ADD};
    d->color = (color_st){0, NVN_LOGIC_OP_COPY, NVN_ALPHA_FUNC_ALWAYS}; d->chmask.mask = 0xffffffffu;
    d->poly = (poly_st){NVN_FACE_NONE, NVN_FRONT_FACE_CCW, NVN_POLYGON_MODE_FILL, 0};
    d->ds = (ds_st){0, 1, NVN_DEPTH_FUNC_LESS, 0, NVN_STENCIL_FUNC_ALWAYS, NVN_STENCIL_FUNC_ALWAYS, 1, 1, 1, 1, 1, 1};
    d->st_vmask[0] = d->st_vmask[1] = d->st_wmask[0] = d->st_wmask[1] = 0xff; d->dr[1] = 1; d->b.samples = 1;
    d->sample_mask = 0xffff; d->patch = 3; d->tess_inner[0] = d->tess_inner[1] = 1; for (int i = 0; i < 4; i++) d->tess_outer[i] = 1;   // (Lichii)
    memset(d->vrs_pal, 5, sizeof d->vrs_pal);   // one invocation a pixel
}
static int cpu_read(uint64_t addr, void *out, size_t n);
// Lichii: a deferred bind (Bind*Deferred) as the memory at its source holds it now, applied as the bind it names (hle_nvn.c bind_handles' pool bases)
static void bind_deferred(vka_dstate *d, const p_bind_defer *b) {
    if (b->stage < 0 || b->stage >= VKA_NSTAGE || b->n <= 0 || b->n > 32) return;
    if (b->kind != DEFER_UBO) DGEN(b->stage);   // (before the read: a partly applied bind is a changed one)
    uint64_t w[64]; const int buf = b->kind == DEFER_UBO || b->kind == DEFER_SSBO;
    if (!cpu_read(b->src, w, (buf ? 16 : 8) * (size_t)b->n)) { VRED_ONCE("deferred bind at %#llx is not readable: not bound", (unsigned long long)b->src); return; }
    for (int i = 0; i < b->n; i++) {
        const int s = b->first + i;
        if (buf) { if (s < 16) (b->kind == DEFER_UBO ? d->b.ubo : d->b.ssbo)[b->stage][s] = (vka_range){nvn_direct_host_of(w[2 * i]), w[2 * i + 1]}; continue; }
        uint64_t v = (uint32_t)w[i], tid = v & 0xfffff, sid = v >> 20;
        if (b->kind == DEFER_SAMP) { if (s < 128) d->b.samp[b->stage][s] = sid ? (sid + (uint64_t)b->sbase) << 20 : v; continue; }
        if (tid) tid += (uint64_t)b->tbase;
        if (sid && b->kind == DEFER_TEX) sid += (uint64_t)b->sbase;
        if (b->kind == DEFER_IMG) { if (s < 32) d->b.img[b->stage][s] = tid | sid << 20; }
        else if (s < VKA_NTEX) d->b.tex[b->stage][s] = tid | sid << 20;
    }
}
int nvn_dpool_base(const void *pool, int tex);   // hle_nvn.c: where a descriptor pool's IDs start in the host table
int vka_state_op(vka_dstate *d, uint32_t op, const void *a) {
    if (!d->inited) vka_dstate_reset(d);
    switch (op) {
    case OP_SET_TEX_POOL: case OP_SET_SAMP_POOL: { int tex = op == OP_SET_TEX_POOL, b = nvn_dpool_base(((const p_set_pool *)a)->pool, tex); if (tex) d->b.tex_base = b; else d->b.samp_base = b; DGEN_ALL(); break; }
    case OP_BIND_PROGRAM: { const p_bind_program *b = a;
        if (b->stages & 0x20) d->cprog = b->prog;
        for (int st = 0; st < VKA_NSTAGE; st++) if (st != 5 && (b->stages >> st & 1)) d->bst[st] = b->prog;   // NVN binds per stage (nvn_mtl.m bind_stages); 6 / 7: NVN2's task and mesh
        break; }
    case OP_BIND_STATE: {
        const p_bind_state *b = a; blend_st bs;
        switch (b->kind) {
        case 0: memcpy(&bs, b->bytes, sizeof bs); d->blend[bs.target] = bs; break;
        case 1: memcpy(&d->color, b->bytes, sizeof d->color); break;
        case 2: memcpy(&d->chmask, b->bytes, sizeof d->chmask); break;
        case 3: memcpy(&d->ms, b->bytes, sizeof d->ms); break;
        case 4: memcpy(&d->poly, b->bytes, sizeof d->poly); break;
        case 5: memcpy(&d->ds, b->bytes, sizeof d->ds); break;
        }
        break; }
    case OP_BIND_VATTR: {
        const p_bind_vattr *b = a;
        if (b->first < 0 || b->n < 0 || b->first > 32 || b->n > 32 - b->first) break;
        const int end = b->first + b->n;
        for (int loc = b->first; loc < end; loc++) {
            memcpy(&d->attr[loc], &b->st[loc - b->first], sizeof d->attr[loc]);
            vka_fmt vf;
            const uint64_t type = !d->attr[loc].fmt || !vka_fmt_of(d->attr[loc].fmt, &vf) ? DMSH_VK_TYPE_FLOAT
                                : vf.kind == 1 ? DMSH_VK_TYPE_UINT
                                : vf.kind == 2 ? DMSH_VK_TYPE_SINT : DMSH_VK_TYPE_FLOAT;
            d->vin_types = (d->vin_types & ~(3ull << (2 * loc))) | (type << (2 * loc));
        }
        if (end > d->nattr) d->nattr = end;
        break;
    }
    case OP_BIND_VSTREAM: { const p_bind_vstream *b = a; if (b->first >= 0 && b->first + b->n <= 16) { memcpy(&d->stream[b->first], b->st, 8 * (size_t)b->n); if (b->first + b->n > d->nstream) d->nstream = b->first + b->n; } break; }
    case OP_BIND_VBUF: case OP_BIND_VBUF1: { p_bind_vbuf tmp; const p_bind_vbuf *b = vbuf_rec(op, a, &tmp); if (b->first >= 0 && b->first + b->n <= 16) memcpy(&d->vbuf[b->first], b->r, sizeof *b->r * (size_t)b->n); break; }
    case OP_BIND_UBO: case OP_BIND_UBO_SMALL: { p_bind_buf tmp; const p_bind_buf *b = bind_buf_rec(op, a, &tmp); if (b->stage >= 0 && b->stage < VKA_NSTAGE && b->index >= 0 && b->index < 16) d->b.ubo[b->stage][b->index] = (vka_range){b->addr, b->size}; break; }
    case OP_BIND_SSBO: { const p_bind_buf *b = a; if (b->stage >= 0 && b->stage < VKA_NSTAGE && b->index >= 0 && b->index < 16) d->b.ssbo[b->stage][b->index] = (vka_range){b->addr, b->size}, DGEN(b->stage); break; }
    case OP_BIND_TEX: case OP_BIND_TEX1: { p_bind_handles t1; const p_bind_handles *b = bind_rec(op, a, &t1);
        if (b->n < 0 || b->n > 32) { VRED_ONCE("texture bind record with count %d: overwritten after recording", b->n); break; }
        uint64_t h[32]; memcpy(h, b->h, 8 * (size_t)b->n);
        if (b->defer && b->src && b->n) {   // BindTexturesDeferred: the handles as memory holds them now (nvn_mtl.m bh_fresh); placed guest memory read directly, else word by word through the fault-safe read
            uint32_t w[32];
            if (vka_addr(b->src, 4u * (uint64_t)b->n, NULL, NULL, NULL)) { memcpy(w, (const void *)(uintptr_t)b->src, 4 * (size_t)b->n); for (int k = 0; k < b->n; k++) h[k] = w[k]; }
            else if (!plat_mem_read(b->src, w, 4 * (size_t)b->n)) for (int k = 0; k < b->n; k++) h[k] = w[k];   // one read for the run (they are in the game's heap; profile p2: 3.4 % in process_vm_readv)
            else for (int k = 0; k < b->n; k++) if (!plat_mem_read(b->src + 4u * k, &w[k], 4)) h[k] = w[k];   // a run across an unreadable page: word by word
        }
        if (b->stage >= 0 && b->stage < VKA_NSTAGE && b->first >= 0 && b->first + b->n <= VKA_NTEX) { memcpy(&d->b.tex[b->stage][b->first], h, 8 * (size_t)b->n); DGEN(b->stage); }
        break; }
    case OP_BIND_SAMP: { const p_bind_handles *b = a; if (b->stage >= 0 && b->stage < VKA_NSTAGE && b->first >= 0 && b->n >= 0 && b->first + b->n <= 128) { memcpy(&d->b.samp[b->stage][b->first], b->h, 8 * (size_t)b->n); DGEN(b->stage); } break; }
    case OP_BIND_IMG: { const p_bind_handles *b = a; if (b->stage >= 0 && b->stage < VKA_NSTAGE && b->first >= 0 && b->n >= 0 && b->first + b->n <= 32) { memcpy(&d->b.img[b->stage][b->first], b->h, 8 * (size_t)b->n); DGEN(b->stage); } break; }
    case OP_STENCIL: { const p_stencil *b = a;
        for (int f = 0; f < 2; f++) if (b->face & (1 << f)) { if (b->which == 0) d->st_vmask[f] = (uint32_t)b->value_mask; else if (b->which == 1) d->st_wmask[f] = (uint32_t)b->mask; else d->st_ref[f] = (uint32_t)b->ref; }
        break; }
    case OP_POLY_OFFSET: d->po = *(const p_poly_offset *)a; break;
    case OP_VIEWPORTS: { const p_viewports *b = a; for (int i = 0; i < b->n && b->first + i < 16; i++) memcpy(d->vp[b->first + i], b->v[i], 16); d->has_vp = 1; break; }
    case OP_DEPTH_RANGE: { const p_depth_range *b = a; d->dr[0] = b->n; d->dr[1] = b->f; break; }
    case OP_DEPTH_CLAMP: d->depth_clamp = ((const p_depth_clamp *)a)->on; break;
    case OP_DEPTH_BOUNDS: d->dbounds = *(const p_depth_bounds *)a; break;
    case OP_VP_SWIZZLE: { const p_vp_swizzle *b = a; if (b->first >= 0 && b->first + b->n <= 16) memcpy(d->vp_sw[b->first], b->sw, 4 * (size_t)b->n); break; }
    case OP_BLEND_COLOR: memcpy(d->blend_color, ((const p_blend_color *)a)->rgba, 16); break;
    case OP_ALPHA_REF: d->alpha_ref = ((const p_alpha_ref *)a)->ref; break;
    case OP_PUSH_CONST: { const p_push_const *b = a; if ((uint32_t)b->offset + b->size <= DMSH_PUSH_SIZE) { memcpy(d->b.push[b->compute ? 1 : 0] + b->offset, b->data, b->size); if (!b->compute) DGEN_ALL(); } break; }
    case OP_TF_BIND: break;
    case OP_TF_STATE: { const p_tf_state *b = a; d->tf_on = b->what == 0 || b->what == 3; break; }
    case OP_PRIM_RESTART: d->restart = *(const p_prim_restart *)a; break;
    case OP_RAST_DISCARD: d->rast_discard = ((const p_rast_discard *)a)->on; break;
    case OP_PATCH_SIZE: d->patch = ((const p_patch_size *)a)->n; break;
    case OP_TESS_LEVELS: { const p_tess_levels *b = a; if (b->outer) memcpy(d->tess_outer, b->v, sizeof d->tess_outer); else memcpy(d->tess_inner, b->v, sizeof d->tess_inner); break; }
    case OP_SAMPLE_MASK: d->sample_mask = ((const p_sample_mask *)a)->mask; break;
    case OP_RASTER: { const p_raster *b = a;
        switch (b->what) {
        case RASTER_CONSERVATIVE: d->cons = b->a; break;
        case RASTER_DILATE: d->dilate = b->f; break;
        case RASTER_CONSERVATIVE_MODE: d->cons_mode = b->a; break;
        case RASTER_SUBPIXEL_BIAS: d->subpixel_bias[0] = b->a; d->subpixel_bias[1] = b->b; break;
        case RASTER_PROVOKING: d->provoking = b->a; break;
        }
        break; }
    case OP_EXCL_SCISSOR: { const p_excl_scissor *b = a;
        if (!b->what) d->excl_on = b->first;
        else if (b->first >= 0 && b->n >= 0 && b->first + b->n <= 16) { memcpy(d->excl[b->first], b->r, 16 * (size_t)b->n); if (b->first + b->n > d->excl_n) d->excl_n = b->first + b->n; }
        break; }
    case OP_VRS_IMAGE: d->vrs = *(const p_vrs_image *)a; break;
    case OP_VRS_PALETTE: { const p_vrs_palette *b = a; memcpy(d->vrs_pal[b->viewport & 15], b->rate, 16);
        static _Atomic int noted; int coarse = 0; for (int i = 0; i < 16; i++) coarse |= b->rate[i] != 5;
        if (coarse && !atomic_exchange(&noted, 1)) VLOG("shading-rate palette: the first with rates other than one invocation a pixel, viewport %d: %u %u %u %u %u %u %u %u %u %u %u %u %u %u %u %u", b->viewport,
                                                        b->rate[0], b->rate[1], b->rate[2], b->rate[3], b->rate[4], b->rate[5], b->rate[6], b->rate[7], b->rate[8], b->rate[9], b->rate[10], b->rate[11], b->rate[12], b->rate[13], b->rate[14], b->rate[15]);
        break; }
    case OP_BIND_DEFER: bind_deferred(d, a); break;
    case OP_PUSH_DEFER: { const p_push_defer *b = a;
        if (!b->compute) DGEN_ALL();   // (before the read, as bind_deferred)
        if ((uint32_t)b->offset + b->size <= DMSH_PUSH_SIZE && !cpu_read(b->src, d->b.push[b->compute ? 1 : 0] + b->offset, b->size)) VRED_ONCE("deferred push constants at %#llx are not readable: not pushed", (unsigned long long)b->src);
        break; }
    default: return 0;
    }
    return 1;
}

// ---------- Static buffers: zeros, a write sink, the support buffer ----------
static vka_span g_zero, g_sink, g_support;
static int statics(void) {
    static int ok = -1; if (ok >= 0) return ok;
    ok = vka_static(65536, V.ub_align > V.sb_align ? V.ub_align : V.sb_align, &g_zero) && vka_static(65536, V.sb_align, &g_sink) && vka_static(VKA_SUPPORT_SIZE, V.ub_align, &g_support);
    if (ok) { memset(g_zero.ptr, 0, 65536); memset(g_sink.ptr, 0, 65536); vka_support_fill(g_support.ptr, VKA_SUPPORT_SIZE); }
    return ok;
}

// ---------- Descriptor sets that do not fit a push (per submission slot) ----------
enum { NSLOT = 64, MAXPOOLS = 64 };   // Lichii: NSLOT must equal vka_exec.c NSLOT (a slot's pools are reset when that slot is taken again)
static VkDescriptorPool g_dp[NSLOT][MAXPOOLS]; static int g_ndp[NSLOT], g_cur_dp[NSLOT];
void vka_dyn_invalidate(void);
static void drv_memo_reset(void);
static void fsc_reset(void);
static struct { VkDescriptorSetLayout l; VkDescriptorSet s[16]; int n, next; } g_sb[16];   // Lichii: set_alloc's batches (DM_VK_REC_SETBATCH)
static void mir_sync(VkCommandBuffer cb);   // DM_VK_SB_MIRROR (before ssbo_desc)
void vka_draw_sub_begin(VkCommandBuffer cb, unsigned slot) {
    g_cb = cb; g_slot = slot % NSLOT; vka_dyn_invalidate();
    { void vka_mem_rec_thread(void); vka_mem_rec_thread(); }   // the address lookups' cache outside TLS for the recording thread (vka_mem.c)
    drv_memo_reset();   // the last submission's scratch spans go with its fence
    g_prof = VKA_ENV("DM_VK_PROF", 0) != 0; g_dyn_filter = VKA_ENV("DM_VK_DYN_FILTER", 1); g_pass_keep = VKA_ENV("DM_VK_PASS_KEEP", 1); g_vb_filter = VKA_ENV("DM_VK_VB_FILTER", 1);   // live: from this submission
    for (int i = 0; i < g_ndp[g_slot]; i++) vk.vkResetDescriptorPool(V.dev, g_dp[g_slot][i], 0);   // the slot's last submission is done (mtl_sub_begin waited for it)
    {   // Lichii: DM_VK_DPOOL_KEEP (live, default 4; 0 = keep all): pools beyond it are destroyed (the slot's sets are all dead, its fence was waited for; not after a hang, the GPU may still read them), so 64 slots do not each keep the pools of their biggest submission. A later big submission makes them again (set_alloc)
        int keep = VKA_ENV("DM_VK_DPOOL_KEEP", 4);
        if (keep > 0 && g_ndp[g_slot] > keep && !vka_hung()) { for (int i = keep; i < g_ndp[g_slot]; i++) { vk.vkDestroyDescriptorPool(V.dev, g_dp[g_slot][i], NULL); g_dp[g_slot][i] = VK_NULL_HANDLE; } g_ndp[g_slot] = keep; }
    }
    if (VKA_ENV("DM_VK_SB_MIRROR", 1)) mir_sync(cb);   // Lichii: the storage-buffer mirrors' copies, before the submission's draws
    g_cur_dp[g_slot] = 0; memset(g_sb, 0, sizeof g_sb);   // (Lichii: the batches' sets went with the pools' reset)
    fsc_reset();   // (Lichii: its sets were the slot's)
    vka_pso_save(0);
    static int ph; VkImageView placeholder(uint8_t dim, int storage);
    if (!V.null_desc && !ph && statics()) {   // no null descriptors: the placeholders are made here, outside any pass (their first use records a clear)
        ph = 1; static const uint8_t dims[] = {1, 2, 3, 1 | DMSH_VK_DIM_ARRAY, 3 | DMSH_VK_DIM_ARRAY};
        for (size_t i = 0; i < sizeof dims; i++) for (int c = 0; c < 3; c++) placeholder(dims[i] | (c == 1 ? DMSH_VK_DIM_SINT : c == 2 ? DMSH_VK_DIM_UINT : 0), 0);
    }
}
int vka_dpool_count(void) { int n = 0; for (int i = 0; i < NSLOT; i++) n += g_ndp[i]; return n; }   // (Lichii: the VRAM line)
// Lichii: DM_VK_REC_SETBATCH=1 (live, default 0): sets of one layout are taken from the pool in batches (1, 2, 4 .. 16 a call, growing as the layout keeps being asked for) and handed out one by one: a
// vkAllocateDescriptorSets call (driver, pool lock, on the replay thread) a set was the cost of every pixel shader set the cache (fs_set_of) missed. The leftovers of a batch stay in their pool (reset
// with it at the submission's start: g_sb is emptied there) and count against its 1024 sets; a layout that takes the entry of another starts again at 1 so a thrashing pair wastes none
static VkDescriptorSet set_alloc(VkDescriptorSetLayout l) {
    if (VKA_ENV("DM_VK_REC_SETBATCH", 0)) {
        typeof(g_sb[0]) *e = &g_sb[((uintptr_t)l >> 4) & 15];
        if (e->l != l) { e->l = l; e->n = 0; e->next = 1; }
        if (e->n) return e->s[--e->n];
        int sz = e->next, i = g_cur_dp[g_slot]; e->next = sz < 16 ? sz * 2 : 16;
        if (sz > 1 && i < g_ndp[g_slot]) {   // (an exhausted or missing pool: the loop below moves on or makes one)
            VkDescriptorSetLayout ls[16]; for (int j = 0; j < sz; j++) ls[j] = l;
            VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = g_dp[g_slot][i], .descriptorSetCount = (uint32_t)sz, .pSetLayouts = ls};
            if (!vk.vkAllocateDescriptorSets(V.dev, &ai, e->s)) { e->n = sz; return e->s[--e->n]; }
        }
    }
    for (;;) {
        int i = g_cur_dp[g_slot];
        if (i == g_ndp[g_slot]) {
            if (i == MAXPOOLS) { VRED_ONCE("descriptor pools exhausted in one submission"); return VK_NULL_HANDLE; }
            VkDescriptorPoolSize ps[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 8192}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2048}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8192},
                                         {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1024}, {VK_DESCRIPTOR_TYPE_SAMPLER, 1024}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1024},
                                         {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 256}, {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 256}};
            VkDescriptorPoolCreateInfo pi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1024, .poolSizeCount = sizeof ps / sizeof *ps, .pPoolSizes = ps};
            if (vk.vkCreateDescriptorPool(V.dev, &pi, NULL, &g_dp[g_slot][i])) { VRED_ONCE("descriptor pool not made"); return VK_NULL_HANDLE; }
            g_ndp[g_slot]++;
        }
        VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = g_dp[g_slot][i], .descriptorSetCount = 1, .pSetLayouts = &l};
        VkDescriptorSet s; VkResult r = vk.vkAllocateDescriptorSets(V.dev, &ai, &s);
        if (!r) return s;
        if (r != VK_ERROR_OUT_OF_POOL_MEMORY && r != VK_ERROR_FRAGMENTED_POOL) { VRED_ONCE("vkAllocateDescriptorSets %d", r); return VK_NULL_HANDLE; }
        g_cur_dp[g_slot]++;
    }
}

// ---------- The render pass ----------
static struct {
    int on; VkRect2D area; uint32_t layers, samples;
    uint32_t ncolor; VkFormat cf[8]; uint8_t ckind[8]; VkFormat df, sf;
    vka_img *cim[8]; uint32_t clv[8], cl0[8]; int nci;   // the colour attachments (DM_VK_NANSCAN)
    p_set_rt rt; int has_rt;                             // the targets it was opened for: a later SET_RT of the same targets keeps it open
    uint32_t cnl[8], dnl; VkExtent2D cext[8], dext;      // each attachment's layers and level size (clears in the pass must cover what they would outside it)
    int swrite;                                          // a draw of the pass wrote memory (storage buffers or images, raw global stores, a geometry shader's claim)
    int bar_pending;                                     // a game barrier came inside the pass and was taken there (vka_rp_game_barrier): the draws after it are checked (bar_hazard)
    int scaled;                                          // Lichii: its targets are at the render scale: viewports and scissors scaled
    VkExtent2D own;                                      // Lichii: the area in the targets' own texels (not scaled): the render area shaders read
    int again;                                           // Lichii: every target was drawn in the frames just before too (drawn_again): only such draws are skipped while their pipeline is made asynchronously
    int vrs; uint64_t vrs_serial; view_t vrs_view; uint8_t vrs_has_view, vrs_rate[16];   // Lichii: its shading-rate attachment's image and palette (vrs_key)
} R;
// Lichii: the render scale's push constants of the draw or dispatch being bound (nvn_direct.h NVN_DIRECT_SCALE_PUSH_SIZE: the scaled textures' bits, the
// pixel stage's down factor; no image is scaled: vka_tex.c img_unscale), and the last pushed, which stays while every layout has the same push constant range (vka_dyn_invalidate forgets it)
static struct { uint32_t tex[4], img[2]; float down, pad; } g_scale_push;
static struct { typeof(g_scale_push) p; int valid; } g_scale_pushed;
// Lichii: the render area pushed last (nvn_direct.h NVN_DIRECT_RENDER_AREA_OFFSET), for draws whose shaders read it (VKA_F_RENDER_AREA)
static struct { float a[4]; int valid; } g_area_pushed;
_Static_assert(sizeof g_scale_push == NVN_DIRECT_SCALE_PUSH_SIZE && offsetof(typeof(g_scale_push), img) == NVN_DIRECT_SCALE_IMAGES_OFFSET && offsetof(typeof(g_scale_push), down) == NVN_DIRECT_SCALE_DOWN_FACTOR_OFFSET, "RescalingLayout");
// Lichii: a shader image binding's storage argument for vka_tex_id_view: 2 keeps a scaled image scaled (a binding the shader only reads, with its bit in
// RescalingPass's image bits, which scale its coordinates), as the normal renderer keeps unwritten images (vk_compute_pipeline.cpp: written ones are scaled down);
// 1 makes it its own size (vka_tex.c img_unscale). DM_VK_SCALE_IMG (default 1; 0 drops every such image, as before)
static int img_storage(const vka_shader *sh, const vka_res *r) {
    return sh && !(r->flags & DMSH_VK_BF_RW) && r->binding >= sh->scale_img_binding && r->binding - sh->scale_img_binding < sh->scale_img_bits && VKA_ENV("DM_VK_SCALE_IMG", 1) ? 2 : 1;
}
// Clears waiting for the pass of their targets (vka_rp_clear), in order: the next draw over the same targets opens its pass with them (loadOp CLEAR, or vkCmdClearAttachments),
// anything else does them outside a pass first (pc_flush), as before
enum { NPC = 16 };
static struct { int n; p_set_rt rt; vka_pclear c[NPC]; } PC;
static void pc_flush(void) { int n = PC.n; PC.n = 0; for (int i = 0; i < n; i++) vka_clear_outside(&PC.c[i]); }
// The same targets: the same textures and the same views of them (field by field: the records' padding is not compared)
static int view_same(const view_t *a, const view_t *b) {
    return a->set_levels == b->set_levels && a->set_layers == b->set_layers && a->set_format == b->set_format && (!a->set_levels || (a->base_level == b->base_level && a->nlevels == b->nlevels)) &&
           (!a->set_layers || (a->min_layer == b->min_layer && a->nlayers == b->nlayers)) && (!a->set_format || a->format == b->format);
}
static int rt_same(const p_set_rt *a, int ha, const p_set_rt *b, int hb) {
    if (!ha || !hb) return !ha && !hb;
    if (a->n != b->n || a->depth != b->depth || !!a->has_dview != !!b->has_dview || (a->has_dview && !view_same(&a->dview, &b->dview))) return 0;
    for (int i = 0; i < a->n && i < 8; i++) {
        if (a->color[i] != b->color[i] || !!a->has_cview[i] != !!b->has_cview[i]) return 0;
        if (a->color[i] && a->has_cview[i] && !view_same(&a->cview[i], &b->cview[i])) return 0;
    }
    return 1;
}
// Game barriers (OP_BARRIER) that came with a pass open: taken inside it (DM_VK_BAR_KEEP), ended it at once, ended it later at a draw that needed it (bar_hazard)
static uint64_t g_bar_in, g_bar_kept, g_bar_late;
extern int vka_xprof; uint64_t now_ns(void); uint64_t vka_t_rpend, vka_t_rp_begin;   // Lichii: DM_VK_PROF (vka_exec.c xp_stats): ns in a pass end (its barrier too) and in rp_begin when it opens a pass
// Lichii: why passes end: vka.h turns each vka_rp_end() into a vka_rp_end_at with its file and line, and a call that finds a pass open counts into that site's bucket (32 sites at most);
// the top buckets are in the replay statistics line
static struct { const char *f; int l; uint64_t n, n0; } g_rpw[32];
void vka_rp_why_stats(char *b, size_t n, double frames) {
    int o[32], k = 0, top = 0; size_t w = 0; b[0] = 0;
    for (int i = 0; i < 32 && g_rpw[i].f; i++) o[k++] = i;
    for (int i = 1; i < k; i++) { int x = o[i], j = i; while (j && g_rpw[o[j - 1]].n - g_rpw[o[j - 1]].n0 < g_rpw[x].n - g_rpw[x].n0) { o[j] = o[j - 1]; j--; } o[j] = x; }
    for (int i = 0; i < k && top < 6 && frames > 0; i++) {
        const uint64_t d = g_rpw[o[i]].n - g_rpw[o[i]].n0; if (!d) break;
        const char *f = g_rpw[o[i]].f, *s; for (s = f; *s; s++) if (*s == '/' || *s == '\\') f = s + 1;
        w += (size_t)snprintf(b + w, n - w, "%s%s:%d %.1f", top++ ? ", " : "render pass ends per frame by call site: ", f, g_rpw[o[i]].l, d / frames);
        if (w >= n) break;
    }
    for (int i = 0; i < k; i++) g_rpw[i].n0 = g_rpw[i].n;
}
void vka_rp_end_at(const char *file, int line) {
    if (PC.n) pc_flush();
    if (!R.on) return;
    for (int i = 0; i < 32; i++) { if (!g_rpw[i].f) { g_rpw[i].f = file; g_rpw[i].l = line; }
                                   if (g_rpw[i].f == file && g_rpw[i].l == line) { g_rpw[i].n++; break; } }
    const uint64_t xe_ = vka_xprof ? now_ns() : 0;
    { extern void vka_occl_pass_end(void); vka_occl_pass_end(); }   // Lichii: DM_VK_OCCL: an occlusion query ends inside its pass (vka_exec.c)
    vk.vkCmdEndRendering(g_cb);
    vka_barrier_pe(g_cb);   // the pass's writes before whatever reads them next (copies, the present, the next pass's samples)
    R.on = 0; vka_tex_feedback(NULL, NULL, 0);
    if (vka_nan_on()) vka_nan_pass(g_cb, R.cim, R.clv, R.cl0, R.nci);
    if (vka_xprof) vka_t_rpend += now_ns() - xe_;
}
static void rt_range(const vka_img *im, const view_t *v, int has_v, uint32_t *lv, uint32_t *l0, uint32_t *nl) {
    *lv = has_v && v->set_levels ? v->base_level : 0;
    *l0 = has_v && v->set_layers ? v->min_layer : 0;
    if (!vka_img_lv(im, lv)) { *lv = im->levels; *nl = 0; return; }   // a level the image leaves out (a sparse texture's unmapped levels)
    uint32_t all = vka_img_slices(im, *lv);
    *nl = has_v && v->set_layers && v->nlayers ? v->nlayers : all - (*l0 < all ? *l0 : 0);
    if (*l0 + *nl > all) *nl = *l0 < all ? all - *l0 : 0;
}
// Lichii: a pass over scaled targets and targets at their own size (beside a small target, or one made at its own size again) draws them all at their own size
static void rp_scale_targets(const p_set_rt *rt, int has_rt) {
    if (!has_rt) return;
    vka_img *ims[9]; int n = 0, scaled = 0;
    for (int i = 0; i < rt->n && i < 8; i++) if (rt->color[i]) { vka_img *im = vka_tex_get(rt->color[i], g_cb); if (im) { ims[n++] = im; scaled += im->scaled; } }
    if (rt->depth) { vka_img *im = vka_tex_get(rt->depth, g_cb); if (im) { ims[n++] = im; scaled += im->scaled; } }
    if (!scaled || scaled == n) return;
    if (PC.n) pc_flush();   // (their rectangles are in their images' sizes)
    for (int i = 0; i < n; i++) if (ims[i]->scaled) vka_tex_unscale(ims[i], g_cb, "a pass with targets at their own size");
}
// Lichii: an attachment's level size in its texture's own texels (lw, lh: the image's), into the smallest so far
static void own_min(const vka_img *im, uint32_t lv, uint32_t lw, uint32_t lh, uint32_t *ow, uint32_t *oh) {
    if (im->scaled) { lw = im->d.width >> lv ? im->d.width >> lv : 1; lh = im->d.height >> lv ? im->d.height >> lv : 1; }
    if (lw < *ow) *ow = lw; if (lh < *oh) *oh = lh;
}
// Lichii: marks im drawn in this frame (the presents the replay filled so far); returns whether a pass drew into it in one of the 3 frames before too
// (targets the game draws every frame, double or triple buffered)
static int drawn_again(vka_img *im) {
    uint64_t vka_present_filled(void); const uint64_t f = vka_present_filled() + 1;
    if (im->drawn[0] != f) { im->drawn[1] = im->drawn[0]; im->drawn[0] = f; }
    return im->drawn[1] && im->drawn[1] + 3 >= f;
}
// ---------- Variable-rate shading (Lichii) ----------
// NVN's shading-rate image (BindShadingRateImage) holds a palette index per 16x16-pixel tile, and a viewport's palette (ShadingRateImagePalette) the rates, as
// VK_NV_shading_rate_image's VkShadingRatePaletteEntryNV. A pass whose draws have an image bound gets a VK_KHR_fragment_shading_rate attachment made from them just
// before it begins (vulkan_nvn_direct_shading_rate.comp): per tile the rate of its index in viewport 0's palette (the replay draws with one viewport). The pipelines
// replace their own rate with the attachment's (vka_pso.c). One attachment per submission slot (slots may run at once on other queues), at most VRS_MAX texels a side
#include "video_core/host_shaders/vulkan_nvn_direct_shading_rate_comp_spv.h"
enum { VRS_TEXEL = 16, VRS_MAX = 1024 };
static struct { VkImage img; VkDeviceMemory mem; VkImageView view; } g_vrs_att[NSLOT];
static struct { VkDescriptorSetLayout dsl; VkPipelineLayout layout; VkPipeline pipe; int failed; } g_vrs;
typedef struct { const tex_t *tex; uint64_t serial; view_t view; uint8_t has_view, rate[16]; } vrs_key;
// A palette entry as a Vulkan rate ((log2 width) << 2 | log2 height): no invocations and several a pixel have none, they shade at full rate
static uint8_t vrs_rate(uint8_t e) {
    static const uint8_t rate[12] = {[6] = 4, [7] = 1, [8] = 5, [9] = 6, [10] = 9, [11] = 10};
    if (e != 5 && (e < 6 || e > 11)) VRED_ONCE("shading-rate palette entry %u (no invocations, or several a pixel) has no Vulkan rate: shaded at full rate", e);
    return e < 12 ? rate[e] : 0;
}
static int vrs_want(const vka_dstate *d, vrs_key *k) {
    memset(k, 0, sizeof *k);
    if (!d->vrs.tex || d->rast_discard) return 0;
    if (d->vrs.tex->magic != MAGIC('T', 'E', 'X', 0)) { VRED_ONCE("the bound shading-rate image's snapshot is no longer a texture (its command memory was reused): drawn at full rate"); return 0; }
    if (!V.vrs) { VRED_ONCE("a shading-rate image is bound and the device has no VK_KHR_fragment_shading_rate attachment of 16x16-pixel texels: drawn at full rate"); return 0; }
    k->tex = d->vrs.tex; k->serial = d->vrs.tex->serial; k->has_view = d->vrs.has_view; if (k->has_view) k->view = d->vrs.view;
    for (int i = 0; i < 16; i++) k->rate[i] = vrs_rate(d->vrs_pal[0][i]);
    return 1;
}
static int vrs_same(const vrs_key *k, int on) {
    return (R.vrs != 0) == on && (!on || (R.vrs_serial == k->serial && R.vrs_has_view == k->has_view && (!k->has_view || view_same(&R.vrs_view, &k->view)) && !memcmp(R.vrs_rate, k->rate, 16)));
}
static int vrs_pipeline(void) {
    if (g_vrs.pipe || g_vrs.failed) return g_vrs.pipe != VK_NULL_HANDLE;
    g_vrs.failed = 1;
    const VkDescriptorSetLayoutBinding b[2] = {{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}, {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .flags = V.push_desc ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR : 0, .bindingCount = 2, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 32};
    VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof VULKAN_NVN_DIRECT_SHADING_RATE_COMP_SPV, .pCode = VULKAN_NVN_DIRECT_SHADING_RATE_COMP_SPV};
    VkShaderModule m = VK_NULL_HANDLE; VkResult r = vk.vkCreateDescriptorSetLayout(V.dev, &li, NULL, &g_vrs.dsl);
    VkPipelineLayoutCreateInfo pi = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &g_vrs.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    if (!r) r = vk.vkCreatePipelineLayout(V.dev, &pi, NULL, &g_vrs.layout);
    if (!r) r = vk.vkCreateShaderModule(V.dev, &mi, NULL, &m);
    VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"}, .layout = g_vrs.layout};
    if (!r) r = vk.vkCreateComputePipelines(V.dev, VK_NULL_HANDLE, 1, &ci, NULL, &g_vrs.pipe);
    if (m) vk.vkDestroyShaderModule(V.dev, m, NULL);
    if (r) { VRED("shading-rate attachment pipeline: %d; shading-rate images are drawn at full rate", r); g_vrs.pipe = VK_NULL_HANDLE; return 0; }
    g_vrs.failed = 0; return 1;
}
static VkImageView vrs_attachment(void) {
    typeof(g_vrs_att[0]) *a = &g_vrs_att[g_slot];
    if (a->view) return a->view;
    VkImageCreateInfo ii = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R8_UINT, .extent = {VRS_MAX, VRS_MAX, 1}, .mipLevels = 1, .arrayLayers = 1,
                            .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR};
    VkMemoryRequirements mr; uint32_t t;
    if (vk.vkCreateImage(V.dev, &ii, NULL, &a->img)) { VRED_ONCE("shading-rate attachment not made: drawn at full rate"); a->img = VK_NULL_HANDLE; return VK_NULL_HANDLE; }
    vk.vkGetImageMemoryRequirements(V.dev, a->img, &mr);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = t = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
    VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = a->img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R8_UINT, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (t == UINT32_MAX || vk.vkAllocateMemory(V.dev, &ai, NULL, &a->mem) || vk.vkBindImageMemory(V.dev, a->img, a->mem, 0) || vk.vkCreateImageView(V.dev, &vi, NULL, &a->view)) {
        VRED_ONCE("shading-rate attachment memory not made: drawn at full rate"); a->view = VK_NULL_HANDLE; return VK_NULL_HANDLE; }   // (kept: not tried again for this slot)
    vka_mem_grew(mr.size);
    vka_img_barrier(g_cb, a->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    return a->view;
}
// The slot's attachment filled for a pass of this area (no pass open): VK_NULL_HANDLE = the pass draws at full rate
static VkImageView vrs_fill(const vrs_key *k, VkExtent2D area) {
    const uint32_t tw = (area.width + VRS_TEXEL - 1) / VRS_TEXEL, th = (area.height + VRS_TEXEL - 1) / VRS_TEXEL;
    if (tw > VRS_MAX || th > VRS_MAX) { VRED_ONCE("a pass of %ux%u with a shading-rate image: larger than the attachment's %d texels a side, drawn at full rate", area.width, area.height, VRS_MAX); return VK_NULL_HANDLE; }
    vka_img *im = vka_tex_get(k->tex, g_cb); if (!im) return VK_NULL_HANDLE;
    if (im->f.kind != 1 || !(im->usage & VK_IMAGE_USAGE_SAMPLED_BIT)) { VRED_ONCE("shading-rate image (format %#x) is not a sampled unsigned integer texture: drawn at full rate", im->d.format); return VK_NULL_HANDLE; }
    uint32_t lv = k->has_view && k->view.set_levels ? k->view.base_level : 0, l0 = k->has_view && k->view.set_layers ? k->view.min_layer : 0;
    if (!vka_img_lv(im, &lv) || l0 >= im->layers) return VK_NULL_HANDLE;
    VkImageView src = vka_view(im, im->f.view, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, lv, 1, l0, 1, NULL), att = vrs_attachment();
    if (!src || !att || !vrs_pipeline()) return VK_NULL_HANDLE;
    VkDescriptorImageInfo ii[2] = {{vka_samp_default(), src, VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, att, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii[0]},
                                 {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &ii[1]}};
    vk.vkCmdBindPipeline(g_cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_vrs.pipe);
    if (V.push_desc) vk.vkCmdPushDescriptorSetKHR(g_cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_vrs.layout, 0, 2, w);
    else { VkDescriptorSet s = set_alloc(g_vrs.dsl); if (!s) return VK_NULL_HANDLE;
           w[0].dstSet = w[1].dstSet = s; vk.vkUpdateDescriptorSets(V.dev, 2, w, 0, NULL); vk.vkCmdBindDescriptorSets(g_cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_vrs.layout, 0, 1, &s, 0, NULL); }
    // An index texel covers 16x16 of the texture's own pixels: with the render scale, the pass's texels are scaled pixels, and the index image may or may not be scaled
    const float s = (float)vka_scale_up / (float)(1u << vka_scale_shift);
    struct { uint8_t rate[16]; uint32_t size[2]; float index_scale; int32_t level; } pc = {.size = {tw, th}, .index_scale = (im->scaled ? s : 1.0f) / (R.scaled ? s : 1.0f)};
    memcpy(pc.rate, k->rate, 16);
    vk.vkCmdPushConstants(g_cb, g_vrs.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vk.vkCmdDispatch(g_cb, (tw + 7) / 8, (th + 7) / 8, 1);
    vka_barrier(g_cb);
    vka_dyn_invalidate();   // (the compute pipeline's push constants and descriptors disturb the draws' ones)
    static _Atomic int noted;
    if (!atomic_exchange(&noted, 1)) VLOG("shading-rate attachment: first pass %ux%u, from texture serial %llu (%ux%u format %#x%s), viewport 0's rates %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x",
                                          area.width, area.height, (unsigned long long)k->serial, im->w, im->h, im->d.format, im->scaled ? ", scaled" : "", k->rate[0], k->rate[1], k->rate[2], k->rate[3],
                                          k->rate[4], k->rate[5], k->rate[6], k->rate[7], k->rate[8], k->rate[9], k->rate[10], k->rate[11]);
    return att;
}
// Opens the pass over the bound targets: 0 = it cannot (no target can be an attachment), logged
static int rp_begin(const p_set_rt *rt, int has_rt, const vka_dstate *d) {
    vrs_key vk_; const int vrs = vrs_want(d, &vk_);
    if (R.on) { if ((!g_pass_keep || rt_same(rt, has_rt, &R.rt, R.has_rt)) && vrs_same(&vk_, vrs)) return 1; vka_rp_end(); }   // a new SET_RT of other targets ends the pass at its first draw (exec does not)
    if (PC.n && !rt_same(rt, has_rt, &PC.rt, 1)) pc_flush();                             // clears of other targets: done before
    if (vka_scale_on()) rp_scale_targets(rt, has_rt);
    VkRenderingAttachmentInfo ca[8], da = {0}, sa; uint32_t w = UINT32_MAX, h = UINT32_MAX, layers = UINT32_MAX, samples = 0, ow = UINT32_MAX, oh = UINT32_MAX;
    vka_img *fb_im[9]; uint32_t fb_lv[9]; int nfb = 0;   // the attachments' images and levels (vka_tex_feedback)
    memset(&R, 0, sizeof R);
    if (has_rt) R.rt = *rt; R.has_rt = has_rt;
    int n = has_rt ? (rt->n < 8 ? rt->n : 8) : 0;
    for (int i = 0; i < n; i++) {
        ca[i] = (VkRenderingAttachmentInfo){VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
        R.cf[i] = VK_FORMAT_UNDEFINED;
        const tex_t *t = rt->color[i]; if (!t) continue;
        vka_disc_hold = 1; vka_img *im = vka_tex_get(t, g_cb); vka_disc_hold = 0; vka_fmt f;
        const int dc = im && im->discarded; if (dc) im->discarded = 0;   // (DM_VK_DISCARD: taken here, used or not)
        if (!im || !vka_fmt_of(rt->has_cview[i] && rt->cview[i].set_format ? rt->cview[i].format : t->d.format, &f)) continue;
        if (!(im->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) || f.kind >= 3) { VRED_ONCE("colour target %d (format %#x) cannot be a Vulkan colour attachment: not drawn into", i, t->d.format); continue; }
        if (im->depth > 1 && !(im->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) continue;   // its slices are drawn into through 2D-array views (img_create)
        uint32_t lv, l0, nl; rt_range(im, &rt->cview[i], rt->has_cview[i], &lv, &l0, &nl);
        if (lv >= im->levels || !nl) continue;
        if (samples && im->samples != samples) { VRED_ONCE("colour targets of different sample counts"); continue; }
        vka_tex_own(im, g_cb);   // (a zero-shared image gets memory of its own before it is drawn into: no pass is open here)
        VkImageView v = vka_view(im, f.view, nl > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, lv, 1, l0, nl, NULL);
        if (!v) continue;
        if (dc) ca[i].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;   // (a whole-attachment clear below still wins)
        ca[i].imageView = v; R.cf[i] = f.view; R.ckind[i] = f.kind; samples = im->samples; fb_im[nfb] = im; fb_lv[nfb++] = lv;
        R.cim[R.nci] = im; R.clv[R.nci] = lv; R.cl0[R.nci++] = l0; R.scaled |= im->scaled;
        uint32_t lw = im->w >> lv ? im->w >> lv : 1, lh = im->h >> lv ? im->h >> lv : 1;
        R.cnl[i] = nl; R.cext[i] = (VkExtent2D){lw, lh};
        if (lw < w) w = lw; if (lh < h) h = lh; if (nl < layers) layers = nl;
        own_min(im, lv, lw, lh, &ow, &oh);
        vka_img_written(im);
    }
    R.ncolor = (uint32_t)n;
    VkRenderingAttachmentInfo *dp = NULL, *sp = NULL;
    if (has_rt && rt->depth) {
        vka_disc_hold = 1; vka_img *im = vka_tex_get(rt->depth, g_cb); vka_disc_hold = 0;
        const int dc = im && im->discarded; if (dc) im->discarded = 0;
        if (im && im->f.kind >= 3 && (im->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) && (!samples || im->samples == samples)) {
            uint32_t lv, l0, nl; rt_range(im, &rt->dview, rt->has_dview, &lv, &l0, &nl);
            if (lv < im->levels && nl) vka_tex_own(im, g_cb);
            VkImageView v = lv < im->levels && nl ? vka_view(im, im->f.vk, nl > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D, im->aspect, lv, 1, l0, nl, NULL) : VK_NULL_HANDLE;
            if (v) {
                da = (VkRenderingAttachmentInfo){VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = v, .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .loadOp = dc ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
                if (im->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) { dp = &da; R.df = im->f.vk; }
                if (im->aspect & VK_IMAGE_ASPECT_STENCIL_BIT) { sp = &da; R.sf = im->f.vk; }
                samples = im->samples; fb_im[nfb] = im; fb_lv[nfb++] = lv; R.scaled |= im->scaled;
                uint32_t lw = im->w >> lv ? im->w >> lv : 1, lh = im->h >> lv ? im->h >> lv : 1;
                R.dnl = nl; R.dext = (VkExtent2D){lw, lh};
                if (lw < w) w = lw; if (lh < h) h = lh; if (nl < layers) layers = nl;
                own_min(im, lv, lw, lh, &ow, &oh);
                vka_img_written(im);
            }
        } else if (im) VRED_ONCE("depth target (format %#x) cannot be a Vulkan depth attachment: drawn without depth", rt->depth->d.format);
    }
    R.again = nfb > 0;
    for (int i = 0; i < nfb; i++) { const int again = drawn_again(fb_im[i]); R.again &= again; }
    if (w == UINT32_MAX) {   // no attachment at all (rasterizer discard, or targets Vulkan cannot take): the viewport's size, for side effects
        if (!d->has_vp) { VRED_ONCE("a draw with no render target and no viewport: skipped"); return 0; }
        w = (uint32_t)fabsf(d->vp[0][2]); h = (uint32_t)fabsf(d->vp[0][3]); if (!w) w = 1; if (!h) h = 1; layers = 1;
    }
    R.area = (VkRect2D){{0, 0}, {w, h}}; R.layers = layers; R.samples = samples ? samples : 1;
    R.own = ow == UINT32_MAX ? R.area.extent : (VkExtent2D){ow, oh};
    // The pending clears of these targets (PC): loadOp CLEAR when one covers its attachment and the attachment is the render area, else vkCmdClearAttachments once the pass
    // begins when the rectangle is inside the render area and the attachment has the pass's layers, else outside before it begins
    int nlate = 0; vka_pclear *late[NPC];
    sa = da;
    for (int k = 0; k < PC.n; k++) {
        vka_pclear *c = &PC.c[k]; int ci = c->ci;
        int att = ci >= 0 ? ci < n && ca[ci].imageView && R.cnl[ci] == layers && R.cnl[ci] == c->nl
                          : R.dnl == layers && R.dnl == c->nl && (!(c->asp & VK_IMAGE_ASPECT_DEPTH_BIT) || dp) && (!(c->asp & VK_IMAGE_ASPECT_STENCIL_BIT) || sp);
        VkExtent2D e = ci >= 0 ? (ci < 8 ? R.cext[ci] : (VkExtent2D){0, 0}) : R.dext;
        int whole = att && !c->rc.offset.x && !c->rc.offset.y && c->rc.extent.width == w && c->rc.extent.height == h && e.width == w && e.height == h;
        int inarea = att && (uint32_t)c->rc.offset.x + c->rc.extent.width <= w && (uint32_t)c->rc.offset.y + c->rc.extent.height <= h;
        if (whole && !nlate) {   // (after a late one it would come first: late too)
            if (ci >= 0) { ca[ci].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; ca[ci].clearValue = c->in; }
            else { if (c->asp & VK_IMAGE_ASPECT_DEPTH_BIT) { da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; da.clearValue.depthStencil.depth = c->in.depthStencil.depth; }
                   if (c->asp & VK_IMAGE_ASPECT_STENCIL_BIT) { sa.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; sa.clearValue.depthStencil.stencil = c->in.depthStencil.stencil; } }
        } else if (inarea) late[nlate++] = c;
        else vka_clear_outside(c);
    }
    if (sp) sp = &sa;
    #undef INAREA
    #undef WHOLE
    VkRenderingFragmentShadingRateAttachmentInfoKHR fsr = {VK_STRUCTURE_TYPE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR, .imageView = vrs ? vrs_fill(&vk_, R.area.extent) : VK_NULL_HANDLE,
                                                           .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .shadingRateAttachmentTexelSize = {VRS_TEXEL, VRS_TEXEL}};
    // (-1: it wanted an attachment and none could be made: the draws after it with the same image do not open the pass again)
    if (vrs) { R.vrs = fsr.imageView ? 1 : -1; R.vrs_serial = vk_.serial; R.vrs_view = vk_.view; R.vrs_has_view = vk_.has_view; memcpy(R.vrs_rate, vk_.rate, 16); }
    vka_tex_feedback(fb_im, fb_lv, nfb);
    VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO, .pNext = fsr.imageView ? &fsr : NULL, .renderArea = R.area, .layerCount = layers, .colorAttachmentCount = (uint32_t)n, .pColorAttachments = ca,
                          .pDepthAttachment = dp, .pStencilAttachment = sp};
    if (vka_gp_active) {   // DM_VK_GPUPROF: what the pass is, for the step it ends
        char b[96]; size_t bn = (size_t)snprintf(b, sizeof b, "%ux%ux%u", w, h, layers);
        for (int i = 0; i < n && bn < sizeof b; i++) if (ca[i].imageView) bn += (size_t)snprintf(b + bn, sizeof b - bn, " c%d:%d%s", i, R.cf[i], ca[i].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR ? "C" : "");
        if (dp || sp) snprintf(b + bn, bn < sizeof b ? sizeof b - bn : 0, " d:%d%s", R.df ? R.df : R.sf, (dp ? dp : sp)->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR ? "C" : "");
        vka_gp_pass(b);
    }
    rts_note(w, h, d, dp || sp);
    vk.vkCmdBeginRendering(g_cb, &ri);
    R.on = 1; vka_n_rp++; { extern void vka_occl_pass_begin(void); vka_occl_pass_begin(); }   // Lichii: DM_VK_OCCL: a pending occlusion query begins in the pass (vka_exec.c)
    if (g_dyn_filter == 2) vka_dyn_invalidate();   // DM_VK_DYN_FILTER=2: the dynamic state set again at each pass (bisect)
    for (int k = 0; k < nlate; k++) { VkClearAttachment c = {late[k]->asp, late[k]->ci >= 0 ? (uint32_t)late[k]->ci : 0, late[k]->in}; VkClearRect cr = {late[k]->rc, 0, layers}; vk.vkCmdClearAttachments(g_cb, 1, &c, 1, &cr); }
    PC.n = 0;
    return 1;
}
int vka_pass_keep(void) { return g_pass_keep; }
// A game barrier (nvnCommandBufferBarrier) with a draw pass open. NVN orders the work before it against the work after it (ORDER_PRIMITIVES / ORDER_FRAGMENTS, the cache
// invalidations); the replay used to end the pass there and record a full barrier, so every barrier between draws into the same targets cost a pass end, a store and a
// load of every attachment on a tiler (the next draw reopens it with LOAD). Inside a pass Vulkan already keeps the attachment writes of draws in rasterization order, so
// what a barrier between two draws of one pass can order is: memory the earlier draws wrote with shader stores (the pass then ends at once, as nvn_mtl.m's OP_BARRIER
// does for a pass with shader writes), and an attachment of the pass that a later draw samples (a feedback read: the pass ends before that draw, bar_hazard). Everything
// else the draws read was written before the pass began, behind the barrier that ended what wrote it. DM_VK_BAR_KEEP=1 takes such barriers inside the pass (live;
// default 0 until phone-checked); the counts are in the replay statistics line either way
int vka_rp_game_barrier(uint32_t bits) {
    (void)bits;
    if (!R.on) return 0;
    g_bar_in++;
    if (R.swrite || !VKA_ENV("DM_VK_BAR_KEEP", 0)) return 0;
    R.bar_pending = 1; g_bar_kept++;
    return 1;
}
void vka_rp_bar_stats(char *b, size_t n, double frames) {
    static uint64_t i0, k0, l0;
    if (frames <= 0 || g_bar_in == i0) { if (n) b[0] = 0; i0 = g_bar_in; k0 = g_bar_kept; l0 = g_bar_late; return; }
    snprintf(b, n, "game barriers inside a draw pass per frame: %.1f, %.1f taken inside it (DM_VK_BAR_KEEP), %.1f of those ended it later at a draw sampling its targets or writing memory",
             (g_bar_in - i0) / frames, (g_bar_kept - k0) / frames, (g_bar_late - l0) / frames);
    i0 = g_bar_in; k0 = g_bar_kept; l0 = g_bar_late;
}
int vka_rp_is_open(void) { return R.on; }
int vka_rp_open_for(const p_set_rt *rt, int has_rt) { return R.on && rt_same(rt, has_rt, &R.rt, R.has_rt); }
// The draw about to come may start a new part of the submission: no pass is open over its targets and no clear waits for them (an open pass over other targets ends at it anyway)
int vka_rp_split_ok(const p_set_rt *rt, int has_rt) { return R.on ? !rt_same(rt, has_rt, &R.rt, R.has_rt) : PC.n ? has_rt && !rt_same(rt, has_rt, &PC.rt, 1) : 1; }
void vka_draw_cb_switch(VkCommandBuffer cb) { g_cb = cb; vka_dyn_invalidate(); }   // the submission goes on in another command buffer (vka_exec.c chunk): its bound state is gone
// Before a clear of these targets records anything (vka_tex_get may record a first upload): a pass over other targets ends, pending clears of other targets are done
void vka_rp_prep_clear(const p_set_rt *rt, int has_rt) {
    if (R.on) { if (!rt_same(rt, has_rt, &R.rt, R.has_rt)) vka_rp_end(); }
    else if (PC.n && !rt_same(rt, has_rt, &PC.rt, 1)) pc_flush();
}
// A clear of one of the bound targets (colour index ci, or depth / stencil when ci < 0) inside the render pass: an open pass over the same targets takes it as
// vkCmdClearAttachments (rasterization-ordered with its draws), a closed one opens over them with it (loadOp CLEAR). 0 = not here: the caller ends the pass and clears outside.
// rc is in the attachment's level (the scissored part), nl the layers the clear names: they must be the attachment's own, within the render area
int vka_rp_clear(const p_set_rt *rt, int has_rt, const vka_dstate *d, const vka_pclear *c) {
    (void)d;
    if (!g_cb || !has_rt || !draws_on()) return 0;
    if (R.on && !rt_same(rt, has_rt, &R.rt, R.has_rt)) return 0;
    if (!R.on) {
        if (PC.n && (!rt_same(rt, has_rt, &PC.rt, 1) || PC.n == NPC)) pc_flush();
        if (!PC.n) PC.rt = *rt;
        PC.c[PC.n++] = *c;
        return 1;
    }
    int ci = c->ci; uint32_t nl = c->nl; VkRect2D rc = c->rc;
    if (ci >= 0 ? ci >= 8 || !R.cf[ci] || R.cnl[ci] != nl || nl != R.layers : ((c->asp & VK_IMAGE_ASPECT_DEPTH_BIT) && !R.df) || ((c->asp & VK_IMAGE_ASPECT_STENCIL_BIT) && !R.sf) || R.dnl != nl || nl != R.layers) return 0;
    if ((uint32_t)rc.offset.x + rc.extent.width > R.area.extent.width || (uint32_t)rc.offset.y + rc.extent.height > R.area.extent.height) return 0;
    VkClearAttachment ca = {c->asp, ci >= 0 ? (uint32_t)ci : 0, c->in}; VkClearRect cr = {rc, 0, nl};
    vk.vkCmdClearAttachments(g_cb, 1, &ca, 1, &cr);
    return 1;
}

// ---------- Formats and fixed-function mappings ----------
// NVN vertex formats 0x01-0x30: four rows (1-4 components) of {UNORM8, SNORM8, UINT8, SINT8, FLOAT16, UNORM16, SNORM16, UINT16, SINT16, FLOAT32, UINT32, SINT32}
#define VF(n, s) VK_FORMAT_##n##_##s
static const VkFormat VROW[4][12] = {
    {VF(R8, UNORM), VF(R8, SNORM), VF(R8, UINT), VF(R8, SINT), VF(R16, SFLOAT), VF(R16, UNORM), VF(R16, SNORM), VF(R16, UINT), VF(R16, SINT), VF(R32, SFLOAT), VF(R32, UINT), VF(R32, SINT)},
    {VF(R8G8, UNORM), VF(R8G8, SNORM), VF(R8G8, UINT), VF(R8G8, SINT), VF(R16G16, SFLOAT), VF(R16G16, UNORM), VF(R16G16, SNORM), VF(R16G16, UINT), VF(R16G16, SINT), VF(R32G32, SFLOAT), VF(R32G32, UINT), VF(R32G32, SINT)},
    {VF(R8G8B8, UNORM), VF(R8G8B8, SNORM), VF(R8G8B8, UINT), VF(R8G8B8, SINT), VF(R16G16B16, SFLOAT), VF(R16G16B16, UNORM), VF(R16G16B16, SNORM), VF(R16G16B16, UINT), VF(R16G16B16, SINT), VF(R32G32B32, SFLOAT), VF(R32G32B32, UINT), VF(R32G32B32, SINT)},
    {VF(R8G8B8A8, UNORM), VF(R8G8B8A8, SNORM), VF(R8G8B8A8, UINT), VF(R8G8B8A8, SINT), VF(R16G16B16A16, SFLOAT), VF(R16G16B16A16, UNORM), VF(R16G16B16A16, SNORM), VF(R16G16B16A16, UINT), VF(R16G16B16A16, SINT), VF(R32G32B32A32, SFLOAT), VF(R32G32B32A32, UINT), VF(R32G32B32A32, SINT)},
};
static const VkFormat VSCALED[4][2][2] = {   // [components][8 / 16 bits][unsigned / signed]
    {{VF(R8, USCALED), VF(R8, SSCALED)}, {VF(R16, USCALED), VF(R16, SSCALED)}}, {{VF(R8G8, USCALED), VF(R8G8, SSCALED)}, {VF(R16G16, USCALED), VF(R16G16, SSCALED)}},
    {{VF(R8G8B8, USCALED), VF(R8G8B8, SSCALED)}, {VF(R16G16B16, USCALED), VF(R16G16B16, SSCALED)}}, {{VF(R8G8B8A8, USCALED), VF(R8G8B8A8, SSCALED)}, {VF(R16G16B16A16, USCALED), VF(R16G16B16A16, SSCALED)}}};
#undef VF
// The Vulkan format for NVN vertex format f whose shader input has class want (DMSH_VK_TYPE_*): the format's own when its class matches, else the same layout in that class
// (Vulkan wants the classes equal). An integer format into a float input keeps its own format and *retype says the input's class must change (DMSH_VK_TYPE_SINT / UINT):
// Maxwell's fetch puts the integer's bits in the register the shader bit-casts, so the vertex module is rewritten to declare that input as an integer vector (vka_spvpatch.c).
// VK_FORMAT_UNDEFINED = not mapped
static VkFormat vin_format(int f, int want, int *changed, int *retype) {
    *changed = 0; *retype = 0;
    int n = 0, col = -1;   // row (components) and column of VROW, or a scaled / packed format
    if (f >= 0x01 && f <= 0x30) { n = (f - 1) / 12 + 1; col = (f - 1) % 12; }
    else if (f >= 0x51 && f <= 0x68) {   // integers read as floats (nvn_mtl.m vconv_i2f): USCALED / SSCALED, none for 32 bits
        int i = (f - 0x51) >> 1, sg = (f - 0x51) & 1, bits = 8 << (i % 3); n = i / 3 + 1;
        if (bits < 32 && want == DMSH_VK_TYPE_FLOAT) return VSCALED[n - 1][bits == 16][sg];
        col = bits == 8 ? 2 + sg : bits == 16 ? 7 + sg : 10 + sg; *changed = want == DMSH_VK_TYPE_FLOAT;
        if (want == DMSH_VK_TYPE_FLOAT) return VROW[n - 1][col];
    } else {
        VkFormat p = f == 0x3D ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : f == 0x69 ? VK_FORMAT_A2B10G10R10_SNORM_PACK32 : f == 0x3F ? VK_FORMAT_B10G11R11_UFLOAT_PACK32 : f == 0x9A ? VK_FORMAT_B8G8R8A8_UNORM : VK_FORMAT_UNDEFINED;
        if (p && want != DMSH_VK_TYPE_FLOAT) { *changed = 1; return want == DMSH_VK_TYPE_UINT ? VK_FORMAT_R32_UINT : VK_FORMAT_R32_SINT; }
        return p;
    }
    static const int8_t cls[12] = {0, 0, 2, 1, 0, 0, 0, 2, 1, 0, 2, 1};   // DMSH_VK_TYPE_* of each column
    if (cls[col] == want) return VROW[n - 1][col];
    if (want == DMSH_VK_TYPE_FLOAT && retype) { *retype = cls[col]; return VROW[n - 1][col]; }
    *changed = 1;
    int bits = col < 4 ? 8 : col < 9 ? 16 : 32, sg = col == 1 || col == 3 || col == 6 || col == 8 || col == 11;
    if (want == DMSH_VK_TYPE_FLOAT) return bits < 32 ? VSCALED[n - 1][bits == 16][sg] : VROW[n - 1][9];
    int base = bits == 8 ? 2 : bits == 16 ? 7 : 10;   // the integer of the same width, in the class asked
    return VROW[n - 1][base + (want == DMSH_VK_TYPE_SINT)];
}
static VkBlendFactor bfac(int f) {
    switch (f) {
    case NVN_BLEND_FUNC_ZERO: return VK_BLEND_FACTOR_ZERO; case NVN_BLEND_FUNC_ONE: return VK_BLEND_FACTOR_ONE;
    case NVN_BLEND_FUNC_SRC_COLOR: return VK_BLEND_FACTOR_SRC_COLOR; case NVN_BLEND_FUNC_ONE_MINUS_SRC_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case NVN_BLEND_FUNC_SRC_ALPHA: return VK_BLEND_FACTOR_SRC_ALPHA; case NVN_BLEND_FUNC_ONE_MINUS_SRC_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case NVN_BLEND_FUNC_DST_ALPHA: return VK_BLEND_FACTOR_DST_ALPHA; case NVN_BLEND_FUNC_ONE_MINUS_DST_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case NVN_BLEND_FUNC_DST_COLOR: return VK_BLEND_FACTOR_DST_COLOR; case NVN_BLEND_FUNC_ONE_MINUS_DST_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case NVN_BLEND_FUNC_SRC_ALPHA_SATURATE: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    case NVN_BLEND_FUNC_SRC1_COLOR: return VK_BLEND_FACTOR_SRC1_COLOR; case NVN_BLEND_FUNC_ONE_MINUS_SRC1_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
    case NVN_BLEND_FUNC_SRC1_ALPHA: return VK_BLEND_FACTOR_SRC1_ALPHA; case NVN_BLEND_FUNC_ONE_MINUS_SRC1_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
    case NVN_BLEND_FUNC_CONSTANT_COLOR: return VK_BLEND_FACTOR_CONSTANT_COLOR; case NVN_BLEND_FUNC_ONE_MINUS_CONSTANT_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case NVN_BLEND_FUNC_CONSTANT_ALPHA: return VK_BLEND_FACTOR_CONSTANT_ALPHA; case NVN_BLEND_FUNC_ONE_MINUS_CONSTANT_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
    }
    return VK_BLEND_FACTOR_ONE;
}
static VkBlendOp bop(int e) { return e >= 1 && e <= 5 ? (VkBlendOp)(e - 1) : VK_BLEND_OP_ADD; }
static int is_src1(int f) { return f >= NVN_BLEND_FUNC_SRC1_COLOR && f <= NVN_BLEND_FUNC_ONE_MINUS_SRC1_ALPHA; }
static int zero_src1(int f) { return f == NVN_BLEND_FUNC_SRC1_COLOR || f == NVN_BLEND_FUNC_SRC1_ALPHA ? NVN_BLEND_FUNC_ZERO : f == NVN_BLEND_FUNC_ONE_MINUS_SRC1_COLOR || f == NVN_BLEND_FUNC_ONE_MINUS_SRC1_ALPHA ? NVN_BLEND_FUNC_ONE : f; }
// An advanced blend mode as fixed-function factors where one exists (nvn_mtl.m adv_blend: the Porter-Duff modes with uncorrelated overlap)
static blend_st adv_blend(blend_st b) {
    if (!b.adv) return b;
    enum { Z = NVN_BLEND_FUNC_ZERO, O = NVN_BLEND_FUNC_ONE, SA = NVN_BLEND_FUNC_SRC_ALPHA, ISA = NVN_BLEND_FUNC_ONE_MINUS_SRC_ALPHA, DA = NVN_BLEND_FUNC_DST_ALPHA, IDA = NVN_BLEND_FUNC_ONE_MINUS_DST_ALPHA };
    static const uint8_t pd[][4] = {
        [NVN_BLEND_ADVANCED_MODE_ZERO] = {Z, Z, Z, Z},        [NVN_BLEND_ADVANCED_MODE_SRC] = {O, Z, O, Z},           [NVN_BLEND_ADVANCED_MODE_DST] = {Z, O, Z, O},
        [NVN_BLEND_ADVANCED_MODE_SRC_OVER] = {O, ISA, O, ISA}, [NVN_BLEND_ADVANCED_MODE_DST_OVER] = {IDA, O, IDA, O},
        [NVN_BLEND_ADVANCED_MODE_SRC_IN] = {DA, Z, DA, Z},     [NVN_BLEND_ADVANCED_MODE_DST_IN] = {Z, SA, Z, SA},
        [NVN_BLEND_ADVANCED_MODE_SRC_OUT] = {IDA, Z, IDA, Z},  [NVN_BLEND_ADVANCED_MODE_DST_OUT] = {Z, ISA, Z, ISA},
        [NVN_BLEND_ADVANCED_MODE_SRC_ATOP] = {DA, ISA, Z, O},  [NVN_BLEND_ADVANCED_MODE_DST_ATOP] = {IDA, SA, O, Z},
        [NVN_BLEND_ADVANCED_MODE_XOR] = {IDA, ISA, IDA, ISA},  [NVN_BLEND_ADVANCED_MODE_PLUS] = {O, O, O, O},
        [NVN_BLEND_ADVANCED_MODE_PLUS_CLAMPED] = {O, O, O, O}, [NVN_BLEND_ADVANCED_MODE_PLUS_CLAMPED_ALPHA] = {O, O, O, O},
    };
    const uint8_t *f = b.adv < sizeof pd / sizeof *pd && pd[b.adv][0] ? pd[b.adv] : NULL;
    if (!f || b.adv_ovl || (b.adv_npm && f[0] != O && f[0] != Z)) { VRED_ONCE("advanced blend mode %#x has no fixed-function equivalent: the state's blend functions are used", (unsigned)b.adv); return b; }
    b.src_rgb = b.adv_npm && f[0] == O ? SA : f[0]; b.dst_rgb = f[1]; b.src_a = f[2]; b.dst_a = f[3];
    b.eq_rgb = b.eq_a = NVN_BLEND_EQUATION_ADD;
    return b;
}
// NVN primitive → Vulkan topology; *expand: 1 quads, 2 line loop (indices made on the CPU), 0 none; -1 = not drawable
static VkPrimitiveTopology topology(int prim, int *expand) {
    *expand = 0;
    switch (prim) {
    case NVN_DRAW_PRIMITIVE_POINTS: return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    case NVN_DRAW_PRIMITIVE_LINES: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    case NVN_DRAW_PRIMITIVE_LINE_LOOP: *expand = 2; return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
    case NVN_DRAW_PRIMITIVE_LINE_STRIP: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
    case NVN_DRAW_PRIMITIVE_TRIANGLES: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    case NVN_DRAW_PRIMITIVE_TRIANGLE_STRIP: case NVN_DRAW_PRIMITIVE_QUAD_STRIP: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;   // a quad strip rasterizes as the triangle strip of its vertices
    case NVN_DRAW_PRIMITIVE_TRIANGLE_FAN: case NVN_DRAW_PRIMITIVE_POLYGON: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
    case NVN_DRAW_PRIMITIVE_QUADS: *expand = 1; return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    case NVN_DRAW_PRIMITIVE_LINES_ADJACENCY: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY;
    case NVN_DRAW_PRIMITIVE_LINE_STRIP_ADJACENCY: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY;
    case NVN_DRAW_PRIMITIVE_TRIANGLES_ADJACENCY: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY;
    case NVN_DRAW_PRIMITIVE_TRIANGLE_STRIP_ADJACENCY: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
    case NVN_DRAW_PRIMITIVE_PATCHES: return VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
    }
    *expand = -1; return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
}
static VkPrimitiveTopology topo_class(VkPrimitiveTopology t) {   // the pipeline's topology: one of each class, the draw sets its own dynamically
    switch (t) {
    case VK_PRIMITIVE_TOPOLOGY_POINT_LIST: return t;
    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST: case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP: case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY: case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    case VK_PRIMITIVE_TOPOLOGY_PATCH_LIST: return t;
    default: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    }
}

// ---------- Guest memory as descriptors ----------
static int cpu_read(uint64_t addr, void *out, size_t n) {   // guest bytes as the CPU sees them now
    // Lichii: addr may be the game's own (a GPU address the game wrote into its data): read at its host pointer
    if (vka_addr(addr, n, NULL, NULL, NULL)) { memcpy(out, (const void *)(uintptr_t)nvn_direct_host_of(addr), n); return 1; }
    return !plat_mem_read(addr, out, n);
}
static int rd_cb(void *ctx, uint64_t addr, void *out, size_t n) { (void)ctx; return cpu_read(addr, out, n); }
// ---------- VRAM vertex cache (Lichii) ----------
// Guest RAM is system memory the GPU imports (vka_mem.c: a host-pointer import, not device local), so every vertex fetch from it crosses PCIe: in Duskbloods' lobby the
// vertex streams alone were ~20 ms of a ~33 ms GPU frame (runs ab1-ab3). A bound vertex range is read from a device-local copy instead, made in an upload batch (which goes
// to the queue before the part it is recorded beside, vka_dev.c "Upload batches"). A copy is never written again once a draw may read it: a refresh goes to a new place
// (the clean bytes copied from the old one on the GPU, the CPU-written pages from guest RAM), and the old place is reused once the last submission that read it is done.
//   - CPU writes: the dirty tracker's pages of the memory the CPU writes (for a virtual pool, the physical pool behind it: nvn_vpool_phys), stamped and protected before
//     the copy; a range is checked once a submission (and again after a GPU write or an invalidation);
//   - GPU writes (copies, fills, inline updates, stores into storage buffers, texture → buffer copies; vka_tex.c gw_add, and pages raw global memory stores wrote once
//     their submission is done): marked per 64 KiB of the buffer the GPU addresses (vka_addr_run: a virtual pool's range and its physical pool are the same bytes there)
//     with the writer's fence. A range under a write not yet done reads guest RAM (the upload batch could run before the write); once it is done, the range is copied again;
//   - a range refreshed or under GPU writes again and again (4 times, each within 3 frames of the last) reads guest RAM for 300 frames, unprotected;
//   - budget: one device-local arena (DM_VK_VB_CACHE_MB, default 3072, at most a quarter of the free device budget), first fit; when it is full, the copies bound least
//     recently are dropped (their places reused once their submissions are done);
//   - ranges of more than 64 MiB (VC_MAXR: a bound size is the whole pool behind the mesh, not what the draw reads; DM_VK_VB_BIG=1, vc_prefix, caches only the first bytes the draw
//     reads: the key is that prefix, so everything below is the ordinary range above), not in one placed segment, or in a virtual pool not backed by one run of physical pages read guest RAM.
// Not cached: index buffers (bound without a size), uniform buffers (the DM_VK_XP_UB_VRAM experiment, run ab3: no gain, and its copies went stale), transform feedback (not on Vulkan).
// DM_VK_VB_CACHE=0 (live): every stream reads guest RAM. Replay thread only (the GPU-write hooks run on it too)
enum { VC_N = 1 << 16, VC_PROBE = 64, VC_GWR = 1 << 16, VC_GWR_SHIFT = 16, VC_LATE = 4096 };
#define VC_NONE (~(VkDeviceSize)0)
#define VC_MAXR ((uint64_t)64 << 20)
enum { VW_OFF, VW_SIZE, VW_TABLE, VW_UNTRACKED, VW_SPLIT, VW_SEGMENT, VW_GPU, VW_CHURN, VW_FULL, VW_BATCH, VW_N };   // why a range reads guest RAM
static const char *const g_vw_name[VW_N] = {"switched off", "over 64 MiB", "table full", "untracked", "virtual pages not one run", "not one segment",
                                            "GPU write not done", "written again and again", "arena full", "no upload batch"};
typedef struct {
    uint64_t addr, size;                   // the bound range (the key)
    const uint8_t *phys; const void *span; // where the CPU writes its bytes and the dirty tracker's range there
    VkBuffer sb; VkDeviceSize so;          // the bytes as the GPU addresses them (vka_addr_run): copied from there, GPU writes matched there
    uint64_t vgen, mgen;                   // nvn_sparse_gen / vka_mem_gen at the resolve
    uint64_t stamp, gwchk, ep, fence;      // dirty generation at the copy, GPU-write generation it includes, cache epoch, last submission that read it
    uint64_t msub, mgw, mep;               // validated in this submission at this GPU-write generation and epoch (memo)
    VkDeviceSize off;                      // the copy in the arena (VC_NONE: none)
    uint32_t last, rframe, cool;           // frame last bound, frame of the last refresh, end of a cooldown
    uint8_t live, kind, why, churn, mok, gpu;   // gpu: a GPU write was seen over it once (DM_VK_VB_NOGPU); kind: 1 tracked directly, 2 through a virtual pool, 0 untracked (why); mok, why: the memo's answer
    uint64_t hash;                         // of the first 256 bytes as the CPU saw them at the copy (vc_watch)
    uint64_t sha, shs; uint32_t shi;       // DM_VK_VB_SHARE: the key of the containing copy this range is served from, and its table index + 1 (0: none; this entry then holds no copy)
} vc_ent;
static vc_ent *g_vc; static VkBuffer g_vc_buf; static VkDeviceMemory g_vc_mem; static VkDeviceSize g_vc_size, g_vc_used; static int g_vc_failed;
static uint64_t g_vc_ep = 1, g_vc_gwgen = 1;
static uint64_t g_vc_wn, g_vc_wseen, g_vc_wbad;   // vc_watch: checks, changes the tracker had seen, changes it had not
static uint64_t g_vc_hit, g_vc_miss, g_vc_why[VW_N], g_vc_new, g_vc_rcpu, g_vc_rgpu, g_vc_rep, g_vc_bytes_g, g_vc_bytes_v, g_vc_evict, g_vc_trk[3];
// The arena's free places (sorted, merged) and the places waiting for their last reader's fence
typedef struct { VkDeviceSize off, len; } vc_ext;
static vc_ext *g_vfree; static int g_nvfree, g_cvfree;
static struct { VkDeviceSize off, len; uint64_t fence; } g_vlate[VC_LATE]; static int g_nvlate;
// GPU writes: per 64 KiB of a buffer (hashed: a collision costs a copy or a guest-RAM bind, never a stale one), the newest write's generation and fence (UINT64_MAX: in
// the submission being recorded, given its fence at the commit); writes over more than 64 MiB go to g_vgw_all
static struct { uint64_t gen, fence, key; } g_vgw[VC_GWR], g_vgw_all;   // key: the last writer's buffer + region (burst counters: a hit by another key may be a hash collision)
// Lichii, burst counters (2026-11-30, the sub-20 fps collapse): vgw_all marks by cause (not placed, 4 GiB or more, list full); pending-write refusals by what matched (the all
// mark, a slot this range's own region last wrote, a slot another buffer/region last wrote); cooldowns started (pending write, refresh); shared serving: a container refused
// while the stream's own bytes had no pending write, a container in cooldown; pending write calls and bytes
static uint64_t g_vb_all[3], g_vb_trig[3], g_vb_cool[2], g_vb_sh_refused, g_vb_sh_clean, g_vb_sh_cooled, g_vb_pend, g_vb_pend_bytes; static int g_vgw_why;
static uint64_t g_vgw_f, g_vb_gwr[3], g_vb_gwr_bytes; static int g_vc_prebar;   // vgw_state's latest fence; DM_VK_VB_GW_REFRESH: refreshed, pending in this submission, over budget
static uint32_t *g_vgw_cur; static int g_nvgw_cur, g_cvgw_cur; static int g_vgw_all_cur;
static struct { uint64_t a, n, fence; } g_vgw_done[1024]; static int g_nvgw_done, g_vgw_done_lost;   // done writes reported under the image table's lock (gml_poll), marked at the next bind
uint64_t nvn_sparse_gen(void); int nvn_vpool_phys(uint64_t a, uint64_t n, const uint8_t **phys);   // hle_nvn.c
uint64_t vka_rp_fence(void); uint64_t vka_frame(void); uint64_t vka_mem_gen(void);   // vka_exec.c: the fence of the submission being recorded, the frame; vka_mem.c
static uint64_t g_vc_sub = 1;   // submissions committed (vka_vc_gpu_commit): the validation memo's clock

static int vc_init(void) {
    if (g_vc_buf || g_vc_failed) return g_vc_buf != VK_NULL_HANDLE;
    g_vc_failed = 1;
    VkDeviceSize want = (VkDeviceSize)VKA_ENV("DM_VK_VB_CACHE_MB", 3072) << 20; uint64_t use, bud;
    if (vka_mem_budget(&use, &bud) && bud > use && want > (bud - use) / 4) want = (bud - use) / 4 & ~(VkDeviceSize)0xFFFFF;
    if (want < (16u << 20)) { VRED("VRAM vertex cache: %llu MiB is too small: vertex streams read guest RAM", (unsigned long long)(want >> 20)); return 0; }
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = want, .usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    if (vk.vkCreateBuffer(V.dev, &bi, NULL, &g_vc_buf)) { g_vc_buf = VK_NULL_HANDLE; VRED("VRAM vertex cache: no buffer: vertex streams read guest RAM"); return 0; }
    VkMemoryRequirements mr; vk.vkGetBufferMemoryRequirements(V.dev, g_vc_buf, &mr);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
    if (ai.memoryTypeIndex == UINT32_MAX || vk.vkAllocateMemory(V.dev, &ai, NULL, &g_vc_mem) || vk.vkBindBufferMemory(V.dev, g_vc_buf, g_vc_mem, 0) || !(g_vc = calloc(VC_N, sizeof *g_vc))
        || !(g_vfree = malloc(64 * sizeof *g_vfree))) {
        if (g_vc_mem) vk.vkFreeMemory(V.dev, g_vc_mem, NULL);
        vk.vkDestroyBuffer(V.dev, g_vc_buf, NULL); g_vc_buf = VK_NULL_HANDLE; free(g_vc); g_vc = NULL; VRED("VRAM vertex cache: no device memory: vertex streams read guest RAM"); return 0; }
    g_cvfree = 64; g_nvfree = 1; g_vfree[0] = (vc_ext){0, want}; g_vc_size = want;
    vka_mem_grew(mr.size); g_vc_failed = 0;
    VLOG("VRAM vertex cache: %llu MiB of device memory (type %u)", (unsigned long long)(want >> 20), ai.memoryTypeIndex);
    return 1;
}

// ---- The arena: first fit over the free places; a place a draw may still read waits for its fence
static void vc_free_now(VkDeviceSize off, VkDeviceSize len) {
    int i = 0; while (i < g_nvfree && g_vfree[i].off < off) i++;
    int prev = i > 0 && g_vfree[i - 1].off + g_vfree[i - 1].len == off, next = i < g_nvfree && off + len == g_vfree[i].off;
    if (prev && next) { g_vfree[i - 1].len += len + g_vfree[i].len; memmove(&g_vfree[i], &g_vfree[i + 1], (size_t)(g_nvfree - i - 1) * sizeof *g_vfree); g_nvfree--; }
    else if (prev) g_vfree[i - 1].len += len;
    else if (next) { g_vfree[i].off = off; g_vfree[i].len += len; }
    else {
        if (g_nvfree == g_cvfree) { vc_ext *n = realloc(g_vfree, 2 * (size_t)g_cvfree * sizeof *g_vfree); if (!n) { VRED_ONCE("VRAM vertex cache: out of memory for its free list: places are lost"); return; } g_vfree = n; g_cvfree *= 2; }
        memmove(&g_vfree[i + 1], &g_vfree[i], (size_t)(g_nvfree - i) * sizeof *g_vfree); g_vfree[i] = (vc_ext){off, len}; g_nvfree++;
    }
    g_vc_used -= len;
}
static void vc_reclaim(void) {
    uint64_t done = vka_done(); int k = 0;
    for (int i = 0; i < g_nvlate; i++) { if (g_vlate[i].fence <= done) vc_free_now(g_vlate[i].off, g_vlate[i].len); else g_vlate[k++] = g_vlate[i]; }
    g_nvlate = k;
}
static void vc_free_later(VkDeviceSize off, VkDeviceSize len, uint64_t fence) {
    if (g_nvlate == VC_LATE) vc_reclaim();
    if (g_nvlate == VC_LATE) { vka_wait_done(g_vlate[0].fence, vka_hang_ns()); vc_reclaim(); }   // (4096 places waiting: the oldest is a frame or two away)
    if (g_nvlate == VC_LATE) { VRED_ONCE("VRAM vertex cache: a place is lost (its reader's fence did not come)"); return; }
    g_vlate[g_nvlate].off = off; g_vlate[g_nvlate].len = len; g_vlate[g_nvlate].fence = fence; g_nvlate++;
}
static VkDeviceSize vc_len(uint64_t size) { return (size + 255) & ~(VkDeviceSize)255; }
static void vc_drop(vc_ent *e) { if (e->off != VC_NONE) { vc_free_later(e->off, vc_len(e->size), e->fence); e->off = VC_NONE; } }
static VkDeviceSize vc_take(VkDeviceSize len) {
    for (int i = 0; i < g_nvfree; i++) if (g_vfree[i].len >= len) {
        VkDeviceSize off = g_vfree[i].off; g_vfree[i].off += len; g_vfree[i].len -= len;
        if (!g_vfree[i].len) { memmove(&g_vfree[i], &g_vfree[i + 1], (size_t)(g_nvfree - i - 1) * sizeof *g_vfree); g_nvfree--; }
        g_vc_used += len; return off;
    }
    return VC_NONE;
}
// A place of len bytes: the waiting places reclaimed, then the copies bound least recently dropped (older than 600, 120, 30, 8, then 2 frames) until one fits
static VkDeviceSize vc_alloc(VkDeviceSize len, uint32_t f) {
    VkDeviceSize off = vc_take(len); if (off != VC_NONE) return off;
    vc_reclaim(); if ((off = vc_take(len)) != VC_NONE) return off;
    // Lichii: a sweep that found no room is not run again in the same frame (binds only make entries younger): with the arena full of copies bound in the last 2 frames,
    // each failed bind swept the 64K table 5 times (~0.4 ms; ~1000 binds a frame in the match: 1 fps)
    static uint32_t full_f = ~0u;
    if (full_f == f) return VC_NONE;
    static const uint32_t ages[] = {600, 120, 30, 8, 2};
    for (size_t a = 0; a < sizeof ages / sizeof *ages; a++) {
        for (uint32_t i = 0; i < VC_N; i++) { vc_ent *e = &g_vc[i]; if (e->live && e->off != VC_NONE && f - e->last > ages[a]) { vc_drop(e); g_vc_evict++; } }
        vc_reclaim(); if ((off = vc_take(len)) != VC_NONE) return off;
    }
    full_f = f;
    return VC_NONE;
}

// ---- GPU writes
static uint32_t vgw_slot(VkBuffer b, VkDeviceSize r) { return (uint32_t)((((uint64_t)(uintptr_t)b ^ r * 0x9E3779B97F4A7C15ull) * 0xff51afd7ed558ccdull) >> 32) & (VC_GWR - 1); }
static int g_vgw_changed;   // a slot took a write in this vgw_range call
static void vgw_set(uint64_t *gen, uint64_t *fence, uint64_t f) {   // a slot (or g_vgw_all) takes a write of fence f (UINT64_MAX: this submission's)
    if (*fence == UINT64_MAX && f == UINT64_MAX) return;   // (pending in this submission already: a range under it reads guest RAM until the write is done)
    *gen = g_vc_gwgen + 1; g_vgw_changed = 1;
    if (*fence != UINT64_MAX && (f == UINT64_MAX || f > *fence)) *fence = f;
}
static void vgw_all(uint64_t f) { if (f == UINT64_MAX && g_vgw_all.fence != UINT64_MAX) g_vgw_all_cur = 1; vgw_set(&g_vgw_all.gen, &g_vgw_all.fence, f); }
static void vgw_mark(VkBuffer b, VkDeviceSize off, uint64_t n, uint64_t f) {
    uint64_t r0 = off >> VC_GWR_SHIFT, r1 = (off + n - 1) >> VC_GWR_SHIFT;
    if (r1 - r0 >= VC_GWR) { g_vb_all[1]++; vgw_all(f); return; }   // (4 GiB and more: every range)
    for (uint64_t r = r0; r <= r1; r++) {
        uint32_t s = vgw_slot(b, r);
        if (f == UINT64_MAX && g_vgw[s].fence != UINT64_MAX) {   // its fence comes at the commit
            if (g_nvgw_cur == g_cvgw_cur) { uint32_t *p = realloc(g_vgw_cur, (size_t)(g_cvgw_cur ? 2 * g_cvgw_cur : 1024) * sizeof *p); if (!p) { g_vb_all[2]++; vgw_all(f); return; } g_vgw_cur = p; g_cvgw_cur = g_cvgw_cur ? 2 * g_cvgw_cur : 1024; }
            g_vgw_cur[g_nvgw_cur++] = s;
        }
        vgw_set(&g_vgw[s].gen, &g_vgw[s].fence, f); g_vgw[s].key = (uint64_t)(uintptr_t)b ^ r * 0x9E3779B97F4A7C15ull;
    }
}
static void mir_gw(VkBuffer b, VkDeviceSize o, uint64_t n, uint64_t f);   // DM_VK_SB_MIRROR (below, before ssbo_desc)
static uint64_t g_mir_inval;   // DM_VK_SB_MIRROR: GPU writes nobody followed (vka_vc_invalidate), up to this fence: taken at the next submission's start
static void vgw_range(uint64_t addr, uint64_t n, uint64_t f) {   // [addr, addr + n) written by the GPU at fence f, in buffer terms
    if (!n) return;   // (followed from the start, cache made or not: a range copied later may lie under a write still in flight)
    static uint64_t la, ln, lsub;   // the same pending write again in this submission (a storage buffer bound draw after draw): nothing new
    if (f == UINT64_MAX && addr == la && n == ln && lsub == g_vc_sub) return;
    if (f == UINT64_MAX) { la = addr; ln = n; lsub = g_vc_sub; g_vb_pend++; g_vb_pend_bytes += n; }
    g_vgw_changed = 0;
    while (n) {
        VkBuffer b; VkDeviceSize o; uint64_t k = vka_addr_run(addr, n, &b, &o);
        if (!k) { g_vb_all[0]++; vgw_all(f); mir_gw(VK_NULL_HANDLE, 0, 0, f); break; }   // (not placed: every range, to be safe)
        mir_gw(b, o, k, f); vgw_mark(b, o, k, f); addr += k; n -= k;
    }
    if (g_vgw_changed) g_vc_gwgen++;
}
// Lichii, burst log (2026-11-30): each distinct GPU write of 32 MiB or more (address, size, source, shader) once, the first 64; their count a frame in the bursts line
static uint64_t g_vb_big, g_vb_big_bytes;
void vka_vc_gpu_write(uint64_t addr, uint64_t n, int tag, uint64_t key) {
    if (n >= (32u << 20) && VKA_ENV("DM_VK_BURST_LOG", 0)) {   // (test runs only: DM_VK_BURST_LOG=1)
        static const char *const src[] = {"buffer copy", "buffer fill", "inline update", "storage buffer the shader may write (whole bound range)", "texel buffer the shader may write", "texture → buffer copy"};
        static struct { uint64_t a, n, key; int tag; } seen[64]; static int nseen;
        int i = 0; while (i < nseen && !(seen[i].a == addr && seen[i].n == n && seen[i].tag == tag && seen[i].key == key)) i++;
        if (i == nseen && nseen < 64) { seen[nseen++] = (typeof(seen[0])){addr, n, key, tag};
            VLOG("VRAM vertex cache: big GPU write #%d: %#llx + %.1f MiB, %s, shader %016llx, frame %llu", nseen, (unsigned long long)addr, n / 1048576.0, tag >= 0 && tag < 6 ? src[tag] : "?",
                 (unsigned long long)key, (unsigned long long)vka_frame()); }
        g_vb_big++; g_vb_big_bytes += n;
    }
    vgw_range(addr, n, UINT64_MAX);
}   // vka_tex.c gw_add: a GPU write recorded in this submission
void vka_vc_gpu_commit(uint64_t fence) {   // vka_tex.c vka_tex_gw_commit: this submission's writes get its fence
    for (int i = 0; i < g_nvgw_cur; i++) if (g_vgw[g_vgw_cur[i]].fence == UINT64_MAX) g_vgw[g_vgw_cur[i]].fence = fence;
    g_nvgw_cur = 0;
    if (g_vgw_all_cur && g_vgw_all.fence == UINT64_MAX) g_vgw_all.fence = fence;
    g_vgw_all_cur = 0;
    g_vc_sub++;   // (also ends vgw_range's repeat filter: the next submission's writes are new)
}
void vka_vc_gpu_done(uint64_t addr, uint64_t n, uint64_t fence) {   // vka_tex.c gml_poll (under its lock): a done write found by a raw global memory log
    if (g_nvgw_done == (int)(sizeof g_vgw_done / sizeof *g_vgw_done)) { g_vgw_done_lost = 1; return; }
    g_vgw_done[g_nvgw_done].a = addr; g_vgw_done[g_nvgw_done].n = n; g_vgw_done[g_nvgw_done].fence = fence; g_nvgw_done++;
}
void vka_vc_invalidate(void) { g_vc_ep++; __atomic_store_n(&g_mir_inval, vka_rp_fence(), __ATOMIC_RELAXED); }   // GPU writes the host could not follow (a raw global memory log full or missing): every copy is made again
static uint64_t g_vc_late_gw, g_vc_late_pages, g_vc_gml_unread;   // Lichii: raw global stores found only after their submission (pages that changed a slot, pages); logs bound unread
static void vgw_done_flush(void) {
    if (g_vgw_done_lost) { g_vgw_done_lost = 0; g_vc_ep++; }
    for (int i = 0; i < g_nvgw_done; i++) { const uint64_t g = g_vc_gwgen; vgw_range(g_vgw_done[i].a, g_vgw_done[i].n, g_vgw_done[i].fence); g_vc_late_pages++; g_vc_late_gw += g_vc_gwgen != g; }
    g_nvgw_done = 0;
}
// GPU writes over e since its copy: 0 none, 1 done (copy it again), 2 one not done (read guest RAM)
static int vgw_state(const vc_ent *e) {
    uint64_t gen = 0, f = 0; int why = 0;
    if (g_vgw_all.gen > e->gwchk) { gen = g_vgw_all.gen; f = g_vgw_all.fence; }
    for (uint64_t r = e->so >> VC_GWR_SHIFT, r1 = (e->so + e->size - 1) >> VC_GWR_SHIFT; r <= r1; r++) {
        uint32_t s = vgw_slot(e->sb, r);
        if (g_vgw[s].gen > e->gwchk) { gen = 1; if (g_vgw[s].fence > f) { f = g_vgw[s].fence; why = g_vgw[s].key == ((uint64_t)(uintptr_t)e->sb ^ r * 0x9E3779B97F4A7C15ull) ? 1 : 2; } }
    }
    g_vgw_why = why; g_vgw_f = f;
    if (!gen) return 0;
    return f == UINT64_MAX || f > vka_done() ? 2 : 1;
}

// ---- Ranges
static void vc_resolve(vc_ent *e) {   // where the CPU writes e's bytes and where the GPU addresses them
    e->vgen = nvn_sparse_gen(); e->mgen = vka_mem_gen(); e->kind = 0;
    if (vka_addr_run(e->addr, e->size, &e->sb, &e->so) < e->size) { e->why = VW_SEGMENT; return; }
    e->phys = (const uint8_t *)(uintptr_t)e->addr;
    if ((e->span = nvn_dirty_span(e->phys, e->size))) { e->kind = 1; return; }
    int r = nvn_vpool_phys(e->addr, e->size, &e->phys);
    if (r > 0 && (e->span = nvn_dirty_span(e->phys, e->size))) { e->kind = 2; return; }
    e->why = r < 0 ? VW_SPLIT : VW_UNTRACKED;
}
// A refresh or a GPU write not done, at frame f: 1 = the range has been at it 4 times, each within 3 frames of the last: guest RAM for 30 frames (DM_VK_VB_COOL; 300 until
// 2026-11-30: a burst of pending GPU writes then held thousands of ranges in guest RAM for 10-30 s, cool30 run: collapsed frames 3.1 % -> 0.9 %)
static int vc_churn(vc_ent *e, uint32_t f) {
    // Lichii: count once per frame, not per validation (~46 submissions a frame made one pending GPU write a 300-frame cooldown); DM_VK_VB_CHURN_SUB=1: the old count
    if (e->churn && e->rframe == f && !VKA_ENV("DM_VK_VB_CHURN_SUB", 0)) return 0;
    e->churn =f - e->rframe <= 3 ? (uint8_t)(e->churn + 1) : 1; e->rframe = f;
    if (e->churn < 4) return 0;
    e->churn = 0; e->cool = f + (uint32_t)VKA_ENV("DM_VK_VB_COOL", 30); vc_drop(e); return 1;   // Lichii: DM_VK_VB_COOL = the cooldown in frames
}
// Sampled check (every 1024th bind from VRAM): the first 256 bytes of the range as the CPU sees them against their hash at the copy. A change the dirty tracker and the
// GPU-write marks did not see is a copy shown stale: counted and logged ([RED], the first 8)
uint64_t dm_guest_read_mapped(void *dst, uintptr_t a, size_t n);   // hle_svc.c
static uint64_t vc_hash(const vc_ent *e) {
    uint8_t b[256]; size_t n = e->size < sizeof b ? (size_t)e->size : sizeof b; uint64_t h = 1469598103934665603ull;
    dm_guest_read_mapped(b, (uintptr_t)e->phys, n);
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}
static int vgw_state(const vc_ent *e);
static void vc_watch(const vc_ent *e) {
    g_vc_wn++;
    if (!e->hash || vc_hash(e) == e->hash) return;   // (0: copied on the GPU after a write not done yet: the CPU's bytes at the copy were not the copy's)
    if (nvn_dirty_since_span(e->span, e->phys, e->size < 256 ? e->size : 256, e->stamp) || vgw_state(e)) { g_vc_wseen++; return; }   // (copied again at its next check)
    if (++g_vc_wbad <= 8) VRED("VRAM vertex cache: the range %#llx+%#llx (%s) changed with no CPU write or GPU write seen since its copy: draws read stale vertices", (unsigned long long)e->addr,
                               (unsigned long long)e->size, e->kind == 2 ? "through a virtual pool" : "tracked directly");
}
// e copied into a new place in an upload batch: all of it (full), or [lo, hi) from guest RAM and the rest from its old copy. 0 = not copied, why in *why
static int vc_copy(vc_ent *e, int full, size_t lo, size_t hi, uint32_t f, int *why) {
    if (e->off == VC_NONE) full = 1;
    VkDeviceSize len = vc_len(e->size), off = vc_alloc(len, f);
    if (off == VC_NONE) { *why = VW_FULL; return 0; }
    VkCommandBuffer ub = vka_up_begin();
    if (!ub || !vka_up_is(ub)) { if (ub) vka_up_end(); vc_free_now(off, len); *why = VW_BATCH; return 0; }
    e->stamp = nvn_dirty_now(); nvn_dirty_protect(e->phys, e->size);   // (the stamp before the GPU reads the bytes: a write after it is seen at the next check)
    e->hash = vc_hash(e);
    if (full) { lo = 0; hi = e->size; }
    if (g_vc_prebar) { vka_barrier(ub); e->hash = 0; }   // DM_VK_VB_GW_REFRESH: after the earlier submissions' writes on the queue
    VkBufferCopy c = {e->so + lo, off + lo, hi - lo}; vk.vkCmdCopyBuffer(ub, e->sb, g_vc_buf, 1, &c);
    VkBufferCopy keep[2]; uint32_t nk = 0;
    if (!full && lo) keep[nk++] = (VkBufferCopy){e->off, off, lo};
    if (!full && hi < e->size) keep[nk++] = (VkBufferCopy){e->off + hi, off + hi, e->size - hi};
    if (nk) vk.vkCmdCopyBuffer(ub, g_vc_buf, g_vc_buf, nk, keep);   // (the old place was written by an earlier batch, which ended with a full barrier)
    vka_barrier(ub); vka_up_end();
    g_vc_bytes_g += hi - lo; g_vc_bytes_v += e->size - (hi - lo);
    vc_drop(e); e->off = off; e->ep = g_vc_ep;
    return 1;
}
// Lichii: DM_VK_VB_DYN=1 (live, default 0): a small range the CPU rewrites every frame ("written again and again") is refreshed in VRAM each time instead of reading guest RAM for 300
// frames: the same copy path as any CPU write (stamped and protected before the copy, only the dirty part copied), so it cannot be stale; it only skips the churn cooldown.
// Bounded per range (DM_VK_VB_DYN_KB, default 256 KiB) and per frame (DM_VK_VB_DYN_MB bytes copied, default 8): past either, the old cooldown rule applies. GPU writes still cool down.
static uint64_t g_vc_imemo, g_vc_dyn, g_vc_dyn_bytes, g_vc_big;   // refreshes the cooldown would have refused, their bytes; streams of ranges over 64 MiB served from VRAM (DM_VK_VB_BIG)
static int vc_dyn_ok(uint32_t f, uint64_t bytes) {
    static uint32_t df; static uint64_t used;
    if (!VKA_ENV("DM_VK_VB_DYN", 0) || bytes > ((uint64_t)VKA_ENV("DM_VK_VB_DYN_KB", 256) << 10)) return 0;
    if (df != f) { df = f; used = 0; }
    if (used + bytes > ((uint64_t)VKA_ENV("DM_VK_VB_DYN_MB", 8) << 20)) return 0;
    used += bytes; g_vc_dyn++; g_vc_dyn_bytes += bytes; return 1;
}
// DM_VK_VB_SHARE (live, default 1): a range not copied yet (or copied on its own) is served from a copy that contains it. The copies are indexed by the 4 MiB blocks they cover
// (8 ways a block, the largest kept; entries are checked when read, so a stale way costs nothing). Only the first bind of a range in a submission looks (a hit is kept as a link).
// The shared copy is a range like any other, so it is checked for CPU writes and GPU writes over all its bytes and refreshed or put in cooldown as a whole; if it refuses, the range
// falls back to its own copy. The offset into it is a multiple of 16 (the vertex alignment the guest's own address had).
enum { VC_X = 4096, VC_XW = 8, VC_XS = 22 };
static uint32_t g_vcx[VC_X][VC_XW]; static uint64_t g_vc_shared;   // streams served by a shared copy
static void vc_ix_add(const vc_ent *e) {
    uint32_t idx = (uint32_t)(e - g_vc) + 1;
    for (uint64_t k = e->addr >> VC_XS, k1 = (e->addr + e->size - 1) >> VC_XS; k <= k1; k++) {
        uint32_t *w = g_vcx[k & (VC_X - 1)]; int vi = 0; uint64_t vs = ~0ull;
        for (int i = 0; i < VC_XW; i++) {
            if (w[i] == idx) { vi = -1; break; }
            const vc_ent *x = w[i] ? &g_vc[w[i] - 1] : NULL; uint64_t s = x && x->live && x->off != VC_NONE ? x->size : 0;
            if (s < vs) { vs = s; vi = i; }
        }
        if (vi >= 0 && vs <= e->size) w[vi] = idx;
    }
}
static vc_ent *vc_find(const vc_ent *e, uint32_t f) {   // the smallest copy that contains e's range and is in use (not in cooldown)
    const uint32_t *w = g_vcx[(e->addr >> VC_XS) & (VC_X - 1)]; vc_ent *best = NULL;
    for (int i = 0; i < VC_XW; i++) if (w[i]) {
        vc_ent *c = &g_vc[w[i] - 1];
        if (c != e && c->live && c->off != VC_NONE && c->kind && (int32_t)(c->cool - f) <= 0 && c->addr <= e->addr && e->addr + e->size <= c->addr + c->size
            && !((e->addr - c->addr) & 15) && (!best || c->size < best->size)) best = c;
    }
    return best;
}
// The copy of [addr, addr + size) for this draw: 1 = *b / *o are it, 0 = read guest RAM
static int vc_serve(vc_ent *e, uint32_t f, VkBuffer *b, VkDeviceSize *o, int quiet);
static int vc_bind(uint64_t addr, uint64_t size, VkBuffer *b, VkDeviceSize *o) {
    #define VC_NO(w) do { g_vc_miss++; g_vc_why[w]++; return 0; } while (0)
    static int was_on;
    const int on = VKA_ENV("DM_VK_VB_CACHE", 1) != 0;
    if (on != was_on) { was_on = on; if (on) g_vc_ep++; }   // (switched on again: every copy is made again)
    if (!on) VC_NO(VW_OFF);
    if (size > VC_MAXR) VC_NO(VW_SIZE);
    if (!vc_init()) return 0;
    if (g_nvgw_done || g_vgw_done_lost) vgw_done_flush();
    const uint32_t f = (uint32_t)vka_frame();
    uint64_t h = (addr ^ size * 0x9E3779B97F4A7C15ull) * 0xff51afd7ed558ccdull; vc_ent *e = NULL, *old = NULL;
    for (uint32_t i = 0; i < VC_PROBE; i++) {
        vc_ent *x = &g_vc[(h + i) & (VC_N - 1)];
        if (!x->live) { old = x; break; }   // (slots are never emptied: the chain ends here)
        if (x->addr == addr && x->size == size) { e = x; break; }
        if (f - x->last > 2 && (!old || (int32_t)(x->last - old->last) < 0)) old = x;   // the least recently bound, if not bound in the last 2 frames
    }
    if (!e) {   // a new range, in an empty slot or in place of the least recently bound one of the neighbourhood
        if (!old) VC_NO(VW_TABLE);
        if (old->live) { vc_drop(old); g_vc_evict++; }
        e = old; memset(e, 0, sizeof *e); e->live = 1; e->addr = addr; e->size = size; e->off = VC_NONE; e->rframe = f - 100; e->cool = f;
        vc_resolve(e); g_vc_trk[e->kind]++;
    }
    #undef VC_NO
    e->last = f;
    if (VKA_ENV("DM_VK_VB_SHARE", 1)) {   // served by a copy that contains the range (found at the first bind in a submission, kept while it holds)
        vc_ent *c = e->shi ? &g_vc[e->shi - 1] : NULL;
        if (c && !(c->live && c->off != VC_NONE && c->addr == e->sha && c->size == e->shs)) c = NULL;
        if (c && (int32_t)(c->cool - f) > 0) g_vb_sh_cooled++;
        if (!c && !(e->msub == g_vc_sub && e->mgw == g_vc_gwgen && e->mep == g_vc_ep)) c = vc_find(e, f);
        if (c && vc_serve(c, f, b, o, 1)) {   // (the container is validated like any range: its CPU writes, GPU writes, churn and last bind all cover these bytes)
            e->shi = (uint32_t)(c - g_vc) + 1; e->sha = c->addr; e->shs = c->size; vc_drop(e);
            *o += e->addr - c->addr; g_vc_shared++; return 1; }
        if (c) { g_vb_sh_refused++; if (e->kind && !vgw_state(e)) g_vb_sh_clean++; }   // (burst counters: would the stream's own bytes have been fine)
        e->shi = 0;
    }
    return vc_serve(e, f, b, o, 0);
}
// e's copy validated and made (quiet: a refusal is not counted: the caller reads another way)
static int vc_serve(vc_ent *e, uint32_t f, VkBuffer *b, VkDeviceSize *o, int quiet) {
    #define VC_NO(w) do { if (!quiet) { g_vc_miss++; g_vc_why[w]++; } return 0; } while (0)
    e->last = f;
    if (e->msub == g_vc_sub && e->mgw == g_vc_gwgen && e->mep == g_vc_ep) {   // validated in this submission, nothing changed since
        if (!e->mok) VC_NO(e->why);
        if (!(++g_vc_hit & 1023)) vc_watch(e); e->fence = vka_rp_fence(); *b = g_vc_buf; *o = e->off; return 1;
    }
    e->msub = g_vc_sub; e->mgw = g_vc_gwgen; e->mep = g_vc_ep; e->mok = 0;
    if ((int32_t)(e->cool - f) > 0) { e->why = VW_CHURN; VC_NO(VW_CHURN); }
    // A mapping or a segment changed, or the pool went (a new pool over the same memory has a span of its own, and its bytes were not tracked before it): resolved
    // again, copied again if its memory moved
    if (e->vgen != nvn_sparse_gen() || e->mgen != vka_mem_gen() || (e->kind && nvn_dirty_span(e->phys, e->size) != e->span)) {
        const uint8_t *p = e->phys; const void *sp = e->span; VkBuffer sb = e->sb; VkDeviceSize so = e->so; int k = e->kind;
        vc_resolve(e); if (e->kind != k || e->phys != p || e->span != sp || e->sb != sb || e->so != so) vc_drop(e);
    }
    if (!e->kind) VC_NO(e->why);
    const int gw = vgw_state(e);
    // Lichii, flicker bisect (2026-11-30, live, default 0): DM_VK_VB_NOGPU=1 never serves a range from VRAM once a GPU write was seen over it (guest RAM from then on)
    if (gw) e->gpu = 1;
    if (e->gpu && VKA_ENV("DM_VK_VB_NOGPU", 0)) { e->gwchk = g_vc_gwgen; e->why = VW_GPU; VC_NO(VW_GPU); }
    // Lichii, burst fix (2026-11-30): DM_VK_VB_GW_REFRESH (live, default 1; 0 = the old rule below). A write not done yet but in an earlier submission (a real fence) is
    // before the upload batch on the queue (one queue: the batch is submitted after every committed submission, vka_exec.c), so the copy is made on the GPU after it, with a
    // barrier first: VRAM instead of guest RAM, and no cooldown. A write in this submission (fence not known yet) still reads guest RAM. Bounded by DM_VK_VB_GW_MB a frame (64).
    if (gw == 2 && g_vgw_f != UINT64_MAX && !V.multi && VKA_ENV("DM_VK_VB_GW_REFRESH", 1)) {
        static uint32_t rf; static uint64_t used;
        if (rf != f) { rf = f; used = 0; }
        if (used + e->size <= ((uint64_t)VKA_ENV("DM_VK_VB_GW_MB", 64) << 20) && g_nvlate < VC_LATE / 2) {   // (each refresh frees a place later: not into vc_free_later's wait)
            const int fresh = e->off == VC_NONE; int why; g_vc_prebar = 1; const int ok = vc_copy(e, 1, 0, e->size, f, &why); g_vc_prebar = 0;
            if (!ok) { e->msub = 0; e->why = (uint8_t)why; VC_NO(why); }
            used += e->size; g_vb_gwr[0]++; g_vb_gwr_bytes += e->size; g_vc_hit++;
            if (fresh) { g_vc_new++; if (VKA_ENV("DM_VK_VB_SHARE", 1)) vc_ix_add(e); } else g_vc_rgpu++;
            e->gwchk = g_vc_gwgen; e->mok = 1; e->fence = vka_rp_fence(); *b = g_vc_buf; *o = e->off; return 1;
        }
        if (!quiet) g_vb_gwr[2]++;
    } else if (gw == 2 && g_vgw_f == UINT64_MAX && !quiet) g_vb_gwr[1]++;
    if (gw == 2) { if (!quiet) g_vb_trig[g_vgw_why]++; if (VKA_ENV("DM_VK_VB_COOL_GW", 1) && !VKA_ENV("DM_VK_VB_GW_REFRESH", 1) && vc_churn(e, f)) g_vb_cool[0]++; e->why = VW_GPU; VC_NO(VW_GPU); }
    int full = e->off == VC_NONE || e->ep != g_vc_ep || gw == 1; size_t lo = 0, hi = e->size;
    if (full || nvn_dirty_bounds_since(e->span, e->phys, e->size, e->stamp, &lo, &hi)) {
        if (VKA_ENV("DM_VK_VB_FULL", 0)) { full = 1; lo = 0; hi = e->size; }   // flicker bisect: DM_VK_VB_FULL=1 copies the whole range, never keeps bytes of the old copy
        const int fresh = e->off == VC_NONE;
        if (!fresh && !vc_dyn_ok(f, full ? e->size : hi - lo) && vc_churn(e, f)) { g_vb_cool[1]++; e->why = VW_CHURN; VC_NO(VW_CHURN); }
        int why; if (!vc_copy(e, full, lo, hi, f, &why)) { e->msub = 0; e->why = (uint8_t)why; VC_NO(why); }   // (not memoized: the next bind tries again)
        if (fresh) { g_vc_new++; if (VKA_ENV("DM_VK_VB_SHARE", 1)) vc_ix_add(e); } else if (gw == 1) g_vc_rgpu++; else if (full) g_vc_rep++; else g_vc_rcpu++;
        // flicker bisect: DM_VK_VB_LATE=1 serves a copy made or refreshed in this submission only from the next one on (guest RAM until then)
        if (VKA_ENV("DM_VK_VB_LATE", 0)) { e->gwchk = g_vc_gwgen; e->why = VW_BATCH; VC_NO(VW_BATCH); }
    }
    #undef VC_NO
    e->gwchk = g_vc_gwgen; e->mok = 1;
    if (!(++g_vc_hit & 1023)) vc_watch(e); e->fence = vka_rp_fence(); *b = g_vc_buf; *o = e->off; return 1;
}
// The replay statistics' line (vka_exec.c, every 300 frames): per frame, then the totals
void vka_vc_stats(char *b, size_t n, double frames) {
    static uint64_t h0, m0, w0[VW_N], c0[4], y0[2], ev0, fl0;
    if (!g_vc || frames <= 0) { if (n) b[0] = 0; return; }
    uint64_t faults, preps; nvn_dirty_stats(&faults, &preps);
    const uint64_t c[4] = {g_vc_new, g_vc_rcpu, g_vc_rgpu, g_vc_rep};
    size_t k = (size_t)snprintf(b, n, "VRAM vertex cache per frame: %.0f streams from VRAM, %.0f from guest RAM (", (g_vc_hit - h0) / frames, (g_vc_miss - m0) / frames);
    for (int i = 0, any = 0; i < VW_N && k < n; i++) if (g_vc_why[i] > w0[i]) { k += (size_t)snprintf(b + k, n - k, "%s%s %.1f", any ? ", " : "", g_vw_name[i], (g_vc_why[i] - w0[i]) / frames); any = 1; }
    if (k < n) k += (size_t)snprintf(b + k, n - k, "); copies %.2f new, %.2f after a CPU write, %.2f after a GPU write, %.2f after an invalidation; %.3f MiB from guest RAM, %.3f MiB kept from "
                                     "the old copy; %.1f dropped for room; tracked pool memory: %.0f CPU writes seen; arena %.0f of %.0f MiB (%d places waiting for their fence); since the start: "
                                     "ranges tracked %llu directly, %llu through a virtual pool, %llu untracked; sampled checks %llu, changes seen %llu, unseen %llu",
                                     (c[0] - c0[0]) / frames, (c[1] - c0[1]) / frames, (c[2] - c0[2]) / frames, (c[3] - c0[3]) / frames, (g_vc_bytes_g - y0[0]) / frames / 1048576.0,
                                     (g_vc_bytes_v - y0[1]) / frames / 1048576.0, (g_vc_evict - ev0) / frames, (faults - fl0) / frames, g_vc_used / 1048576.0, g_vc_size / 1048576.0, g_nvlate,
                                     (unsigned long long)g_vc_trk[1], (unsigned long long)g_vc_trk[2], (unsigned long long)g_vc_trk[0], (unsigned long long)g_vc_wn,
                                     (unsigned long long)g_vc_wseen, (unsigned long long)g_vc_wbad);
    { static uint64_t d0, db0, g0, im0, sh0; if (k < n) snprintf(b + k, n - k, "; DM_VK_VB_DYN %.2f refreshes a frame (%.3f MiB), DM_VK_VB_BIG %.1f streams of ranges over 64 MiB from VRAM (%.1f index scans saved by the memo); DM_VK_VB_SHARE %.1f streams from a shared (containing) copy", (g_vc_dyn - d0) / frames, (g_vc_dyn_bytes - db0) / frames / 1048576.0, (g_vc_big - g0) / frames, (g_vc_imemo - im0) / frames, (g_vc_shared - sh0) / frames);
      d0 = g_vc_dyn; db0 = g_vc_dyn_bytes; g0 = g_vc_big; im0 = g_vc_imemo; sh0 = g_vc_shared; }
    { static uint64_t lg0, lp0, gu0; VLOG("VRAM vertex cache per frame: %.2f raw global store pages found after their submission (%.2f changed a tracked range), %.2f store logs bound unread",
        (g_vc_late_pages - lp0) / frames, (g_vc_late_gw - lg0) / frames, (g_vc_gml_unread - gu0) / frames); lg0 = g_vc_late_gw; lp0 = g_vc_late_pages; gu0 = g_vc_gml_unread; }
    if (VKA_ENV("DM_VK_BURST_LOG", 0)) { static uint64_t gr0[3], grb0, a0[3], t0[3], k0[2], sr0, sc0, so0, p0, pb0, bg0, bgb0;
      VLOG("VRAM vertex cache bursts per frame: whole-memory GPU-write marks %.2f (not placed %.2f, 4 GiB+ %.2f, list full %.2f); pending-write refusals %.1f (the whole-memory mark %.1f, "
           "own region %.1f, another buffer/region in the slot %.1f); cooldowns started %.2f (pending write %.2f, refreshes %.2f); shared copy refused %.1f (stream's own bytes clean %.1f), "
           "container in cooldown %.1f; pending GPU writes %.1f (%.3f MiB), of 32 MiB or more %.2f (%.1f MiB); DM_VK_VB_GW_REFRESH copies %.1f (%.2f MiB), refused: write in this "
           "submission %.1f, over budget or places %.1f",
           (g_vb_all[0] + g_vb_all[1] + g_vb_all[2] - a0[0] - a0[1] - a0[2]) / frames, (g_vb_all[0] - a0[0]) / frames, (g_vb_all[1] - a0[1]) / frames, (g_vb_all[2] - a0[2]) / frames,
           (g_vb_trig[0] + g_vb_trig[1] + g_vb_trig[2] - t0[0] - t0[1] - t0[2]) / frames, (g_vb_trig[0] - t0[0]) / frames, (g_vb_trig[1] - t0[1]) / frames, (g_vb_trig[2] - t0[2]) / frames,
           (g_vb_cool[0] + g_vb_cool[1] - k0[0] - k0[1]) / frames, (g_vb_cool[0] - k0[0]) / frames, (g_vb_cool[1] - k0[1]) / frames, (g_vb_sh_refused - sr0) / frames, (g_vb_sh_clean - sc0) / frames,
           (g_vb_sh_cooled - so0) / frames, (g_vb_pend - p0) / frames, (g_vb_pend_bytes - pb0) / frames / 1048576.0, (g_vb_big - bg0) / frames, (g_vb_big_bytes - bgb0) / frames / 1048576.0,
           (g_vb_gwr[0] - gr0[0]) / frames, (g_vb_gwr_bytes - grb0) / frames / 1048576.0, (g_vb_gwr[1] - gr0[1]) / frames, (g_vb_gwr[2] - gr0[2]) / frames);
      memcpy(a0, g_vb_all, sizeof a0); memcpy(t0, g_vb_trig, sizeof t0); memcpy(k0, g_vb_cool, sizeof k0); sr0 = g_vb_sh_refused; sc0 = g_vb_sh_clean; so0 = g_vb_sh_cooled; p0 = g_vb_pend; pb0 = g_vb_pend_bytes; bg0 = g_vb_big; bgb0 = g_vb_big_bytes; memcpy(gr0, g_vb_gwr, sizeof gr0); grb0 = g_vb_gwr_bytes; }
    h0 = g_vc_hit; m0 = g_vc_miss; memcpy(w0, g_vc_why, sizeof w0); memcpy(c0, c, sizeof c0); y0[0] = g_vc_bytes_g; y0[1] = g_vc_bytes_v; ev0 = g_vc_evict; fl0 = faults;
}
// Lichii, opt-in experiments DM_VK_XP_UB_BAR / DM_VK_XP_SB_BAR (bytes, default 0 = off): a fragment-stage uniform buffer (UB), a read-only storage buffer of the fragment stage or
// of a dispatch (SB) of up to that many bytes is copied at every draw into the BAR ring (vka_bar_scratch: DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT) and that span is bound, so the shader
// reads VRAM, not guest RAM over PCIe. Nothing is kept between draws, so a CPU write cannot leave a copy stale. A range with a GPU write not done (vgw_state 2: the cache's
// tracker, which hashes buffer + 64 KiB region, so a neighbour's write skips it too) is not copied: it is bound in place as before. Returns 0 = take the old path
static uint64_t g_xb_bytes[2], g_xb_n[2], g_xb_nobar[2], g_xb_cap[2], g_xb_fail[2], g_xb_gpu[2];   // [0] UB, [1] SB
static int bar_copy(int k, uint64_t cap, uint64_t addr, uint64_t size, uint64_t pad, VkDeviceSize align, VkDescriptorBufferInfo *bi) {
    if (!cap || !size) return 0;
    if (size > cap) { g_xb_cap[k]++; return 0; }
    VkBuffer b; VkDeviceSize o;
    if (vka_addr_run(addr, size, &b, &o) >= size) { vc_ent e = {.sb = b, .so = o, .size = size}; if (vgw_state(&e) == 2) { g_xb_gpu[k]++; return 0; } }
    vka_span s; if (!vka_bar_scratch(size + pad, align, &s)) { g_xb_nobar[k]++; return 0; }
    if (!cpu_read(addr, s.ptr, size)) { g_xb_fail[k]++; return 0; }   // (the old path then reads zeros / binds nothing, as before)
    if (pad) memset((uint8_t *)s.ptr + size, 0, pad);
    g_xb_bytes[k] += size + pad; g_xb_n[k]++;
    *bi = (VkDescriptorBufferInfo){s.buf, s.off, size + pad}; return 1;
}
static uint64_t g_mir_full[4];   // DM_VK_SB_MIRROR whole copies by cause: ranges past MIR_P (or past the end), GPU write not placed, invalidation, CPU write log lost
static uint64_t g_mb_st[6];   // DM_VK_SB_MIRROR_BOUND (below, mb_tally)
static uint64_t g_mir_excl;   // Lichii DM_VK_SB_MIRROR_GW_OFF_MB: segments no longer mirrored after a huge GPU write
static uint64_t g_mir_defer[2];   // Lichii DM_VK_SB_MIRROR_COPY_MB: syncs that left bytes for later, the bytes left
static uint64_t g_mir_st[6];   // Lichii DM_VK_SB_MIRROR (mir_bind): bindings served, bound in place (copy pending or a GPU write in this submission), not mirrored, syncs that copied, bytes copied, whole-segment copies
static uint64_t g_sbvc[4];   // Lichii DM_VK_SB_VC (ssbo_desc): served, refused by the cache, no size known, copy offset not storage-aligned
static void census_stats(double frames);   // (below: DM_VK_CENSUS)
void vka_xb_stats(char *b, size_t n, double frames) {
    static uint64_t y0[2], n0[2], b0[2], c0[2], f0[2], g0[2];
    census_stats(frames);
    { static uint64_t s0[4]; uint64_t d[4]; for (int k = 0; k < 4; k++) { d[k] = g_sbvc[k] - s0[k]; s0[k] = g_sbvc[k]; }   // Lichii: DM_VK_SB_VC
      if (d[0] | d[1] | d[2] | d[3]) VLOG("storage buffers from the VRAM cache per frame (DM_VK_SB_VC): %.1f served, %.1f refused by the cache, %.1f no size, %.1f copy not aligned",
                                          d[0] / frames, d[1] / frames, d[2] / frames, d[3] / frames); }
    { static uint64_t s0[6]; uint64_t d[6]; int any = 0; for (int k = 0; k < 6; k++) { d[k] = g_mir_st[k] - s0[k]; s0[k] = g_mir_st[k]; any |= d[k] != 0; }   // Lichii: DM_VK_SB_MIRROR
      uint64_t flt, prp; nvn_dirty_stats(&flt, &prp); static uint64_t flt0; const double fpf = (flt - flt0) / frames; flt0 = flt; uint64_t w1, p1, k1; nvn_dirty_times(&w1, &p1, &k1); static uint64_t w0, p0, k0; const double tw = (double)(w1 - w0), tp = (double)(p1 - p0), tt = (double)(k1 - k0); w0 = w1; p0 = p1; k0 = k1;
      if (any) VLOG("storage-buffer mirror per frame (DM_VK_SB_MIRROR): %.1f bindings served, %.1f in place (copy pending or GPU write), %.1f not mirrored; %.1f syncs copied %.2f MiB, %.2f whole-segment copies; %.0f tracked-page faults (all users), handling them %.2f ms, re-protecting %.2f ms, protection changes %.2f ms",
                    d[0] / frames, d[1] / frames, d[2] / frames, d[3] / frames, d[4] / frames / 1048576.0, d[5] / frames, fpf, tw / frames / 1e6, tp / frames / 1e6, tt / frames / 1e6);
      static uint64_t f0[4]; uint64_t e[4]; for (int k = 0; k < 4; k++) { e[k] = g_mir_full[k] - f0[k]; f0[k] = g_mir_full[k]; }
      static uint64_t df0[2]; const double dfs = (g_mir_defer[0] - df0[0]) / frames, dfb = (g_mir_defer[1] - df0[1]) / frames / 1048576.0; df0[0] = g_mir_defer[0]; df0[1] = g_mir_defer[1];
      if (any) VLOG("storage-buffer mirror whole copies caused per frame: %.2f ranges past %d, %.2f GPU writes not placed, %.2f invalidations, %.2f CPU write logs lost",
                    e[0] / frames, VKA_ENV("DM_VK_SB_MIRROR_P", 8192), e[1] / frames, e[2] / frames, e[3] / frames);
      if (any && VKA_ENV("DM_VK_BURST_LOG", 0) && VKA_ENV("DM_VK_SB_MIRROR_COPY_MB", 0)) VLOG("storage-buffer mirror per frame: over DM_VK_SB_MIRROR_COPY_MB %d: %.2f syncs left %.1f MiB for later",
                    VKA_ENV("DM_VK_SB_MIRROR_COPY_MB", 0), dfs, dfb);
      static uint64_t b0[6]; uint64_t c[6]; for (int k = 0; k < 6; k++) { c[k] = g_mb_st[k] - b0[k]; b0[k] = g_mb_st[k]; }
      if (any && VKA_ENV("DM_VK_SB_MIRROR_BOUND", 0))
          VLOG("storage-buffer mirror pages per frame (DM_VK_SB_MIRROR_BOUND): %.2f MiB bound by draws, %.2f MiB copied, %.2f MiB of the copied also bound; bindings %.1f marked, %.1f of no known size, %.1f over 16 MiB",
               c[0] * 4096.0 / frames / 1048576.0, c[1] * 4096.0 / frames / 1048576.0, c[2] * 4096.0 / frames / 1048576.0, c[3] / frames, c[4] / frames, c[5] / frames); }
    if (!g_xb_n[0] && !g_xb_n[1] && !g_xb_nobar[0] && !g_xb_nobar[1] && !g_xb_cap[0] && !g_xb_cap[1] && !g_xb_fail[0] && !g_xb_fail[1] && !g_xb_gpu[0] && !g_xb_gpu[1]) { if (n) b[0] = 0; return; }
    snprintf(b, n, "BAR ring per frame (DM_VK_XP_UB_BAR): UB %.1f bindings, %.1f KiB copied; fallbacks: %.1f no BAR type, %.1f over the cap, %.1f read failed, %.1f GPU write not done. "
             "(DM_VK_XP_SB_BAR): SB %.1f bindings, %.1f KiB copied; fallbacks: %.1f no BAR type, %.1f over the cap, %.1f read failed, %.1f GPU write not done",
             (g_xb_n[0] - n0[0]) / frames, (g_xb_bytes[0] - b0[0]) / frames / 1024.0, (g_xb_nobar[0] - y0[0]) / frames, (g_xb_cap[0] - c0[0]) / frames, (g_xb_fail[0] - f0[0]) / frames, (g_xb_gpu[0] - g0[0]) / frames,
             (g_xb_n[1] - n0[1]) / frames, (g_xb_bytes[1] - b0[1]) / frames / 1024.0, (g_xb_nobar[1] - y0[1]) / frames, (g_xb_cap[1] - c0[1]) / frames, (g_xb_fail[1] - f0[1]) / frames, (g_xb_gpu[1] - g0[1]) / frames);
    for (int k = 0; k < 2; k++) { y0[k] = g_xb_nobar[k]; n0[k] = g_xb_n[k]; b0[k] = g_xb_bytes[k]; c0[k] = g_xb_cap[k]; f0[k] = g_xb_fail[k]; g0[k] = g_xb_gpu[k]; }
}
// A uniform buffer: bound in place when Vulkan's offset alignment allows, else a copy of what the CPU sees now (a GPU write earlier in this submission is missed: logged)
// xcap: DM_VK_XP_UB_BAR's cap for this binding (0 = not an experiment's)
static int ubo_desc(uint64_t addr, uint64_t size, VkDescriptorBufferInfo *bi, uint64_t xcap) {
    if (!size || size > V.ub_range) size = size ? V.ub_range : 65536 < V.ub_range ? 65536 : V.ub_range;
    if (bar_copy(0, xcap, addr, size, 0, V.ub_align, bi)) return 1;
    VkBuffer b; VkDeviceSize o;
    uint64_t run = vka_addr_run(addr, size, &b, &o);
    if (run && !(o % V.ub_align) && !(addr % V.ub_align)) { *bi = (VkDescriptorBufferInfo){b, o, run}; return 1; }
    vka_span s; if (!vka_scratch(size, V.ub_align, &s)) return 0;
    if (!cpu_read(addr, s.ptr, size)) { memset(s.ptr, 0, size); VRED_ONCE("uniform buffer at %#llx is not readable: it reads zeros", (unsigned long long)addr); }
    else if (run) VRED_ONCE("uniform buffer at %#llx is not %llu-byte aligned: bound as a copy of the CPU's bytes", (unsigned long long)addr, (unsigned long long)V.ub_align);
    else VRED_ONCE("uniform buffer at %#llx is not in placed guest RAM: bound as a copy of the CPU's bytes", (unsigned long long)addr);
    *bi = (VkDescriptorBufferInfo){s.buf, s.off, size}; return 1;
}
// Lichii: DM_VK_SB_MIRROR (live, default 1 since mirp2 2026-11-30: C-E 36.8 -> 28.6 ms a frame; 0 = bind in place): a read-only storage buffer is bound to a VRAM mirror of the placed guest-RAM segment it lies in, at the same offset, instead of
// reading guest RAM over PCIe. Nsight 2026-11-29: direct mode's shaders wait on L1TEX-class loads 59 % of the time against 17 % in the normal renderer; the census (C-E):
// ~25,500 read-only storage bindings a frame, 64 MiB to 1 GiB each, all in 2 placed buffers of 1,032 MiB, so per-range copies (DM_VK_SB_VC) thrash. A mirror is the whole
// segment, copied once with its pages write-protected. At each submission's start (vka_draw_sub_begin: in its own command buffer, after the barrier that orders it behind
// the earlier work on its queue), the pages the CPU wrote since (the dirty tracker's second log: nvn_dirty_take_mirror, protected again as they are taken) and the ranges
// the GPU wrote (vgw_range) are copied again, then a barrier before the draws. The game's NVN queues run on several Vulkan queues, which no barrier orders: a mirror
// whose last reader or pending writer on another queue is not done waits (bound in place) until it is. A GPU write recorded in this submission, a mirror made in it, or
// a copy still pending bind in place until the next submission's start. A segment table change re-checks each mirror; one whose segment moved or went is dropped.
// shortcut: pages the dirty tracker never arms (the front end's command records) and the completion thread's event and counter writes are not followed; upgrade if a shader reads those through a storage buffer
enum { MIR_N = 8, MIR_P = 8192, MIR_Q = NVN_DIRECT_MAX_QUEUES };
typedef struct { VkBuffer src, buf; VkDeviceMemory mem; const uint8_t *h; VkDeviceSize size; uint64_t mgen, sub, gpu_sub, wfence, rf[MIR_Q]; int failed, full, wq, np; VkBufferCopy p[MIR_P]; uint64_t *bmb, *bmc; uint32_t bf; uint64_t used; int excl; } mir_t;   // bmb, bmc: DM_VK_SB_MIRROR_BOUND's page bitmaps (bound, copied)
static mir_t g_mir[MIR_N]; static int g_nmir;
// Lichii (DM_VK_SB_MIRROR_BOUND=1, live): each frame, the mirrors' 4 KiB pages that draws bind (by the binding's known size: its own, else the descriptor's) against
// the pages the syncs copied, summed over frames and logged with the mirror's line: how much of the copy volume an upload of only the bound ranges (the normal
// renderer's buffer cache) would skip. Bindings of no known size bind to the segment's end and are only counted.
// shortcut: bindings over 16 MiB are only counted, not marked; fine for a measurement
static uint64_t g_mb_fr = ~0ull;   // g_mb_st (above):   // pages bound, copied, copied and bound; bindings marked, of no known size, over 16 MiB
static void mb_mark(uint64_t **bm, const mir_t *m, VkDeviceSize o, uint64_t n) {
    if (!n || o >= m->size || (!*bm && !(*bm = calloc((m->size >> 12) / 64 + 1, 8)))) return;
    const uint64_t e = (o + n < m->size ? o + n : m->size) - 1;
    for (uint64_t p = o >> 12; p <= e >> 12; p++) (*bm)[p >> 6] |= 1ull << (p & 63);
}
static void mb_tally(void) {   // a new frame: last frame's pages into g_mb_st, bitmaps cleared
    if (vka_frame() == g_mb_fr) return;
    g_mb_fr = vka_frame();
    for (int i = 0; i < g_nmir; i++) {
        mir_t *m = &g_mir[i]; const size_t w = (m->size >> 12) / 64 + 1;
        for (size_t k = 0; k < w && (m->bmb || m->bmc); k++) {
            const uint64_t x = m->bmb ? m->bmb[k] : 0, y = m->bmc ? m->bmc[k] : 0;
            g_mb_st[0] += __builtin_popcountll(x); g_mb_st[1] += __builtin_popcountll(y); g_mb_st[2] += __builtin_popcountll(x & y);
        }
        if (m->bmb) memset(m->bmb, 0, w * 8);
        if (m->bmc) memset(m->bmc, 0, w * 8);
    }
}
int vka_rp_vkqueue(void);   // vka_exec.c
static void mir_pend(mir_t *m, VkDeviceSize o, uint64_t n) {   // [o, o + n) to copy again (past MIR_P ranges: all of it)
    if (m->full) return;
    // Lichii: DM_VK_SB_MIRROR_P (live, default MIR_P): the ranges kept before a whole copy. mbound2 2026-11-30: at 512, 0.8 whole copies a frame (the 120 MiB
    // segment) made ~96 of the ~110 MiB copied a frame
    int cap = VKA_ENV("DM_VK_SB_MIRROR_P", MIR_P); if (cap < 1 || cap > MIR_P) cap = MIR_P;
    if (o >= m->size) { m->full = 1; m->np = 0; g_mir_full[0]++; return; }
    if (n > m->size - o) n = m->size - o;
    if (m->np) { VkBufferCopy *l = &m->p[m->np - 1];   // (touches the last range: one range)
        if (o <= l->srcOffset + l->size && o + n >= l->srcOffset) { const VkDeviceSize a = o < l->srcOffset ? o : l->srcOffset, e = o + n > l->srcOffset + l->size ? o + n : l->srcOffset + l->size;
            l->srcOffset = l->dstOffset = a; l->size = e - a; return; } }
    if (m->np >= cap) { m->full = 1; m->np = 0; g_mir_full[0]++; return; }
    m->p[m->np++] = (VkBufferCopy){o, o, n};
}
static void mir_free(mir_t *m);
static void mir_gw(VkBuffer b, VkDeviceSize o, uint64_t n, uint64_t f) {   // vgw_range: the GPU writes [o, o + n) of b (b NULL: anything; f UINT64_MAX: in this submission)
    const int cur = f == UINT64_MAX, q = cur ? vka_rp_vkqueue() : -1; const uint64_t wf = cur ? vka_rp_fence() : f;
    for (int i = 0; i < g_nmir; i++) {
        mir_t *m = &g_mir[i];
        if (m->failed || m->excl || (b && m->src != b)) continue;
        // Lichii, burst fix (2026-12-01): DM_VK_SB_MIRROR_GW_OFF_MB (default 256; 0 = never): a GPU write of that much or more ends this segment's mirror for the run (bound in
        // place from then on). Shader 737d8a1b58ba0c37 writes ~860 MiB of a 1 GiB segment, bounds unknown: each write had the mirror copy it all again (drops of 1-8 s).
        // wext_play1 ran with the mirror off by mistake: 15 such writes, no long drop, the same frame time
        { const uint64_t off = (uint64_t)VKA_ENV("DM_VK_SB_MIRROR_GW_OFF_MB", 256) << 20;
          if (b && off && n >= off) { m->excl = 1; m->np = 0; m->full = 0; mir_free(m); m->buf = VK_NULL_HANDLE; m->mem = VK_NULL_HANDLE; g_mir_excl++;
              VLOG("storage-buffer mirror: %#llx+%#llx no longer mirrored (a GPU write of %.1f MiB into it)", (unsigned long long)(uintptr_t)m->h, (unsigned long long)m->size, n / 1048576.0); continue; } }
        if (cur) m->gpu_sub = g_vc_sub;
        if (wf > m->wfence) m->wfence = wf;
        m->wq = m->wq == -2 || m->wq == q ? q : -1;   // (-2 none pending, -1 several queues or not known)
        if (!b) { if (!m->full) g_mir_full[1]++; m->full = 1; m->np = 0; } else mir_pend(m, o, n);
    }
}
static uint64_t mir_last(const mir_t *m) { uint64_t f = 0; for (int q = 0; q < MIR_Q; q++) if (m->rf[q] > f) f = m->rf[q]; return f; }   // its last reader's fence (fences complete in order)
static void mir_free(mir_t *m) {   // its buffer goes once its last reader (or copy) is done
    static struct { VkBuffer b; VkDeviceMemory mem; uint64_t f; } dead[MIR_N]; static int nd;
    for (int i = 0; i < nd; i++) if (dead[i].f <= vka_done()) { vk.vkDestroyBuffer(V.dev, dead[i].b, NULL); vk.vkFreeMemory(V.dev, dead[i].mem, NULL); dead[i--] = dead[--nd]; }
    if (m) { free(m->bmb); free(m->bmc); m->bmb = m->bmc = NULL; }
    if (!m || !m->buf) return;
    if (nd == MIR_N) { VRED_ONCE("storage-buffer mirror: a dropped mirror's memory is lost (8 already wait for their fences)"); return; }
    dead[nd].b = m->buf; dead[nd].mem = m->mem; dead[nd].f = mir_last(m); nd++;
}
static uint64_t mir_seg(const uint8_t *h, VkBuffer *b) {   // the length of the segment that starts at h at offset 0 of its buffer *b, 0 = none
    VkDeviceSize o = 0; *b = VK_NULL_HANDLE; uint64_t n = vka_addr_run((uint64_t)(uintptr_t)h, UINT64_MAX, b, &o);
    return o ? 0 : n;
}
static mir_t *mir_get(uint64_t addr, VkBuffer b, VkDeviceSize o) {   // the mirror of b (addr lies in it at o), made on first use; NULL = b is not mirrored
    const uint64_t mg = vka_mem_gen();
    for (int i = 0; i < g_nmir; i++) {
        mir_t *m = &g_mir[i]; VkBuffer b2;
        if (m->mgen != mg) {   // (a refusal is tried again after a table change)
            if (m->failed || (!m->excl && (mir_seg(m->h, &b2) != m->size || b2 != m->src)) || (m->excl && mir_seg(m->h, &b2) != m->size)) {   // (an excluded one stays while its segment does)
                if (!m->failed) VLOG("storage-buffer mirror: %#llx+%#llx dropped (its segment changed)", (unsigned long long)(uintptr_t)m->h, (unsigned long long)m->size);
                mir_free(m); g_mir[i--] = g_mir[--g_nmir]; continue; }
            m->mgen = mg;
        }
        if (m->src == b) return m->failed || m->excl ? NULL : m;
    }
    if (g_nmir == MIR_N) return NULL;
    mir_t *m = &g_mir[g_nmir++]; memset(m, 0, sizeof *m); m->src = b; m->mgen = mg; m->failed = 1; m->wq = -2;
    // Where the CPU writes it: the address itself (a physical pool; or, given in the game's terms, its host address) or the physical pages behind a virtual pool's alias.
    // The segment must start at offset 0 of its buffer and lie in one tracked span (nvn_dirty_protect covers it)
    const uint8_t *p = (const uint8_t *)(uintptr_t)addr; VkBuffer pb; VkDeviceSize po;
    if (!nvn_dirty_span(p, 1) && !(nvn_vpool_phys(addr, 1, &p) > 0 && nvn_dirty_span(p, 1))
        && !nvn_dirty_span(p = (const uint8_t *)(uintptr_t)nvn_direct_host_of(addr), 1)) {
        VRED_ONCE("storage-buffer mirror: %#llx is in no tracked span: its segment is not mirrored", (unsigned long long)addr); return NULL; }
    if (!vka_addr_run((uint64_t)(uintptr_t)p, 1, &pb, &po) || pb != b || po != o) {
        VRED_ONCE("storage-buffer mirror: %#llx's CPU address %p is not at its offset %#llx: its segment is not mirrored", (unsigned long long)addr, (const void *)p, (unsigned long long)o); return NULL; }
    const uint8_t *h = p - po; VkBuffer b2; const uint64_t n = mir_seg(h, &b2);
    static uint64_t total; const uint64_t cap = (uint64_t)VKA_ENV("DM_VK_SB_MIRROR_MB", 2048) << 20;
    if (b2 != b || n <= po || !nvn_dirty_span(h, n) || total + n > cap) {
        VRED_ONCE("storage-buffer mirror: the segment of %#llx is not mirrored (%s)", (unsigned long long)addr,
                  b2 != b || n <= po ? "it does not start at offset 0 of its buffer" : total + n > cap ? "over DM_VK_SB_MIRROR_MB" : "not one tracked span");
        return NULL; }
    VkBufferCreateInfo ci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = n, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    if (vk.vkCreateBuffer(V.dev, &ci, NULL, &m->buf)) { m->buf = VK_NULL_HANDLE; VRED_ONCE("storage-buffer mirror: no buffer"); return NULL; }
    VkMemoryRequirements mr; vk.vkGetBufferMemoryRequirements(V.dev, m->buf, &mr);
    uint32_t t = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);   // (VRAM outside the BAR, if there is such a type)
    if (t == UINT32_MAX) t = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = t};
    if (t == UINT32_MAX || vk.vkAllocateMemory(V.dev, &ai, NULL, &m->mem) || vk.vkBindBufferMemory(V.dev, m->buf, m->mem, 0)) {
        if (m->mem) vk.vkFreeMemory(V.dev, m->mem, NULL);
        vk.vkDestroyBuffer(V.dev, m->buf, NULL); m->buf = VK_NULL_HANDLE; m->mem = VK_NULL_HANDLE; VRED_ONCE("storage-buffer mirror: no device memory"); return NULL; }
    vka_mem_grew(mr.size); total += n;
    m->h = h; m->size = n; m->full = 1; m->failed = 0;   // (copied at the next submission's start)
    VLOG("storage-buffer mirror: %#llx+%#llx (%llu MiB, memory type %u)", (unsigned long long)(uintptr_t)h, (unsigned long long)n, (unsigned long long)(n >> 20), t);
    return m;
}
// vka_draw_sub_begin: every mirror brought up to date in cb, before the submission's draws; m->sub = this submission when it was
static void mir_sync(VkCommandBuffer cb) {
    const uint64_t sub = g_vc_sub, done = vka_done(), fence = vka_rp_fence(); const int q = vka_rp_vkqueue();
    const uint64_t inv = __atomic_exchange_n(&g_mir_inval, 0, __ATOMIC_RELAXED);
    if (inv) g_mir_full[2]++;
    for (int i = 0; inv && i < g_nmir; i++) { mir_t *m = &g_mir[i]; m->full = 1; m->np = 0; if (inv > m->wfence) m->wfence = inv; m->wq = -1; }
    vgw_done_flush();   // (done GPU writes found by raw global memory logs reach mir_gw)
    nvn_dirty_set_ahead(VKA_ENV("DM_VK_SB_AHEAD", 16));   // Lichii (live, default 16; 0 = off): pages one CPU write also disarms (nvn_tracking.c g_ahead). st_a0/st_a16 2026-11-30: faults ~2,550 -> ~240 a frame, write tracking ~5 ms less CPU, the frame settles at ~22 ms in ~15 s instead of ~1 min; same steady frame
    static nvn_dirty_range wr[4096];
    const int nwr = nvn_dirty_take_mirror(wr, 4096); int any = 0;
    // (lazy1 2026-11-30: ~2,500 tracked-page faults a frame with the mirror, ~0 without; each copied page is written about once a frame, so
    // protecting once a frame instead of at every sync left the faults the same and copied ~150 MiB a frame: removed)
    for (int i = 0; i < g_nmir; i++) {
        mir_t *m = &g_mir[i];
        if (m->failed || m->excl) continue;
        if (m->sub && VKA_ENV("DM_VK_SB_MIRROR_FREEZE", 0)) { m->np = 0; m->full = 0; m->wq = -2; m->wfence = 0; continue; }   // (frozen: no copies)
        const uintptr_t lo = (uintptr_t)m->h, hi = lo + m->size;
        if (nwr < 0) { if (!m->full) g_mir_full[3]++; m->full = 1; m->np = 0; }   // (the log overflowed)
        else for (int k = 0; k < nwr && !m->full; k++) {
            const uintptr_t a = wr[k].lo > lo ? wr[k].lo : lo, e = wr[k].hi < hi ? wr[k].hi : hi;
            if (a < e) { nvn_dirty_protect((const void *)a, e - a); mir_pend(m, a - lo, e - a); }   // (protected before the copy reads it: a write after is in the next take)
        }
        int wait = q < 0 || q >= MIR_Q || (m->wq != -2 && m->wq != q && m->wfence > done);
        for (int k = 0; k < MIR_Q && !wait; k++) wait = k != q && m->rf[k] > done;
        if (wait) continue;   // (an earlier reader or writer on another queue may still run: bound in place until it is done)
        if (m->full) { nvn_dirty_protect(m->h, m->size); m->p[0] = (VkBufferCopy){0, 0, m->size}; m->np = 1; m->full = 0; g_mir_st[5]++; }
        // Lichii, burst fix (2026-11-30): DM_VK_SB_MIRROR_COPY_MB (default 0 = no limit; mirmb_play1 at 128: worse, ~8 s at 10 fps instead of a spike) bytes copied a frame per mirror.
        // (Named DM_VK_SB_MIRROR_MB at first, which is the mirrors' total size cap below: setting it to 0 turned the mirror off.) Shader 737d8a1b58ba0c37 binds an
        // ~860 MiB storage buffer it may write, marked whole: each submission after it copied all of it again (gwref_play1: 701 MiB a frame, a 1.1 s stall; ~100 ms spikes).
        // Past the budget the rest stays pending and the mirror binds in place (guest RAM) until a later sync has copied it all.
        const uint32_t fr = (uint32_t)vka_frame(); if (m->bf != fr) { m->bf = fr; m->used = 0; } uint64_t used = m->used;
        const uint64_t cap = (uint64_t)VKA_ENV("DM_VK_SB_MIRROR_COPY_MB", 0) << 20;
        int nc = 0; VkDeviceSize part = 0;   // ranges copied whole, then part of the next
        if (!cap) nc = m->np;
        else while (nc < m->np && used < cap) {
            if (m->p[nc].size <= cap - used) { used += m->p[nc].size; nc++; continue; }
            part = cap - used; used = cap; break;
        }
        m->used = used;
        if (nc || part) {
            VkBufferCopy tail = part ? (VkBufferCopy){m->p[nc].srcOffset, m->p[nc].dstOffset, part} : (VkBufferCopy){0};
            if (nc) vk.vkCmdCopyBuffer(cb, m->src, m->buf, (uint32_t)nc, m->p);
            if (part) vk.vkCmdCopyBuffer(cb, m->src, m->buf, 1, &tail);
            for (int k = 0; k <= nc && k < m->np; k++) { const VkBufferCopy *c = k < nc ? &m->p[k] : &tail; if (!c->size) continue; g_mir_st[4] += c->size;
                if (VKA_ENV("DM_VK_SB_MIRROR_BOUND", 0)) { mb_tally(); mb_mark(&m->bmc, m, c->dstOffset, c->size); } }
            m->rf[q] = fence; any = 1;
        }
        if (nc < m->np) {   // (some left: the next syncs copy it; bound in place till then)
            if (part) { m->p[nc].srcOffset += part; m->p[nc].dstOffset += part; m->p[nc].size -= part; }
            memmove(m->p, m->p + nc, (size_t)(m->np - nc) * sizeof *m->p); m->np -= nc;
            g_mir_defer[0]++; for (int k = 0; k < m->np; k++) g_mir_defer[1] += m->p[k].size;
            continue;
        }
        m->np = 0; m->wfence = 0; m->wq = -2; m->sub = sub;
    }
    if (any) { vka_barrier(cb); g_mir_st[3]++; }
}
static VkBuffer mir_bind(uint64_t addr, VkBuffer b, VkDeviceSize o, uint64_t run, uint64_t need) {   // the mirror to bind [o, o + run) of b from (addr there), VK_NULL_HANDLE = bind in place; need: the binding's known size, 0 = none
    mir_free(NULL);   // (dropped mirrors whose fence came)
    mir_t *m = mir_get(addr, b, o); const int q = vka_rp_vkqueue();
    if (!m) { g_mir_st[2]++; return VK_NULL_HANDLE; }
    if (VKA_ENV("DM_VK_SB_MIRROR_BOUND", 0)) { mb_tally(); if (!need) g_mb_st[4]++; else if (need > 16u << 20) g_mb_st[5]++; else { mb_mark(&m->bmb, m, o, need); g_mb_st[3]++; } }
    if (m->sub && VKA_ENV("DM_VK_SB_MIRROR_FREEZE", 0) && o + run <= m->size && q >= 0 && q < MIR_Q) { m->rf[q] = vka_rp_fence(); g_mir_st[0]++; return m->buf; }   // (frozen)
    if (m->sub != g_vc_sub || m->full || m->np || m->gpu_sub == g_vc_sub || o + run > m->size || q < 0 || q >= MIR_Q) { g_mir_st[1]++; return VK_NULL_HANDLE; }
    m->rf[q] = vka_rp_fence(); g_mir_st[0]++; return m->buf;
}
// Lichii (DM_VK_SB_VC, live, default 0): a read-only storage buffer of known size (bound, or from its descriptor: vka_res.dsize) is read from the VRAM vertex cache's copy
// (vc_bind: CPU writes, GPU writes recorded in this submission or not done, and churn already refuse a copy), not from guest RAM over PCIe. Nsight 2026-11-29: direct mode's
// shaders wait on L1TEX-class loads 59 % of the time against 17 % in the normal renderer, and uniform buffers in VRAM changed nothing (DM_VK_XP_STAGES A/B).
// shortcut: a store by the same draw to the bytes it also reads read-only is not seen (its write is recorded after this bind); upgrade if a game does that
static int ssbo_desc(uint64_t addr, uint64_t size, VkDescriptorBufferInfo *bi, uint64_t xcap, int ro, uint64_t dsize) {   // xcap: DM_VK_XP_SB_BAR's cap (0 = not an experiment's)
    VkBuffer b; VkDeviceSize o;
    if (ro && VKA_ENV("DM_VK_SB_VC", 0)) {
        const uint64_t n = size ? size : dsize;
        if (!n || n > V.sb_range) g_sbvc[2]++;
        else if (!vc_bind(addr, n, &b, &o)) g_sbvc[1]++;
        else if (o % V.sb_align) g_sbvc[3]++;
        else { g_sbvc[0]++; *bi = (VkDescriptorBufferInfo){b, o, (n + 3) & ~(VkDeviceSize)3}; return 1; }
    }
    uint64_t run = vka_addr_run(addr, size ? size : V.sb_range, &b, &o);
    if (!run) { VRED_ONCE("storage buffer at %#llx is not in placed guest RAM: it is not bound", (unsigned long long)addr); return 0; }
    if (run > V.sb_range) run = V.sb_range;
    VkBuffer mb = ro && VKA_ENV("DM_VK_SB_MIRROR", 1) ? mir_bind(addr, b, o, run, size ? size : dsize) : VK_NULL_HANDLE;
    if (mb) { *bi = (VkDescriptorBufferInfo){mb, o, run}; return 1; }
    if (bar_copy(1, xcap, addr, run, (4 - (run & 3)) & 3, V.sb_align, bi)) return 1;   // (rounded up to 4: the padding reads zeros)
    *bi = (VkDescriptorBufferInfo){b, o, run}; return 1;
}
// Driver segments (c0, c2, the push bank) and raw global memory's table, kept from the last draw of this submission that filled them: a draw whose segment holds the same
// bytes binds the same scratch span (DM_VK_DRV_MEMO, live, default 1). Each draw used to fill a fresh 2.5 KB span per segment it reads (memset and fill into scratch, under
// the scratch lock: ~10 KB of writes a draw, ~80 MB a frame in DKB's level), so no two draws' pushes were ever the same and the push dedupe (push_same) never matched them.
// Graphics stages only: an indirect dispatch's counts are copied into its c0 by the GPU (vka_dispatch). A span lives until the submission's fence (vka_scratch_retire at
// its commit), so the memo is forgotten at each submission's start (vka_draw_sub_begin)
typedef struct { VkBuffer buf; VkDeviceSize off; } c0_at;
static struct { int valid, pool; vka_span s; uint64_t gen, mgen; uint32_t binst, samples; uint8_t b[DMSH_DRV_SIZE]; } g_dm[VKA_NSTAGE][3];   // gen .. samples: DM_VK_DRV_GEN's key
static struct { int valid; uint64_t gen; vka_span s; } g_gm;
static struct { int valid; uint32_t ref; vka_span s; } g_sm_ref;   // the support buffer with the alpha test's reference (stage_writes)
static int g_drv_memo = 1, g_drv_gen; static uint64_t g_dm_hit, g_dm_miss;
static void drv_memo_reset(void) { for (int st = 0; st < VKA_NSTAGE; st++) for (int b = 0; b < 3; b++) g_dm[st][b].valid = 0; g_gm.valid = 0; g_sm_ref.valid = 0; g_drv_memo = VKA_ENV("DM_VK_DRV_MEMO", 1); g_drv_gen = VKA_ENV("DM_VK_DRV_GEN", 0); }
static int drv_seg(const vka_dstate *d, int st, int bank, int pool, VkDescriptorBufferInfo *bi, c0_at *c0, const vka_shader *sh) {
    size_t sz = vka_drv_size(bank); vka_span s;
    if (bank == VKA_BANK_NVN2_CS_C0) {   // Lichii: a recompiled compute shader's c[0] in its own layout (nvn_recompile.c)
        if (!vka_scratch(DMSH_DRV_SIZE, V.ub_align, &s)) return 0;
        vka_rc_cs_c0(sh, &d->b, s.ptr);
        *bi = (VkDescriptorBufferInfo){s.buf, s.off, DMSH_DRV_SIZE};
        if (c0) { c0->buf = s.buf; c0->off = s.off; }
        return 1;
    }
    // One memo slot per segment kind: c0, c2 and the push bank. Any other driver bank (an all-zero c17-style read of DMSH_DRV_SIZE bytes) takes the fill below: sharing
    // the push bank's slot, an all-zero push block matched it and the 0x100-byte span was bound with a 0xA00-byte range (other draws' scratch, or past the buffer)
    int bi_ = bank == 0 ? 0 : bank == 2 ? 1 : bank == DMSH_PUSH_BANK ? 2 : -1;
    if (g_drv_memo && bi_ >= 0 && st != 5 && sz <= DMSH_DRV_SIZE) {
        static uint8_t tmp[DMSH_DRV_SIZE];
        typeof(g_dm[0][0]) *m = &g_dm[st][bi_];
        // DM_VK_DRV_GEN: nothing the fill reads has changed since the slot was filled or last compared (d->gen: vka_state_op; base_instance, samples: per draw; vka_mem_gen: nvn_direct_guest_of's map), so skip the fill and the compare
        const uint64_t mg = g_drv_gen ? vka_mem_gen() : 0;
        if (g_drv_gen && m->valid && m->gen == d->gen[st] && m->pool == pool && m->mgen == mg && m->binst == d->b.base_instance && m->samples == d->b.samples) { g_dm_hit++; *bi = (VkDescriptorBufferInfo){m->s.buf, m->s.off, sz}; return 1; }
        vka_drv_fill(&d->b, st, bank, pool, tmp);
        if (m->valid && !memcmp(m->b, tmp, sz)) { m->gen = d->gen[st]; m->pool = pool; m->mgen = mg; m->binst = d->b.base_instance; m->samples = d->b.samples; g_dm_hit++; *bi = (VkDescriptorBufferInfo){m->s.buf, m->s.off, sz}; return 1; }
        if (!vka_scratch(sz, V.ub_align, &s)) return 0;
        memcpy(s.ptr, tmp, sz); memcpy(m->b, tmp, sz); m->s = s; m->valid = 1; m->gen = d->gen[st]; m->pool = pool; m->mgen = mg; m->binst = d->b.base_instance; m->samples = d->b.samples; g_dm_miss++;
        *bi = (VkDescriptorBufferInfo){s.buf, s.off, sz};
        return 1;
    }
    if (!vka_scratch(sz, V.ub_align, &s)) return 0;
    vka_drv_fill(&d->b, st, bank, pool, s.ptr);
    *bi = (VkDescriptorBufferInfo){s.buf, s.off, sz};
    if (bank == 0 && c0) { c0->buf = s.buf; c0->off = s.off; }
    return 1;
}
// Raw global memory's table (dmsh_abi.h DMSH_GMEM_MAP_*): entry 0 empty, then the placed chunks by address with delta = device address - guest address, unused entries at ~0
// (kept while no segment comes or goes: vka_mem_gen, and DM_VK_DRV_MEMO)
uint64_t vka_mem_gen(void);
static int gmem_map(VkDescriptorBufferInfo *bi) {
    size_t n = (size_t)DMSH_GMEM_MAP_ENTRIES * DMSH_GMEM_MAP_ENTRY;
    uint64_t gen = vka_mem_gen();
    if (g_drv_memo && g_gm.valid && g_gm.gen == gen) { *bi = (VkDescriptorBufferInfo){g_gm.s.buf, g_gm.s.off, n}; return 1; }
    vka_span s; if (!vka_scratch(n, V.sb_align, &s)) return 0;
    memset(s.ptr, 0xff, n); memset(s.ptr, 0, DMSH_GMEM_MAP_ENTRY);
    static uint64_t lo[DMSH_GMEM_MAP_ENTRIES], hi[DMSH_GMEM_MAP_ENTRIES], bda[DMSH_GMEM_MAP_ENTRIES];
    int k = vka_mem_chunks(lo, hi, bda, DMSH_GMEM_MAP_ENTRIES - 1);
    for (int i = 0; i < k && i + 1 < DMSH_GMEM_MAP_ENTRIES; i++) { uint64_t e[4] = {lo[i], hi[i], bda[i] - lo[i], 0}; memcpy(s.ptr + (size_t)(i + 1) * DMSH_GMEM_MAP_ENTRY, e, sizeof e); }
    g_gm.valid = 1; g_gm.gen = gen; g_gm.s = s;   // (a segment that came between the read of gen and the table: the next draw sees a new gen and builds it again)
    *bi = (VkDescriptorBufferInfo){s.buf, s.off, n}; return 1;
}
// A compute program's shared memory past the device's limit (DMSH_VK_KIND_SHARED_SPILL; Ryujinx StructuredIr/SharedSpillInfo.cs): one buffer for the process
// (DM_VK_SHARED_SPILL_MB, default 16 MiB, at least one slice), reused by every such dispatch: each dispatch ends with a barrier (vka_dispatch), so the next one finds it free.
// A dispatch binds slices for as many workgroups as it has, or as the buffer holds; workgroup w takes slice w mod the slices bound. A dispatch with more workgroups than
// that runs in parts (vkCmdDispatchBase, a barrier between them), each part's linear indices a contiguous run no longer than the slices, so no two workgroups that may run
// at once share a slice. An indirect dispatch's group count is known only on the GPU: it gets the whole buffer (open: correct while no two workgroups the buffer's slice
// count apart run at once, which in-order workgroup launch makes very likely but Vulkan does not promise)
static vka_span g_spill; static VkDeviceSize g_spill_cap, g_spill_range;
static uint32_t spill_bytes(const vka_shader *cs) {
    for (unsigned i = 0; i < cs->e->bind_count; i++) if (cs->b[i].kind == DMSH_VK_KIND_SHARED_SPILL) return cs->b[i].bytes;
    return 0;
}
static int spill_buf(uint32_t slice) {
    static int failed;
    if (!g_spill.buf && !failed) {   // made once, at the first such dispatch (one try: a failure is logged once and their dispatches are skipped)
        VkDeviceSize cap = (VkDeviceSize)VKA_ENV("DM_VK_SHARED_SPILL_MB", 16) << 20, lim = V.props.limits.maxStorageBufferRange;
        if (lim && cap > lim) cap = lim;
        if (cap < (VkDeviceSize)DMSH_VK_SHARED_MAX * 2) cap = (VkDeviceSize)DMSH_VK_SHARED_MAX * 2;   // at least one slice of any program the build moves (they declare under twice the limit)
        if ((lim && cap > lim) || !vka_static(cap, V.sb_align, &g_spill)) { failed = 1; g_spill.buf = VK_NULL_HANDLE; VRED("no shared memory spill buffer of %llu bytes", (unsigned long long)cap); return 0; }
        g_spill_cap = cap;
        VLOG("shared memory spill buffer: %llu KiB (%llu slices of the first program's %u bytes)", (unsigned long long)(cap >> 10), (unsigned long long)(cap / slice), slice);
    }
    return g_spill.buf && g_spill_cap >= slice;
}
static void spill_dispatch(uint32_t x, uint32_t y, uint32_t z, uint64_t ns) {
    int first = 1;
    #define PART(bx, by, bz, cx, cy, cz) do { if (!first) vka_barrier(g_cb); first = 0; vk.vkCmdDispatchBase(g_cb, bx, by, bz, cx, cy, cz); } while (0)
    #define MIN(a, b) ((a) < (b) ? (a) : (b))
    if ((uint64_t)x * y <= ns) { uint32_t c = (uint32_t)(ns / ((uint64_t)x * y)); for (uint32_t z0 = 0; z0 < z; z0 += c) PART(0, 0, z0, x, y, MIN(c, z - z0)); }
    else if (x <= ns) { uint32_t c = (uint32_t)(ns / x); for (uint32_t zz = 0; zz < z; zz++) for (uint32_t y0 = 0; y0 < y; y0 += c) PART(0, y0, zz, x, MIN(c, y - y0), 1); }
    else for (uint32_t zz = 0; zz < z; zz++) for (uint32_t yy = 0; yy < y; yy++) for (uint32_t x0 = 0; x0 < x; x0 += (uint32_t)ns) PART(x0, yy, zz, MIN((uint32_t)ns, x - x0), 1, 1);
    #undef PART
    #undef MIN
}
static int gmem_log(VkDescriptorBufferInfo *bi) {
    // Lichii, flicker bisect (2026-11-30, live, default 0): the pages a program's raw global stores write are known only once its submission is done (vka_tex.c gml_poll),
    // so the VRAM vertex cache can serve copies they made stale until then. DM_VK_VB_GML=1: every range reads guest RAM until this submission is done, then is copied again
    if (VKA_ENV("DM_VK_VB_GML", 0)) { g_vgw_changed = 0; vgw_all(UINT64_MAX); if (g_vgw_changed) g_vc_gwgen++; }
    if (vka_tex_gml_take(bi)) return 1;   // read when the submission is done: the textures over the pages its stores wrote are uploaded again
    g_vc_gml_unread++;
    size_t n = ((size_t)1 + (1u << DMSH_GMEM_LOG_LOG2)) * 4;
    vka_span s; if (!vka_scratch(n, V.sb_align, &s)) return 0;
    memset(s.ptr, 0, n);
    *bi = (VkDescriptorBufferInfo){s.buf, s.off, n}; return 1;
}

// Placeholders for unbound images when the device has no null descriptors: 1x1 images of the shapes a shader may declare, zero (float, sint and uint views)
VkImageView placeholder(uint8_t dim, int storage) {
    static vka_img *im2, *im3, *im1; static VkImageView cache[3][7][3];
    int cls = dim & DMSH_VK_DIM_SINT ? 1 : dim & DMSH_VK_DIM_UINT ? 2 : 0, d = dim & DMSH_VK_DIM_MASK, a = (dim & DMSH_VK_DIM_ARRAY) != 0;
    if ((dim & DMSH_VK_DIM_MS) || d == 0) return VK_NULL_HANDLE;   // 1D shapes: the replay makes no 1D images (vka_tex.c img_create) and the translator declares none
    VkImageViewType vt = d == 0 ? (a ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D) : d == 2 ? VK_IMAGE_VIEW_TYPE_3D : d == 3 ? (a ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY : VK_IMAGE_VIEW_TYPE_CUBE) : a ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    if (cache[storage][vt][cls]) return cache[storage][vt][cls];
    vka_img **pim = d == 2 ? &im3 : d == 0 ? &im1 : &im2;
    if (!*pim) {   // a texture of our own, made through the same path as the game's (zeroed at first use)
        static tex_t t[3]; tex_t *tt = &t[d == 2 ? 1 : d == 0 ? 2 : 0]; memset(tt, 0, sizeof *tt);
        tt->d.target = d == 2 ? NVN_TEXTURE_TARGET_3D : d == 0 ? NVN_TEXTURE_TARGET_1D_ARRAY : NVN_TEXTURE_TARGET_CUBEMAP_ARRAY; tt->d.format = NVN_FORMAT_RGBA8;
        tt->d.width = 1; tt->d.height = 1; tt->d.depth = d == 2 ? 1 : 6; tt->d.levels = 1; tt->d.flags = NVN_TEXTURE_FLAGS_IMAGE;
        nvn_tex_layout(&tt->d, &tt->L); tt->serial = nvn_new_serial();
        *pim = vka_tex_get(tt, g_cb);
        if (!*pim) return VK_NULL_HANDLE;
    }
    static const VkFormat f[3] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SINT, VK_FORMAT_R8G8B8A8_UINT};
    uint32_t na = vt == VK_IMAGE_VIEW_TYPE_CUBE || vt == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY ? 6 : vt == VK_IMAGE_VIEW_TYPE_2D_ARRAY || vt == VK_IMAGE_VIEW_TYPE_1D_ARRAY ? (*pim)->layers : 1;
    return cache[storage][vt][cls] = vka_view(*pim, f[cls], vt, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, na, NULL);
}

// Where a draw's CPU time goes (DM_VK_PROF=1, logged with the replay statistics): the virtual counter at each phase boundary of vka_draw
static uint64_t g_pt_last, g_pt[9], g_ps[6]; static int g_pt_ph;
#if defined(__x86_64__)   // x86-64: a nanosecond counter stands in for the generic timer
static inline uint64_t cntvct(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec; }
#else
static inline uint64_t cntvct(void) { uint64_t v; __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v)); return v; }
#endif
// Lichii (DM_VK_CENSUS=1, live): what the shaders read from guest memory, by class and stage, with the bound sizes and the guest-RAM footprint (distinct placed
// buffers, lowest to highest byte bound in each), logged with the replay statistics (vka_xb_stats). Measures what a VRAM mirror of the pools would have to hold
enum { CS_UB, CS_SB_RO, CS_SB_RW, CS_TB_RO, CS_TB_RW, CS_GMEM, CS_N, CS_ST = 9, CS_BK = 7, CS_NB = 256 };
static uint64_t g_cs_n[CS_N][CS_ST], g_cs_bk[CS_N][CS_BK], g_cs_frames0;
static struct { VkBuffer b; VkDeviceSize lo, hi; uint32_t cls; } g_cs_buf[CS_NB]; static int g_cs_nbuf, g_cs_lost;
static void census(int st, int cls, VkBuffer b, VkDeviceSize off, VkDeviceSize range) {
    if (!VKA_ENV("DM_VK_CENSUS", 0)) return;
    g_cs_n[cls][st >= 0 && st < CS_ST - 1 ? st : CS_ST - 1]++;
    static const uint64_t lim[CS_BK - 1] = {65536, 1 << 20, 16 << 20, 64 << 20, 256ull << 20, 1ull << 30};
    int k = 0; while (k < CS_BK - 1 && range >= lim[k]) k++;
    g_cs_bk[cls][k]++;
    if (!b || cls == CS_UB || cls == CS_GMEM) return;
    for (int i = 0; i < g_cs_nbuf; i++) if (g_cs_buf[i].b == b) {
        if (off < g_cs_buf[i].lo) g_cs_buf[i].lo = off; if (off + range > g_cs_buf[i].hi) g_cs_buf[i].hi = off + range; g_cs_buf[i].cls |= 1u << cls; return; }
    if (g_cs_nbuf == CS_NB) { g_cs_lost++; return; }
    g_cs_buf[g_cs_nbuf++] = (__typeof__(g_cs_buf[0])){b, off, off + range, 1u << cls};
}
static void census_stats(double frames) {
    static const char *cn[CS_N] = {"UB", "SB read-only", "SB written", "texel read-only", "texel written", "raw global map"};
    int any = 0; for (int c = 0; c < CS_N; c++) for (int t = 0; t < CS_ST; t++) any |= g_cs_n[c][t] != 0;
    if (!any) return;
    char b[1800]; size_t o = 0;
    o += (size_t)snprintf(b + o, sizeof b - o, "census per frame (DM_VK_CENSUS; stages V F G TC TE C task mesh texel?; sizes <64K <1M <16M <64M <256M <1G >=1G):");
    for (int c = 0; c < CS_N && o < sizeof b; c++) {
        o += (size_t)snprintf(b + o, sizeof b - o, " | %s:", cn[c]);
        for (int t = 0; t < CS_ST && o < sizeof b; t++) o += (size_t)snprintf(b + o, sizeof b - o, " %.0f", g_cs_n[c][t] / frames);
        o += (size_t)snprintf(b + o, sizeof b - o, " / sizes");
        for (int k = 0; k < CS_BK && o < sizeof b; k++) o += (size_t)snprintf(b + o, sizeof b - o, " %.0f", g_cs_bk[c][k] / frames);
    }
    double mib[CS_N] = {0}, all = 0; int nb[CS_N] = {0};
    for (int i = 0; i < g_cs_nbuf; i++) { double m = (g_cs_buf[i].hi - g_cs_buf[i].lo) / 1048576.0; all += m;
        for (int c = 0; c < CS_N; c++) if (g_cs_buf[i].cls >> c & 1) { mib[c] += m; nb[c]++; } }
    if (o < sizeof b) o += (size_t)snprintf(b + o, sizeof b - o, " | footprint over these frames: %d placed buffers, %.0f MiB (SB read-only %d / %.0f MiB, SB written %d / %.0f MiB, texel read-only %d / %.0f MiB, texel written %d / %.0f MiB)%s",
                                             g_cs_nbuf, all, nb[1], mib[1], nb[2], mib[2], nb[3], mib[3], nb[4], mib[4], g_cs_lost ? ", table full" : "");
    VLOG("%s", b);
    memset(g_cs_n, 0, sizeof g_cs_n); memset(g_cs_bk, 0, sizeof g_cs_bk); g_cs_nbuf = 0; g_cs_lost = 0;
}
// Lichii: texel buffers. A view of a buffer texture's storage where it lies in placed guest RAM, in its NVN format (vka_tex_id_buffer), as the console's texture header
// describes it to the shader. Views are made on the recording thread, once per submission for the same range and format, and destroyed once the GPU reached the
// fence of the submission that made them (vka_tbuf_retire at its commit). Orbitals' (Unreal Engine 5) particle and compute shaders read and write theirs this way
typedef struct { VkBuffer buf; VkDeviceSize off, range; VkFormat f; VkBufferView v; uint64_t fence; } tbv_ent;
static tbv_ent *g_tbv; static size_t g_ntbv, g_ctbv, g_tbv_open;   // [g_tbv_open, g_ntbv): the views of the submission being recorded
static pthread_mutex_t g_tbv_mu = PTHREAD_MUTEX_INITIALIZER;
static VkBufferView tbv_get(VkBuffer buf, VkDeviceSize off, VkDeviceSize range, VkFormat f) {
    pthread_mutex_lock(&g_tbv_mu);
    for (size_t i = g_tbv_open; i < g_ntbv; i++)
        if (g_tbv[i].buf == buf && g_tbv[i].off == off && g_tbv[i].range == range && g_tbv[i].f == f) { VkBufferView v = g_tbv[i].v; pthread_mutex_unlock(&g_tbv_mu); return v; }
    VkBufferView v = VK_NULL_HANDLE;
    VkBufferViewCreateInfo ci = {VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, .buffer = buf, .format = f, .offset = off, .range = range};
    if (g_ntbv == g_ctbv) { size_t c = g_ctbv ? 2 * g_ctbv : 64; tbv_ent *n = realloc(g_tbv, c * sizeof *n); if (n) { g_tbv = n; g_ctbv = c; } }
    if (g_ntbv < g_ctbv && vk.vkCreateBufferView(V.dev, &ci, NULL, &v) == VK_SUCCESS) g_tbv[g_ntbv++] = (tbv_ent){buf, off, range, f, v, 0};
    pthread_mutex_unlock(&g_tbv_mu);
    return v;
}
void vka_tbuf_retire(uint64_t fence) {
    pthread_mutex_lock(&g_tbv_mu);
    for (size_t i = g_tbv_open; i < g_ntbv; i++) g_tbv[i].fence = fence;
    uint64_t done = vka_done(); size_t m = 0;
    for (size_t i = 0; i < g_ntbv; i++) {
        if (g_tbv[i].fence <= done) vk.vkDestroyBufferView(V.dev, g_tbv[i].v, NULL);
        else g_tbv[m++] = g_tbv[i];
    }
    g_ntbv = g_tbv_open = m;
    pthread_mutex_unlock(&g_tbv_mu);
}
// Texture ID r->tid as the texel buffer binding r: VK_NULL_HANDLE (unbound, reported once) when it is not a buffer texture Vulkan can view where it lies
static VkBufferView tbuf_view(const vka_shader *sh, const vka_res *r) {
    int storage = r->desc == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
    uint64_t addr = 0, bytes = 0; uint32_t texel = 1; VkBuffer b; VkDeviceSize o;
    VkFormat f = vka_tex_id_buffer(r->tid, storage, &addr, &bytes, &texel);
    uint64_t run = f != VK_FORMAT_UNDEFINED && bytes ? vka_addr_run(addr, bytes, &b, &o) : 0;   // (bytes: whole texels)
    // The view's offset: a whole texel where the device takes single-texel alignment (a three-component format's texel being one component), else its alignment in bytes,
    // as GPU emulation binds texel buffers. A game's buffer textures sit at any texel of its pools
    const uint32_t unit = texel % 3 ? texel : texel / 3, bytes_align = storage ? V.tb_salign : V.tb_ualign;
    const uint64_t align = (storage ? V.tb_ssingle : V.tb_usingle) && unit < bytes_align ? unit : bytes_align;
    const char *why = f == VK_FORMAT_UNDEFINED ? "not a buffer texture in a format the device views" : !run ? "its storage is not in placed guest RAM"
                    : run < bytes ? "its storage lies across two placed segments (one view holds one buffer)"
                    : o % align ? "its storage is not at an offset the device views" : NULL;
    if (why) {
        static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) { char d[320]; vka_tex_id_desc(r->tid, d, sizeof d);
            VRED("shader %016llx binding %u: texture ID %d as a texel buffer: %s, it reads as unbound (%s; offset %#llx, alignment %llu)", (unsigned long long)sh->key, r->binding, r->tid, why, d,
                 (unsigned long long)o, (unsigned long long)align); }
        return VK_NULL_HANDLE;
    }
    census(-1, storage && (r->flags & DMSH_VK_BF_RW) ? CS_TB_RW : CS_TB_RO, b, o, run);
    if (storage && (r->flags & DMSH_VK_BF_RW)) vka_tex_gw_opaque(addr, run, 1, sh->key);   // the shader may store into it
    return tbv_get(b, o, run, f);
}
// ---------- Set 0 from the walk ----------
typedef struct { VkWriteDescriptorSet w[512]; VkDescriptorBufferInfo bi[512]; VkDescriptorImageInfo ii[512]; VkBufferView bv[512]; uint32_t n; } writes_t;
static writes_t g_w;
static vka_res g_res[512];   // the NaN scan's own walk (DM_VK_NANSCAN_FS)
// Lichii diagnostics (DM_VK_NANSCAN_FS, the first 2 probed draws): the pixel shader's binding records and what the walk (g_res, n entries) made of each; a texture handle
// read from a uniform buffer (TEX_UBO) is read again once the submission is done: a handle written after the record time (an inline update, a GPU write) reads differently then
static struct { uint64_t addr; uint32_t was; int binding; } g_hchk[64]; static int g_nhchk;
static void hchk_done(void *arg) {
    (void)arg;
    for (int i = 0; i < g_nhchk; i++) { uint32_t now = 0; int ok = cpu_read(g_hchk[i].addr, &now, 4);
        VLOG("NaN scan: binding %d: texture handle at %#llx read %#x at record time, %#x%s after the submission", g_hchk[i].binding, (unsigned long long)g_hchk[i].addr, g_hchk[i].was, now, ok ? "" : " (unreadable)"); }
    g_nhchk = 0;
}
static void nan_fs_bindings(const vka_dstate *d, const vka_shader *fs, int n) {
    static int probes; if (probes >= 2) return; probes++;
    VLOG("NaN scan: fragment %016llx: %u binding records, walk gave %d entries, tex base %d samp base %d", (unsigned long long)fs->key, fs->e->bind_count, n, d->b.tex_base, d->b.samp_base);
    for (unsigned i = 0; i < fs->e->bind_count; i++) {
        const dmsh_vk_bind *b = &fs->b[i]; char r[160] = "";
        for (int k = 0; k < n; k++) if (g_res[k].binding == b->binding && g_res[k].elem == 0) {
            snprintf(r, sizeof r, "what %u tid %d sid %d addr %#llx size %llu", g_res[k].what, g_res[k].tid, g_res[k].sid, (unsigned long long)g_res[k].addr, (unsigned long long)g_res[k].size);
            if (g_res[k].what == VKA_R_TEX && g_res[k].tid) { char t[200]; vka_tex_id_desc(g_res[k].tid, t, sizeof t); size_t o = strlen(r); snprintf(r + o, sizeof r - o, " (%.100s)", t); }
            break; }
        uint64_t ua = 0; uint32_t word = 0;
        if (b->kind == DMSH_VK_KIND_TEX_UBO && b->reg >= 0 && b->reg < 16 && d->b.ubo[1][b->reg].addr) {
            ua = d->b.ubo[1][b->reg].addr + b->off; cpu_read(ua, &word, 4);
            if (g_nhchk < 64) g_hchk[g_nhchk++] = (typeof(g_hchk[0])){ua, word, b->binding};
        }
        VLOG("NaN scan:   binding %u kind %u set %u desc %u count %u reg %d off %u dim %u skind %u sreg %d soff %u flags %#x%s%s ubo word %#llx = %#x -> %s", b->binding, b->kind, b->set, b->desc,
             b->count, b->reg, b->off, b->dim, b->skind, b->sreg, b->soff, b->flags, b->set == DMSH_VK_SET_POOL ? " (pool set)" : "", "", (unsigned long long)ua, word, r[0] ? r : "nothing (null)");
    }
    if (g_nhchk) vka_after(vka_fence_last() + 1, hchk_done, NULL);
}
// One stage's results as descriptor writes. 0 = the draw cannot run (logged)
// Lichii, burst fix (2026-11-30): DM_VK_SB_WEXT (live, default 1; 0 = the whole binding): a dispatch's written storage buffer is marked only as far as its stores can reach
// (the recompiler's StorageWriteExtent, as the normal renderer's buffer cache uses it), not the whole bound range. Shader 737d8a1b58ba0c37 binds ~860 MiB it may write:
// marked whole, every cached vertex range and the storage-buffer mirror under it were copied again (bursts at 10 fps, a 1.1 s stall, ~100 ms spikes)
static struct { uint32_t g[3]; int ind; } g_disp;   // the dispatch being bound (vka_dispatch)
static uint64_t sb_reach(int st, const vka_shader *sh, const vka_res *r, uint64_t range) {
    if (st != 5 || !VKA_ENV("DM_VK_SB_WEXT", 1)) return range;
    const uint32_t block[3] = {sh->e->local[0], sh->e->local[1], sh->e->local[2]};
    const uint64_t x = vka_rc_write_extent(sh, r->binding, block, g_disp.ind ? NULL : g_disp.g);
    if (range >= (32u << 20) && VKA_ENV("DM_VK_BURST_LOG", 0)) {   // (test runs only, DM_VK_BURST_LOG=1: the big ones, once per shader and binding)
        static struct { uint64_t key; uint16_t b; } seen[64]; static int ns; int i = 0;
        while (i < ns && !(seen[i].key == sh->key && seen[i].b == r->binding)) i++;
        if (i == ns && ns < 64) { seen[ns].key = sh->key; seen[ns].b = r->binding; ns++;
            if (x == UINT64_MAX) VLOG("storage buffer write reach: shader %016llx binding %u: not known (%s): the whole %.1f MiB", (unsigned long long)sh->key, r->binding, g_disp.ind ? "indirect dispatch" : "no bound", range / 1048576.0);
            else VLOG("storage buffer write reach: shader %016llx binding %u: %llu bytes of %.1f MiB (groups %u,%u,%u, local %u,%u,%u)", (unsigned long long)sh->key, r->binding, (unsigned long long)x, range / 1048576.0,
                      g_disp.g[0], g_disp.g[1], g_disp.g[2], block[0], block[1], block[2]); }
    }
    return x < range ? x : range;
}
static int stage_writes(const vka_dstate *d, int st, const vka_shader *sh, const vka_res *r, int n, int pool, c0_at *c0) {
    for (int i = 0; i < n; i++) {
        if (g_w.n == 512) { VRED_ONCE("more than 512 descriptors in one draw"); return 0; }
        uint32_t k = g_w.n;
        VkWriteDescriptorSet *w = &g_w.w[k]; VkDescriptorBufferInfo *bi = &g_w.bi[k]; VkDescriptorImageInfo *ii = &g_w.ii[k];
        *w = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = r[i].binding, .dstArrayElement = r[i].elem, .descriptorCount = 1, .descriptorType = (VkDescriptorType)r[i].desc};
        int ok = 1;
        switch (r[i].desc) {
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: {
            int storage = r[i].desc == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            switch (r[i].what) {
            case VKA_R_BUF: { const int xm = VKA_ENV("DM_VK_XP_STAGES", 0);   // Lichii: stage mask (bit = st) for the two experiments; 0 = fragment (+ compute for SB) as before
                ok = storage ? ssbo_desc(r[i].addr, r[i].size, bi, !(r[i].flags & DMSH_VK_BF_RW) && (xm ? xm >> st & 1 : st == 1 || st == 5) ? (uint64_t)VKA_ENV("DM_VK_XP_SB_BAR", 0) : 0,
                                         !(r[i].flags & DMSH_VK_BF_RW), r[i].dsize)
                             : ubo_desc(r[i].addr, r[i].size, bi, (xm ? xm >> st & 1 : st == 1) ? (uint64_t)VKA_ENV("DM_VK_XP_UB_BAR", 0) : 0); }
                if (ok && storage && (r[i].flags & DMSH_VK_BF_RW)) vka_tex_gw_opaque(r[i].addr, sb_reach(st, sh, &r[i], bi->range), 0, sh->key);   // the shader may store into it
                if (ok) census(st, !storage ? CS_UB : (r[i].flags & DMSH_VK_BF_RW) ? CS_SB_RW : CS_SB_RO, bi->buffer, bi->offset, bi->range);
                break;
            case VKA_R_C1: if (sh->c1_len) *bi = (VkDescriptorBufferInfo){sh->c1.buf, sh->c1.off, (sh->c1_len + 15) & ~(VkDeviceSize)15}; else ok = 0; break;
            case VKA_R_SUPPORT:
                if (st == 1 && (sh->e->flags & DMSH_VK_F_ALPHA_TEST) && d->color.alpha_func && d->color.alpha_func != NVN_ALPHA_FUNC_ALWAYS) {   // word 0: the alpha test's reference
                    vka_span s;
                    if (g_drv_memo && g_sm_ref.valid && !memcmp(&g_sm_ref.ref, &d->alpha_ref, 4)) s = g_sm_ref.s;   // the same reference as the last alpha-tested draw: its copy (DM_VK_DRV_MEMO)
                    else { if (!vka_scratch(VKA_SUPPORT_SIZE, V.ub_align, &s)) return 0;
                           memcpy(s.ptr, g_support.ptr, VKA_SUPPORT_SIZE); memcpy(s.ptr, &d->alpha_ref, 4);
                           g_sm_ref.valid = 1; memcpy(&g_sm_ref.ref, &d->alpha_ref, 4); g_sm_ref.s = s; }
                    *bi = (VkDescriptorBufferInfo){s.buf, s.off, VKA_SUPPORT_SIZE};
                } else *bi = (VkDescriptorBufferInfo){g_support.buf, g_support.off, VKA_SUPPORT_SIZE};
                break;
            case VKA_R_DRV: { uint64_t td_ = g_prof ? cntvct() : 0;
                if (!drv_seg(d, st, r[i].bank, pool, bi, c0, sh)) return 0;
                if (g_prof) g_ps[3] += cntvct() - td_;
                break; }
            case VKA_R_GMEM_MAP: ok = gmem_map(bi); census(st, CS_GMEM, VK_NULL_HANDLE, 0, 0); break;
            case VKA_R_GMEM_LOG: ok = gmem_log(bi); break;
            case VKA_R_SHARED_SPILL: ok = st == 5 && g_spill_range && g_spill.buf; if (ok) *bi = (VkDescriptorBufferInfo){g_spill.buf, g_spill.off, g_spill_range}; break;
            case VKA_R_LOOP_GUARD: ok = sh->loop_guard.buf != VK_NULL_HANDLE; if (ok) *bi = (VkDescriptorBufferInfo){sh->loop_guard.buf, sh->loop_guard.off, 16}; break;   // (Lichii, nvn_recompile.c)
            default: ok = 0; break;
            }
            if (!ok) { if (V.null_desc) *bi = (VkDescriptorBufferInfo){VK_NULL_HANDLE, 0, VK_WHOLE_SIZE}; else *bi = (VkDescriptorBufferInfo){storage ? g_sink.buf : g_zero.buf, storage ? g_sink.off : g_zero.off, 65536}; }
            w->pBufferInfo = bi;
            break; }
        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: case VK_DESCRIPTOR_TYPE_SAMPLER: case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: {
            int storage = r[i].desc == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; uint64_t ti_ = g_prof ? cntvct() : 0;
            VkImageView v = VK_NULL_HANDLE; VkSampler s = VK_NULL_HANDLE; VkImageLayout lay = VK_IMAGE_LAYOUT_GENERAL;
            if (r[i].desc != VK_DESCRIPTOR_TYPE_SAMPLER) {
                int tid = (r[i].what == VKA_R_TEX || r[i].what == VKA_R_IMG) ? r[i].tid : 0, scaled = 0;
                if (tid) v = vka_tex_id_view_rec(tid, g_cb, r[i].dim, storage ? img_storage(sh, &r[i]) : 0, &lay, &scaled);
                if (scaled && storage && r[i].binding >= sh->scale_img_binding && r[i].binding - sh->scale_img_binding < sh->scale_img_bits) {   // (kept scaled: img_storage)
                    unsigned b = sh->scale_img_bit + r[i].binding - sh->scale_img_binding; g_scale_push.img[b >> 5] |= 1u << (b & 31); }
                if (scaled && r[i].what == VKA_R_TEX && r[i].binding >= sh->scale_tex_binding && r[i].binding - sh->scale_tex_binding < sh->scale_tex_bits) {   // (the render scale: RescalingPass's bit)
                    unsigned b = sh->scale_tex_bit + r[i].binding - sh->scale_tex_binding; g_scale_push.tex[b >> 5] |= 1u << (b & 31); }
                // A 2D texture in a 3D or cube slot: what the game leaves bound where a shader's branch does not sample (DKB's materials keep a 1x1 2D texture in their volume slot 12).
                // It reads as unbound, zeros, as nvn_mtl.m's zero 3D / zero cube fallback does; noted once. Other mismatches are reported
                int dd = r[i].dim & DMSH_VK_DIM_MASK, tt = tid && !v ? vka_tex_id_target(tid) : -1;
                if (tid && !v && (dd == 2 || dd == 3) && (tt == NVN_TEXTURE_TARGET_2D || tt == NVN_TEXTURE_TARGET_2D_ARRAY)) {
                    static _Atomic int noted; if (!atomic_exchange(&noted, 1)) { char why[320]; vka_tex_id_desc(tid, why, sizeof why);
                        VLOG("%s binding fallback: shader %016llx binding %u, texture ID %d is a 2D texture (%s): it reads as zeros (the shader may leave it unused)", dd == 2 ? "3D" : "cube", (unsigned long long)sh->key, r[i].binding, tid, why); }
                } else if (tid && !v) { static _Atomic int nm; if (atomic_fetch_add(&nm, 1) < 8) { char why[320]; vka_tex_id_desc(tid, why, sizeof why);
                    VRED("shader %016llx binding %u: texture ID %d has no view of shape %#x%s: it reads as unbound (%s)", (unsigned long long)sh->key, r[i].binding, tid, r[i].dim, storage ? " (storage)" : "", why); } }
                if (!v && !V.null_desc) v = placeholder(r[i].dim, storage);
                if (!v && !V.null_desc) { VRED_ONCE("an unbound image of shape %#x and no null descriptors: the draw is skipped", r[i].dim); return 0; }
            }
            if (r[i].desc == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || r[i].desc == VK_DESCRIPTOR_TYPE_SAMPLER) {
                s = r[i].sid ? vka_samp_id_rec(r[i].sid) : VK_NULL_HANDLE;
                if (!s) s = vka_samp_default();
            }
            *ii = (VkDescriptorImageInfo){s, v, lay};
            w->pImageInfo = ii; if (g_prof) { g_ps[4] += cntvct() - ti_; g_ps[5]++; }
            break; }
        case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
            g_w.bv[k] = r[i].what == VKA_R_TBUF ? tbuf_view(sh, &r[i]) : VK_NULL_HANDLE;   // (Lichii)
            if (!g_w.bv[k] && !V.null_desc) { VRED_ONCE("an unbound texel buffer and no null descriptors: the draw is skipped"); return 0; }
            w->pTexelBufferView = &g_w.bv[k];
            break;
        default: VRED_ONCE("descriptor type %u in a binding record", r[i].desc); return 0;
        }
        g_w.n++;
    }
    return 1;
}
// Each stage's bindings, walked once a draw or dispatch (walk_all): the images first used are made from them (make_images), then set 0 is written from them (bind_sets)
static struct { int n[VKA_NSTAGE], pool[VKA_NSTAGE]; char why[VKA_NSTAGE][200]; vka_res r[VKA_NSTAGE][512]; } g_wk;
uint64_t vka_frame(void);
// Lichii: DM_VK_REC_WALK=1 (live, default 0): a stage's walk is not made again when its inputs are the last walk's: the same shader, the stage's slice of the bindings (uniform and storage buffer
// ranges, texture / sampler / image handles, the pools' bases) byte for byte, and every guest word the walk read still holding the value it read (those words are logged as host pointers on the
// walk that made the memo and compared in place), with no memory segment placed or released since (vka_mem_gen: the pointers stay valid). g_wk.r[st] is then still that walk's result: only walk_all
// writes it, and it drops the memo of a stage that has no shader or whose walk it cannot keep (a refused walk, a read off placed memory, more than 48 words)
typedef struct { int valid, nlog, tex_base, samp_base; const vka_shader *sh; uint64_t key, gen; vka_range ubo[16], ssbo[16]; uint64_t tex[VKA_NTEX], samp[128], img[32]; struct { const void *hp; uint8_t n, v[8]; } log[48]; } wmemo;
static wmemo g_wm[VKA_NSTAGE];
static int wl_rd(void *ctx, uint64_t addr, void *out, size_t n) {   // cpu_read, logging the words it finds in placed memory
    wmemo *m = ctx;
    if (n <= 8 && m->nlog >= 0 && m->nlog < 48 && vka_addr(addr, n, NULL, NULL, NULL)) {
        const void *hp = (const void *)(uintptr_t)nvn_direct_host_of(addr); memcpy(out, hp, n);
        m->log[m->nlog].hp = hp; m->log[m->nlog].n = (uint8_t)n; memcpy(m->log[m->nlog].v, out, n); m->nlog++; return 1; }
    m->nlog = -1; return cpu_read(addr, out, n);
}
static int wm_same(const wmemo *m, const vka_bstate *b, int st, const vka_shader *s, uint64_t gen) {
    if (!m->valid || m->sh != s || m->key != s->key || m->gen != gen || m->tex_base != b->tex_base || m->samp_base != b->samp_base) return 0;
    if (memcmp(m->ubo, b->ubo[st], sizeof m->ubo) || memcmp(m->ssbo, b->ssbo[st], sizeof m->ssbo) || memcmp(m->tex, b->tex[st], sizeof m->tex) || memcmp(m->samp, b->samp[st], sizeof m->samp) || memcmp(m->img, b->img[st], sizeof m->img)) return 0;
    for (int i = 0; i < m->nlog; i++) if (memcmp(m->log[i].hp, m->log[i].v, m->log[i].n)) return 0;
    return 1;
}
static void walk_all(const vka_dstate *d, vka_shader *const sh[VKA_NSTAGE]) {
    uint64_t t0_ = g_prof ? cntvct() : 0;
    const int memo = VKA_ENV("DM_VK_REC_WALK", 0); const uint64_t gen = memo ? vka_mem_gen() : 0;
    for (int st = 0; st < VKA_NSTAGE; st++) {
        vka_shader *s = sh[st];
        if (memo && s && wm_same(&g_wm[st], &d->b, st, s, gen)) continue;   // (g_wk.n / pool / why / r[st] are the memo's walk's: nothing wrote them since)
        g_wm[st].valid = 0; g_wk.n[st] = 0; g_wk.pool[st] = 0; if (!s) continue;
        wmemo *m = &g_wm[st]; m->nlog = 0;
        g_wk.n[st] = vka_walk(&d->b, st, s->e, s->b, s->lib->h->ssbo_align, V.sb_align, memo ? wl_rd : rd_cb, memo ? (void *)m : NULL, g_wk.r[st], 512, &g_wk.pool[st], g_wk.why[st], sizeof g_wk.why[st]);
        if (memo && g_wk.n[st] >= 0 && m->nlog >= 0) {
            m->sh = s; m->key = s->key; m->gen = gen; m->tex_base = d->b.tex_base; m->samp_base = d->b.samp_base;
            memcpy(m->ubo, d->b.ubo[st], sizeof m->ubo); memcpy(m->ssbo, d->b.ssbo[st], sizeof m->ssbo); memcpy(m->tex, d->b.tex[st], sizeof m->tex); memcpy(m->samp, d->b.samp[st], sizeof m->samp); memcpy(m->img, d->b.img[st], sizeof m->img);
            m->valid = 1;
        }
    }
    if (g_prof) g_ps[0] += cntvct() - t0_;
}
// Writes set 0 from the walk (walk_all, just before) and binds it (and set 1 for shaders that read the pools). c0: where the compute stage's c0 went (an indirect dispatch copies its counts there)
// The last push descriptor set per bind point, as the words that decide it (layout, each write's binding, type and count, each descriptor's info): a draw whose writes
// are the same word for word skips its push (DM_VK_PUSH_DEDUP=0: every draw pushes). Pushed descriptors stay bound across draws and pipeline binds while the layout stays
// the same (Vulkan's pipeline layout compatibility); a new command buffer or a set bound in their place forgets them (vka_dyn_invalidate, bind_sets)
static struct { uint64_t *w; size_t n, cap; } g_pd[2];
static uint64_t g_pd_skip, g_pd_push, g_pd_skip_all, g_pd_push_all, g_pd_delta_w, g_pd_delta_all;
// The replay statistics' line: driver segments bound again (DM_VK_DRV_MEMO) and pushes skipped (DM_VK_PUSH_DEDUP) since the last line
void vka_drv_memo_stats(char *b, size_t n) {
    static uint64_t h0, m0, s0, p0;
    uint64_t h = g_dm_hit - h0, m = g_dm_miss - m0, sk = g_pd_skip_all - s0, pu = g_pd_push_all - p0;
    h0 = g_dm_hit; m0 = g_dm_miss; s0 = g_pd_skip_all; p0 = g_pd_push_all;
    if (!h && !m && !sk && !pu) { if (n) b[0] = 0; return; }
    snprintf(b, n, "descriptors: driver segments %.0f %% the same bytes as the draw before (bound again: DM_VK_DRV_MEMO); push descriptor sets %.0f %% skipped as the same (DM_VK_PUSH_DEDUP); "
             "partial pushes (DM_VK_PUSH_DELTA) wrote %.0f %% of their descriptors", h + m ? 100.0 * h / (double)(h + m) : 0.0, sk + pu ? 100.0 * sk / (double)(sk + pu) : 0.0,
             g_pd_delta_all ? 100.0 * g_pd_delta_w / (double)g_pd_delta_all : 0.0);
    g_pd_delta_w = g_pd_delta_all = 0;
}
static VkWriteDescriptorSet g_dw[512]; static uint32_t g_dwn;   // the writes that changed (push_same returns 2)
static int push_same(VkPipelineBindPoint bp, VkPipelineLayout layout) {
    static uint64_t *buf; static size_t cap;
    size_t need = 2 + (size_t)g_w.n * 5, k = 0;
    if (need > cap) { cap = need * 2; buf = realloc(buf, cap * sizeof *buf); if (!buf) { cap = 0; return 0; } }
    buf[k++] = (uint64_t)layout; buf[k++] = g_w.n;
    for (uint32_t i = 0; i < g_w.n; i++) {
        const VkWriteDescriptorSet *w = &g_w.w[i];
        buf[k++] = (uint64_t)w->dstBinding | (uint64_t)w->dstArrayElement << 16 | (uint64_t)w->descriptorType << 32 | (uint64_t)w->descriptorCount << 48;
        if (w->descriptorCount != 1) return (g_pd[bp == VK_PIPELINE_BIND_POINT_COMPUTE].n = 0), 0;   // (the walk writes one descriptor per write)
        if (w->pBufferInfo) { buf[k++] = (uint64_t)w->pBufferInfo->buffer; buf[k++] = w->pBufferInfo->offset; buf[k++] = w->pBufferInfo->range; }
        else if (w->pImageInfo) { buf[k++] = (uint64_t)w->pImageInfo->sampler; buf[k++] = (uint64_t)w->pImageInfo->imageView; buf[k++] = w->pImageInfo->imageLayout; }
        else if (w->pTexelBufferView) { buf[k++] = (uint64_t)*w->pTexelBufferView; buf[k++] = 0; buf[k++] = 0; }
        else { buf[k++] = 1; buf[k++] = 1; buf[k++] = 1; }
    }
    int c = bp == VK_PIPELINE_BIND_POINT_COMPUTE;
    if (VKA_ENV("DM_VK_PUSH_DEDUP", 1) && g_pd[c].n == k && !memcmp(g_pd[c].w, buf, k * sizeof *buf)) { g_pd_skip++; g_pd_skip_all++; return 1; }
    // DM_VK_PUSH_DELTA=1 (live, default 0 until phone-checked): the same layout and the same writes in the same order as the last push, some of them with other descriptors:
    // only those are pushed. Vulkan lets push descriptors be updated incrementally; the others stay as the last push left them (until the set is disturbed: a new command
    // buffer or part, a set bound in its place, which forget g_pd)
    g_dwn = 0;
    if (VKA_ENV("DM_VK_PUSH_DELTA", 0) && g_pd[c].n == k && g_pd[c].w[0] == buf[0] && g_pd[c].w[1] == buf[1]) {
        int ok = 1;
        for (uint32_t i = 0; i < g_w.n && ok; i++) {
            const uint64_t *a = g_pd[c].w + 2 + 4 * (size_t)i, *b = buf + 2 + 4 * (size_t)i;
            if (a[0] != b[0]) ok = 0; else if (memcmp(a + 1, b + 1, 3 * sizeof *a)) g_dw[g_dwn++] = g_w.w[i];
        }
        if (!ok) g_dwn = 0;
    }
    if (k > g_pd[c].cap) { g_pd[c].cap = k * 2; g_pd[c].w = realloc(g_pd[c].w, g_pd[c].cap * sizeof *buf); if (!g_pd[c].w) { g_pd[c].cap = g_pd[c].n = 0; return 0; } }
    memcpy(g_pd[c].w, buf, k * sizeof *buf); g_pd[c].n = k; g_pd_push++; g_pd_push_all++;
    if (g_dwn) { g_pd_delta_w += g_dwn; g_pd_delta_all += g_w.n; return 2; }
    return 0;
}
// Lichii: the pixel shader's set (VKA_SET_FS) of a draw, allocated from the submission slot's pools and written, or the one an earlier draw of the slot
// wrote with the same descriptors (draws repeat a material's textures and constants). Its own set lets the fragment shader library depend on that shader only (vka_pso.c)
enum { FSC = 8192, FSC_PROBE = 16 };
static struct { uint64_t h; VkDescriptorSetLayout l; uint64_t *w; uint32_t n; VkDescriptorSet set; } g_fsc[FSC];
static unsigned g_fsc_n; static uint64_t g_fsc_hit, g_fsc_miss;
static void fsc_reset(void) {
    if (!g_fsc_n) return;
    for (unsigned i = 0; i < FSC; i++) free(g_fsc[i].w);
    memset(g_fsc, 0, sizeof g_fsc); g_fsc_n = 0;
}
void vka_fsc_stats(uint64_t *hit, uint64_t *miss) { *hit = g_fsc_hit; *miss = g_fsc_miss; }
static VkDescriptorSet fs_set_of(VkDescriptorSetLayout l, VkWriteDescriptorSet *w, uint32_t n) {
    static uint64_t *buf; static size_t cap;
    size_t need = 1 + 4 * (size_t)n, k = 0; int keyed = 1;
    if (need > cap) { cap = need * 2; buf = realloc(buf, cap * sizeof *buf); if (!buf) { cap = 0; keyed = 0; } }
    uint64_t h = 1469598103934665603ull ^ (uint64_t)l;
    for (uint32_t i = 0; keyed && i < n; i++) {
        if (w[i].descriptorCount != 1) { keyed = 0; break; }
        uint64_t a = (uint64_t)w[i].dstBinding | (uint64_t)w[i].dstArrayElement << 16 | (uint64_t)w[i].descriptorType << 32, b = 0, c = 0, e = 0;
        if (w[i].pBufferInfo) { b = (uint64_t)w[i].pBufferInfo->buffer; c = w[i].pBufferInfo->offset; e = w[i].pBufferInfo->range; }
        else if (w[i].pImageInfo) { b = (uint64_t)w[i].pImageInfo->sampler; c = (uint64_t)w[i].pImageInfo->imageView; e = w[i].pImageInfo->imageLayout; }
        else if (w[i].pTexelBufferView) b = (uint64_t)*w[i].pTexelBufferView;
        buf[k++] = a; buf[k++] = b; buf[k++] = c; buf[k++] = e;
        for (int q = 0; q < 4; q++) { h ^= buf[k - 4 + q]; h *= 0x100000001b3ull; h ^= h >> 29; }
    }
    unsigned slot = 0;
    if (keyed) for (unsigned p = 0; p < FSC_PROBE; p++) {
        slot = (unsigned)(h + p) & (FSC - 1);
        if (!g_fsc[slot].set) break;
        if (g_fsc[slot].h == h && g_fsc[slot].l == l && g_fsc[slot].n == n && !memcmp(g_fsc[slot].w, buf, k * sizeof *buf)) { g_fsc_hit++; return g_fsc[slot].set; }
        slot = FSC;   // (full probe: not kept)
    }
    g_fsc_miss++;
    VkDescriptorSet set = set_alloc(l); if (!set) return VK_NULL_HANDLE;
    for (uint32_t i = 0; i < n; i++) w[i].dstSet = set;
    if (n) vk.vkUpdateDescriptorSets(V.dev, n, w, 0, NULL);
    if (keyed && slot < FSC && !g_fsc[slot].set && 4 * (g_fsc_n + 1) <= 3 * FSC) {
        uint64_t *c = malloc((k ? k : 1) * sizeof *c);
        if (c) { memcpy(c, buf, k * sizeof *c); g_fsc[slot] = (typeof(g_fsc[0])){h, l, c, n, set}; g_fsc_n++; }
    }
    return set;
}
// One stage's descriptor writes, appended to g_w. 0 = the draw cannot run (logged)
static int stage_bind(const vka_dstate *d, vka_shader *const sh[VKA_NSTAGE], int st, c0_at *c0, int *any_pool) {
    vka_shader *s = sh[st]; if (!s) return 1;
    if (st == 1 && d->rast_discard) return 1;   // no fragments: its stage's records are not read (the layout keeps them unwritten: partially bound is not needed for push descriptors)
    int n = g_wk.n[st];
    if (n < 0) { static _Atomic int k; if (atomic_fetch_add(&k, 1) < 16) VRED("shader %016llx: %s; skipped", (unsigned long long)s->key, g_wk.why[st]); return 0; }
    *any_pool |= g_wk.pool[st];
    return stage_writes(d, st, s, g_wk.r[st], n, g_wk.pool[st], st == 5 ? c0 : NULL);
}
// DM_VK_SET_SKIP=1 (live, default 0): the pixel shader set (VKA_SET_FS) and the pool set are not bound again when this bind point already has them, with the same layout, in this command buffer
// (no dynamic offsets). lay: the layout every set of the bind point was last bound with; a draw or dispatch with another layout forgets them (sets 1.. are disturbed by an incompatible set 0 push or bind).
// vka_dyn_invalidate forgets them too: a new command buffer or part, and every helper pass that binds sets or a pipeline of its own (compute VRS, nanscan, FSR, DLSS, the stencil clear)
static struct { VkPipelineLayout lay; VkDescriptorSet fs, pool; } g_bs[2];
static void pool_unscale(const vka_dstate *d, vka_shader *sh, int st);
static int bind_sets(const vka_dstate *d, vka_shader *const sh[VKA_NSTAGE], const vka_layout *lay, VkPipelineBindPoint bp, c0_at *c0) {
    g_w.n = 0;
    const int bc = bp == VK_PIPELINE_BIND_POINT_COMPUTE, skip = VKA_ENV("DM_VK_SET_SKIP", 0);
    if (g_bs[bc].lay != lay->layout) g_bs[bc].lay = lay->layout, g_bs[bc].fs = g_bs[bc].pool = VK_NULL_HANDLE;   // (before set 0 is pushed or bound with it)
    if (vka_scale_on()) memset(&g_scale_push, 0, sizeof g_scale_push);
    int any_pool = 0;
    const int fs_own = bp == VK_PIPELINE_BIND_POINT_GRAPHICS && lay->set_fs;   // (Lichii: the pixel shader's writes go to its own set, after the others)
    uint64_t t1_ = g_prof ? cntvct() : 0;
    for (int st = 0; st < VKA_NSTAGE; st++) if (!(fs_own && st == 1) && !stage_bind(d, sh, st, c0, &any_pool)) return 0;
    if (g_prof) g_ps[1] += cntvct() - t1_;
    if (sh[2] && sh[2]->gs_fx > 0 && bp == VK_PIPELINE_BIND_POINT_GRAPHICS) {   // the claim words, zeroed (vka_spv_gs_claim); bound also when the draw takes no claim (the layout has them)
        if (g_w.n == 512) { VRED_ONCE("more than 512 descriptors in one draw"); return 0; }
        VkDeviceSize n = 4 * (VkDeviceSize)(g_claim_words ? g_claim_words : 1); vka_span cs;
        if (!vka_scratch(n, V.sb_align, &cs)) return 0;
        memset(cs.ptr, 0, (size_t)n);
        uint32_t k = g_w.n++;
        g_w.bi[k] = (VkDescriptorBufferInfo){cs.buf, cs.off, n};
        g_w.w[k] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = VKA_GS_CLAIM_BINDING, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &g_w.bi[k]};
    }
    const uint32_t npre = g_w.n;
    if (fs_own && !stage_bind(d, sh, 1, c0, &any_pool)) return 0;
    const uint32_t nall = g_w.n;
    g_w.n = npre;   // set 0: the writes before the pixel shader's
    uint64_t t2_ = g_prof ? cntvct() : 0;
    if (lay->push) { int ps = g_w.n ? push_same(bp, lay->layout) : 1;
                     if (ps == 0) vk.vkCmdPushDescriptorSetKHR(g_cb, bp, lay->layout, 0, g_w.n, g_w.w);
                     else if (ps == 2) vk.vkCmdPushDescriptorSetKHR(g_cb, bp, lay->layout, 0, g_dwn, g_dw); }
    else if (lay->set0) {
        g_pd[bp == VK_PIPELINE_BIND_POINT_COMPUTE].n = 0;   // set 0 bound as a set: the last push is no longer what the draws see
        VkDescriptorSet set = set_alloc(lay->set0); if (!set) return 0;
        for (uint32_t i = 0; i < g_w.n; i++) g_w.w[i].dstSet = set;
        if (g_w.n) vk.vkUpdateDescriptorSets(V.dev, g_w.n, g_w.w, 0, NULL);
        vk.vkCmdBindDescriptorSets(g_cb, bp, lay->layout, 0, 1, &set, 0, NULL);
    }
    g_w.n = nall;
    if (fs_own) {
        VkDescriptorSet fs = fs_set_of(lay->set_fs, g_w.w + npre, nall - npre); if (!fs) return 0;
        if (!skip || g_bs[bc].fs != fs) { vk.vkCmdBindDescriptorSets(g_cb, bp, lay->layout, VKA_SET_FS, 1, &fs, 0, NULL); g_bs[bc].fs = fs; }
    }
    if (g_prof) g_ps[2] += cntvct() - t2_;
    if (any_pool && bp == VK_PIPELINE_BIND_POINT_COMPUTE && vka_tex_lazy_pending()) vka_tex_lazy_make(g_cb);
    if ((any_pool & 2) && bp == VK_PIPELINE_BIND_POINT_COMPUTE && vka_tex_pool_scaled()) { if (sh[5]) pool_unscale(d, sh[5], 5); else vka_tex_pool_unscale(g_cb, 0, NULL, -1); }   // (Lichii: as make_images does for draws; no pass is open)
    if (any_pool) { VkDescriptorSet ps = vka_bindless_set(); if (ps) { if (!skip || g_bs[bc].pool != ps) { vk.vkCmdBindDescriptorSets(g_cb, bp, lay->layout, 1, 1, &ps, 0, NULL); g_bs[bc].pool = ps; } } else VRED_ONCE("a shader reads the texture pool and there is no pool set"); }
    if (vka_scale_on()) {   // the render scale's push constants (Lichii's RescalingLayout): every layout has them while it scales (vka_pso.c pipe_layout)
        g_scale_push.down = bp == VK_PIPELINE_BIND_POINT_GRAPHICS && R.scaled ? (float)(1u << vka_scale_shift) / (float)vka_scale_up : 1.0f;
        if (!g_scale_pushed.valid || memcmp(&g_scale_pushed.p, &g_scale_push, sizeof g_scale_push)) {
            vk.vkCmdPushConstants(g_cb, lay->layout, VK_SHADER_STAGE_ALL, 0, sizeof g_scale_push, &g_scale_push);
            g_scale_pushed.p = g_scale_push; g_scale_pushed.valid = 1;
        }
    }
    if (bp == VK_PIPELINE_BIND_POINT_GRAPHICS) {   // the render area, for shaders that read it in place of the console's blit parameters (Lichii's BlitConstantsPass)
        int area = 0;
        for (int st = 0; st < VKA_NSTAGE; st++) if (sh[st] && (sh[st]->e->flags & VKA_F_RENDER_AREA)) area = 1;
        float a[4] = {(float)R.own.width, (float)R.own.height, 0, 0};
        if (area && (!g_area_pushed.valid || memcmp(g_area_pushed.a, a, sizeof a))) {
            vk.vkCmdPushConstants(g_cb, lay->layout, VK_SHADER_STAGE_ALL, NVN_DIRECT_RENDER_AREA_OFFSET, sizeof a, a);
            memcpy(g_area_pushed.a, a, sizeof a); g_area_pushed.valid = 1;
        }
    }
    return 1;
}
// Lichii: a pool image handle program's reads (nvn_direct_eval_handle): constant buffer words as the walk reads them, storage words from the walk's buffers
typedef struct { const vka_bstate *s; int st; const vka_shader *sh; const vka_res *r; int nr; int fs; uint32_t fi, fo; int have_c0; uint8_t c0[DMSH_DRV_SIZE]; } pool_rd;   // f*: the read that failed (DM_VK_BURST_LOG)
static int pool_read(void *ctx, int storage, uint32_t index, uint32_t off, uint32_t *w) {
    pool_rd *p = ctx; p->fs = storage; p->fi = index; p->fo = off;
    if (storage) {
        for (int i = 0; i < p->nr; i++) if (p->r[i].what == VKA_R_BUF && p->r[i].binding == index)
            return (!p->r[i].size || off + 4ull <= p->r[i].size) && cpu_read(p->r[i].addr + off, w, 4);
        return 0;
    }
    if (index == 0 && p->st == 5 && p->sh->nvn2_control) {   // NVN2 compute's c[0] as its dispatch binds it (vka_rc_cs_c0)
        if (off + 4ull > DMSH_DRV_SIZE) return 0;
        if (!p->have_c0) { vka_rc_cs_c0(p->sh, p->s, p->c0); p->have_c0 = 1; }
        memcpy(w, p->c0 + off, 4); return 1;
    }
    if (index == 2) { *w = (uint32_t)(vka_c2_handle(p->s, p->st, off & ~7u) >> (off & 4) * 8); return 1; }   // (the driver's handle tables)
    if (index >= 3 && index < 19) { const vka_range *u = &p->s->ubo[p->st][index - 3]; return u->addr && (!u->size || off + 4ull <= u->size) && cpu_read(u->addr + off, w, 4); }
    return 0;
}
// Lichii (DM_VK_SCALE_IMG): before stage st's shader uses the image pool, the images it reaches there made at their own size (it writes them at that size, and reads them
// with no scale bit), from its handle programs for this draw or dispatch; every scaled pool image when one can't be computed (vka_tex.c vka_tex_pool_unscale)
static void pool_unscale(const vka_dstate *d, vka_shader *sh, int st) {
    int ids[16], n = sh->pool_words ? 0 : -1, prog = 0; uint32_t h, at = 0, alen = 0; char why[96] = "no handle programs (a shader translated before them)";
    static pool_rd p; p = (pool_rd){&d->b, st, sh, g_wk.r[st], g_wk.n[st] > 0 ? g_wk.n[st] : 0, 0, 0, 0, 0, {0}};   // (static: c0 is large; the recording thread only)
    for (uint32_t pc = 0; n >= 0 && pc < sh->pool_words; prog++) {
        uint32_t len = sh->pool_code[pc++];
        if (!len || pc + len > sh->pool_words) { n = -1; snprintf(why, sizeof why, "handle %d not computable for a dispatch", prog); }
        else if (!nvn_direct_eval_handle(sh->pool_code + pc, len, pool_read, &p, &h)) {
            n = -1; at = pc; alen = len; snprintf(why, sizeof why, "handle %d: no %s %u + %#x", prog, p.fs ? "storage buffer binding" : "constant buffer c", p.fi, p.fo); }
        else if (h & 0xfffff) {   // (ID 0: no image, as the walk takes it; the pool's entry 0 is never written)
            int id = (int)(h & 0xfffff), dup = 0; for (int k = 0; k < n; k++) dup |= ids[k] == id;
            if (!dup && n == 16) { n = -1; snprintf(why, sizeof why, "more than 16 images"); } else if (!dup) ids[n++] = id; }
        pc += len;
    }
    if (n < 0 && VKA_ENV("DM_VK_BURST_LOG", 0)) {   // (once a shader)
        static uint64_t seen[64]; static int nseen; int known = 0; for (int k = 0; k < nseen; k++) known |= seen[k] == sh->key;
        if (!known && nseen < 64) { seen[nseen++] = sh->key; char code[300] = ""; int o = 0;   // (the program's words: shader_info.h HandleOp)
            for (uint32_t k = 0; k < alen && o < (int)sizeof code - 12; k++) o += snprintf(code + o, sizeof code - o, " %x", sh->pool_code[at + k]);
            VLOG("render scale: shader %016llx: its image pool handles not computed (%s): every pool image made at its own size; program%s", (unsigned long long)sh->key, why, code); }
    }
    vka_tex_pool_unscale(g_cb, sh->key, ids, n);
}
// Images first used by a draw (from the walk, walk_all), or remade with storage use (vka_tex.c img_storage_upgrade): dry = only whether there is one
static int make_images(const vka_dstate *d, vka_shader *const sh[VKA_NSTAGE], int dry) {
    int any = 0;
    for (int st = 0; st < VKA_NSTAGE; st++) {
        if (!sh[st]) continue;
        const vka_res *r = g_wk.r[st];
        for (int i = 0; i < g_wk.n[st]; i++) if ((r[i].what == VKA_R_TEX || r[i].what == VKA_R_IMG) && r[i].tid
                                                 && (vka_tex_id_pending_rec(r[i].tid, r[i].dim) || (r[i].what == VKA_R_IMG && vka_tex_id_storage_pending(r[i].tid, img_storage(sh[st], &r[i]) == 2)))) {   // (an image remade with storage use copies its content: outside the pass)
            any = 1; if (dry) return 1;
            vka_tex_id_view(r[i].tid, g_cb, r[i].dim, r[i].what == VKA_R_IMG ? img_storage(sh[st], &r[i]) : 0, NULL);
        }
        if (g_wk.pool[st] && vka_tex_lazy_pending()) { any = 1; if (dry) return 1; vka_tex_lazy_make(g_cb); }   // (Lichii: the pool read by index: every ID's image first)
        if ((g_wk.pool[st] & 2) && vka_tex_pool_scaled()) { any = 1; if (dry) return 1; pool_unscale(d, sh[st], st); }   // (Lichii: images by index, not scaled: vka_tex.c)
    }
    return any;
}

// The draw writes memory: a storage buffer or image it writes, raw global stores (their write log), a geometry shader's claimed writes (from the walk, walk_all)
static int draw_writes(vka_shader *const sh[VKA_NSTAGE], const vka_dstate *d) {
    if (sh[2] && sh[2]->gs_fx > 0) return 1;
    for (int st = 0; st < VKA_NSTAGE; st++) {
        if (!sh[st] || (st == 1 && d->rast_discard)) continue;
        const vka_res *r = g_wk.r[st];
        for (int i = 0; i < g_wk.n[st]; i++) if ((r[i].flags & DMSH_VK_BF_RW) || r[i].what == VKA_R_IMG || r[i].what == VKA_R_GMEM_LOG) return 1;
    }
    return 0;
}
// After a game barrier taken inside the pass (vka_rp_game_barrier): this draw needs the pass ended first when it writes memory (earlier draws of the pass may read what it
// overwrites), reads the texture pool directly (any texture, the pass's targets among them), or samples a texture whose image the pass draws into
static int bar_hazard(vka_shader *const sh[VKA_NSTAGE], const vka_dstate *d) {
    if (draw_writes(sh, d)) return 1;
    for (int st = 0; st < VKA_NSTAGE; st++) {
        if (!sh[st] || (st == 1 && d->rast_discard)) continue;
        if (g_wk.pool[st] || g_wk.n[st] < 0) return 1;
        const vka_res *r = g_wk.r[st];
        for (int i = 0; i < g_wk.n[st]; i++) if ((r[i].what == VKA_R_TEX || r[i].what == VKA_R_TBUF) && r[i].tid && vka_tex_id_in_pass(r[i].tid)) return 1;
    }
    return 0;
}

// ---------- Draws ----------
// A program's shaders by its serial (a program that gets new shaders gets a new serial, hle_nvn.c), remembered for the draws after: the shader table's lock and lookup
// were taken once per stage of every draw
static struct { uint64_t serial; vka_progsh ps; } g_pm[64];
static int resolve(const prog_t *p, int st, vka_shader **out, unsigned *bad) {
    *out = NULL; if (!p) return 1;
    vka_progsh ps;
    uint64_t sr = p->serial; typeof(g_pm[0]) *m = &g_pm[(sr ^ sr >> 6) & 63];
    if (sr && m->serial == sr && vka_progsh_current(&m->ps)) ps = m->ps;
    else { if (!vka_prog_shaders(p, &ps)) return 0; if (sr) { m->serial = sr; m->ps = ps; } }
    if (ps.bad & (1u << st | VKA_BAD_MISSING)) { *bad |= 1u << st; return 1; }
    *out = ps.sh[st]; return 1;
}
// Vertex input: an attribute per input location the vertex shader reads (Location = NVN attribute index), each from its stream; an input no attribute feeds reads a zero buffer.
// With VK_EXT_vertex_input_dynamic_state the descriptions are set per draw, else they go into the pipeline key
static struct { VkVertexInputBindingDescription2EXT b[33]; VkVertexInputAttributeDescription2EXT a[32]; uint32_t nb, na, used, zb; int zero; } VI;
// Lichii: DM_VK_REC_VIN=1 (live, default 0): the last draw's vertex input kept with the inputs that made it (the shader's input mask and types, the attribute and stream state): a draw with the
// same inputs keeps VI as it is (only vin_build writes it) and takes the class bits from the memo; the vin_bind compare of VI against what the command buffer holds becomes a generation compare.
// =2: also no vkCmdSetVertexInputEXT again after each pipeline bind (Vulkan keeps dynamic vertex input across vkCmdBindPipeline; the hardening in vin_bind is skipped: A/B on the device)
static struct { int valid; uint32_t mask, nattr, vin_u, vin_s; uint64_t types; va_st attr[16]; vs_st stream[16]; } VM; static uint64_t g_vi_gen;
static void vin_build(const vka_dstate *d, const vka_shader *vs, vka_gkey *k) {
    const int memo = V.vin_dyn && VKA_ENV("DM_VK_REC_VIN", 0) > 0;
    if (memo && VM.valid && VM.mask == vs->e->vin_mask && VM.types == vs->e->vin_types && VM.nattr == (uint32_t)d->nattr && !memcmp(VM.attr, d->attr, sizeof VM.attr) && !memcmp(VM.stream, d->stream, sizeof VM.stream)) { k->vin_u |= VM.vin_u; k->vin_s |= VM.vin_s; return; }
    VM.valid = 0; g_vi_gen++;   // (VI is rebuilt: the memo is gone until the end of this build, and what vin_bind copied is another generation)
    VI.nb = VI.na = VI.used = 0; VI.zero = 0;
    k->vin_types = vs->e->vin_types;
    VI.zb = V.max_vin_bindings > 32 ? 31 : V.max_vin_bindings > 16 ? V.max_vin_bindings - 1 : 15;   // the zero buffer's binding: past the 16 streams when the device has room
    for (uint32_t loc = 0; loc < 32; loc++) {
        if (!(vs->e->vin_mask >> loc & 1)) continue;
        int want = (int)(vs->e->vin_types >> (2 * loc) & 3), changed = 0, retype = 0;
        const va_st *a = (int)loc < d->nattr ? &d->attr[loc] : NULL;
        VkFormat f = a && a->fmt ? vin_format(a->fmt, want, &changed, &retype) : VK_FORMAT_UNDEFINED;
        if (retype == DMSH_VK_TYPE_UINT) k->vin_u |= 1u << loc; else if (retype == DMSH_VK_TYPE_SINT) k->vin_s |= 1u << loc;
        if (a && a->fmt && !f) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 4) VRED("vertex attribute format %#x is not mapped: the input reads zeros", a->fmt); }
        if (changed) { static uint64_t seen[4]; unsigned b = a->fmt & 255; if (!(seen[b >> 6] >> (b & 63) & 1)) { seen[b >> 6] |= 1ull << (b & 63);
            VRED("vertex attribute format %#x feeds a %s input: bound as VkFormat %d of that class (values may differ from Maxwell's fetch)", a->fmt, want == 0 ? "float" : want == 1 ? "sint" : "uint", f); } }
        if (!f) {
            f = want == DMSH_VK_TYPE_UINT ? VK_FORMAT_R32G32B32A32_UINT : want == DMSH_VK_TYPE_SINT ? VK_FORMAT_R32G32B32A32_SINT : VK_FORMAT_R32G32B32A32_SFLOAT;
            VI.a[VI.na++] = (VkVertexInputAttributeDescription2EXT){VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT, NULL, loc, VI.zb, f, 0};
            VI.zero = 1; continue;
        }
        uint32_t st = a->stream & 15;
        VI.a[VI.na++] = (VkVertexInputAttributeDescription2EXT){VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT, NULL, loc, st, f, a->offset};
        VI.used |= 1u << st;
    }
    for (uint32_t st = 0; st < 16; st++) if (VI.used >> st & 1) {
        uint32_t div = d->stream[st].divisor;
        if (div > 1 && !V.divisor) { VRED_ONCE("instance divisor %u and no vertexAttributeInstanceRateDivisor: drawn with divisor 1", div); div = 1; }
        VI.b[VI.nb++] = (VkVertexInputBindingDescription2EXT){VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT, NULL, st, d->stream[st].stride,
                                                               div ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX, div ? div : 1};
    }
    if (VI.zero) VI.b[VI.nb++] = (VkVertexInputBindingDescription2EXT){VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT, NULL, VI.zb, 0, VK_VERTEX_INPUT_RATE_VERTEX, 1};
    if (!V.vin_dyn) {
        k->vin_static = 1;
        for (uint32_t i = 0; i < VI.na; i++) { uint32_t l = VI.a[i].location; k->va[l].fmt = VI.a[i].format; k->va[l].offset = VI.a[i].offset; k->va[l].binding = (uint8_t)VI.a[i].binding; k->va[l].used = 1; }
        for (uint32_t i = 0; i < VI.nb; i++) { uint32_t b = VI.b[i].binding; k->vb[b].stride = VI.b[i].stride; k->vb[b].divisor = VI.b[i].inputRate ? VI.b[i].divisor : 0; k->vb[b].used = 1; }
    }
    if (memo) { VM.mask = vs->e->vin_mask; VM.types = vs->e->vin_types; VM.nattr = (uint32_t)d->nattr; memcpy(VM.attr, d->attr, sizeof VM.attr); memcpy(VM.stream, d->stream, sizeof VM.stream); VM.vin_u = k->vin_u; VM.vin_s = k->vin_s; VM.valid = 1; }
}
// The vertex buffers the command buffer holds (slot: buffer, offset, size): a draw binds only the slots that changed, consecutive ones in one call. Vulkan keeps vertex
// buffer bindings across pipeline binds and passes for the life of the command buffer; forgotten with the dynamic state (vka_dyn_invalidate: a new command buffer or
// part). Profile p2: vin_bind was 13 % of the replay thread, one vkCmdBindVertexBuffers2 a stream a draw. DM_VK_VB_FILTER=0 (live): every slot every draw
static struct { int valid, vin_stale; uint64_t vgen; VkBuffer b[33]; VkDeviceSize o[33], sz[33]; uint32_t vnb, vna; VkVertexInputBindingDescription2EXT vb[33]; VkVertexInputAttributeDescription2EXT va[32]; } VB;
static void vb_set(uint32_t slot, VkBuffer b, VkDeviceSize o, VkDeviceSize sz, uint32_t *n0, uint32_t *nn, VkBuffer *rb, VkDeviceSize *ro, VkDeviceSize *rs) {
    if (slot >= 33) return;
    if (VB.valid && g_vb_filter && VB.b[slot] == b && VB.o[slot] == o && VB.sz[slot] == sz) return;
    VB.b[slot] = b; VB.o[slot] = o; VB.sz[slot] = sz;
    if (*nn && *n0 + *nn != slot) { vk.vkCmdBindVertexBuffers2(g_cb, *n0, *nn, rb, ro, rs, NULL); *nn = 0; }   // a run ends: bound in one call
    if (!*nn) *n0 = slot;
    rb[*nn] = b; ro[*nn] = o; rs[*nn] = sz; (*nn)++;
}
// Lichii: DM_VK_VB_BIG=1 (live, default 0): a vertex stream bound with more than 64 MiB (the whole pool) is cached as the prefix [addr, addr + plen) the draw reads: first..first + count
// vertices (draw arrays), base vertex + the largest index (indexed: indices scanned on the CPU, so a draw whose indices cannot be read, hold the type's all-ones value, or is
// indirect reads guest RAM as before), or the instances at the stream's divisor. plen is rounded up (8 steps a power of two) so a changing count does not make a new range every
// time, and is cached by vc_bind like any range (own key, CPU-write tracking, GPU-write marks, sampled check): bytes the draw does not read are never trusted.
static const p_draw *g_vc_dw; static const p_draw_idx *g_vc_di; static int g_vc_have, g_vc_ok; static int64_t g_vc_mx;   // (have: the indices of this draw scanned)
// the draw being bound (set in vka_draw before vin_bind)
static uint32_t *read_indices(uint64_t addr, int itype, uint32_t count);
// Lichii: the largest index of an indexed draw, memoized per (address, type, count) in a direct-mapped table while the index bytes cannot have changed: the same stamp and
// protect as a vertex range (CPU writes: the dirty tracker; GPU writes: vgw_state over a vc_ent made for the range), the mappings (sparse / memory generation) and the span
// unchanged. Index bytes the tracker cannot follow are scanned every draw. 1 = *mx is the largest index; 0 = unknown (unreadable, too many, or the type's all-ones value)

static int vc_maxidx(const p_draw_idx *di, int64_t *mx) {
    static struct { uint64_t ibuf; int itype, count; vc_ent e; int64_t mx; int ok, valid; } T[256];
    if (di->count <= 0 || di->count > (1 << 22)) return 0;
    const size_t isz = di->itype == 0 ? 1 : di->itype == 1 ? 2 : 4, n = isz * (size_t)di->count;
    uint32_t h = (uint32_t)(((di->ibuf >> 2) ^ (uint64_t)di->count * 0x9E3779B1u ^ (uint64_t)di->itype) * 0x9E3779B97F4A7C15ull >> 56); __typeof__(T[0]) *t = &T[h];
    if (t->valid && t->ibuf == di->ibuf && t->itype == di->itype && t->count == di->count) {
        vc_ent *e = &t->e;
        if (e->vgen == nvn_sparse_gen() && e->mgen == vka_mem_gen() && nvn_dirty_span(e->phys, e->size) == e->span && !nvn_dirty_since_span(e->span, e->phys, e->size, e->stamp) && !vgw_state(e)) {
            g_vc_imemo++; *mx = t->mx; return t->ok; }
    }
    t->valid = 0;
    vc_ent e; memset(&e, 0, sizeof e); e.addr = di->ibuf; e.size = n; e.vgen = nvn_sparse_gen(); e.mgen = vka_mem_gen();
    int tracked = vka_addr_run(e.addr, e.size, &e.sb, &e.so) >= e.size && (e.phys = (const uint8_t *)(uintptr_t)e.addr, (e.span = nvn_dirty_span(e.phys, e.size)) != NULL);
    if (!tracked && vka_addr_run(e.addr, e.size, &e.sb, &e.so) >= e.size) { int r = nvn_vpool_phys(e.addr, e.size, &e.phys); tracked = r > 0 && (e.span = nvn_dirty_span(e.phys, e.size)) != NULL; }
    if (tracked) { e.gwchk = g_vc_gwgen; e.stamp = nvn_dirty_now(); nvn_dirty_protect(e.phys, e.size); }   // (stamped and protected before the scan: a later write is seen)
    uint32_t *ix = read_indices(di->ibuf, di->itype, (uint32_t)di->count); if (!ix) return 0;
    uint32_t m = 0; for (int i = 0; i < di->count; i++) if (ix[i] > m) m = ix[i];
    free(ix); int ok = m != (di->itype == 0 ? 0xFFu : di->itype == 1 ? 0xFFFFu : 0xFFFFFFFFu); *mx = m;
    if (tracked) { t->ibuf = di->ibuf; t->itype = di->itype; t->count = di->count; t->e = e; t->mx = m; t->ok = ok; t->valid = 1; }
    return ok;
}
static uint64_t vc_prefix(const vka_dstate *d, uint32_t st, uint64_t size) {
    const p_draw *dw = g_vc_dw; const p_draw_idx *di = g_vc_di; uint32_t stride = d->stream[st].stride, div = d->stream[st].divisor;
    if (!stride || (dw ? dw->ind || dw->mdi_cnt : !di || di->ind || di->mdi_cnt)) return 0;
    int64_t inst = (dw ? dw->instances : di->instances) > 0 ? (dw ? dw->instances : di->instances) : 1, bi = dw ? dw->base_instance : di->base_instance, vmax;
    if (div) vmax = bi + (inst - 1) / div;
    else if (dw) vmax = (int64_t)dw->first + dw->count - 1;
    else {
        if (!g_vc_have) { g_vc_have = 1; g_vc_ok = vc_maxidx(di, &g_vc_mx); }   // the largest index once a draw
        if (!g_vc_ok) return 0;
        vmax = (int64_t)di->base_vertex + g_vc_mx;
    }
    if (vmax < 0) return 0;
    uint64_t need = ((uint64_t)vmax + 1) * stride + 256, plen = 262144; while (plen < need) plen <<= 1;   // (next power of two: one copy serves the counts between)
    return plen < size ? plen : size;
}
static void vin_bind(const vka_dstate *d) {
    if (!VB.valid) memset(&VB, 0, sizeof VB);
    // The vertex input state too only when it changed (it was set every draw: up to 65 descriptions copied into the encoder's ring and the driver), and again after
    // every pipeline bind: Vulkan keeps dynamic vertex input across vkCmdBindPipeline, but drivers have lost it there before (hardening; the buffers stay filtered)
    if (V.vin_dyn) {
        const int rec = VKA_ENV("DM_VK_REC_VIN", 0);   // Lichii: see VM (vin_build): =1 generation compare, =2 also no re-set after a pipeline bind
        int same = VB.valid && (!VB.vin_stale || rec >= 2) && g_vb_filter && VB.vnb == VI.nb && VB.vna == VI.na
                   && ((rec > 0 && VB.vgen == g_vi_gen) || (!memcmp(VB.vb, VI.b, VI.nb * sizeof *VI.b) && !memcmp(VB.va, VI.a, VI.na * sizeof *VI.a)));
        if (!same) { vk.vkCmdSetVertexInputEXT(g_cb, VI.nb, VI.b, VI.na, VI.a); VB.vnb = VI.nb; VB.vna = VI.na; VB.vgen = g_vi_gen; memcpy(VB.vb, VI.b, VI.nb * sizeof *VI.b); memcpy(VB.va, VI.a, VI.na * sizeof *VI.a); }
        VB.vin_stale = 0;
    }
    VkBuffer rb[33]; VkDeviceSize ro[33], rs[33]; uint32_t n0 = 0, nn = 0;
    for (uint32_t st = 0; st < 16; st++) if (VI.used >> st & 1) {   // each stream at its address, as far as it is bound and placed
        VkBuffer b = g_zero.buf; VkDeviceSize o = g_zero.off, sz = 65536;
        uint64_t addr = d->vbuf[st].address, size = d->vbuf[st].size;
        if (addr && !VKA_ENV("DM_VK_XP_VB_ZERO", 0)) { VkBuffer cb; VkDeviceSize co; uint64_t run = vka_addr_run(addr, size ? size : 1ull << 30, &cb, &co), plen = 0;
                    if (run && size > (64ull << 20) && VKA_ENV("DM_VK_VB_BIG", 0) && (plen = vc_prefix(d, st, size)) && plen < size && run >= plen) {   // (a big binding: its prefix)
                        if (vc_bind(addr, plen, &cb, &co)) { b = cb; o = co; sz = plen; g_vc_big++; } else if (run) { run = vka_addr_run(addr, size, &cb, &co); b = cb; o = co; sz = run; } }
                    else if (run && size && run >= size && vc_bind(addr, size, &cb, &co)) { b = cb; o = co; sz = size; }   // (the VRAM vertex cache)
                    else if (run) { b = cb; o = co; sz = run; } else VRED_ONCE("vertex stream at %#llx is not in placed guest RAM: it reads zeros", (unsigned long long)addr); }
        vb_set(st, b, o, sz, &n0, &nn, rb, ro, rs);
    }
    if (VI.zero) vb_set(VI.zb, g_zero.buf, g_zero.off, 65536, &n0, &nn, rb, ro, rs);
    if (nn) vk.vkCmdBindVertexBuffers2(g_cb, n0, nn, rb, ro, rs, NULL);
    VB.valid = 1;
}

// The guest indices of an indexed draw as 32-bit values (the CPU's view): for primitives Vulkan has no topology for and 8-bit indices on a device without them
static uint32_t *read_indices(uint64_t addr, int itype, uint32_t count) {
    size_t isz = itype == 0 ? 1 : itype == 1 ? 2 : 4; uint8_t *raw = malloc(isz * count + 4); uint32_t *o = malloc(4 * (size_t)count + 4);
    if (!raw || !o || !cpu_read(addr, raw, isz * count)) { free(raw); free(o); return NULL; }
    for (uint32_t i = 0; i < count; i++) o[i] = isz == 1 ? raw[i] : isz == 2 ? ((uint16_t *)raw)[i] : ((uint32_t *)raw)[i];
    free(raw); return o;
}

// The dynamic state the command buffer holds: each draw sets only what changed (the draw path set some 25 states a draw). Valid from the first draw of a submission until
// something else binds a graphics pipeline with static state (the masked stencil clear: vka_dyn_invalidate) or the submission ends; every graphics pipeline of the draws has
// the same dynamic states (vka_pso.c), so binding one keeps them, except a mesh pipeline, which has no topology or primitive restart (vka_draw resets DY.topo / DY.pr after one)
static struct { int valid; VkPipeline pipe; VkViewport vp; VkRect2D sc; uint32_t cull, ff, topo, dt, dw, dc, dbt, stt, dbe, rd, pr, sop[8], smask[6]; float db[3], bc[4], dbr[2]; } DY;
#define DY_SET(f, val, call) do { if (!DY.valid || !g_dyn_filter || memcmp(&DY.f, &(val), sizeof DY.f)) { memcpy(&DY.f, &(val), sizeof DY.f); call; } } while (0)
#define DY_SET1(f, val, call) do { uint32_t v_ = (val); if (!DY.valid || !g_dyn_filter || DY.f != v_) { DY.f = v_; call; } } while (0)
// The index buffer the command buffer holds: bound again only when it changes (DM_VK_VB_FILTER), forgotten with the dynamic state
static struct { int valid; VkBuffer b; VkDeviceSize o; VkIndexType t; } IB;
static void ib_bind(VkBuffer b, VkDeviceSize o, VkIndexType t) {
    if (IB.valid && g_vb_filter && IB.b == b && IB.o == o && IB.t == t) return;
    vk.vkCmdBindIndexBuffer(g_cb, b, o, t); IB.valid = 1; IB.b = b; IB.o = o; IB.t = t;
}
void vka_dyn_invalidate(void) { DY.valid = 0; VB.valid = 0; IB.valid = 0; g_pd[0].n = g_pd[1].n = 0; memset(g_bs, 0, sizeof g_bs); g_scale_pushed.valid = 0; g_area_pushed.valid = 0; }
#define PT(i) do { if (g_prof) { uint64_t t_ = cntvct(); if ((i) > 0 && g_pt_ph == (i) - 1) g_pt[(i) > 0 ? (i) - 1 : 0] += t_ - g_pt_last; g_pt_last = t_; g_pt_ph = (i); } } while (0)
void vka_draw_prof(char *b, size_t n, double draws) {
    if (!g_prof || draws <= 0) { if (n) b[0] = 0; return; }
    uint64_t f;
#if defined(__x86_64__)
    f = 1000000000ull;
#else
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
#endif
    double us = 1e6 / (double)f / draws;
    static const char *nm[8] = {"resolve", "layout", "images+pass+key", "vertex input", "pipeline", "sets", "vertex buffers+dynamic", "draw"};
    size_t o = 0; for (int i = 0; i < 8 && o < n; i++) o += snprintf(b + o, n - o, "%s%s %.2f", i ? ", " : "", nm[i], g_pt[i] * us);
    if (o < n) o += snprintf(b + o, n - o, "; pushes %.0f%% skipped as the last one", g_pd_skip + g_pd_push ? 100.0 * g_pd_skip / (double)(g_pd_skip + g_pd_push) : 0.0);
    g_pd_skip = g_pd_push = 0;
    if (o < n) o += snprintf(b + o, n - o, "; sets: walk %.2f, writes %.2f (driver segments %.2f, %.1f images %.2f), push %.2f", g_ps[0] * us, g_ps[1] * us, g_ps[3] * us, g_ps[5] / draws, g_ps[4] * us, g_ps[2] * us);
    memset(g_ps, 0, sizeof g_ps);
    memset(g_pt, 0, sizeof g_pt);
}
typedef struct { VkCommandBuffer cb; VkRect2D r; } excl_arg;   // Lichii: the exclusive scissor, through the encoder thread when it records
static void excl_call(const void *a) { const excl_arg *x = a; V.set_excl_scissor(x->cb, 0, 1, &x->r); }
// The records of an indirect mesh draw of one dimension are {count, first} (DrawMeshTasksIndirect: derived from the NVN2 driver in OoT's sdk NSO, function at sdk+0x6814e0,
// a 2-word DMA into the draw method that DrawMeshTasks writes count, first to); VK_EXT_mesh_shader reads {x, y, z}. Each record's count is copied on the GPU into {count, 1, 1}
// of scratch memory, outside the render pass (the game's culling writes the records earlier in the frame). first is not applied, as for the direct draw
static int mesh_records(const p_draw *dw, vka_span *s) {
    const uint32_t n = dw->mdi_max > 0 ? (uint32_t)dw->mdi_max : 1, st = dw->mdi_stride > 0 ? (uint32_t)dw->mdi_stride : 8;
    VkBuffer b; VkDeviceSize o;
    if (!vka_addr(dw->ind, (uint64_t)(n - 1) * st + 4, &b, &o, NULL) || !vka_scratch(12 * (VkDeviceSize)n, 16, s)) return 0;
    VkBufferCopy *c = malloc(n * sizeof *c);
    if (!c) return 0;
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t w[3] = {0, 1, 1}; memcpy(s->ptr + 12 * (size_t)i, w, 12);
        c[i] = (VkBufferCopy){o + (VkDeviceSize)i * st, s->off + 12 * (VkDeviceSize)i, 4};
    }
    vka_rp_end(); vka_barrier(g_cb);
    vk.vkCmdCopyBuffer(g_cb, b, s->buf, n, c);
    vka_barrier(g_cb);
    free(c);
    return 1;
}
void vka_draw(vka_dstate *d, const p_set_rt *rt, int has_rt, const p_scissor *sc, int has_sc, const p_draw *dw, const p_draw_idx *di) {
    if (!g_cb || !draws_on() || !statics()) { g_skipped++, vka_skip_line[__LINE__ & 2047]++; return; }
    if (!d->inited) vka_dstate_reset(d);
    // An NVN2 mesh draw (hle_nvn.c): a multi-draw of them is one record, drawn whole below
    const int mesh = dw && (dw->prim == NVN_PRIM_MESH || dw->prim == NVN_PRIM_MESH_3D);
    uint64_t mdi = mesh ? 0 : dw ? dw->mdi_cnt : di->mdi_cnt; int mdi_i = dw ? dw->mdi_i : di->mdi_i;
    // An indirect-count multi-draw (hle_nvn.c records one draw per possible record): on a device with drawIndirectCount the first record draws them all with the count the
    // GPU reads (vkCmdDraw*IndirectCount, at most mdi_max), and the other records are skipped; else each record reads the count on the CPU at replay
    int mdi_gpu = mdi && V.draw_indirect_count && (dw ? dw->mdi_max : di->mdi_max) > 0;
    if (mdi_gpu && mdi_i > 0) return;
    if (mdi && !mdi_gpu) { uint32_t cnt = 0; if (!cpu_read(mdi, &cnt, 4) || (uint32_t)mdi_i >= cnt) return;   // past the multi-draw's count (read now: a count the GPU writes in this submission is not seen)
               VRED_ONCE("indirect-count multi-draws read their count on the CPU at replay"); }
    d->b.base_instance = mesh ? 0 : (uint32_t)(dw ? dw->base_instance : di->base_instance);   // (a 3D mesh draw's z: hle_nvn.c)
    vka_shader *sh[VKA_NSTAGE] = {0}; unsigned bad = 0;
    vka_rc_draw(d, mesh ? -1 : dw ? dw->prim : di->prim);   // Lichii: the state shaders recompiled at this draw read (nvn_recompile.c)
    PT(0);
    // An NVN2 mesh draw (nvnCommandBufferDrawMeshTasks and its indirect, 3D and multi-draw forms, hle_nvn.c): the task (optional) and mesh shaders of one program, the
    // fragment stage's shader, in a mesh pipeline (vka_pso.c pstate_fill) drawn with vkCmdDrawMeshTasks*EXT: no vertex input, primitive type or index buffer
    if (mesh) {
        if (!V.mesh) SKIP("mesh draw (nvnCommandBufferDrawMeshTasks) on a device without VK_EXT_mesh_shader (or DM_VK_MESH=0): skipped");
        // The program whose task and mesh shaders run: the fragment stage's when it has a mesh shader (a program's stages are bound together), else the one bound at the
        // mesh stage bit. Task and mesh come from the same program (a program's task shader feeds its own mesh shader)
        const prog_t *mp = d->bst[7];
        { vka_shader *m = NULL; unsigned b2 = 0; if (d->bst[1] && d->bst[1] != mp && resolve(d->bst[1], 7, &m, &b2) && (m || (b2 & 1u << 7))) mp = d->bst[1]; }
        if (!resolve(mp, 6, &sh[6], &bad) || !resolve(mp, 7, &sh[7], &bad) || !resolve(d->bst[1], 1, &sh[1], &bad)) SKIP("mesh draw skipped: a program without shaders");
        if (bad) { g_skipped++, vka_skip_line[__LINE__ & 2047]++; return; }   // a refused or missing shader (logged when it was made)
        if (!sh[7]) SKIP("mesh draw with no mesh shader bound: skipped");
        if (d->bst[6] && d->bst[6] != mp) VRED_ONCE("mesh draw: a program bound at the task stage bit apart from the mesh program; drawn with the mesh program's own task shader, if any");
        // A pixel shader with per-primitive inputs reads what its mesh shader writes per primitive (Vulkan matches only equally decorated interfaces). The other way round
        // (a mesh shader with per-primitive outputs, a pixel shader without the decoration: vk_android_build.py leaves a pixel shader also drawn with vertex shaders per
        // vertex) the flags cannot tell whether it reads those locations: a red line
        if (sh[1] && (sh[1]->e->flags & DMSH_VK_F_MESH_PRIM) && !(sh[7]->e->flags & DMSH_VK_F_MESH_PRIM))
            SKIP("mesh draw: pixel shader %016llx reads per-primitive inputs that mesh shader %016llx does not write: skipped", (unsigned long long)sh[1]->key, (unsigned long long)sh[7]->key);
        if (sh[1] && !(sh[1]->e->flags & DMSH_VK_F_MESH_PRIM) && (sh[7]->e->flags & DMSH_VK_F_MESH_PRIM))
            VRED_ONCE("mesh draw: mesh shader %016llx writes per-primitive outputs and pixel shader %016llx has no per-primitive inputs: any it reads there are undefined", (unsigned long long)sh[7]->key, (unsigned long long)sh[1]->key);
        if (dw->prim == NVN_PRIM_MESH && !dw->ind && dw->first) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 4) VRED("mesh draw with first workgroup %d (count %d): drawn from 0 (the translated task / mesh shaders read their workgroup index with no base; open)", dw->first, dw->count); }
        if (!dw->ind && (dw->count <= 0 || (dw->prim == NVN_PRIM_MESH_3D && (dw->instances <= 0 || dw->base_instance <= 0)))) return;
        if (dw->ind && (!vk.vkCmdDrawMeshTasksIndirectEXT || !vk.vkCmdDrawMeshTasksIndirectCountEXT)) SKIP("indirect mesh draw on a device without vkCmdDrawMeshTasksIndirect(Count)EXT: skipped");
        if (d->tf_on) VRED_ONCE("transform feedback with a mesh draw: drawn without capture");
    } else {
        for (int st = 0; st < 5; st++) if (!resolve(d->bst[st], st, &sh[st], &bad)) SKIP("draw skipped: a program without shaders");
        if (bad) { g_skipped++, vka_skip_line[__LINE__ & 2047]++; return; }   // a refused or missing shader (logged when it was made)
        if (!sh[0]) SKIP("draw with no vertex shader bound: skipped");
        if (sh[1] && (sh[1]->e->flags & DMSH_VK_F_MESH_PRIM)) SKIP("pixel shader %016llx reads per-primitive mesh outputs and is drawn with a vertex shader: skipped", (unsigned long long)sh[1]->key);
        if (d->rast_discard && d->tf_on) SKIP("transform feedback is not on Vulkan yet (F_TF): the draw is skipped");
        if (d->tf_on) VRED_ONCE("transform feedback is not on Vulkan yet: the draw is drawn without capture");
    }
    if (d->poly.cull == NVN_FACE_FRONT_AND_BACK && !d->rast_discard) return;
    int prim = dw ? dw->prim : di->prim, expand = 0;
    VkPrimitiveTopology topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;   // (a mesh pipeline's: every translated mesh shader outputs triangles)
    if (!mesh) {
        topo = topology(prim, &expand);
        if (expand < 0) SKIP("primitive type %d not on Vulkan: the draw is skipped", prim);
        if (topo == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST) {   // (Lichii: the patch size is the pipeline's)
            if (!sh[4]) SKIP("patches drawn with no tessellation evaluation shader: skipped");
            if (!sh[3]) SKIP("patches drawn with tessellation evaluation shader %016llx and no control shader: NVN's default levels (outer %g %g %g %g, inner %g %g) need a control stage on Vulkan; skipped",
                             (unsigned long long)sh[4]->key, d->tess_outer[0], d->tess_outer[1], d->tess_outer[2], d->tess_outer[3], d->tess_inner[0], d->tess_inner[1]);
            if (d->patch < 1 || d->patch > (int)V.props.limits.maxTessellationPatchSize) SKIP("patch size %d: beyond the device's %u, skipped", d->patch, V.props.limits.maxTessellationPatchSize);
        }
    }
    uint64_t ind = dw ? dw->ind : di->ind;
    // A geometry shader that writes memory makes those writes in the run that claims its primitive (vka_spv_gs_claim): a zeroed word per primitive at VKA_GS_CLAIM_BINDING.
    // Primitive IDs restart with each instance and an indirect draw's count is the GPU's, so those draws take the shader as it is (each run writing)
    g_claim_words = 0;
    if (sh[2] && sh[2]->gs_fx > 0) {
        int inst_n = dw ? dw->instances : di->instances;
        if (!ind && inst_n <= 1) { int32_t c = dw ? dw->count : di->count; g_claim_words = c > 0 ? (uint32_t)c : 1; }
        else VRED_ONCE("geometry shader %016llx writes memory in an %s draw: drawn without the claim, its writes repeated by the device's runs of each primitive", (unsigned long long)sh[2]->key, ind ? "indirect" : "instanced");
    }
    if (expand && ind) SKIP("an indirect draw of quads or a line loop is not on Vulkan yet: skipped");

    PT(1);
    // The last draw's shaders' layout (layouts live as long as the device): the layout table's lock and hash a draw
    static vka_shader *lsh[VKA_NSTAGE]; static vka_layout llay; static int lok;
    vka_layout lay;
    if (lok && !memcmp(lsh, sh, sizeof lsh)) lay = llay;
    else { lok = 0; if (!vka_layout_of(sh, 0, &lay)) SKIP("draw skipped: no pipeline layout"); memcpy(lsh, sh, sizeof lsh); llay = lay; lok = 1; }
    // Images first used by this draw are made (cleared or uploaded) outside the render pass, then the pass opens over the bound targets
    PT(2);
    walk_all(d, sh);
    if (make_images(d, sh, 1)) { vka_rp_end(); make_images(d, sh, 0); }
    if (R.on && R.bar_pending && bar_hazard(sh, d)) { g_bar_late++; vka_rp_end(); }   // the game barrier taken inside the pass is needed here: the pass ends (its full barrier) first
    if (vka_nan_on() >= 2 && sh[1] && !d->rast_discard && vka_nan_probe(sh[1]->key)) {   // DM_VK_NANSCAN_FS: this draw's sampled textures, scanned before it
        char why[8]; int n = vka_walk(&d->b, 1, sh[1]->e, sh[1]->b, sh[1]->lib->h->ssbo_align, 0, rd_cb, NULL, g_res, 512, NULL, why, sizeof why), m = 0;
        nan_fs_bindings(d, sh[1], n);
        static vka_img *ims[64]; static int bs[64], ts[64];
        for (int i = 0; i < n && m < 64; i++) if (g_res[i].what == VKA_R_TEX && g_res[i].tid) { ims[m] = vka_tex_id_img(g_res[i].tid, g_cb); bs[m] = g_res[i].binding; ts[m++] = g_res[i].tid;
            static _Atomic int nd; if (atomic_fetch_add(&nd, 1) < 32) { char why[320]; vka_tex_id_desc(g_res[i].tid, why, sizeof why); vka_img *im = ims[m - 1];
                if (getenv("DM_VK_NANSCAN_DUMP") && im && im->d.format >= 0x79 && im->d.format <= 0x94) vka_tex_id_dump(g_res[i].tid);
                vka_tex_id_check(g_res[i].tid);
                VLOG("NaN scan: input binding %u dim %#x texture ID %d sampler %d: %s; image inited %d gpu_owned %d track %d", g_res[i].binding, g_res[i].dim, g_res[i].tid, g_res[i].sid, why, im ? im->inited : -1, im ? im->gpu_owned : -1, im ? im->track : -1); } }
        int on = R.on; vka_rp_end(); (void)on;
        vka_nan_inputs(g_cb, ims, bs, ts, m);
    }
    vka_span mrec = {0};
    if (mesh && ind && dw->prim == NVN_PRIM_MESH && !mesh_records(dw, &mrec))
        SKIP("indirect mesh draw: records at %#llx (%d, stride %d) not in one placed segment: skipped", (unsigned long long)ind, dw->mdi_max, dw->mdi_stride);
    { const uint64_t xr_ = vka_xprof ? now_ns() : 0; const int rok_ = rp_begin(rt, has_rt, d); if (vka_xprof) vka_t_rp_begin += now_ns() - xr_;   // (DM_VK_PROF: includes the pass end of another pass it replaces)
      if (!rok_) { g_skipped++, vka_skip_line[__LINE__ & 2047]++; return; } }
    if (!R.swrite && draw_writes(sh, d)) R.swrite = 1;   // (a game barrier in this pass from now on ends it: vka_rp_game_barrier)
    d->b.samples = R.samples;
    vka_gkey k; memset(&k, 0, V.vin_dyn ? offsetof(vka_gkey, va) : sizeof k);   // (va, vb: only without vertex input dynamic state, vin_build; the pipeline lookup reads no further then)
    k.ncolor = (uint8_t)R.ncolor; k.samples = (uint8_t)R.samples; k.dfmt = R.df; k.sfmt = R.sf;
    k.topo = mesh ? 0 : (uint8_t)topo_class(topo);
    k.poly_mode = (uint8_t)(d->poly.mode == NVN_POLYGON_MODE_LINE && V.fill_lines ? VK_POLYGON_MODE_LINE : d->poly.mode == NVN_POLYGON_MODE_POINT && V.fill_lines ? VK_POLYGON_MODE_POINT : VK_POLYGON_MODE_FILL);
    k.depth_clamp = d->depth_clamp && V.depth_clamp; k.a2c = d->ms.a2c != 0;
    // Lichii: the sample mask, the patch size, conservative rasterization, the provoking vertex, viewport swizzles, the exclusive scissor, VRS
    k.sample_mask = (uint16_t)(d->sample_mask & ((1u << k.samples) - 1));
    if (!mesh && (sh[3] || sh[4])) k.patch = (uint8_t)d->patch;
    if (d->cons) {
        if (!V.cons) VRED_ONCE("conservative rasterization and no VK_EXT_conservative_rasterization: drawn without it");
        else { k.cons = 1; k.dilate = (uint8_t)(d->dilate * 4.0f + 0.5f); }
        if (d->cons_mode) VRED_ONCE("conservative rasterization mode %d (snapping before rasterization) has no Vulkan equivalent: drawn as mode 0", d->cons_mode);
        if (d->subpixel_bias[0] || d->subpixel_bias[1]) VRED_ONCE("subpixel precision bias %d,%d has no Vulkan equivalent: drawn without it", d->subpixel_bias[0], d->subpixel_bias[1]);
    }
    if (d->provoking == 1) { if (V.provoking_last) k.provoking_last = 1; else VRED_ONCE("the last vertex provokes and the device cannot (VK_EXT_provoking_vertex provokingVertexLast): the first does"); }
    uint32_t vsw; memcpy(&vsw, d->vp_sw[0], 4);   // (stored XOR the identity: 0 unchanged; 0x100 alone, y negated, is a viewport flip below)
    if (vsw && vsw != 0x100) { if (V.vp_swizzle) memcpy(k.vp_sw, d->vp_sw[0], 4);
                               else VRED_ONCE("viewport swizzle %d,%d,%d,%d and no VK_NV_viewport_swizzle: drawn unswizzled", d->vp_sw[0][0], d->vp_sw[0][1] ^ 2, d->vp_sw[0][2] ^ 4, d->vp_sw[0][3] ^ 6); }
    const int excl = d->excl_on && d->excl_n > 0 && d->excl[0][2] > 0 && d->excl[0][3] > 0;
    if (excl) { if (V.excl_scissor) k.excl = 1; else VRED_ONCE("an exclusive scissor and no VK_NV_scissor_exclusive: drawn without it"); }
    k.vrs = R.vrs > 0;
    if (d->color.logic_op != NVN_LOGIC_OP_COPY && V.logic_op) { k.logic_en = 1; k.logic_op = (uint8_t)d->color.logic_op; }
    k.gl_depth = !vka_depth_zero();
    const vka_shader *fs = d->rast_discard ? NULL : sh[1];
    // The pixel shader's module (android/SHADERS.md "Variants"): MOD_UINT when every target it writes is a UINT attachment, MOD_UINT_MIXED when the UINT ones are exactly its
    // uint_mask, MOD_DUAL when target 0 blends with a SRC1 factor; else the base. The alpha test is the base's specialization constant in every variant
    uint32_t umask = 0, amask = 0;
    for (uint32_t i = 0; i < R.ncolor; i++) if (R.cf[i]) { amask |= 1u << i; if (R.ckind[i] == 1) umask |= 1u << i; }
    int variant = DMSH_VK_MOD_BASE;
    if (fs) {
        uint32_t fm = fs->e->fout_mask;
        if ((umask & fm) && (umask & fm) == (amask & fm) && vka_shlib_module(fs->lib, fs->e, DMSH_VK_MOD_UINT)) variant = DMSH_VK_MOD_UINT;
        else if ((umask & fm) && fs->e->uint_mask == (umask & fm) && vka_shlib_module(fs->lib, fs->e, DMSH_VK_MOD_UINT_MIXED)) variant = DMSH_VK_MOD_UINT_MIXED;
        else if ((d->color.blend_en & 1) && V.dual_src && vka_shlib_module(fs->lib, fs->e, DMSH_VK_MOD_DUAL)) {
            blend_st b0 = adv_blend(d->blend[0]);
            if (is_src1(b0.src_rgb) || is_src1(b0.dst_rgb) || is_src1(b0.src_a) || is_src1(b0.dst_a)) variant = DMSH_VK_MOD_DUAL;
        }
        if ((fs->e->flags & DMSH_VK_F_ALPHA_TEST) && d->color.alpha_func != NVN_ALPHA_FUNC_ALWAYS) k.alpha_func = (uint8_t)d->color.alpha_func;
    }
    // No library variant for a float output into an integer attachment (the library has MOD_UINT only for outputs made of integer bits or constants): the base module
    // with those outputs retyped as the integer vectors of their bits (VKA_FS_RETYPE, vka_spv_fout_retype), which is what the hardware writes. DM_VK_FOUT_RETYPE=0: not written, as before
    // Only a module that was rewritten is used (one the rewrite refuses falls back to the base module, whose float outputs those targets then do not take: written = 0 below).
    // MOD_UINT_MIXED / MOD_DUAL pipelines keep their variant; a float output there into another integer target stays unwritten (open)
    if (fs && variant == DMSH_VK_MOD_BASE && VKA_ENV("DM_VK_FOUT_RETYPE", 1)) {
        uint32_t fu = 0, fsm = 0;
        for (uint32_t i = 0; i < R.ncolor; i++) if (R.cf[i] && (R.ckind[i] == 1 || R.ckind[i] == 2) && (fs->e->fout_mask >> i & 1) && (fs->e->fout_types >> (2 * i) & 3) == DMSH_VK_TYPE_FLOAT) { if (R.ckind[i] == 1) fu |= 1u << i; else fsm |= 1u << i; }
        if ((fu | fsm) && vka_shader_fout_retyped((vka_shader *)fs, fu, fsm)) variant = VKA_FS_RETYPE;
    }
    k.fs_variant = (uint8_t)variant; k.gs_fx = g_claim_words != 0;
    int src1_used = 0;
    for (uint32_t i = 0; i < R.ncolor; i++) {
        k.cfmt[i] = R.cf[i];
        if (!R.cf[i]) continue;
        uint32_t m = d->chmask.mask >> (4 * i) & 0xf;
        int written = fs && (fs->e->fout_mask >> i & 1);
        int out_cls = !fs ? 0 : variant == DMSH_VK_MOD_UINT || (variant == DMSH_VK_MOD_UINT_MIXED && (fs->e->uint_mask >> i & 1)) ? DMSH_VK_TYPE_UINT : (int)(fs->e->fout_types >> (2 * i) & 3);
        int att_cls = R.ckind[i] == 1 ? DMSH_VK_TYPE_UINT : R.ckind[i] == 2 ? DMSH_VK_TYPE_SINT : DMSH_VK_TYPE_FLOAT;
        if (variant == VKA_FS_RETYPE && out_cls == DMSH_VK_TYPE_FLOAT && att_cls != DMSH_VK_TYPE_FLOAT) out_cls = att_cls;   // (retyped in the module: vka_pso.c fout_masks)
        if (written && out_cls != att_cls) {   // Vulkan leaves a class mismatch undefined: the target is not written (SINT attachments have no variant yet)
            static _Atomic int n; if (atomic_fetch_add(&n, 1) < 4) VRED("fragment shader %016llx writes a %s output to a %s target %u: that target is not written", (unsigned long long)fs->key,
                                                                       out_cls == 0 ? "float" : out_cls == 1 ? "sint" : "uint", att_cls == 0 ? "float" : att_cls == 1 ? "sint" : "uint", i);
            written = 0;
        }
        k.att[i].mask = written ? (uint8_t)m : 0;   // outputs the shader does not write leave the target as it was (Maxwell writes only the shader's outputs)
        if (written && (d->color.blend_en >> i & 1) && att_cls == DMSH_VK_TYPE_FLOAT) {
            blend_st b = adv_blend(d->blend[i]);
            if (variant != DMSH_VK_MOD_DUAL && (is_src1(b.src_rgb) || is_src1(b.dst_rgb) || is_src1(b.src_a) || is_src1(b.dst_a))) {   // no second source: it reads as zero
                src1_used = 1; b.src_rgb = zero_src1(b.src_rgb); b.dst_rgb = zero_src1(b.dst_rgb); b.src_a = zero_src1(b.src_a); b.dst_a = zero_src1(b.dst_a); }
            k.att[i] = (typeof(k.att[i])){1, (uint8_t)bfac(b.src_rgb), (uint8_t)bfac(b.dst_rgb), (uint8_t)bop(b.eq_rgb), (uint8_t)bfac(b.src_a), (uint8_t)bfac(b.dst_a), (uint8_t)bop(b.eq_a), (uint8_t)m};
        }
    }
    if (src1_used) VRED_ONCE("a SRC1 blend factor with no dual-source module (MOD_DUAL; the profile's dual_want.tsv) or no dualSrcBlend: the second source reads as zero");

    PT(3);
    if (!mesh) vin_build(d, sh[0], &k);
    PT(4);
    VkPipeline p = vka_gfx_pipeline(sh, &lay, &k, !R.again);
    if (!mesh && topo == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST && VKA_ENV("DM_VK_PATCHLOG", 0)) {   // Lichii: each new tessellated draw setup once (the lobby particle bug)
        static uint64_t seen[1024]; static int ns;
        uint64_t h = 1469598103934665603ull; for (int st = 0; st < 5; st++) h = (h ^ (sh[st] ? sh[st]->key : 0)) * 1099511628211ull;
        h = (h ^ (uint64_t)d->patch << 8 ^ (uint64_t)(p != VK_NULL_HANDLE) << 16 ^ (uint64_t)d->poly.cull << 20) * 1099511628211ull;
        int i = 0; while (i < ns && seen[i] != h) i++;
        if (i == ns && ns < 1024) { seen[ns++] = h;
            VLOG("patch draw: frame %llu vs %016llx tcs %016llx tes %016llx fs %016llx patch %d levels outer %g %g %g %g inner %g %g, %s count %d instances %d, cull %d discard %d, %u vertex bindings, pipeline %s",
                 (unsigned long long)vka_frame(), sh[0] ? (unsigned long long)sh[0]->key : 0ull, sh[3] ? (unsigned long long)sh[3]->key : 0ull, sh[4] ? (unsigned long long)sh[4]->key : 0ull,
                 sh[1] ? (unsigned long long)sh[1]->key : 0ull, d->patch, d->tess_outer[0], d->tess_outer[1], d->tess_outer[2], d->tess_outer[3], d->tess_inner[0], d->tess_inner[1],
                 di ? "indexed" : "arrays", di ? di->count : dw->count, di ? di->instances : dw->instances, (int)d->poly.cull, (int)d->rast_discard, (unsigned)VI.nb, p ? "ready" : "not ready (draw skipped)"); }
    }
    if (!p) { g_skipped++, vka_skip_line[__LINE__ & 2047]++; return; }
    if (!DY.valid || !g_dyn_filter || DY.pipe != p) { vk.vkCmdBindPipeline(g_cb, VK_PIPELINE_BIND_POINT_GRAPHICS, p); DY.pipe = p; VB.vin_stale = 1; }
    if (vka_nan_on()) vka_nan_draw(mesh ? sh[7]->key : sh[0]->key, fs ? fs->key : 0);
    PT(5);
    if (!bind_sets(d, sh, &lay, VK_PIPELINE_BIND_POINT_GRAPHICS, NULL)) { g_skipped++, vka_skip_line[__LINE__ & 2047]++; return; }
    PT(6);
    if (!mesh) { g_vc_dw = dw; g_vc_di = di; g_vc_have = 0; vin_bind(d); }   // (the draw's range for DM_VK_VB_BIG)

    // Viewport and scissor. The translator writes clip space for Metal (y up, origin upper left): Metal's viewport, flipped for a lower-left window origin as on Metal, then given
    // a negative height, maps it as Metal does (android/SHADERS.md "Depth and Y")
    float vx = d->has_vp ? d->vp[0][0] : 0, vy = d->has_vp ? d->vp[0][1] : 0, vw = d->has_vp ? d->vp[0][2] : (float)R.area.extent.width, vh = d->has_vp ? d->vp[0][3] : (float)R.area.extent.height;
    if (R.scaled && d->has_vp) { float f = (float)vka_scale_up / (float)(1u << vka_scale_shift); vx *= f; vy *= f; vw *= f; vh *= f; }   // (Lichii: the render scale)
    if (vka_origin_ll()) { vy += vh; vh = -vh; }
    if (vsw == 0x100) { vy += vh; vh = -vh; }   // (other swizzles are the pipeline's: k.vp_sw)
    float n0 = d->dr[0] < 0 ? 0 : d->dr[0] > 1 ? 1 : d->dr[0], n1 = d->dr[1] < 0 ? 0 : d->dr[1] > 1 ? 1 : d->dr[1];
    if (!vw) vw = 1; if (!vh) vh = 1;
    VkViewport vp = {vx, vy + vh, vw, -vh, n0, n1};
    DY_SET(vp, vp, vk.vkCmdSetViewport(g_cb, 0, 1, &vp));
    VkRect2D scr = R.area;
    if (has_sc && !d->rast_discard) {
        int64_t x0 = sc->x < 0 ? 0 : sc->x, y0 = sc->y < 0 ? 0 : sc->y, x1 = (int64_t)sc->x + sc->w, y1 = (int64_t)sc->y + sc->h;
        if (R.scaled) { x0 = x0 * vka_scale_up >> vka_scale_shift; y0 = y0 * vka_scale_up >> vka_scale_shift; x1 = x1 * vka_scale_up >> vka_scale_shift; y1 = y1 * vka_scale_up >> vka_scale_shift; }
        if (x1 > R.area.extent.width) x1 = R.area.extent.width; if (y1 > R.area.extent.height) y1 = R.area.extent.height;
        if (x1 <= x0 || y1 <= y0) return;   // an empty scissor: nothing drawn
        scr = (VkRect2D){{(int32_t)x0, (int32_t)y0}, {(uint32_t)(x1 - x0), (uint32_t)(y1 - y0)}};
    }
    // (DM_VK_XP_VB_ZERO=1, vin_bind: experiment (wrong picture), every vertex stream reads the zeros buffer in device memory, to split vertex fetch from guest RAM off the rest)
    { int xs = VKA_ENV("DM_VK_XP_SCISSOR", 0);   // experiment (wrong picture): every draw's scissor cut to xs x xs pixels, to split a pass's GPU time into per-pixel and per-draw work
      if (xs > 0) { if (scr.extent.width > (uint32_t)xs) scr.extent.width = (uint32_t)xs; if (scr.extent.height > (uint32_t)xs) scr.extent.height = (uint32_t)xs; } }
    DY_SET(sc, scr, vk.vkCmdSetScissor(g_cb, 0, 1, &scr));
    if (k.excl) {   // (Lichii: VK_NV_scissor_exclusive, set at every such draw: other pipelines do not keep it)
        int64_t ex[4] = {d->excl[0][0], d->excl[0][1], (int64_t)d->excl[0][0] + d->excl[0][2], (int64_t)d->excl[0][1] + d->excl[0][3]};
        if (R.scaled) for (int i = 0; i < 4; i++) ex[i] = ex[i] * vka_scale_up >> vka_scale_shift;
        for (int i = 0; i < 2; i++) if (ex[i] < 0) ex[i] = 0;
        excl_arg x = {g_cb, {{(int32_t)ex[0], (int32_t)ex[1]}, {(uint32_t)(ex[2] > ex[0] ? ex[2] - ex[0] : 0), (uint32_t)(ex[3] > ex[1] ? ex[3] - ex[1] : 0)}}};
        if (!vka_enc_call(excl_call, &x, sizeof x)) excl_call(&x);
    }
    // Rasterizer and depth / stencil
    // (DM_VK_XP_CULL_ALL=1: experiment (no picture), every triangle culled after the vertex stage: the vertex work stays, setup and raster go)
    DY_SET1(cull, (uint32_t)(VKA_ENV("DM_VK_XP_CULL_ALL", 0) ? VK_CULL_MODE_FRONT_AND_BACK : d->poly.cull == NVN_FACE_FRONT ? VK_CULL_MODE_FRONT_BIT : d->poly.cull == NVN_FACE_BACK ? VK_CULL_MODE_BACK_BIT : d->poly.cull == NVN_FACE_FRONT_AND_BACK ? VK_CULL_MODE_FRONT_AND_BACK : VK_CULL_MODE_NONE), vk.vkCmdSetCullMode(g_cb, DY.cull));
    DY_SET1(ff, (uint32_t)((d->poly.front == NVN_FRONT_FACE_CCW) != vka_queue_origin_ll() ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE), vk.vkCmdSetFrontFace(g_cb, DY.ff));   // as nvn_mtl.m's winding
    // A mesh pipeline has no input assembly: the topology and primitive restart are not set for it, and set again at the next draw that has them (its pipeline bind may
    // have left them undefined)
    if (mesh) DY.topo = DY.pr = ~0u;
    else DY_SET1(topo, (uint32_t)(topo), vk.vkCmdSetPrimitiveTopology(g_cb, DY.topo));
    int hd = R.df != VK_FORMAT_UNDEFINED, hs = R.sf != VK_FORMAT_UNDEFINED;
    DY_SET1(dt, (uint32_t)(hd && d->ds.dt), vk.vkCmdSetDepthTestEnable(g_cb, DY.dt));
    DY_SET1(dw, (uint32_t)(hd && d->ds.dt && d->ds.dw), vk.vkCmdSetDepthWriteEnable(g_cb, DY.dw));
    DY_SET1(dc, (uint32_t)(d->ds.df >= 1 && d->ds.df <= 8 ? (VkCompareOp)(d->ds.df - 1) : VK_COMPARE_OP_ALWAYS), vk.vkCmdSetDepthCompareOp(g_cb, DY.dc));
    // Depth bounds (SetDepthBounds): the test against the stored depth; the range clamped to [0, 1] (no VK_EXT_depth_range_unrestricted)
    DY_SET1(dbt, (uint32_t)(hd && V.depth_bounds && d->dbounds.on), vk.vkCmdSetDepthBoundsTestEnable(g_cb, DY.dbt));
    if (DY.dbt) { float r[2] = {d->dbounds.lo < 0 ? 0 : d->dbounds.lo > 1 ? 1 : d->dbounds.lo, d->dbounds.hi < 0 ? 0 : d->dbounds.hi > 1 ? 1 : d->dbounds.hi};
                  DY_SET(dbr, r, vk.vkCmdSetDepthBounds(g_cb, r[0], r[1])); }
    DY_SET1(stt, (uint32_t)(hs && d->ds.st), vk.vkCmdSetStencilTestEnable(g_cb, DY.stt));
    #define SOP(x) ((x) >= 1 && (x) <= 8 ? (VkStencilOp)((x) - 1) : VK_STENCIL_OP_KEEP)
    #define SCMP(x) ((x) >= 1 && (x) <= 8 ? (VkCompareOp)((x) - 1) : VK_COMPARE_OP_ALWAYS)
    { uint32_t so[8] = {SOP(d->ds.fail_f), SOP(d->ds.zpass_f), SOP(d->ds.zfail_f), SCMP(d->ds.sf_f), SOP(d->ds.fail_b), SOP(d->ds.zpass_b), SOP(d->ds.zfail_b), SCMP(d->ds.sf_b)};
      DY_SET(sop, so, (vk.vkCmdSetStencilOp(g_cb, VK_STENCIL_FACE_FRONT_BIT, so[0], so[1], so[2], so[3]), vk.vkCmdSetStencilOp(g_cb, VK_STENCIL_FACE_BACK_BIT, so[4], so[5], so[6], so[7]))); }
    #undef SOP
    #undef SCMP
    { uint32_t sm[6] = {d->st_vmask[0], d->st_vmask[1], d->st_wmask[0], d->st_wmask[1], d->st_ref[0], d->st_ref[1]};
      DY_SET(smask, sm, (vk.vkCmdSetStencilCompareMask(g_cb, VK_STENCIL_FACE_FRONT_BIT, sm[0]), vk.vkCmdSetStencilCompareMask(g_cb, VK_STENCIL_FACE_BACK_BIT, sm[1]),
                         vk.vkCmdSetStencilWriteMask(g_cb, VK_STENCIL_FACE_FRONT_BIT, sm[2]), vk.vkCmdSetStencilWriteMask(g_cb, VK_STENCIL_FACE_BACK_BIT, sm[3]),
                         vk.vkCmdSetStencilReference(g_cb, VK_STENCIL_FACE_FRONT_BIT, sm[4]), vk.vkCmdSetStencilReference(g_cb, VK_STENCIL_FACE_BACK_BIT, sm[5]))); }
    int bias_bit = d->poly.mode == NVN_POLYGON_MODE_POINT ? NVN_POLYGON_OFFSET_ENABLE_POINT : d->poly.mode == NVN_POLYGON_MODE_LINE ? NVN_POLYGON_OFFSET_ENABLE_LINE : NVN_POLYGON_OFFSET_ENABLE_FILL;
    int bias = (d->poly.offset_en & bias_bit) != 0;
    DY_SET1(dbe, (uint32_t)(bias), vk.vkCmdSetDepthBiasEnable(g_cb, DY.dbe));
    { float db[3] = {bias ? d->po.units : 0, bias && V.depth_bias_clamp ? d->po.clamp : 0, bias ? d->po.factor : 0}; DY_SET(db, db, vk.vkCmdSetDepthBias(g_cb, db[0], db[1], db[2])); }
    DY_SET1(rd, (uint32_t)(d->rast_discard != 0), vk.vkCmdSetRasterizerDiscardEnable(g_cb, DY.rd));
    DY_SET(bc, d->blend_color, vk.vkCmdSetBlendConstants(g_cb, d->blend_color));
    if (!DY.valid) vk.vkCmdSetLineWidth(g_cb, 1.0f);
    int restart = di && d->restart.on;
    if (restart) { uint32_t all = di->itype == 0 ? 0xff : di->itype == 1 ? 0xffff : 0xffffffffu; if (d->restart.index != all) VRED_ONCE("primitive restart index %#x is not the all-ones index Vulkan restarts at", d->restart.index); }
    if (!mesh) DY_SET1(pr, (uint32_t)(restart), vk.vkCmdSetPrimitiveRestartEnable(g_cb, DY.pr));
    DY.valid = 1;

    PT(7);
    // The draw
    uint32_t inst = (uint32_t)((dw ? dw->instances : di->instances) > 0 ? (dw ? dw->instances : di->instances) : 1), binst = d->b.base_instance;
    if (mesh && !ind) {   // count workgroups of the task shader, or of the mesh shader without one (the device's limit per dimension: maxTaskWorkGroupCount / maxMeshWorkGroupCount, 65535 on the Adreno 840)
        const int d3 = dw->prim == NVN_PRIM_MESH_3D;
        const uint32_t g[3] = {(uint32_t)dw->count, d3 ? (uint32_t)dw->instances : 1, d3 ? (uint32_t)dw->base_instance : 1}, *maxg = sh[6] ? V.task_groups : V.mesh_groups;
        static uint32_t largest; if (g[0] > largest) { largest = g[0]; static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VLOG("mesh draw: largest so far %u workgroups (task %016llx mesh %016llx)", largest, sh[6] ? (unsigned long long)sh[6]->key : 0ull, (unsigned long long)sh[7]->key); }
        if (g[0] > maxg[0] || g[1] > maxg[1] || g[2] > maxg[2]) SKIP("mesh draw of %ux%ux%u workgroups: more than the device's %ux%ux%u; skipped", g[0], g[1], g[2], maxg[0], maxg[1], maxg[2]);
        vk.vkCmdDrawMeshTasksEXT(g_cb, g[0], g[1], g[2]);
    } else if (mesh) {   // indirect: {x, y, z} records as they are, {count, first} ones as mesh_records made them; a count the GPU reads where the device can
        uint32_t n = dw->mdi_max > 0 ? (uint32_t)dw->mdi_max : 1, st = mrec.buf ? 12 : dw->mdi_stride > 0 ? (uint32_t)dw->mdi_stride : 12;
        VkBuffer b = mrec.buf; VkDeviceSize o = mrec.off;
        if (!b && (!vka_addr(ind, (uint64_t)(n - 1) * st + 12, &b, &o, NULL) || (o & 3) || (st & 3) || st < 12))
            SKIP("indirect mesh draw: records at %#llx (%u, stride %u) not in one placed segment or not aligned: skipped", (unsigned long long)ind, n, st);
        VkBuffer cb_; VkDeviceSize co_;
        if (dw->mdi_cnt && V.draw_indirect_count && vka_addr(dw->mdi_cnt, 4, &cb_, &co_, NULL) && !(co_ & 3)) vk.vkCmdDrawMeshTasksIndirectCountEXT(g_cb, b, o, cb_, co_, n, st);
        else {
            if (dw->mdi_cnt) { uint32_t c = 0; if (!cpu_read(dw->mdi_cnt, &c, 4)) SKIP("indirect-count mesh draw: count at %#llx not readable: skipped", (unsigned long long)dw->mdi_cnt);
                               if (c < n) n = c; VRED_ONCE("indirect-count mesh draws read their count on the CPU at replay"); }
            if (n == 1 || V.multi_draw_indirect) { if (n) vk.vkCmdDrawMeshTasksIndirectEXT(g_cb, b, o, n, st); }
            else for (uint32_t i = 0; i < n; i++) vk.vkCmdDrawMeshTasksIndirectEXT(g_cb, b, o + (VkDeviceSize)i * st, 1, 12);
        }
    } else if (expand) {   // quads or a line loop: the indices made here, 32-bit, in scratch memory
        uint32_t count = (uint32_t)(dw ? dw->count : di->count), *src = NULL;
        if (di && !(src = read_indices(di->ibuf, di->itype, count))) SKIP("indices at %#llx are not readable: the draw is skipped", (unsigned long long)di->ibuf);
        uint32_t nout = expand == 1 ? count / 4 * 6 : count + 1; vka_span s;
        if (!nout || !vka_scratch(4 * (VkDeviceSize)nout, 4, &s)) { free(src); return; }
        uint32_t *o = (uint32_t *)s.ptr, base = dw ? (uint32_t)dw->first : 0;
        #define IX(i) (src ? src[i] : base + (i))
        if (expand == 1) for (uint32_t q = 0; q < count / 4; q++) { static const uint8_t t[6] = {0, 1, 2, 0, 2, 3}; for (int j = 0; j < 6; j++) o[6 * q + j] = IX(4 * q + t[j]); }
        else { for (uint32_t i = 0; i < count; i++) o[i] = IX(i); o[count] = IX(0); }
        #undef IX
        free(src);
        ib_bind(s.buf, s.off, VK_INDEX_TYPE_UINT32);
        vk.vkCmdDrawIndexed(g_cb, nout, inst, 0, di ? di->base_vertex : 0, binst);
    } else if (dw) {
        if (ind) { VkBuffer b; VkDeviceSize o; if (!vka_addr(ind, 16, &b, &o, NULL) || (o & 3)) SKIP("indirect draw arguments at %#llx are not in placed guest RAM: skipped", (unsigned long long)ind);
                   VkBuffer cb_; VkDeviceSize co_;
                   if (mdi_gpu && vka_addr(ind, (uint64_t)(dw->mdi_max - 1) * (uint32_t)dw->mdi_stride + 16, NULL, NULL, NULL) && vka_addr(mdi, 4, &cb_, &co_, NULL) && !(co_ & 3) && dw->mdi_stride >= 16 && !(dw->mdi_stride & 3))
                       vk.vkCmdDrawIndirectCount(g_cb, b, o, cb_, co_, (uint32_t)dw->mdi_max, (uint32_t)dw->mdi_stride);
                   else if (mdi_gpu) SKIP("indirect-count multi-draw: records at %#llx (%d, stride %d) or count at %#llx not in one placed segment: skipped", (unsigned long long)ind, dw->mdi_max, dw->mdi_stride, (unsigned long long)mdi);
                   else vk.vkCmdDrawIndirect(g_cb, b, o, 1, 16); }
        else vk.vkCmdDraw(g_cb, (uint32_t)dw->count, inst, (uint32_t)dw->first, binst);
    } else {
        VkBuffer ib; VkDeviceSize io; VkIndexType it = di->itype == 0 ? VK_INDEX_TYPE_UINT8 : di->itype == 1 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
        size_t isz = di->itype == 0 ? 1 : di->itype == 1 ? 2 : 4;
        if (it == VK_INDEX_TYPE_UINT8 && !V.idx8) {   // 8-bit indices on a device without them: widened on the CPU
            if (ind) SKIP("an indirect draw of 8-bit indices on a device without them: skipped");
            uint32_t *src = read_indices(di->ibuf, 0, (uint32_t)di->count); vka_span s;
            if (!src || !vka_scratch(2 * (VkDeviceSize)di->count + 4, 4, &s)) { free(src); SKIP("8-bit indices at %#llx not readable: skipped", (unsigned long long)di->ibuf); }
            for (int i = 0; i < di->count; i++) ((uint16_t *)s.ptr)[i] = (uint16_t)src[i];
            free(src); ib = s.buf; io = s.off; it = VK_INDEX_TYPE_UINT16;
            if (restart) VRED_ONCE("primitive restart with widened 8-bit indices");
        } else if (!vka_addr(di->ibuf, ind ? isz : isz * (uint64_t)(di->count > 0 ? di->count : 1), &ib, &io, NULL) || io % isz) SKIP("index buffer at %#llx is not in placed guest RAM: skipped", (unsigned long long)di->ibuf);
        ib_bind(ib, io, it);
        if (ind) { VkBuffer b; VkDeviceSize o; if (!vka_addr(ind, 20, &b, &o, NULL) || (o & 3)) SKIP("indirect draw arguments at %#llx are not in placed guest RAM: skipped", (unsigned long long)ind);
                   VkBuffer cb_; VkDeviceSize co_;
                   if (mdi_gpu && vka_addr(ind, (uint64_t)(di->mdi_max - 1) * (uint32_t)di->mdi_stride + 20, NULL, NULL, NULL) && vka_addr(mdi, 4, &cb_, &co_, NULL) && !(co_ & 3) && di->mdi_stride >= 20 && !(di->mdi_stride & 3))
                       vk.vkCmdDrawIndexedIndirectCount(g_cb, b, o, cb_, co_, (uint32_t)di->mdi_max, (uint32_t)di->mdi_stride);
                   else if (mdi_gpu) SKIP("indirect-count multi-draw: records at %#llx (%d, stride %d) or count at %#llx not in one placed segment: skipped", (unsigned long long)ind, di->mdi_max, di->mdi_stride, (unsigned long long)mdi);
                   else vk.vkCmdDrawIndexedIndirect(g_cb, b, o, 1, 20); }
        else vk.vkCmdDrawIndexed(g_cb, (uint32_t)di->count, inst, 0, di->base_vertex, binst);
    }
    g_draws++;
    if (vka_gp_active) { char b[96]; const int32_t cnt = dw ? dw->count : di->count;   // DM_VK_GPUPROF_DRAWS
        snprintf(b, sizeof b, "%s %d x%u vp %.0fx%.0f sc %ux%u pass %ux%u", mesh ? "mesh" : ind ? "indirect" : di ? "indexed" : "arrays", cnt, inst, d->vp[0][2], d->vp[0][3],
                 scr.extent.width, scr.extent.height, R.area.extent.width, R.area.extent.height);
        vka_gp_draw(g_cb, sh[0] ? sh[0]->key : sh[7] ? sh[7]->key : 0, sh[1] ? sh[1]->key : 0, b); }
    PT(8);
    if (vka_nan_on() >= 2 && vka_nan_split(R.cim, R.nci)) vka_rp_end();   // DM_VK_NANSCAN=2: a scan inside the game's pass
}

int dm_sdk_ounce(void);
static int g_nvn2 = -1;
void vka_set_nvn2(int on) { g_nvn2 = on != 0; }
int vka_nvn2(void) { if (g_nvn2 < 0) g_nvn2 = dm_sdk_ounce(); return g_nvn2; }   // first called at a dispatch or a capture, after the modules are loaded
void vka_dispatch(vka_dstate *d, const p_dispatch *dp) {
    if (!g_cb || !draws_on() || !statics()) { g_skipped++, vka_skip_line[__LINE__ & 2047]++; return; }
    if (!d->inited) vka_dstate_reset(d);
    vka_rp_end();
    vka_shader *sh[VKA_NSTAGE] = {0}; unsigned bad = 0;
    d->b.dispatch[0] = (uint32_t)dp->x; d->b.dispatch[1] = (uint32_t)dp->y; d->b.dispatch[2] = (uint32_t)dp->z; d->b.nvn2 = (uint32_t)vka_nvn2();
    vka_rc_draw(d, -1);   // Lichii: the state shaders recompiled at this dispatch read (nvn_recompile.c)
    if (!resolve(d->cprog, 5, &sh[5], &bad)) SKIP("dispatch skipped: a program without shaders");
    if (bad) { g_skipped++, vka_skip_line[__LINE__ & 2047]++; return; }
    if (!sh[5]) SKIP("dispatch with no compute shader bound: skipped");
    vka_layout lay; if (!vka_layout_of(sh, 1, &lay)) SKIP("dispatch skipped: no pipeline layout");
    VkPipeline p = vka_cs_pipeline(sh[5], &lay);
    if (vka_nan_on()) vka_tex_watch_dispatch(sh[5]->key);
    if (!p) { g_skipped++, vka_skip_line[__LINE__ & 2047]++; return; }
    VkBuffer ib = VK_NULL_HANDLE; VkDeviceSize io = 0;
    if (dp->ind && (!vka_addr(dp->ind, 12, &ib, &io, NULL) || (io & 3))) SKIP("indirect dispatch arguments at %#llx are not in placed guest RAM: skipped", (unsigned long long)dp->ind);
    uint32_t sb = spill_bytes(sh[5]); uint64_t ns = 0;   // shared memory in the spill buffer: the slices this dispatch binds (spill_buf)
    if (sb) {
        if (!spill_buf(sb)) SKIP("dispatch of %016llx skipped: no shared memory spill buffer of %u bytes", (unsigned long long)sh[5]->key, sb);
        uint64_t cap = g_spill_cap / sb, total = dp->ind ? cap : (uint64_t)(dp->x > 0 ? dp->x : 0) * (uint64_t)(dp->y > 0 ? dp->y : 0) * (uint64_t)(dp->z > 0 ? dp->z : 0);
        ns = total < cap ? total : cap; if (!ns) ns = 1;
        g_spill_range = ns * sb;
        if (dp->ind) VRED_ONCE("indirect dispatch of a program with its shared memory in the spill buffer (%016llx): its %llu slices are shared by workgroups that many apart", (unsigned long long)sh[5]->key, (unsigned long long)ns);
    }
    c0_at c0 = {0};
    g_disp.ind = dp->ind != 0; g_disp.g[0] = dp->x > 0 ? (uint32_t)dp->x : 0; g_disp.g[1] = dp->y > 0 ? (uint32_t)dp->y : 0; g_disp.g[2] = dp->z > 0 ? (uint32_t)dp->z : 0;
    walk_all(d, sh);
    if (!bind_sets(d, sh, &lay, VK_PIPELINE_BIND_POINT_COMPUTE, &c0)) { g_skipped++, vka_skip_line[__LINE__ & 2047]++; return; }
    if (dp->ind && c0.buf) {   // the group counts the GPU wrote, into c0's dispatch words before the dispatch reads them (nvn_mtl.m g_c0_dim_buf); NVN2 reads them at c0 + 4 too
        VkBufferCopy c[2] = {{io, c0.off + DMSH_C0_DISPATCH, 12}, {io, c0.off + DMSH_C0_DISPATCH_NVN2, 12}};
        vk.vkCmdCopyBuffer(g_cb, ib, c0.buf, d->b.nvn2 ? 2 : 1, c);
        vka_barrier(g_cb);
    }
    // DM_VK_DISPATCH_LOG=1: one line per dispatch (its index in the submission's run of dispatches since the last log reset, key, groups, workgroup, shared memory, flags);
    // DM_VK_DISPATCH_SKIP=<from>[,<to>]: dispatches from..to (default: to the end) are recorded without their vkCmdDispatch, to find the one that writes a wrong picture
    uint64_t vka_frame(void); static unsigned long long nd; static uint64_t fr = ~0ull; static int lg; if (vka_frame() != fr) { fr = vka_frame(); lg = (int)VKA_ENV("DM_VK_DISPATCH_LOG", 0); nd = 0; }
    unsigned long long di = nd++; const char *sk = getenv("DM_VK_DISPATCH_SKIP"); int skip = 0;
    if (sk && *sk) { char *e; unsigned long long a = strtoull(sk, &e, 10), b = *e == ',' ? strtoull(e + 1, NULL, 10) : ~0ull; skip = di >= a && di <= b; }
    if (lg) VLOG("dispatch %llu: %016llx groups %d,%d,%d%s local %u,%u,%u shared %u flags %#x%s", di, (unsigned long long)sh[5]->key, dp->x, dp->y, dp->z, dp->ind ? " (indirect)" : "",
                 sh[5]->e->local[0], sh[5]->e->local[1], sh[5]->e->local[2], sh[5]->e->shared, sh[5]->e->flags, skip ? " SKIPPED" : "");
    if (skip) { vka_barrier(g_cb); g_dispatches++; return; }
    if (vka_gp_active) {   // Lichii: DM_VK_GPUPROF: what the dispatch is, for the step its barrier ends
        char b[96]; snprintf(b, sizeof b, "dispatch %016llx %dx%dx%d%s local %ux%ux%u shared %u%s", (unsigned long long)sh[5]->key, dp->x, dp->y, dp->z, dp->ind ? " ind" : "",
                             sh[5]->e->local[0], sh[5]->e->local[1], sh[5]->e->local[2], sh[5]->e->shared, sb ? " spill" : "");
        vka_gp_pass(b);
    }
    vk.vkCmdBindPipeline(g_cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    if (dp->ind) vk.vkCmdDispatchIndirect(g_cb, ib, io);
    else if (dp->x > 0 && dp->y > 0 && dp->z > 0) {
        if (sb && (uint64_t)dp->x * dp->y * dp->z > ns) spill_dispatch((uint32_t)dp->x, (uint32_t)dp->y, (uint32_t)dp->z, ns);
        else vk.vkCmdDispatch(g_cb, (uint32_t)dp->x, (uint32_t)dp->y, (uint32_t)dp->z);
    }
    // DM_VK_CS_BAR=1 (pr2369): only the dispatch's own shader writes, to everything after (image stores, VRS fill, indirect args and transfers included); a spill dispatch keeps the full barrier (it frees the shared memory spill buffer for the next dispatch)
    if (!sb && VKA_ENV("DM_VK_CS_BAR", 0)) vka_barrier_from(g_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    else vka_barrier(g_cb);
    g_dispatches++;
}
void vka_draw_stats(uint64_t *draws, uint64_t *skipped, uint64_t *dispatches, uint64_t *pipelines) {
    if (draws) *draws = g_draws; if (skipped) *skipped = g_skipped; if (dispatches) *dispatches = g_dispatches; if (pipelines) *pipelines = 0;
}

// Lichii: the teardown (vka_dev.c vka_destroy): the descriptor pools (their sets with them), the shading-rate attachments and pipeline (the static spans go with
// vka_shader.c's blocks, the placeholders with the images)
void vka_draw_destroy(void) {
    fsc_reset();
    for (size_t i = 0; i < g_ntbv; i++) vk.vkDestroyBufferView(V.dev, g_tbv[i].v, NULL);
    free(g_tbv); g_tbv = NULL; g_ntbv = g_ctbv = g_tbv_open = 0;
    for (int s = 0; s < NSLOT; s++) for (int i = 0; i < g_ndp[s]; i++) vk.vkDestroyDescriptorPool(V.dev, g_dp[s][i], NULL);
    for (int s = 0; s < NSLOT; s++) {
        if (g_vrs_att[s].view) vk.vkDestroyImageView(V.dev, g_vrs_att[s].view, NULL);
        if (g_vrs_att[s].img) vk.vkDestroyImage(V.dev, g_vrs_att[s].img, NULL);
        if (g_vrs_att[s].mem) vk.vkFreeMemory(V.dev, g_vrs_att[s].mem, NULL);
    }
    if (g_vrs.pipe) vk.vkDestroyPipeline(V.dev, g_vrs.pipe, NULL);
    if (g_vrs.layout) vk.vkDestroyPipelineLayout(V.dev, g_vrs.layout, NULL);
    if (g_vrs.dsl) vk.vkDestroyDescriptorSetLayout(V.dev, g_vrs.dsl, NULL);
}
#endif
