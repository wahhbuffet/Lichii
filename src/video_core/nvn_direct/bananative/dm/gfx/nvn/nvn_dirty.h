// From Banana Native (github.com/hugorosario/BananaNative, Android port of github.com/seedds/nxnative by seedds), MIT: see LICENSE in src/video_core/nvn_direct/bananative.
// Write-protect dirty-page tracking for guest memory (nvn_dirty.c)
#pragma once
#include <stddef.h>
#include <stdint.h>

void nvn_dirty_add_range(const void *pool, const void *mem, size_t size);   // Lichii: track this pool's pages, keyed by pool object
void nvn_dirty_stat(int *live, int *peak, int *cap);                // number of registered memory pools, peak, tracking table capacity (for the memory readout line)
void nvn_dirty_remove_range(const void *pool);                   // Lichii: remove this pool's registration; other pools can share its pages
int nvn_dirty_tracked(const void *addr, size_t len);
void nvn_dirty_protect(const void *addr, size_t len);              // Set the covered pages read-only
void nvn_dirty_hold(const void *addr, size_t len);                 // Unprotect (and stamp) every protected page of [addr, addr+len) and protect nothing more until nvn_dirty_unhold
void nvn_dirty_unhold(void);                                       // (a placement swapping those pages, vka_mem.c place: the tracker's protections must not change under it)
uint64_t nvn_dirty_now(void);                                      // Current generation: take the content's stamp before nvn_dirty_protect and before reading it
int nvn_dirty_since(const void *addr, size_t len, uint64_t stamp); // Covered pages were written after the stamp -> 1
const void *nvn_dirty_span(const void *addr, size_t len);          // The tracked range holding the span (a handle to keep; NULL = untracked)
int nvn_dirty_since_span(const void *span, const void *addr, size_t len, uint64_t stamp);   // nvn_dirty_since through a kept handle (rechecked, scanned again only if it no longer holds the span)
int nvn_dirty_bounds_since(const void *span, const void *addr, size_t len, uint64_t stamp, size_t *lo, size_t *hi);   // the written byte range [lo, hi) since stamp, by pages; 0 = none
void nvn_dirty_times(uint64_t *written_ns, uint64_t *protect_ns, uint64_t *track_ns);   // Lichii: cumulative wall ns in game-write handling, nvn_dirty_protect, protection changes
void nvn_dirty_set_ahead(int pages);   // Lichii: a CPU write also disarms and logs up to this many armed pages after it (DM_VK_SB_AHEAD)
void nvn_dirty_stats(uint64_t *faults, uint64_t *preps);           // Cumulative: number of page faults triggered by game writes, number of pages unprotected before host writes
void nvn_dirty_mp_stats(uint64_t *calls, uint64_t *pages, uint64_t *ns);   // Cumulative: this module's mprotect call count, pages covered, time spent
void nvn_dirty_slot_stats(int *live, int *used_slots, uint64_t *adds_total); // Currently live slots, slot table high-water mark, total number of registrations
void nvn_dirty_debug(const void *span, const void *addr, size_t len, uint64_t stamp, char *out, size_t n);   // diagnostics: the range and page states behind a span
// Lichii: the page ranges the CPU wrote since the last call, neighbours merged, into out (one taker: vka_tex_prepare); -1 = more than max or the log
// overflowed (the taker checks every image)
typedef struct { uintptr_t lo, hi; } nvn_dirty_range;
int nvn_dirty_take(nvn_dirty_range *out, int max);
int nvn_dirty_take_mirror(nvn_dirty_range *out, int max);   // the same log for a second taker (vka_draw.c DM_VK_SB_MIRROR)
void nvn_tracking_destroy(void);                                  // Lichii: the teardown frees every span (nvn_tracking.c)
