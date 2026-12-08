// Halo attention at four queries per KV head, head_dim 256, KV page of FOUR tokens: Qwen4-Exp's
// QSA layers at four ranks, where a rank declares 4 query heads over its 1 KV head (16 over 2
// whole). Geometry only; halo_attn_paged_gqa8.hip is the body, and this unit is the block-16 gqa4
// unit (halo_attn_paged_h256_gqa4.hip) with the page moved from 16 to 4 -- the ratio a four-rank
// world hands a rank, at the page the indexer selects.
//
// The ratio changes two bounds, both stated in the row: the decode verify width is 64 / gqa = 16,
// and the prefill block carries 384 / gqa = 96 query positions.
//
// No head_dim 128 leg (gqa 4 at 128 is the DFlash2 drafter's windowed geometry, served by its own
// unit) and no head_dim 64 leg (LFM2's prefill, which the block-16 gqa4 unit already defines).
//
// gfx1151: both bands -- the split-KV decode leg comes from the generic body too.
#define HALO_ATTN_GQA  4
#define HALO_ATTN_H128 0
#define HALO_ATTN_H64  0
#define G8_BLOCK_SIZE  4
/* Qwen4-Exp declares no fp8_v4 / k6_v4 cache for these layers (arch/qwen4exp_fp8), so no v4 leg;
 * the fused gate+quantise rows sit beside its unfused pair (attn_paged_gate_quant). */
#define HALO_ATTN_V4   0
#define HALO_ATTN_GQ   1

/* The body pastes the ratio alone into its entry names, and halo_attn_paged_h256_gqa4.hip already
 * owns halo_rad_attn_*_h256_gqa4_* at block 16, so the page joins the name here:
 * halo_rad_attn_prefill_h256_gqa4_bs4_fp8 and so on (GQ_SYM is overridable in the body). */
#define GQ_JOIN4_(a, b, c, d) a##b##c##d
#define GQ_JOIN4(a, b, c, d)  GQ_JOIN4_(a, b, c, d)
#define GQ_SYM(pre, suf)      GQ_JOIN4(pre, HALO_ATTN_GQA, _bs4, suf)

#include "halo_attn_paged_gqa8.hip"
