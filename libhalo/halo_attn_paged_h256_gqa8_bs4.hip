// Halo attention at eight queries per KV head, head_dim 256, KV page of FOUR tokens: Qwen4-Exp's
// QSA layers (16 query heads over 2 KV heads) at one rank. Geometry only; halo_attn_paged_gqa8.hip
// is the body, and this unit is its block-16 gqa8 leg with the page moved from 16 to 4.
//
// The page is the indexer's block size (docs/QSA.md), so a selected block is a page and sparse
// attention is this kernel with a different block table. Nothing else moves: a decode workgroup
// still holds 64 rows of q_len * gqa, so the verify width is 8 here and a wider verify takes the
// prefill kernel, which serves any q_len causally. Both bounds are stated in the row.
//
// No head_dim 128 or 64 leg: nothing in scope is gqa 8 at those widths over 4-token pages, and the
// block-16 unit (halo_attn_paged_gqa8.hip) already defines those entry points at 16.
//
// gfx1151: both bands -- the split-KV decode leg comes from the generic body too.
#define HALO_ATTN_GQA  8
#define HALO_ATTN_H128 0
#define G8_BLOCK_SIZE  4
/* Qwen4-Exp declares no fp8_v4 / k6_v4 cache for these layers (arch/qwen4exp_fp8), so no v4 leg;
 * the fused gate+quantise rows sit beside its unfused pair (attn_paged_gate_quant). */
#define HALO_ATTN_V4   0
#define HALO_ATTN_GQ   1

/* The body pastes the ratio alone into its entry names, and halo_attn_paged_gqa8.hip already owns
 * halo_rad_attn_*_h256_gqa8_* at block 16, so the page joins the name here:
 * halo_rad_attn_prefill_h256_gqa8_bs4_fp8 and so on (GQ_SYM is overridable there). */
#define GQ_JOIN4_(a, b, c, d) a##b##c##d
#define GQ_JOIN4(a, b, c, d)  GQ_JOIN4_(a, b, c, d)
#define GQ_SYM(pre, suf)      GQ_JOIN4(pre, HALO_ATTN_GQA, _bs4, suf)

#include "halo_attn_paged_gqa8.hip"
