/* rad_fp8.h -- compatibility aliases over arch/common/rad_linear.h.
 *
 * Upstream renamed this file and its types after our base commit (rad_fp8.h -> rad_linear.h,
 * ActFP8 -> ActQ, LinearFP8 -> LinearQ, ...). The fork's blocks and plugins still use the old
 * names, so they are aliased here rather than duplicated. The two real fork additions (the dense
 * Q6_K/Q8_0 reading and the per-tensor rotation split) live in rad_linear.h itself.
 */
#ifndef RAD_FP8_H
#define RAD_FP8_H

#include "rad_linear.h"

namespace rad::arch {

static constexpr int RAD_FP8_BLOCK = RAD_SCALE_GROUP;

inline int64_t fp8_blocks(int64_t n) { return scale_groups(n); }

using ActFP8       = ActQ;
using QuantFP8     = QuantAct;
using LinearFP8    = LinearQ;
using NormQuantFP8 = NormQuant;
using GateQuantFP8 = GateQuant;
using DenseFP8     = DenseQ;

}  // namespace rad::arch

#endif  /* RAD_FP8_H */
