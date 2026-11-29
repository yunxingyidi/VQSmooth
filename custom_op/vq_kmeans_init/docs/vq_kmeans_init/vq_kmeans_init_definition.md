# VQ KMeans initialization definition

Accelerate the center initialization bottleneck for D=2 VQ. This operator initializes centers only; assignment and Lloyd updates remain unchanged. It follows the existing code's Euclidean-distance weighting, rather than changing it to squared-distance KMeans++ weighting.

Inputs: contiguous FP32 points [G,2,R], contiguous FP32 uniforms [G,K], same NPU. G>=0, 1<=R<=16384, 1<=K<=256. Finite points with abs(x)<=16384 and uniforms in [0,1); these numerical preconditions are caller obligations. Empty G is accepted and returns empty tensors; empty R, invalid ranks, strides, dtypes and device combinations are errors. Uniform column zero is unused.
Outputs: FP16 centers [G,K,2] and INT32 point indices [G,K]. The first index is zero. Repeated centers are permitted, including K>R. Identical points or zero total weight select zero.

Per group, keep FP16 nearest distances w[r], initially infinity. At center j, store the selected original FP32 point cast to FP16. Unless j==K-1, update:
  delta0 = FP32(x[0,r] - selected[0]); delta1 = FP32(x[1,r] - selected[1]);
  d = FP16(sqrt(FP32(FP32(delta0*delta0) + FP32(delta1*delta1))));
  w[r] = min(w[r],d).
Sample the next index from the inclusive cumulative sum of w with threshold u[j+1]*sum(w). Use FP32 reduction/sampling arithmetic and the first index whose cumulative weight is >= threshold. Zero threshold returns index zero. Clamp any roundoff past the end to R-1. Padded weights are zero.

Reference pseudocode: initialize s=0,w=inf; for j: emit s and half(points[s]); if j+1<K: update w from points[s]; s=searchsorted(cumsum(w.float()), u[j+1]*sum(w.float())).clamp(0,R-1), or s=0 for sum==0.

Numerical distinction: legacy torch uses cdist and normalizes weights to FP16 before cumsum; the new operator uses explicit coordinate differences and FP32 weighted sampling. Bitwise equality with legacy random centers is not a requirement. Small reduction rounding can change choices near CDF boundaries and cascade through later centers. The default backend must remain torch; integration is opt-in. Validate sampling against the weights induced by each actual selected center, with an FP32 reduction error allowance, and compare reconstruction error after Lloyd iterations. Against the new FP32 reference, identical uniforms and exactly representable weights require exact index/center parity. This does not assert parity with the legacy FP16-normalized reference. No iterative sum of the distance state is used; only a running minimum, so distance accumulation error does not grow with K.

Acceptance: exact parity for small integer-distance and CDF-boundary fixtures. For random cases, gather(indices) must exactly reproduce emitted centers, and every actual selected point must contain its supplied uniform in its inclusive FP32 CDF interval within 2e-5. Boundaries and zero weights use exact dedicated checks. Across three fixed seeds, mean reconstruction MSE after ten unchanged Lloyd iterations must be <=1.10 times the legacy initialization baseline; report individual ratios. Opt-in adapter validates finite/bounded points and uniforms; backend, RNG mapping and sampling precision are recorded in checkpoint metadata. Legacy half-sum overflow and cdist cancellation are additional reasons that cross-backend initial centers are not generally identical.
