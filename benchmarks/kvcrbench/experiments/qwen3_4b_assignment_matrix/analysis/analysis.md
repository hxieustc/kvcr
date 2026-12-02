# Qwen3-4B KVCR Assignment Cost Matrix Expanded Run

## 1. Test Setup

### Run Context

This analysis consolidates the successful Qwen3-4B expanded matrix runs from the
retry directories under `/tmp/kvcrbench-qwen3-expanded-matrix-20260812*` into a
single final artifact directory.

| Parameter | Value |
| --- | --- |
| Model | `/images/models/Qwen/Qwen3-4B` |
| Router | `mockrouter` |
| Workers | 2, GPUs `0,1` |
| Block size | 32 tokens |
| KV bytes/token | 147,456 bytes |
| KV bytes/block | `32 x 147,456 = 4,718,592` bytes (4.50 MiB) |
| Checksum mode | `off` |
| KVCR operation timeout | 30 000 ms |
| Phase timestamp probes | enabled (`KVCRBENCH_PHASE_TIMESTAMPS=1`) |
| Final run root | `benchmarks/kvcrbench/experiments/qwen3_4b_assignment_matrix` |

All 56 matrix cells have one selected successful run directory in `runs/` and a
corresponding config in `configs/`. Earlier failed attempts are retained only in
`analysis/all_attempts.csv`; they are not copied into `runs/`.

### Test Matrix

The matrix covers seven ISL groups. Each group uses one cacheable prompt length
`N`, where `ISL = N x 32 + 32` tokens. Each profile splits those `N` cacheable
blocks across local G1 hits, local G2 hits, remote G2 fetches, and local misses.

| group | N blocks | ISL tokens | profiles |
| --- | --- | --- | --- |
| n64 | 64 | 2080 | all_miss, all_remote, all_g1, half_g1_miss, half_g1_quarter_remote, half_g1_remote, half_g2_miss, half_g2_remote |
| n128 | 128 | 4128 | all_miss, all_remote, all_g1, half_g1_miss, half_g1_quarter_remote, half_g1_remote, half_g2_miss, half_g2_remote |
| n256 | 256 | 8224 | all_miss, all_remote, all_g1, half_g1_miss, half_g1_quarter_remote, half_g1_remote, half_g2_miss, half_g2_remote |
| n320 | 320 | 10272 | all_miss, all_remote, all_g1, half_g1_miss, half_g1_quarter_remote, half_g1_remote, half_g2_miss, half_g2_remote |
| n384 | 384 | 12320 | all_miss, all_remote, all_g1, half_g1_miss, half_g1_quarter_remote, half_g1_remote, half_g2_miss, half_g2_remote |
| n448 | 448 | 14368 | all_miss, all_remote, all_g1, half_g1_miss, half_g1_quarter_remote, half_g1_remote, half_g2_miss, half_g2_remote |
| n512 | 512 | 16416 | all_miss, all_remote, all_g1, half_g1_miss, half_g1_quarter_remote, half_g1_remote, half_g2_miss, half_g2_remote |

Column definitions: `prefix-p-g1` = local G1-hit prefix blocks only;
`prefix-p-g2` = local G2-hit prefix blocks only; `remote r` = remote-fetched
blocks; `miss m` = recomputed blocks.

| group | profile | N | prefix-p-g1 | prefix-p-g2 | remote r | miss m | TTFT ms | all-G1 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| n64 | all_miss | 64 | 0 | 0 | 0 | 64 | 207.800 | 93.199 |
| n64 | all_remote | 64 | 0 | 0 | 64 | 0 | 296.017 | 93.199 |
| n64 | all_g1 | 64 | 64 | 0 | 0 | 0 | 93.199 | 93.199 |
| n64 | half_g1_miss | 64 | 32 | 0 | 0 | 32 | 100.115 | 93.199 |
| n64 | half_g1_quarter_remote | 64 | 32 | 0 | 16 | 16 | 206.072 | 93.199 |
| n64 | half_g1_remote | 64 | 32 | 0 | 32 | 0 | 201.320 | 93.199 |
| n64 | half_g2_miss | 64 | 0 | 32 | 0 | 32 | 107.871 | 93.199 |
| n64 | half_g2_remote | 64 | 0 | 32 | 32 | 0 | 270.861 | 93.199 |
| n128 | all_miss | 128 | 0 | 0 | 0 | 128 | 327.521 | 103.071 |
| n128 | all_remote | 128 | 0 | 0 | 128 | 0 | 414.989 | 103.071 |
| n128 | all_g1 | 128 | 128 | 0 | 0 | 0 | 103.071 | 103.071 |
| n128 | half_g1_miss | 128 | 64 | 0 | 0 | 64 | 161.977 | 103.071 |
| n128 | half_g1_quarter_remote | 128 | 64 | 0 | 32 | 32 | 215.813 | 103.071 |
| n128 | half_g1_remote | 128 | 64 | 0 | 64 | 0 | 237.338 | 103.071 |
| n128 | half_g2_miss | 128 | 0 | 64 | 0 | 64 | 177.425 | 103.071 |
| n128 | half_g2_remote | 128 | 0 | 64 | 64 | 0 | 260.250 | 103.071 |
| n256 | all_miss | 256 | 0 | 0 | 0 | 256 | 605.679 | 103.630 |
| n256 | all_remote | 256 | 0 | 0 | 256 | 0 | 614.714 | 103.630 |
| n256 | all_g1 | 256 | 256 | 0 | 0 | 0 | 103.630 | 103.630 |
| n256 | half_g1_miss | 256 | 128 | 0 | 0 | 128 | 321.094 | 103.630 |
| n256 | half_g1_quarter_remote | 256 | 128 | 0 | 64 | 64 | 363.180 | 103.630 |
| n256 | half_g1_remote | 256 | 128 | 0 | 128 | 0 | 349.833 | 103.630 |
| n256 | half_g2_miss | 256 | 0 | 128 | 0 | 128 | 372.388 | 103.630 |
| n256 | half_g2_remote | 256 | 0 | 128 | 128 | 0 | 390.959 | 103.630 |
| n320 | all_miss | 320 | 0 | 0 | 0 | 320 | 756.234 | 112.477 |
| n320 | all_remote | 320 | 0 | 0 | 320 | 0 | 690.925 | 112.477 |
| n320 | all_g1 | 320 | 320 | 0 | 0 | 0 | 112.477 | 112.477 |
| n320 | half_g1_miss | 320 | 160 | 0 | 0 | 160 | 377.541 | 112.477 |
| n320 | half_g1_quarter_remote | 320 | 160 | 0 | 80 | 80 | 392.257 | 112.477 |
| n320 | half_g1_remote | 320 | 160 | 0 | 160 | 0 | 372.496 | 112.477 |
| n320 | half_g2_miss | 320 | 0 | 160 | 0 | 160 | 429.715 | 112.477 |
| n320 | half_g2_remote | 320 | 0 | 160 | 160 | 0 | 392.782 | 112.477 |
| n384 | all_miss | 384 | 0 | 0 | 0 | 384 | 907.897 | 116.435 |
| n384 | all_remote | 384 | 0 | 0 | 384 | 0 | 746.338 | 116.435 |
| n384 | all_g1 | 384 | 384 | 0 | 0 | 0 | 116.435 | 116.435 |
| n384 | half_g1_miss | 384 | 192 | 0 | 0 | 192 | 513.313 | 116.435 |
| n384 | half_g1_quarter_remote | 384 | 192 | 0 | 96 | 96 | 432.952 | 116.435 |
| n384 | half_g1_remote | 384 | 192 | 0 | 192 | 0 | 443.572 | 116.435 |
| n384 | half_g2_miss | 384 | 0 | 192 | 0 | 192 | 572.331 | 116.435 |
| n384 | half_g2_remote | 384 | 0 | 192 | 192 | 0 | 449.150 | 116.435 |
| n448 | all_miss | 448 | 0 | 0 | 0 | 448 | 1081.592 | 112.095 |
| n448 | all_remote | 448 | 0 | 0 | 448 | 0 | 750.370 | 112.095 |
| n448 | all_g1 | 448 | 448 | 0 | 0 | 0 | 112.095 | 112.095 |
| n448 | half_g1_miss | 448 | 224 | 0 | 0 | 224 | 577.315 | 112.095 |
| n448 | half_g1_quarter_remote | 448 | 224 | 0 | 112 | 112 | 560.599 | 112.095 |
| n448 | half_g1_remote | 448 | 224 | 0 | 224 | 0 | 501.916 | 112.095 |
| n448 | half_g2_miss | 448 | 0 | 224 | 0 | 224 | 647.779 | 112.095 |
| n448 | half_g2_remote | 448 | 0 | 224 | 224 | 0 | 489.901 | 112.095 |
| n512 | all_miss | 512 | 0 | 0 | 0 | 512 | 1275.104 | 133.738 |
| n512 | all_remote | 512 | 0 | 0 | 512 | 0 | 908.227 | 133.738 |
| n512 | all_g1 | 512 | 512 | 0 | 0 | 0 | 133.738 | 133.738 |
| n512 | half_g1_miss | 512 | 256 | 0 | 0 | 256 | 755.384 | 133.738 |
| n512 | half_g1_quarter_remote | 512 | 256 | 0 | 128 | 128 | 702.763 | 133.738 |
| n512 | half_g1_remote | 512 | 256 | 0 | 256 | 0 | 445.605 | 133.738 |
| n512 | half_g2_miss | 512 | 0 | 256 | 0 | 256 | 820.481 | 133.738 |
| n512 | half_g2_remote | 512 | 0 | 256 | 256 | 0 | 611.166 | 133.738 |

---

## 2. Cost Model Concepts

The analysis uses the all-G1 row at the same ISL as the baseline. This removes
most fixed request overhead and lets the model reason about extra TTFT caused by
not assigning the request to a worker with a complete GPU-resident prefix.

The symbolic model is:

```text
TTFT_ms = all_G1_TTFT_for_same_ISL + delta_TTFT_ms

delta_TTFT_ms = recompute_cost(miss m)
              + remote_fetch_cost(remote r, context)
              + local_G2_cost(prefix-p-g2, context)
              + residual noise
```

Core concepts:

- **G1 hit:** the target worker already has the KV blocks in the GPU tier. This
  is the baseline and should be preferred when available.
- **Local G2 hit:** the target worker has blocks outside the GPU tier. These
  blocks avoid recomputation, but they are not free because lookup, movement,
  and promotion still add latency.
- **Remote G2 fetch:** another worker has the blocks. Fetching has a fixed
  control/setup component and a per-block data-path component.
- **Miss:** the target worker recomputes the KV blocks. This grows faster than
  linearly with context because prefill attention work scales with the active
  context length.
- **Context:** the same number of remote blocks can cost different TTFT
  depending on whether the target also has a local G1 prefix that overlaps the
  remote path.

No coefficients are introduced in this section. The closed-form formulas are
reported in Section 3 for the joint fit and in Section 4 for ordered,
context-specific fits.

All-G1 baselines used by the fits:

| N blocks | ISL tokens | all-G1 TTFT ms |
| --- | --- | --- |
| 64 | 2080 | 93.199 |
| 128 | 4128 | 103.071 |
| 256 | 8224 | 103.630 |
| 320 | 10272 | 112.477 |
| 384 | 12320 | 116.435 |
| 448 | 14368 | 112.095 |
| 512 | 16416 | 133.738 |

Note that the all-G1 baseline is not perfectly monotonic. These are single-run
measurements, so small scheduling and runtime variance is expected.

---

## 3. Joint Fitting

This section fits multiple routing-critical curves together. The goal is a
single pooled routing heuristic, not a per-profile physical law. The fit uses
only these profiles:

- `all_miss`: isolates recompute cost;
- `all_remote`: isolates pure remote fetch when the target has no local prefix;
- `half_g1_remote`: captures remote fetch when a G1 prefix is present.

The remaining four profiles are kept out of the coefficient fit and used as
cross-checks in Section 3.4. This avoids contaminating the main remote/recompute
coefficients with local-G2 and mixed remote+miss effects.

### 3.1 Joint Fit Definition

Training groups are `n64`, `n128`, `n256`, `n384`, and `n512`.
Validation groups are `n320` and `n448`.

The joint fit uses one shared remote term for both `all_remote` and
`half_g1_remote`:

```text
delta_TTFT_joint = a_miss x m + b_miss x m^2
                 + remote_fixed x I(r > 0)
                 + remote_per_block x r
```

Fitted coefficients:

```text
f_miss_joint(m)  = 1.645140 x m + 0.001131 x m^2
remote_joint(r)  = 80.358461 + 1.366182 x r
```

Fit quality over the three fitted profiles:

| split | rows | RMSE ms | MAE ms |
| --- | --- | --- | --- |
| train | 15 | 42.798 | 28.062 |
| validation | 6 | 36.967 | 27.386 |
| all | 21 | 41.216 | 27.869 |

![Joint fit: important profiles](joint_fit_important_curves.png)

The joint remote curve is a compromise between pure all-remote and G1-overlapped
remote behavior. It is useful as a pooled heuristic, but the residuals show that
remote fixed cost is context-dependent.

### 3.2 Joint Fit Residuals

| split | group | profile | remote r | miss m | actual delta ms | pred delta ms | residual ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | n64 | all_miss | 0 | 64 | 114.601 | 109.922 | 4.679 |
| train | n64 | all_remote | 64 | 0 | 202.818 | 167.794 | 35.024 |
| train | n64 | half_g1_remote | 32 | 0 | 108.121 | 124.076 | -15.955 |
| train | n128 | all_miss | 0 | 128 | 224.450 | 229.112 | -4.662 |
| train | n128 | all_remote | 128 | 0 | 311.918 | 255.230 | 56.688 |
| train | n128 | half_g1_remote | 64 | 0 | 134.268 | 167.794 | -33.527 |
| train | n256 | all_miss | 0 | 256 | 502.049 | 495.292 | 6.757 |
| train | n256 | all_remote | 256 | 0 | 511.084 | 430.101 | 80.983 |
| train | n256 | half_g1_remote | 128 | 0 | 246.203 | 255.230 | -9.027 |
| validation | n320 | all_miss | 0 | 320 | 643.757 | 642.282 | 1.475 |
| validation | n320 | all_remote | 320 | 0 | 578.447 | 517.537 | 60.911 |
| validation | n320 | half_g1_remote | 160 | 0 | 260.019 | 298.948 | -38.928 |
| train | n384 | all_miss | 0 | 384 | 791.462 | 798.540 | -7.077 |
| train | n384 | all_remote | 384 | 0 | 629.903 | 604.972 | 24.931 |
| train | n384 | half_g1_remote | 192 | 0 | 327.137 | 342.665 | -15.528 |
| validation | n448 | all_miss | 0 | 448 | 969.497 | 964.064 | 5.433 |
| validation | n448 | all_remote | 448 | 0 | 638.275 | 692.408 | -54.133 |
| validation | n448 | half_g1_remote | 224 | 0 | 389.821 | 386.383 | 3.437 |
| train | n512 | all_miss | 0 | 512 | 1141.365 | 1138.855 | 2.510 |
| train | n512 | all_remote | 512 | 0 | 774.489 | 779.844 | -5.355 |
| train | n512 | half_g1_remote | 256 | 0 | 311.866 | 430.101 | -118.235 |

The all-miss rows fit tightly. Most joint error comes from forcing
`all_remote` and `half_g1_remote` through one shared remote curve. This is the
expected tradeoff of the joint model: it minimizes aggregate error, but it hides
that a local G1 prefix changes the visible remote fixed cost.

### 3.3 Observed TTFT By Profile

![Measured TTFT by profile](ttft_by_profile.png)

| group | ISL | all-G1 TTFT ms | all-miss TTFT ms | all-remote TTFT ms | best profile | best TTFT ms | all-remote - all-miss ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| n64 | 2080 | 93.199 | 207.800 | 296.017 | all_g1 | 93.199 | 88.217 |
| n128 | 4128 | 103.071 | 327.521 | 414.989 | all_g1 | 103.071 | 87.468 |
| n256 | 8224 | 103.630 | 605.679 | 614.714 | all_g1 | 103.630 | 9.035 |
| n320 | 10272 | 112.477 | 756.234 | 690.925 | all_g1 | 112.477 | -65.309 |
| n384 | 12320 | 116.435 | 907.897 | 746.338 | all_g1 | 116.435 | -161.559 |
| n448 | 14368 | 112.095 | 1081.592 | 750.370 | all_g1 | 112.095 | -331.222 |
| n512 | 16416 | 133.738 | 1275.104 | 908.227 | all_g1 | 133.738 | -366.877 |

Observed behavior:

- all-G1 is the best assignment whenever available.
- all-remote is worse than all-miss for `n64`, `n128`, and `n256`, then becomes
  faster from `n320` onward.
- the joint break-even between the pooled remote curve and recompute curve is
  about 170.4 blocks.
- the all-G1 baseline and some mixed-profile rows are noisy enough that routing
  decisions should use a margin, not only a sign comparison.

---

## 4. Ordered Fitting

Ordered fitting fits each important curve independently after the joint fit.
This produces context-specific formulas that are better for reasoning about
routing decisions.

### 4.1 Recompute Cost

The recompute fit uses only `all_miss` training rows:

```text
f_miss_ordered(m) = 1.645140 x m + 0.001131 x m^2
```

Raw miss data:

| group | profile | N | prefix-p-g1 | prefix-p-g2 | remote r | miss m | TTFT ms | all-G1 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| n64 | all_miss | 64 | 0 | 0 | 0 | 64 | 207.800 | 93.199 |
| n64 | half_g1_miss | 64 | 32 | 0 | 0 | 32 | 100.115 | 93.199 |
| n64 | half_g1_quarter_remote | 64 | 32 | 0 | 16 | 16 | 206.072 | 93.199 |
| n64 | half_g2_miss | 64 | 0 | 32 | 0 | 32 | 107.871 | 93.199 |
| n128 | all_miss | 128 | 0 | 0 | 0 | 128 | 327.521 | 103.071 |
| n128 | half_g1_miss | 128 | 64 | 0 | 0 | 64 | 161.977 | 103.071 |
| n128 | half_g1_quarter_remote | 128 | 64 | 0 | 32 | 32 | 215.813 | 103.071 |
| n128 | half_g2_miss | 128 | 0 | 64 | 0 | 64 | 177.425 | 103.071 |
| n256 | all_miss | 256 | 0 | 0 | 0 | 256 | 605.679 | 103.630 |
| n256 | half_g1_miss | 256 | 128 | 0 | 0 | 128 | 321.094 | 103.630 |
| n256 | half_g1_quarter_remote | 256 | 128 | 0 | 64 | 64 | 363.180 | 103.630 |
| n256 | half_g2_miss | 256 | 0 | 128 | 0 | 128 | 372.388 | 103.630 |
| n320 | all_miss | 320 | 0 | 0 | 0 | 320 | 756.234 | 112.477 |
| n320 | half_g1_miss | 320 | 160 | 0 | 0 | 160 | 377.541 | 112.477 |
| n320 | half_g1_quarter_remote | 320 | 160 | 0 | 80 | 80 | 392.257 | 112.477 |
| n320 | half_g2_miss | 320 | 0 | 160 | 0 | 160 | 429.715 | 112.477 |
| n384 | all_miss | 384 | 0 | 0 | 0 | 384 | 907.897 | 116.435 |
| n384 | half_g1_miss | 384 | 192 | 0 | 0 | 192 | 513.313 | 116.435 |
| n384 | half_g1_quarter_remote | 384 | 192 | 0 | 96 | 96 | 432.952 | 116.435 |
| n384 | half_g2_miss | 384 | 0 | 192 | 0 | 192 | 572.331 | 116.435 |
| n448 | all_miss | 448 | 0 | 0 | 0 | 448 | 1081.592 | 112.095 |
| n448 | half_g1_miss | 448 | 224 | 0 | 0 | 224 | 577.315 | 112.095 |
| n448 | half_g1_quarter_remote | 448 | 224 | 0 | 112 | 112 | 560.599 | 112.095 |
| n448 | half_g2_miss | 448 | 0 | 224 | 0 | 224 | 647.779 | 112.095 |
| n512 | all_miss | 512 | 0 | 0 | 0 | 512 | 1275.104 | 133.738 |
| n512 | half_g1_miss | 512 | 256 | 0 | 0 | 256 | 755.384 | 133.738 |
| n512 | half_g1_quarter_remote | 512 | 256 | 0 | 128 | 128 | 702.763 | 133.738 |
| n512 | half_g2_miss | 512 | 0 | 256 | 0 | 256 | 820.481 | 133.738 |

The quadratic term is positive, so recompute average and marginal costs both
increase with suffix length.

### 4.2 Pure Remote Fetch Cost

The pure all-remote fit uses only `all_remote` training rows:

```text
remote_all_ordered(r) = 148.066606 + 1.257351 x r
```

This is the right remote estimate when the target has no useful local G1 prefix
and must stall on remote KV arrival.

### 4.3 Half-G1 Remote Cost And Monotonic Fix

The previous half-G1-remote curve used an unconstrained quadratic:

```text
unconstrained_hgr(r) = 17.907103
                     + 2.477950 x r
                     - 0.005061 x r^2
```

That curve is not acceptable: the negative quadratic term makes the fitted curve
decrease near the high end of the measured range. TTFT may have single-run noise,
but the expected service cost for adding remote blocks should not decrease as a
routing primitive.

The fix is to use the lowest-order monotonic model that fits the data:

```text
half_g1_remote_ordered(r) = 86.800809 + 1.032130 x r
```

The slope is positive, so the curve is non-decreasing. A constrained quadratic
with non-negative curvature collapses to the same linear model (`quadratic = 0`),
which means the data does not support a monotone quadratic term for this profile.
The N512 measured point remains below the monotone trend and is treated as a
single-run anomaly or overlap effect, not as evidence that larger transfers are
intrinsically cheaper.

### 4.4 Ordered Fit Residuals

| split | group | profile | remote r | miss m | actual delta ms | pred delta ms | residual ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | n64 | all_miss | 0 | 64 | 114.601 | 109.922 | 4.679 |
| train | n64 | all_remote | 64 | 0 | 202.818 | 228.537 | -25.719 |
| train | n64 | half_g1_remote | 32 | 0 | 108.121 | 119.829 | -11.708 |
| train | n128 | all_miss | 0 | 128 | 224.450 | 229.112 | -4.662 |
| train | n128 | all_remote | 128 | 0 | 311.918 | 309.007 | 2.910 |
| train | n128 | half_g1_remote | 64 | 0 | 134.268 | 152.857 | -18.590 |
| train | n256 | all_miss | 0 | 256 | 502.049 | 495.292 | 6.757 |
| train | n256 | all_remote | 256 | 0 | 511.084 | 469.948 | 41.136 |
| train | n256 | half_g1_remote | 128 | 0 | 246.203 | 218.913 | 27.290 |
| validation | n320 | all_miss | 0 | 320 | 643.757 | 642.282 | 1.475 |
| validation | n320 | all_remote | 320 | 0 | 578.447 | 550.419 | 28.029 |
| validation | n320 | half_g1_remote | 160 | 0 | 260.019 | 251.942 | 8.078 |
| train | n384 | all_miss | 0 | 384 | 791.462 | 798.540 | -7.077 |
| train | n384 | all_remote | 384 | 0 | 629.903 | 630.889 | -0.986 |
| train | n384 | half_g1_remote | 192 | 0 | 327.137 | 284.970 | 42.168 |
| validation | n448 | all_miss | 0 | 448 | 969.497 | 964.064 | 5.433 |
| validation | n448 | all_remote | 448 | 0 | 638.275 | 711.360 | -73.085 |
| validation | n448 | half_g1_remote | 224 | 0 | 389.821 | 317.998 | 71.823 |
| train | n512 | all_miss | 0 | 512 | 1141.365 | 1138.855 | 2.510 |
| train | n512 | all_remote | 512 | 0 | 774.489 | 791.830 | -17.341 |
| train | n512 | half_g1_remote | 256 | 0 | 311.866 | 351.026 | -39.160 |

Ordered fit quality over the three important profiles:

| split | rows | RMSE ms | MAE ms |
| --- | --- | --- | --- |
| train | 15 | 22.134 | 16.846 |
| validation | 6 | 43.555 | 31.320 |
| all | 21 | 29.865 | 20.982 |

Per-curve fit quality:

| curve | rows | RMSE ms | MAE ms |
| --- | --- | --- | --- |
| all_miss | 7 | 5.034 | 4.656 |
| all_remote | 7 | 35.438 | 27.029 |
| half_g1_remote_monotone | 7 | 37.345 | 31.259 |

![Ordered fit: three cases](ordered_fit_three_curves.png)

In this plot, the orange triangles are raw `half_g1_remote` measurements, while
the orange line is the monotone fitted routing curve.

### 4.5 Break-Even Intuition

![Recompute vs all-remote fetch cost](recompute_vs_remote.png)

| blocks | f_miss ms | avg miss ms/block | marginal miss ms/block | joint remote ms | ordered all-remote ms | ordered half-G1 remote ms |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | 109.922 | 1.718 | 1.790 | 167.794 | 228.537 | 152.857 |
| 128 | 229.112 | 1.790 | 1.935 | 255.230 | 309.007 | 218.913 |
| 192 | 357.568 | 1.862 | 2.080 | 342.665 | 389.478 | 284.970 |
| 256 | 495.292 | 1.935 | 2.224 | 430.101 | 469.948 | 351.026 |
| 320 | 642.282 | 2.007 | 2.369 | 517.537 | 550.419 | 417.082 |
| 384 | 798.540 | 2.080 | 2.514 | 604.972 | 630.889 | 483.139 |
| 448 | 964.064 | 2.152 | 2.659 | 692.408 | 711.360 | 549.195 |
| 512 | 1138.855 | 2.224 | 2.804 | 779.844 | 791.830 | 615.251 |
| 640 | 1516.239 | 2.369 | 3.093 | 954.715 | 952.771 | 747.364 |

Break-even estimates:

| comparison | break-even blocks | interpretation |
| --- | --- | --- |
| joint pooled remote vs recompute | 170.4 | pooled heuristic over all-remote and half-G1-remote |
| ordered all-remote vs recompute | 228.9 | use when target has no local G1 prefix |
| ordered half-G1-remote vs recompute | 116.5 | use when target already has a G1 prefix and fetches a remote suffix |

Because the ordered remote per-block cost is lower than the recompute marginal
cost throughout the measured range, the main decision is whether the request is
large enough to amortize remote fixed cost.

---

## 5. Transfer Bandwidth and Phase Breakdown

Transfer volume is computed from the KV layout:

```text
bytes = remote_blocks x 32 tokens/block x 147456 bytes/token
      = remote_blocks x 4718592 bytes/block
```

Service bandwidth is computed as:

```text
bandwidth_MiB/s = transfer_MiB / (remote_service_ms / 1000)
```

![Remote G2 service bandwidth](remote_bandwidth.png)

Per-cell transfer timing:

| N | profile | remote blocks | MiB | service ms | MiB/s | control ms | pin ms | submit ms | post-submit NIXL ms | write_done send->recv ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | all_remote | 64 | 288.00 | 119.882 | 2402.37 | 2.964 | 4.425 | 66.283 | 7.080 | -1.470 |
| 64 | half_g1_quarter_remote | 16 | 72.00 | 102.364 | 703.37 | 3.839 | 6.304 | 20.998 | 4.185 | 0.814 |
| 64 | half_g1_remote | 32 | 144.00 | 90.385 | 1593.18 | 3.522 | 4.087 | 33.796 | 4.800 | 0.972 |
| 64 | half_g2_remote | 32 | 144.00 | 90.055 | 1599.03 | 3.052 | 4.181 | 34.389 | 4.838 | 0.565 |
| 128 | all_remote | 128 | 576.00 | 181.146 | 3179.75 | 5.460 | 5.383 | 126.326 | 5.869 | -0.396 |
| 128 | half_g1_quarter_remote | 32 | 144.00 | 97.802 | 1472.37 | 3.140 | 3.966 | 37.161 | 4.614 | 0.403 |
| 128 | half_g1_remote | 64 | 288.00 | 122.091 | 2358.90 | 3.286 | 4.388 | 66.993 | 4.550 | 0.857 |
| 128 | half_g2_remote | 64 | 288.00 | 145.623 | 1977.71 | 4.395 | 5.190 | 82.296 | 5.768 | 0.703 |
| 256 | all_remote | 256 | 1152.00 | 369.921 | 3114.18 | 5.287 | 8.649 | 307.195 | 5.994 | -0.279 |
| 256 | half_g1_quarter_remote | 64 | 288.00 | 136.494 | 2109.99 | 4.362 | 4.696 | 77.432 | 5.581 | 0.784 |
| 256 | half_g1_remote | 128 | 576.00 | 206.196 | 2793.45 | 4.469 | 5.357 | 149.984 | 6.373 | -0.023 |
| 256 | half_g2_remote | 128 | 576.00 | 202.111 | 2849.92 | 5.603 | 6.410 | 141.341 | 6.675 | -1.636 |
| 320 | all_remote | 320 | 1440.00 | 403.920 | 3565.06 | 5.825 | 5.282 | 331.448 | 4.968 | 1.792 |
| 320 | half_g1_quarter_remote | 80 | 360.00 | 134.953 | 2667.59 | 3.034 | 4.780 | 74.042 | 6.298 | -1.034 |
| 320 | half_g1_remote | 160 | 720.00 | 209.989 | 3428.75 | 4.211 | 5.919 | 149.235 | 6.110 | -0.626 |
| 320 | half_g2_remote | 160 | 720.00 | 195.112 | 3690.19 | 2.770 | 5.978 | 137.273 | 6.181 | -0.692 |
| 384 | all_remote | 384 | 1728.00 | 474.048 | 3645.20 | 4.877 | 9.569 | 419.703 | 5.643 | -0.365 |
| 384 | half_g1_quarter_remote | 96 | 432.00 | 122.436 | 3528.39 | 3.620 | 3.641 | 84.593 | 6.195 | -0.426 |
| 384 | half_g1_remote | 192 | 864.00 | 265.319 | 3256.45 | 5.622 | 6.310 | 201.810 | 5.452 | 0.588 |
| 384 | half_g2_remote | 192 | 864.00 | 226.793 | 3809.64 | 6.769 | 6.906 | 156.542 | 10.184 | -0.458 |
| 448 | all_remote | 448 | 2016.00 | 429.291 | 4696.11 | 9.332 | 9.740 | 362.355 | 6.369 | -0.690 |
| 448 | half_g1_quarter_remote | 112 | 504.00 | 188.109 | 2679.30 | 4.562 | 5.326 | 127.871 | 5.991 | 0.170 |
| 448 | half_g1_remote | 224 | 1008.00 | 310.386 | 3247.57 | 6.987 | 6.893 | 250.346 | 5.610 | -0.019 |
| 448 | half_g2_remote | 224 | 1008.00 | 250.616 | 4022.09 | 5.819 | 6.945 | 186.875 | 5.856 | 0.747 |
| 512 | all_remote | 512 | 2304.00 | 568.962 | 4049.48 | 4.695 | 11.622 | 495.386 | 7.004 | -0.601 |
| 512 | half_g1_quarter_remote | 128 | 576.00 | 214.674 | 2683.14 | 4.558 | 4.204 | 145.920 | 5.846 | 0.664 |
| 512 | half_g1_remote | 256 | 1152.00 | 289.744 | 3975.92 | 7.258 | 8.317 | 219.930 | 11.747 | 1.384 |
| 512 | half_g2_remote | 256 | 1152.00 | 340.671 | 3381.56 | 7.298 | 7.583 | 278.261 | 5.648 | 1.100 |

Phase averages grouped by transfer size:

| remote blocks | samples | avg service ms | avg control ms | avg source pin ms | avg submit ms | avg post-submit NIXL ms | avg MiB/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 1 | 102.364 | 3.839 | 6.304 | 20.998 | 4.185 | 703.37 |
| 32 | 3 | 92.747 | 3.238 | 4.078 | 35.115 | 4.751 | 1554.86 |
| 64 | 4 | 131.022 | 3.752 | 4.675 | 73.251 | 5.745 | 2212.24 |
| 80 | 1 | 134.953 | 3.034 | 4.780 | 74.042 | 6.298 | 2667.59 |
| 96 | 1 | 122.436 | 3.620 | 3.641 | 84.593 | 6.195 | 3528.39 |
| 112 | 1 | 188.109 | 4.562 | 5.326 | 127.871 | 5.991 | 2679.30 |
| 128 | 4 | 201.032 | 5.022 | 5.339 | 140.893 | 6.191 | 2876.57 |
| 160 | 2 | 202.551 | 3.491 | 5.949 | 143.254 | 6.146 | 3559.47 |
| 192 | 2 | 246.056 | 6.195 | 6.608 | 179.176 | 7.818 | 3533.04 |
| 224 | 2 | 280.501 | 6.403 | 6.919 | 218.611 | 5.733 | 3634.83 |
| 256 | 3 | 333.445 | 6.614 | 8.183 | 268.462 | 7.796 | 3490.56 |
| 320 | 1 | 403.920 | 5.825 | 5.282 | 331.448 | 4.968 | 3565.06 |
| 384 | 1 | 474.048 | 4.877 | 9.569 | 419.703 | 5.643 | 3645.20 |
| 448 | 1 | 429.291 | 9.332 | 9.740 | 362.355 | 6.369 | 4696.11 |
| 512 | 1 | 568.962 | 4.695 | 11.622 | 495.386 | 7.004 | 4049.48 |

Worker logs in all selected remote-transfer runs contain `Backend UCX was
instantiated`, so these timings are for the NIXL UCX backend path.

**Bottleneck interpretation.** With checksum disabled, the dominant measured
phase remains `transfer_submit`, especially for larger transfers. The
post-submit `nixl_completion` interval is small compared with `transfer_submit`,
so the observed bottleneck is in the setup/submission path around the NIXL call
rather than the wait after NIXL accepts the transfer. Control enqueue and source
pinning are smaller but nonzero contributors.

---

## 6. Request Assignment Guidance

Use the target worker's local cache first:

- **G1 hit available:** prefer that worker. All-G1 is consistently the fastest
  profile in this expanded matrix.
- **No G1 coverage:** compare pure remote fetch against local recompute using
  the ordered all-remote curve:

```text
recompute_suffix_ms = 1.645140 x m + 0.001131 x m^2
remote_fetch_ms     = 148.066606 + 1.257351 x r
```

For this Qwen3-4B / block-size-32 / two-worker local mockrouter setup, pure
remote fetch becomes attractive when the missed suffix is large enough to
amortize fixed remote overhead, around 229 blocks by
the ordered fit. The measured all-remote rows beat all-miss from `n320` onward,
while `n64`, `n128`, and `n256` favor recompute or local G1.

If the candidate worker already has a strong G1 prefix and only needs a remote
suffix, use the monotone half-G1-remote curve as the better context-specific
remote estimate. Its lower fixed cost reflects overlap between local G1 work and
remote fetch setup.

**Prefer remote fetch when:**

- the missed suffix is near or above the relevant break-even region;
- the source worker has the requested blocks resident and can serve them without
  timeout;
- the target has weak or no local G1 coverage;
- the predicted win is larger than the validation/model error.

**Prefer local recompute when:**

- the missed suffix is below the break-even region;
- the target has a strong G1 prefix hit;
- the remote plan would fetch only tens of blocks, where fixed overhead
  dominates;
- the routing decision has high uncertainty.

**Conservative routing rule for this measured setup:**

```text
Prefer G1-hit worker.
Else use ordered all-remote vs recompute cost for no-G1 candidates.
Use half-G1-remote cost only for candidates that already have a G1 prefix.
Require a safety margin because validation residuals are tens of milliseconds.
```

---

## Appendix: Generated Artifacts

| file | contents |
| --- | --- |
| `results.tsv` | merged successful cell results, rewritten to final run paths |
| `run_dirs.txt` | one selected successful run directory per cell |
| `configs/` | 56 TOML configs for the expanded matrix |
| `runs/` | 56 copied successful run directories only |
| `analysis/source_selection.csv` | mapping from original retry run dirs to final run dirs |
| `analysis/all_attempts.csv` | all observed attempts, including failed attempts not copied to runs/ |
| `analysis/test_matrix_shaped.csv` | full matrix in requested shape |
| `analysis/cost_cells.csv` | per-cell metrics and model features |
| `analysis/relationships.csv` | all-G1/all-miss/all-remote comparison by group |
| `analysis/joint_important_fit_predictions.csv` | joint-fit predictions and residuals for all_miss/all_remote/half_g1_remote |
| `analysis/ordered_fit_predictions.csv` | ordered-fit predictions and residuals for important profiles |
| `analysis/remaining_profile_checks.csv` | diagnostic checks for profiles excluded from fitting |
| `analysis/miss_curve_fits.json` | fit coefficients and fit quality |
| `analysis/miss_curve.csv` | evaluated recompute and remote curves |
| `analysis/transfer_phase_breakdown.csv` | fine-grained transfer timing from KVCRBENCH_EVENT logs |
| `analysis/transfer_phase_by_size.csv` | transfer phase averages by remote block count |
| `analysis/joint_fit_important_curves.png` | joint pooled fit for important profiles |
| `analysis/recompute_vs_remote.png` | ordered all-miss vs all-remote fitted cost curves |
| `analysis/ordered_fit_three_curves.png` | ordered recompute/all-remote/half-G1-remote curves |
| `analysis/remote_fixed_by_source.png` | remote fixed overhead by fitting source |
| `analysis/ttft_by_profile.png` | measured TTFT by profile and N |
| `analysis/remaining_profile_residuals.png` | remaining profile residuals against fitted primitives |
| `analysis/remote_bandwidth.png` | remote transfer service bandwidth scatter |
