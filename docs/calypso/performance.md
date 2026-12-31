# Calypso throughput and numerical limits

```text
[one decision] --> [many boards at once] --> [one shared update]
     |                     |                         |
[idle lanes]        [move fewer bytes]      [merge all contributions]
```

**What limits speed?** One position may leave most of the card idle.
Thousands of boards can fill it but overwhelm memory. Learning from them
adds a twist: every board contributes to the **same** weight gradient.
More boards lengthen that sum without creating more answers to compute.

The goal is maximum sustained useful throughput on one full graphics
processor (GPU), subject to correctness, capacity and service limits.
Not peak arithmetic, minimum time for one move or time to playing quality;
those are distinct questions. Calypso is untested. Batch sizes, schedules
and acceptance margins here are proposals, not measurements.
Sources checked 2026-12-13. Paired figures give **[Pilot / XL](player.md#two-sizes)** unless
labeled otherwise.

[Calypso research library](README.md) ·
[Work](#counting-useful-work) · [Memory](#physical-batches) ·
[Precision](#native-precision) · [CubeCL](#what-cubecl-supplies) ·
[Threads](#mixed-execution) · [Fusion](#fusion-boundaries) ·
[Weight gradients](#the-long-sum) · [Timing](#how-to-judge-a-faster-schedule) ·
[Reuse](#what-can-be-reused)

## Counting useful work

```text
[whole prefix] --> [history read] --+
                                    v
[squares] --> [spatial] --> [prepare] --> [visits] --> [finish] --> [scores]
```

**Why not count weights?** The same middle blocks run on 64 squares on
every visit, and attention multiplies data by data with no new weights.
Count one multiply and accumulate (MAC) as two floating-point operations
(FLOPs). These are useful matrix products only: one requested exit,
raw next-move loss, no extra supervision. A board block lets each square
attend to the others. The middle blocks work in pairs: route revises
relationship maps; use reads the revision. A separate time block represents
the move history; cross-attention lets squares read it.

Let D = 256 / 1024 square channels, H = 128 / 256 history channels.
With P = 1 / 3 preparation blocks and as many finishing blocks, J = 2 / 8
middle blocks and v visits, there are `N = 1 + 2P + Jv` board calls
and `R = Jv/2` four-head map writes. Fast takes one visit; main takes 3 / 4.

- Features, blocks, transport between partners, decoder projection and
  move scores cost
  `F₀ = 64·55D + N(64·8D² + 8192D) + R·8·64³ + 64·384D + 64·320·64` MACs.
  Each block projects queries, keys, values (Q,K,V) and attention output
  plus two feedforward (FF) matrices of width 2D. Scoring and reading
  values add `2·64²D`. Each write adds two square products per active head.
- For L visible events including start, cross-attention adds
  `128H(D+L)` for the 64 queries, their read and return projection.
  With a valid cache, one new history slot adds `10H²+2HL` for the
  temporal block, cross K,V projection and temporal attention. Every
  intervening ply (one player's move) needs its slot. From cold, replace
  that last cost by `10LH²+HL(L+1)` for the whole causal triangle.
- Training on all T plies shares the history. Averaging hot costs over
  L = 1 through T gives `F = F₀ + 10H² + 128DH + 65H(T+1)` per target.
  Weight games by real target count. Pilot main at T = 128 gives
  `335659008 + 163840 + 4194304 + 1073280 = 341090432` MACs.

| Billion forward MACs per decision | Pilot fast / main | XL fast / main |
|---|---:|---:|
| Hot L = 32 | 0.19375 / 0.34055 | 8.25264 / 21.36403 |
| Hot L = 128 | 0.19535 / 0.34215 | 8.25583 / 21.36723 |
| Cold L = 128 | 0.21823 / 0.36504 | 8.34322 / 21.45462 |
| Hot L = 512 | 0.20174 / 0.34854 | 8.26861 / 21.38001 |
| Cold L = 512 | 0.31895 / 0.46575 | 8.67048 / 21.78187 |
| All plies T = 128 | 0.19429 / 0.34109 | 8.25372 / 21.36511 |

Both operand derivatives except the fixed feature input bring training to
`2(3F − 64·55D)` FLOPs. At T = 128: 2.045 / 128.183 billion on main.
With one sampled exit per batch (⅓ fast, ⅔ main), forward averages
0.29216 / 16.99465 billion MACs, hence **1.751 / 101.961 quadrillion
training FLOPs per million decisions**, not per million games.
Rebuilding every main board block including transport once adds
`2[N(64·8D² + 8192D) + R·8·64³]` or 0.654 / 42.597 billion FLOPs per
main decision. Charge other repeated attention, padding (e.g. 55 to 64
physical features), scale scans, packing, nonlinear functions, reductions
and the update separately. Do not count the same replay twice.

**Can XL sustain 10,000 training positions/s?** That's the target, not
evidence. Pilot is for a short system sanity check, not a full training
run. At 1,024 real XL decisions per update without accumulation, the
budget averages `1024/10000` seconds = **102.4 ms per complete update**.
The 128-ply sampled mix alone requires `101.96068096 × 10⁹ × 10000` ≈
**1.02 PFLOP/s** (quadrillion useful FLOPs/s), before replay and overhead. A peak
four-bit rate cannot establish feasibility.

At sustained rate r including updates on one single-GPU node, a pass
over 100 million decisions costs `100000000/(3600r)` node-hours:
**2.78 node-hours at the target**, plus any overhead outside r. That's
conditional arithmetic, not a dataset count or a training-time forecast.

## Physical batches

```text
[ready games] --> [board rows together] --> [saved states or replay]
                        |                            |
                  [real targets]             [peak live bytes]
```

**What is a batch here?** B real decision positions (roots) sharing
one physical board projection of 64B rows. Neither queue depth nor
padded slots count. Four successive groups of 256 do not give XL the
parallelism of 1,024, even if gradients feed one update. Training on 64
whole 128-ply games gives 8,192 roots. Two 512-ply games already give
1,024: targets from the same game can be correlated. Keep both
seats, shuffle intact games, group by length and requested exit, drain
partial batches and track fill, launched rows and games. Dropping long
games to improve utilization changes the task. Serving needs B different
ready games, and waiting for them costs latency.

The target is one full NVIDIA [RTX PRO 6000 Blackwell Server Edition](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/),
not a partition or an SXM accelerator. The advertised 96 GB GDDR7 and
1,597 GB/s are not measured free memory or bandwidth. The card has
[compute capability 12.0](https://developer.nvidia.com/cuda-gpus), called SM120 here. GB is decimal;
KiB, MiB and GiB use powers of 1024. Budget against observed free bytes,
not 96 GiB. Even 96 billion bytes is only 89.4 GiB.

### What lives at once

```text
[model] + [saves] + [temporary work] + [history] + [slack]
```

**Why save less?** Reading and writing activations can cost more than
recomputing them. One unit U is a board of 64D bfloat16 (BF16, two-byte)
values = 32 / 128 KiB. All D/64 head maps of 64² entries together cost
the same. Single precision (FP32) costs twice that.

- Main has N = 9 / 39, v = 3 / 4. Full training saves per block:
  input, middle residual, QKV, attention output, FP32 pre-activation z and
  FP32 probabilities = `1+1+3+1+4+2 = 12U`, plus 64 FP32 inverse RMS values
  for FF (256 bytes). Compared with 10U using BF16 z, the extra 2U alone
  adds 4.5 / 9.75 GiB over N calls at full B. Rebuild normalized inputs and FF
  activation. Across banks save each one's own updates: BF16 map states,
  centered probabilities and first transport products, plus FP32 tanh
  including initialization: `(v+1)+2v+2(v+1) = 5v+3` units.
- Allow 32U more: up to 8 for raw preparation, visit exits and final
  block output plus normalized root and spatial skip (`v+4`), 6 for input
  and history paths and 18 shared across reverse work, packs, reductions
  and decoder. Assumes one event per target, no full cross-score array,
  and reuse after last read. Replay instead keeps block inputs and BF16
  map states and allows 16U extra to rebuild one interior and map path.
  Reproduce casts and random draws; rounded states are not invertible.
- Serving allows 16U (4 state/root, 3 QKV, 1 maps, 8 reusable scratch).
  Two caches, temporal and cross, each store a rotated key and plain value
  in BF16: `2·2·2HL` bytes per game at allocated length L. Grow by pages
  without trimming. Undo invalidates the suffix; changed weights or
  encoding invalidate everything. No detached training cache.

| Main working budget per root | Pilot B → GiB | XL B → GiB |
|---|---:|---:|
| Full `(12N+5v+3+32)U + 256N` bytes | 8,192 → 39.518 | 1,024 → 65.385 |
| Replay `(N+v+1+48)U` | 32,768 → 61 | 4,096 → 46 |
| Serve `16U+8HL`, L = 128 | 65,536 → 40 | 16,384 → 36 |
| Serve, L = 512 | 65,536 → 64 | 16,384 → 48 |

Doubling XL full B alone breaks capacity at **130.77 GiB**.
Pilot at L = 512 needs 512 KiB of scratch
and states plus 512 KiB of caches per game. Even one write and one read
of just the explicit full saves at the first training sizes cost
`2B((12N+5v+3)U + 256N)` = 63.04 / 122.77 GiB logically. At rated bandwidth
if all went to device memory, that's 42.4 / 82.5 ms, concerning against the XL
budget. Not a lower bound on elapsed time: caches, extra reads and
compute overlap all matter.

**Add model storage.** For n = 5 / 15 distinct board blocks, Muon updates
`8nD²+10H²+2DH` = 2,850,816 / 127,008,768 hidden weights including
history and cross. Each costs 14 bytes: BF16 working copy plus FP32 master,
gradient and momentum. AdamW's two moments bring the remaining 158,724 /
603,408 parameters to 18 bytes each. Total 0.040 / 1.666 GiB. Two packed
orientations of eligible weights add `2·8(n−2)D²·9/16` bytes = 1.6875 /
117 MiB before outer factors and alignment. This training allowance is
conservative for a frozen player that needs no optimizer.

Proposed extra slack: 8 GiB for device context, fragmentation, queues,
recorded graphs and partial sums. Proposed ceiling: 90% of observed
available memory **before** model allocation. XL full thus needs about
75.16 GiB including slack, not 65.385. No fit is proven. Each allocation,
coexisting graph buffers, page churn, sparse targets, split reductions
and update workspace after reverse must fit actual peaks. An overrun
invalidates the budget, not the definition of B.

### Other limits

```text
[host records] --> [transfer] --> [indexed pages] --> [board grid]
```

**Can an array fit and still fail?** At both serving probes a joined QKV
has `3·64BD` = 3,221,225,472 elements (6 GiB). At L = 512 even **one**
key bank has BHL = 2³² / 2³¹ elements (8 / 4 GiB). CubeCL v0.12.0-pre.3
[AddressType](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-ir/src/address.rs) selects by element count with a separate signed
rule. Neither checks every byte product. Across 511–513 slots, wide
base addresses, offsets, row strides, descriptor and allocator page limits
matter. Even a grid axis of 65,536 exceeds y or z (65,535; x allows
2³¹−1, [CUDA 13.5 Table 33](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)). Flattened grids with checked local
views or proven 64-bit addressing could preserve the physical batch.

An [example host, G7e.2xlarge](https://aws.amazon.com/ec2/instance-types/g7e/) has eight virtual CPUs and 64 GiB
of system memory (Product Details), less than the card. The [CubeCL pinned pool](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-cuda/src/compute/stream.rs#L150-L161)
assumes ample host memory. Bound resident and page-locked bytes
separately. Two reusable staging slots could carry
legally replayed records: 32 bytes for a four-bit piece ID per square,
4 for game base and 4 for target and color. At 8,192 roots that's 320 KiB
before worklists versus 55 MiB for `8192·64·55` dense BF16 features.
Gather recent boards within the game; only the **previous** label can
supply a move event. Stable device slots and short move replies for
independent legality checks avoid copying histories and all scores back.
Charge feed gaps, transfers and queue wait; overlap needs evidence and
safe buffer lifetimes.

## Native precision

```text
[wide values] --> [scaled codes] --> [native product] --> [wide sum]
```

**Which four-bit work is fixed?** Native NVIDIA FP4 (NVFP4) from the
first training step on hidden board Q,K,V, attention output and FF up/down
projections. Exclude the spatial block and **only the last** finishing
block, not XL's whole finish. Require all three products: forward, input
gradient and weight gradient. That covers 3 of 5 / 13 of 15 fast calls,
7 of 9 / 37 of 39 main calls. Eligible main forward work is
`(N−2)·64·8D²/F` ≈ 68.9% / 93.0% at T = 128, not a time share.

Feature input, temporal and cross paths, policy output, attention itself
and map products stay wider: BF16 operands, FP32 accumulators. Scores,
reductions, normalization statistics, nonlinear evaluation and gradient
merges use FP32. The backward products approximate the [smooth derivatives](player.md#where-feedback-goes),
not derivatives of discrete rounding. Wide references are checks, not a
wide training start. Frozen inference has no backward or update; a claim
about deployed moves must name and check its actual forward precision.

### Three directions

```text
[X and W] --> [output]       [G and transposed W] --> [input gradient]
[rotated transposes of G and X] --------------------> [weight gradient]
```

**Why not transpose the codes?** Scaling follows the summation axis.
For inputs X and weight rows W, `Y = XWᵀ` (ᵀ means transpose). Incoming
gradient G with respect to Y gives input and weight gradients `dX = GW`
and `dW = GᵀX`. Store each product's two row sets contiguous along their
common length K. Their widths are input channels, output channels and
64B respectively. Pack from BF16 working values each way, never from a
previous quantization.

This proposal adapts [NVIDIA v2 §§2,4 and Appendix B](https://arxiv.org/html/2509.25149v2). Each four-bit
value has a sign, two exponent bits and one fraction bit (E2M1). A local
scale uses an eight-bit float with four exponent and three fraction bits
(E4M3). Share a weight scale on a 16×16 square, repeated for 16 vectors
in either orientation. Reuse weights until update. Activations X and
gradients G get separate scales per 1×16 along the current K. Only dW
rotates both transposes on the right by the same fixed signed 16-row
Hadamard blocks (orthogonal sums and differences divided by four).
This can spread outliers without crossing boards; the rotations cancel
before rounding. Take maxima **after** any rotation.

The outer FP32 factor g is per logical weight matrix, but per decision
and direction for X and G. A maximum over other roots could change an
earlier prediction when only the future changes, despite a causal mask.
Reject nonfinite inputs and transforms before reduction. Use
`g = 2688 / max magnitude` (1 if all zero; guard tiny denominators before division to cap at maximum finite).
Local scale s is `min(448, local maximum magnitude · g / 6)` rounded to
nearest even E4M3. Zero scale means zero codes. Otherwise clamp `(x·g)/s`
to ±6, without precomputing g/s. Decode code q as `q·s/g`. Count underflows and
clipping. Example: outer maximum 448, local 17,
g = 6, s = 16; 6.375 clips even with stochastic rounding.

Round X and W to nearest even. In both G packs, between magnitudes
0, ½, 1, 1½, 2, 3, 4, 6, choose the higher neighbor with probability
equal to fractional distance from the lower. Restore sign. Key draws by
seed, step, sample occurrence, matrix, visit, direction and logical element,
not thread order. Replay needs the same draws.

**Outer factors stay separate.** For two constant rows of 64 values
2⁻⁶⁶, both g values are `2688·2⁶⁶`, s = 448 and q = 6. Multiplying the
two reciprocals first gives less than 2⁻¹⁵⁰ and rounds to zero in FP32,
yet the decoded dot is `64·2⁻¹³² = 2⁻¹²⁶`. Apply each reciprocal to the
FP32 subtotal in turn before any cast or skip addition. Reassociation or
flushing tiny values can break this; extreme ratios may need rescaling
by exponent. In dW even the place of the subtotal matters (see
[the long sum](#the-long-sum)).

### What accuracy comparisons show

```text
[training format] --> [loss]      [evaluation format] --> [task score]
```

**Does this preserve accuracy?** Some language results are close, not
proof of equivalence or chess strength.

- [NVIDIA, February 2026, setup and Table 1](https://developer.nvidia.com/blog/using-nvfp4-low-precision-model-training-for-higher-throughput-without-losing-accuracy/): Llama 3 8B,
  one trillion tokens from the DCLM dataset, B200 GPUs (count not stated in
  setup), final four layers BF16. NVFP4 versus BF16 training gave 45.64%
  versus 45.98% on the MMLU benchmark and 75.59% versus 76.44% on HellaSwag. Both
  evaluated in **BF16**. In the [separate report, Table 2](https://arxiv.org/html/2509.25149v2), the
  12-billion-parameter comparison was against **eight-bit FP8**, not BF16.
- [ResRound v1, Appendix A and Tables 3, 5–6](https://arxiv.org/html/2612.11732v1): four RTX PRO 6000
  Blackwell GPUs for quality, eight for separate full-step timings.
  On the 100-million-parameter proxy (about 1.57 billion tokens), mean
  validation loss over the last 5% and three seeds was 3.53111 with native Transformer
  Engine NVFP4 versus 3.49137 BF16. On Llama 1.24B, 25 billion tokens,
  one run each, unweighted 12-task accuracy averaged 50.75% versus
  51.91%. Validation and inference were BF16. These are the baseline
  rows, not the authors' corrected recipe.
- [What the Loss Curve Misses v1 §3](https://arxiv.org/html/2611.12832v1) instead multiplied quantized
  operands in FP32 on one RTX 4090. Emulation can probe rare failures,
  not validate native instructions or timing.

## What CubeCL supplies

```text
[tile operations] --> [backend filter] --> [instruction] --> [execution proof]
```

**Is the multiply available?** There is a source path, not a demonstrated
player. The design restricts model math, derivatives and updates to CubeCL,
a language and runtime for parallel kernels (GPU functions).
No CubeK, other math framework or handwritten GPU code. NVIDIA CUDA driver and
compiler internals of CubeCL are not another model stack.

The workspace pins **v0.12.0-pre.3**. [Calypso compute](../../crates/calypso-compute/src/lib.rs)
enables `std` and `tile` without default features. `center_score_row`
subtracts the mean over 64 keys for one board query and head. It handles
[fresh scores before map bias](player.md#revising-relationships) and the
[direct gradient contribution](player.md#where-feedback-goes) with the same
FP32 operation. One row is 256 bytes: two passes, then a finite-result check.

**What else compiles?** The private [row kernels](../../crates/calypso-compute/src/rows.rs)
and projections cover one [FF call and its gradients](player.md#where-feedback-goes).
Board rows M = 64B for 1 through 32,768 / 4,096 real roots; time rows M = 1
through 2²¹ / 2¹⁸ real slots. Slice longer histories contiguously, never truncate.
At C = D or H, FF products including gradients cost `24MC²` useful FLOPs.
Use this order and round to nearest even at BF16 boundaries:

1. `ff_norm` takes the actual BF16 skip X₁, saves FP32 inverse RMS a and
   applies FP32 learned gain before rounding. Project C → 2C to FP32 z.
   `ff_gelu` evaluates the Gaussian formula (CubeCL approximates erf) and
   emits BF16 activation. The staged products fit it and its slope with
   polynomials instead (`wide.rs::fitted`). Project 2C → C to FP32.
   `ff_skip` adds X₁ once in FP32 and rounds to BF16 X₂.
2. Keep dX₂ in FP32. `ff_cast` rounds it once for both down gradients.
   `ff_gelu_backward` takes FP32 down dX and the **same z**, emitting BF16
   for both up gradients. The up product's epilogue rounds up dX once to
   BF16; `ff_norm_gain` widens it and uses X₁ and a for both the reverse
   and the gain partials (see step 5 of ordinary attention).
   `ff_add` adds untouched dX₂ to the indirect path in FP32.
   Sum groups and tied calls at fixed weights and gain. Don't divide by visits.

One batch of board rows `BU = 2MC` bytes is 256 / 128 MiB in BF16 at full size;
replay batches quadruple it. Save `4BU` for z and `4M` bytes for a per retained
call. The [full budget](#what-lives-at-once) releases normalized inputs and
activation (`3BU`) after forward and pays to regenerate them identically for
up and down dW. Narrow at producers, not via extra FP32 writes and reads.
Logical bytes per element: skip 8, GELU and cast 6, reverse GELU 10, add 12,
plus status. No partial norm or partial maximum suffices.

**Shared projections.** Use contiguous row-major BF16 bits (`u16`) for X `[M,I]`,
W `[O,I]` and G `[M,O]`; all [three directions](#three-directions) return FP32.
For attention use separate square Q,K,V,O at D or H;
cross Q D→H, K,V H→H and O H→D.

- [Native](../../crates/calypso-compute/src/expansion.rs) only on [eligible boards](#native-precision).
  `ff_scan` then `ff_inputs`, `ff_gradients` or `ff_weights` read unchanged originals.
  Where `ff_norm` only feeds a pack, `ff_norm_packed` normalizes and scans each
  board, then rebuilds the same BF16 values and packs them without storing them.
  Each pack costs 9/16 bytes per value per orientation. Keep both weight layouts
  until update; release other packs after their product. Both G packs use
  Philox4x32-10 (up to seven 23-bit draws per value). Replay seed, step, board
  occurrence, visit 0–3 and matrix ID `6·block + index`: number distinct eligible
  blocks from zero in model order and Q,K,V,O,up,down from zero within each.
  Direction, width and logical position also distinguish draws.
- `ff_factors` supplies two balanced reciprocals per board. `ff_product` applies
  them separately after each full Y or dX dot. For dW, rescale each zero-seeded
  board subtotal **before** adding it. `ff_merge` sums contiguous ranges in order;
  write then read `4·min(B,8)·I·O` bytes of partials (4 / 64 MiB per FF matrix at
  both probes), then release them.
- [Wide](../../crates/calypso-compute/src/wide.rs) for padded features, spatial, last finish,
  time, cross and policy. `ff_wide` takes X,W for forward, G,W for dX or G,X for dW.
  Never set both `dx` and `dw`. Guard tails. For R×N outputs and depth K,
  logical BF16 reads cost `2K(RN/32 + ceil(R/16)·N)` bytes: 12 / 24 GiB per
  board FF projection per direction at full batches, four times that at replay.
  Write `4RN` bytes plus status. This isn't measured device traffic.
  Time Q,K,V and cross K,V each [share one launch](../../crates/calypso-compute/src/grouped.rs) per direction.

**Ordinary attention.** The [read kernels](../../crates/calypso-compute/src/attention.rs)
cover time and cross reads. Board blocks use [flash board attention](#flash-board-attention).
Bind the shared projections above in [player order](player.md#one-decision).
Use contiguous `[row,head,64]` views so joining heads needs no copy.

1. `ff_norm` once per source, then separate Q,K,V. For cross, take Q from
   spatial output and K,V once from completed time output with its own norm.
   In [position](../../crates/calypso-compute/src/position.rs), `attn_tag` adds
   the absolute square tag to cross Q. Then `attn_rotate` turns time and cross
   Q,K in FP32 at their game-relative slots (all squares at decision time).
   Use time layout starting at zero for the full K bank. Never rotate V
   or board projections.
   Round Q,K,V with `ff_cast` only after positioning.
2. `attn_dot` forms raw QKᵀ. `attn_history` divides by eight and
   normalizes visible scores in place to FP32 A. `attn_read` with A,V gives Y. Round joined Y for O, then
   `ff_skip` adds the projection to the original input (spatial for cross).
3. Keep direct FP32 feedback and cast a copy for both O gradients. Cast O's
   input gradient to BF16 dY. Replay A from saved Q,K. `attn_dot` on dY,V
   gives Z. `attn_backward` uses FP32 A and Z for the [row correction](#one-slot-versus-many-queries),
   replacing Z with dS.
4. `attn_read` takes dS,K for dQ. `attn_keys` takes A,dY for dV and dS,Q
   for dK. Both round coefficients to BF16 for products with FP32 sums;
   set `scaled` only for dQ,dK to divide the new subtotal by eight.
   Start key and displacement totals at zero. Add in order across query
   groups at fixed weights, including every later reader in the same game.
5. Undo Q,K rotations (`inverse`), K only after all contributions. Gather
   cross tag gradients with `attn_tags` from unrotated FP32 dQ.
   Cast dQ,dK,dV to BF16 for projection gradients. The D-wide input
   gradients (board Q,K,V and cross Q) round once to BF16 in their product's
   epilogue; H-wide ones (time Q,K,V, cross K,V) stay FP32. `ff_add` combines
   input gradients per source, widened, as ((Q + K) + V) in FP32 before the
   reverse on the original input and saved inverse RMS. With a gain gradient,
   `ff_norm_gain` does both in one read: of 512 cubes, cube l reverses rows
   l, l + 512, ... with `ff_norm_backward`'s row math, so dX and its BF16
   copy are unchanged, and sums its rows' gain products in row order. It
   loads four rows before one shared exchange of their row sums.
   `ff_gain_total` folds the 512 lane sums in a fixed order. Without a gain
   gradient, `ff_norm_backward` takes one row per cube.
   Add direct feedback once. Sum shared gradients in FP32 and finish cross
   history feedback before [reversing time once](player.md#where-feedback-goes).

**Flash board attention.** Board blocks never store scores. In [square](../../crates/calypso-compute/src/attention/square.rs)
one cube of 128 units owns one head of ceil(boards/16) strided boards.
Q, K, V and dY panels land in shared memory padded to 72 BF16 per row.

- `attn_square`: S = QKᵀ/8 + displacement in FP32 MMA sums, row softmax in
  registers, then P (BF16) times V. Writes BF16 Y directly.
- `attn_square_backward`: replays S and P, Z = dY Vᵀ, dS = P(Z − rowsum(PZ))
  in FP32. P and dS pass to the products as BF16. Writes BF16 dQ, dK, dV
  for the projection gradients and the cube's in-order board sum of FP32 dS
  as one stripe of parts; `attn_shift` adds stripes, then squares.
- `attn_square_map` and `attn_square_map_backward` serve use blocks: the
  active bank's heads add half the map to S before softmax. Forward also
  writes that bank of the map compact `[board,query,bank head,key]`, since
  later routes overwrite the map in place; backward replays from the copy and
  writes the bank's FP32 dS in the same layout for `write_backward`.
- `attn_square_route` and `attn_square_route_backward` do the same for
  routes. Forward also writes the bank's fresh centered scores (before the
  bias) and probabilities, compact, for `write` and `transport`. Backward
  adds transport's compact X to Z before the row correction, writes dS,
  then adds the direct score feedback GC before the products and stripes.
  `map_backward` then updates H from that dS. On attempts that log `qk_max`,
  forward of both kernels also writes each cube's largest |Q·K|/8 before
  the shift; other launches compile without it.
- `attn_square_prepare` and `attn_square_prepare_backward` serve the last
  prepare block. Forward also writes the BF16 map tanh(center(S)) for every
  head. Backward replays S and adds center(H(1 − tanh²)) to dS after the row
  correction, so neither FP32 scores nor tanh are saved.
- Every flash kernel also scans the BF16 tiles it stores for the packs that
  read them: Y forward, dQ, dK and dV backward, each plain and rotated, as
  `ff_scan` would. The rotation's three lane stages run as XOR shuffles
  within a plane, the last within the thread. Each cube leaves one part
  per board and head; `ff_settle_parts` then settles each board.
- Status is one count per cube from an FP32 probe (`x·0` is zero only for
  finite x) over scores, sums, outputs and parts.

**How much scratch?** Take b consecutive decisions at a time without
shrinking the physical projections. For h heads and R questions per decision,
store `[b,R,h,P]` scores with keys contiguous. Board layout is one `u32` h,
R = P = 64, with matching local Q,K,V. Time and cross use M packed slots
within the limits above, including starts. Bind `u32` layout
`[h,R,first,b,(start,end) per slot]` with exclusive game ends, R = 1 or 64
respectively. Q covers slots `[first,first+b)`. Keep all M keys and values.
P is the longest visible prefix in this group. Read only from game start
through the query slot inclusive.
Require `bRhP ≤ 2²⁵` scores (128 MiB FP32); smaller groups cost more launches and scans of all M keys.

Each visible pair per head costs 64 multiply-adds per product: two products
forward and five backward including score replay. Count `64BD` pairs per
board call, `(H/64)·Σ T(T+1)/2` for time over games of T slots, 64 times
that for cross. At [full batches](#what-lives-at-once) with M = B, saved
BF16 board Q,K,V,Y cost 4BU (1,024 / 512 MiB). Instead of retaining FP32 A
per call, two temporary FP32 arrays for A and Z cost another 4BU for a full
board group, at most 128 MiB each for history. Cross dK,dV together add 8 / 2 MiB.
These aren't peaks: budget casts, status, projections and other live paths too.

Run `nix develop -c cargo test --locked -p calypso-compute --lib`.
The two-row host check supplies known product, transcendental and BF16
boundaries; it doesn't execute the block.
For PTX run the stable [driverless build and offline repeat](../../AGENTS.md#development-environment).
Require the `lowers_*_to_sm120` tests for scores, packs, products, wide, GELU and
rows. Match logged cases, entries and shared bytes to `share/`. The FF check
emitted PTX 8.7 for `sm_120a`: `center_scores.ptx` and 33 `ff_*.ptx` (12 scan,
packing, factors, merge and totals; seven native and six wide products; eight
row kernels). These are representative shapes, not every specialization.
Trace scaled 16×8×64 and BF16 16×8×16 products to FP32 stores, reductions,
barriers and rounding. Verify rescaling order and shared offsets against reserved
bytes. With inputs resident this local build took 301 s
(four cores requested); its offline rebuild matched. The earlier expansion-only
build took 272 s with a 3.8 GiB sampled drop in free space.

The combined build and offline repeat matched on all 47 PTX files:
the same 34 plus 13 `attn_*.ptx` (three score and probability, four
position, six read and reverse).
Both sizes use the same attention bodies with runtime widths and no shared
memory. Check `lowers_*_to_sm120` for these too, including both scaling and
rotation variants. Host cases check visible prefixes, shifts, rotations,
reader ranges and FP32 feedback, not device products. The linked suite
passed 27 tests and ignored five. The [attention trial](../../crates/calypso-compute/src/attention/live_tests.rs)
would check synthetic Pilot board feedback, cross tags, rotations, hidden
keys and accumulated value gradients, not a full block or XL execution.

The Pilot check now compiles every specialization used by scoring and
training, including both directions of feedback, all map and policy kernels,
and each optimizer shape. Match every logged entry to a nonempty PTX file in
`share/`. Keep the original `center_scores.ptx` name. Recheck the set when a
launch changes: the earlier sample missed a slice copy that failed LLVM
verification in both `prepare` and `route`.

In the PTX for `center_scores`,
each thread guards a complete row, sums 64 keys in order, scales by 1/64 and subtracts
in FP32. Adjacent threads start 256 bytes apart. PTX isn't execution evidence.
The `chess-wm` application does not launch these kernels.

**Pilot forward.** The optional [score command](../../README.md#pilot-scoring)
uses [the Pilot dispatcher](../../crates/calypso-compute/src/pilot.rs) on up to
8,192 decisions per batch. It initializes one FP32 slab with Philox seed zero,
unit gains, zero shifts and uniform draws within ±√(3/input width) for
projections and ±0.02 for embeddings. A single cast covers hidden and policy
matrices; only the working feature matrix and inputs pad 55 columns to 64.
The [paired maps](player.md#revising-relationships) use fresh centered scores
for the write and biased scores for the read. The entire raw move row shares
one normalization. After checking writes and all folded status fields,
the host sums per-decision FP32 losses in FP64 for reporting only. The XL
run also sums them per difficulty pool, with no extra read. One
checked status request can still entail multiple device copies. The ignored
`pilot::live_tests::forward` probes both exits, map transport and extreme
scores; it does not establish throughput, fit or learning.

**Pilot training.** The [two runs](../../README.md#pilot-training) use one
Philox draw per update (seed zero; separate keys for initialization, exit
and gradients). One third of draws select one visit, the rest three.
An XL run draws its depth from 1 to 4 visits by its `depths=` weights.
Reverse the full history and [every visit](player.md#where-feedback-goes).
Sum the tied calls in reverse order before computing one global norm and
clipping at 1. The [update](../../crates/calypso-compute/src/pilot/update.rs)
batches 40 hidden matrices by six shapes for Muon (rate 0.01) and runs one
AdamW pass (0.001) over all other weights. Each of Muon's five
Newton-Schulz steps forms its three products on tensor cores from BF16
operands with FP32 sums, one launch per shape, and rounds X to BF16
between steps, as [Muon's reference iteration](https://kellerjordan.github.io/posts/muon/) does. Neither uses weight decay.
The shapes share one write check at the end of the update, not one each.
Each shape writes only its own weights, so no write lands twice. The cost is
peak memory: the Newton-Schulz scratch of every shape (six in Pilot, eight
in XL) stays live until that check.
Rebuild working weights and packs before checking the complete update.
The [checkpoint](../../crates/calypso-compute/src/pilot/checkpoint.rs)
uses a 24-byte header and 24,711,216 bytes of FP32 masters and optimizer
state, not packed copies. Resume uses the next update number.

At 8,192 main-depth decisions, budget 55 GiB of device payload for this
implementation, distinct from the earlier design estimate: 27 GiB for nine
board saves, 5.75 GiB for map saves, up to 5.75 GiB for other saves and
model storage, and 16 GiB for temporary work plus rounding up. Keep 8 GiB
extra and stay within 90% of measured free memory. Measure actual peaks,
including allocator and pinned host memory. Neither the estimate nor the
synthetic `pilot::live_tests::step` proves fit, restart or learning.

**XL in the same dispatcher.** The [larger layout](player.md#two-sizes)
uses 127,617,296 weights. The last of three preparation blocks seeds
all sixteen maps. Each visit runs four pairs in order, each using
only its own four-head bank. Of three finishing blocks only the last is
wide. Native projections use matrix IDs 0–77 and tied visit codes 0–3;
Pilot retains 0–17 and 1–3. Sum XL's four main-depth gradients in FP32
as `((fourth + third) + second) + first`. The 100 hidden matrices now
span eight shapes because the time FF no longer matches cross attention.
FP32 masters and optimizer state take 1,023,372,480 bytes. The same ignored
forward and step tests include XL, not a measured training run.

**What would the ignored GPU tests prove?** After the separate score check,
the [expansion trials](../../crates/calypso-compute/src/expansion/live_tests.rs)
use two synthetic boards at a time, Pilot before XL. An asymmetric exact case
checks every code and scale in all six layouts, Y, dX, both dW partials and
their sum. One seeded input per size checks those products against FP64 dots
of the device's own decoded packs. `check_dots` sets the FP32 error bound
from sum length and absolute products. Both cases check invalid counts.
Require the `mxf4nvf4` instructions in each product's `sm_120a` PTX, successful
driver JIT and matching results on the verified card. A pass covers only
these cases, not quantization accuracy on games or throughput.

`feedforward_on_sm120` applies the same checks to the Pilot native down
projection (512 → 256). Then it runs the two-row Pilot time case end to end:
128 → 256 → 128 with opposite signs, a nonuniform gain and sparse weights.
It checks the BF16 boundaries, FP32 products, both weight gradients, gain
and input feedback, including the unrounded direct path. Each stage has
separate status. See the [approved-device procedure](../../AGENTS.md#development-environment).

Before launch the application must validate exclusive contiguous FP32 scratch
`[B,h,64,64]`: B > 0 roots, h = 4 / 16 heads initially or four on a route.
Copy S (with displacement, no map bias) for SC or map feedback G for GC; keep both originals.
Check device limits, exact U32 scalar count and wide byte and grid products:
`B·h × 1 × 1` cubes of 64 threads. Serving with all heads can reach 2³⁰ scalars, 2³² bytes.

For FF check exact lengths, eligibility, direction flags, draw IDs, aligned
disjoint buffers, shared memory and flattened x grids. Checked indexing alone
isn't validation: up to 2³⁰ elements need 2³² FP32 bytes. No fallback.
Keep each stage's status until confirmed. One `u32` invalid count per:

- 128-thread row cube (one row for either norm, one channel for gain,
  otherwise 128 elements); check square overflow before taking a reciprocal;
- native scan (board or matrix), native product or merge plane, or wide
  16×32 output tile. Packing records underflow and clipping separately in
  two contiguous fields, one entry per warp in each.

Fold with `ff_totals` (one field, two for packing; ≤2³⁰ events per field).
Reject all dependents on any invalid count, failed stage or missing status.
A zero placeholder can hide a failed partial in a finite sum.

For attention validate exact aligned, disjoint views, whole games
packed from zero with matching bounds at each slot, nonempty prefixes,
ordered coverage of every query exactly once and absolute
square indices (reflect only ranks for Black). Check wide byte products and
capacity: up to 2²⁹ elements or 2 GiB per FP32 view. Launch `ceil(owners/64)`
cubes along x, each with 64 threads. Supply one fresh `u32` failure word per owner: one
query-head row for dots, normalization and softmax reverse, one pair for
rotation, otherwise one output scalar. Fold and check before reuse as above.
Stop on leakage, lost feedback, wrong precision or missing evidence.

The app must own the client and order work across threads. Before acceptance or reuse,
read or `sync_buffers` outputs and mutated state; reject failed or nonfinite batches.
Stop input, drain, join under one deadline, release and verify runners stopped even on failure.

Before production use, model and hardware owners must verify driver JIT
(API ≥12080), both paths on exact cases including tails and boundary impulses,
and batch rejection. Trace application dispatch and executed instructions
for FP32 centering and eligible NVFP4 forward, dX and dW separately.
Measure memory and unprofiled time at scale. Pilot is a sanity check only.

CubeCL’s [features](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl/Cargo.toml#L20-L73) include `cuda`,
`tile` (includes the standard library) and `persistence`. The
[exports](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl/src/lib.rs#L79-L95) include `cubecl::tile`. [Tile::mm and mma](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-tile/src/ops/matmul/base.rs)
start and accumulate products **inside** a kernel, not a ready-made host
scheduler for general matrix multiplication. The [upstream comparison](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/README.md#L265-L274)
places ready-made kernels in CubeK. Stable 0.11.4 has [no tile feature](https://github.com/tracel-ai/cubecl/blob/v0.11.4/crates/cubecl/Cargo.toml)
and [its LLVM path clears scaled instructions](https://github.com/tracel-ai/cubecl/blob/v0.11.4/crates/cubecl-llvm/src/shared/lowered_features.rs#L120-L137).

The candidate [CUDA compiler](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-cuda/src/compiler.rs#L11-L32) uses the LLVM compiler
backend by default unless C++ is selected.
[SmArch](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-ir/src/nvidia.rs#L35-L65) targets `sm_120a` here.
Check [device features after filtering](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-cuda/src/runtime.rs#L442-L453): the
[manual tables](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-cpp/src/cuda/mma/manual.rs) and [LLVM filter](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-llvm/src/shared/lowered_features.rs#L139-L193) admit a
16×8×16 BF16 matrix multiply-accumulate (MMA) and a scaled **16×8×64**
MMA, both into FP32. The latter needs paired E2M1 on both sides, four
nonnegative E4M3 scales per row per 64. Larger tiles still need this exact
instruction shape, `Instruction::Mma` with `MmaOperands::BlockScaled`
([selection](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-tile/src/ops/matmul/instruction.rs#L434-L440), [exact shape](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-tile/src/ops/matmul/instruction.rs#L674-L714),
[lowering](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-llvm/src/nvptx/matrix.rs#L625-L689)).

[Block-scaled tests](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-tile/tests/tile/block_scaled.rs#L285-L386) illustrate low bits first, eight
codes per 32-bit word and four separate scale bytes per scale word:
logical width K for values, K/64 words for scales. That's 9 bytes per
16 values before outer factors. It does not settle rounding: the tile
[block_scale](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-tile/src/stage/transport/quantize.rs#L316-L336) rounds **up**. A supported type or a test
that can skip isn't proof. Each direction needs nonzero asymmetric answers
from the native product, not unpacking into BF16. Missing native support
blocks the claim.

### XL rates and batches

```text
[whole games] -> [passes at fixed weights] -> [one clip] -> [one update]
```

**How much does each move count?** Draw one exit per update. Divide the
policy feedback by the real move count of the **whole update**, sum the
pass gradients in FP32 in order, then clip the global norm at 1. Pick the
smallest of 8,192, 16,384 and 32,768 moves per update projected to keep
optimizer time at or below 10% of training time. If none qualifies, report
the miss and use 32,768. Fix that limit and the measured physical pass limit
for the [run](../../README.md#xl-run). Do not ramp either one.

Use each peak below times the chosen multiplier times one
[schedule factor](../../crates/calypso-compute/src/pilot/run.rs). Compare
0.5, 1 and 2 on the same first-stage prefix using held-out loss; discard
probe weights. Count real moves through the current update, including
skips. Warm up linearly from zero to 1 over 2²¹ moves, so an
8,192-move first update gets 1/256. Stay at 1 after warmup, without
resetting when pool weights change. Only a separate evaluation copy cools down. For
its `D` applied updates multiply the factor by `(D−k)/D`, where `k` starts
at zero and counts only updates applied since the copied save. The first
step uses the full factor; the last uses `1/D`, never zero. This separates
steady training from a short final decay as in
[MiniCPM Eq. 1](https://arxiv.org/pdf/2404.06395) and
[Hägele et al. §3](https://arxiv.org/pdf/2405.18392). The warmup length and
the proposed 2,000-step linear decay are choices for this run, not measured
optima.

For [Muon](player.md#where-feedback-goes) let `r = outputs/inputs` and
`b` be the longer side. Transfer each corresponding Pilot rate as
`0.01 √((r_XL/r_Pilot)(b_Pilot/b_XL))` before the `0.2√b` gain
([width transfer, Table 1 and Appendix G](https://arxiv.org/pdf/2512.05620),
[Moonlight Eq. 4](https://arxiv.org/pdf/2502.16982)). This gives 0.005 on
boards, 0.01/√2 on time and cross K,V,O, and 0.005/√2 on cross Q.
Multiply old weights by `1 − 0.01η` for scheduled rate η, before gain.
AdamW uses no decay: keep 0.001 except for the move projection, where
quadrupling input width gives 0.00025 by the inverse-width rule
([Table 3](https://arxiv.org/pdf/2203.03466)). These transfers from text
models are hypotheses for chess. Sources checked 2026-12-14.

**How many moves fit in one pass?** On one RTX PRO 6000 (2026-12-14,
`pilot::live_tests::xl_update_timing` and its 2,048 and 4,096 twins, one
synthetic pass per update on the training path), times are means of ten
updates after two warm-ups; fast passes use one visit, main passes four.
The last column projects 8,192 moves per update as 8,192/roots passes plus
one update. Memory is CubeCL's pool after the last update, not a peak.

```text
 roots  ms/update  fast pass  main pass  update  moves/s  8,192/update  in use / reserved
 1,024      827.6      372.4      873.1   154.8    1,237         1,479  1.33 / 67.1 GiB
 2,048  out of device memory in the first update (95.6 GiB card)
 4,096  not run: it needs more memory than 2,048
```

**What do the stability logs cost?** Timed in one process on one RTX PRO
6000 (2026-12-15), with each of the [run's](../../README.md#xl-run) logs
switched on and off update by update at 1,024 roots, the median of eight
updates per case: `log_z`, the norm split and the one gain read each moved a
pass or an update by less than 0.1%, within the noise. A separate kernel
that re-read each middle block's BF16 Q and K for `qk_max` added 0.6% to a
one-visit pass and 0.95% to a four-visit pass. The middle attention kernels
now keep that peak from the scores they already form, on every eighth
attempt only: all five logs together then measure +0.06% or less. Separate
processes differed by up to 3.5% on the same code, so an earlier
cross-session estimate of 3.1% per pass was mostly that difference; compare
such costs in one process.

**What does held-out scoring cost?** Five first-stage cells of 512 games
took 119.5 s at main depth on the same card (2026-12-14), about 47 ms per
game. The [run](../../README.md#xl-run) scores the same 1,472 games at
four visits and at one; by the forward MACs above (about 0.9 + d visits
per game at depth d) that costs as much as 2,048 games at four visits:
about 96 s, under 3% of an hour for any cell count. Checking the first
eight games of each cell for illegal choices at both depths adds an
estimated 0.7 s per cell: eight games at the rate above plus reading back
about 50 MB of raw scores per depth.

## Mixed execution

```text
[warp scores] --> [lane arithmetic] --> [shared reductions] --> [warp read]
```

**Can ordinary threads help the matrix units?** Yes, but not by leaving
an instruction halfway through. A tile is a rectangle of work, not an
instruction. On [CubeCL's CUDA target](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/README.md#L48-L56) a cube is a thread
block; a plane is a warp of 32 lanes. Single-instruction multiple-thread execution (SIMT)
lets lanes work on their own values. All must participate in the same
warp MMA. Mask invalid data, not participants. See [CUDA 13.5 §1.2.2.2](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)
and [NVIDIA PTX instruction specification 9.5 §§9.7.16.5.8, 9.7.16.5.14](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html).

One possible ordinary board head uses one cube with four planes, each
owning 16 query rows and all 64 keys. A 16×64 result takes eight 8-column
pieces and four depth steps per piece: 32 BF16 MMAs for scores and 32 for
the value read, 32 FP32 cells per lane per full result.

**Lane 5** in the manual 16×8×16 instruction owns columns 2,3 on rows
1,9 (zero-based). In general lane `4g+t` holds columns `2t,2t+1` on rows
g and g+8 (PTX Figure 86; [element_positions](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-ir/src/nvidia.rs#L66-L111)).
Across eight pieces it has 16 cells on each row. Combine locally per row,
then exchange within each quartet with exclusive-or masks 1 and 2 on lane IDs
([reduce_across_units](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-tile/src/tile/kind/plane/mma/base.rs#L709-L746)). Whole [plane_sum or plane_max](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-core/src/frontend/plane.rs)
would mix queries. Conversely, after laying one row across 32 lanes with
two keys each, a whole-plane reduction makes sense.

Do not assume the same access to vendor fragments, the pieces held in
registers. CUDA [target properties](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-cuda/src/runtime.rs#L528-L543) inherit
[hidden positions](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-ir/src/runtime_properties.rs#L74-L81) for `Instruction::Cmma`
([hides_cell_positions](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-tile/src/ops/matmul/instruction.rs#L58-L71)). A [drain](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-tile/src/tile/accumulator/base.rs#L271-L279) writes cells
to matching memory. Direct reuse as a left operand instead needs
[compatible manual fragments](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-tile/src/ops/matmul/instruction.rs#L562-L605). [Tile::reduce_dimension](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-tile/src/ops/reduce/base.rs) needs
vector divisibility and rejects hardware-fragment destinations. `Tile::dot`
needs matching spaces and widths and repeats work across participating
units; it is not a free collective reduction.

### One slot versus many queries

```text
[one new event] --> [time query] --> [cross keys and values]
                                              |
[all squares] -----------------------> [simultaneous reads]
```

**When might ordinary lane arithmetic win?** On a frozen append one
temporal query fills just 1/16 of a naive 16-row tile. Other games have
different keys. Contiguous lane dot products could avoid wasted rows.
Cross-attention at the same time instead shares a different key bank
among 64 queries. Per head, q queries do `4q·64L` useful FLOPs against
`4·64L` bytes for one BF16 read of K and V. That's **1 versus 64 FLOPs
per key/value byte**, ignoring queries, outputs and extra reads. This
choice concerns wide attention, not eligible dense projections.

Training can group 32 temporal queries per game/head tile or all 64
cross queries per root/head. Only time is causal. Exclude other games,
future slots and padding **before** row maxima, skipping empty tiles.
For streamed keys, combine exponential sums and weighted values by
rescaling both to the common larger maximum. Row log sums allow recovery
of probabilities A from scores without a full stored cross matrix.

Adapting [FlashAttention-2 v1 §§3.1–3.3](https://arxiv.org/html/2307.08691v1), a query owner can finish
dQ; a key owner gathers dK and dV over **all** later or same-time readers,
including every corresponding square. With T = 128 and the full-save
batches, cross-attention offers `BH/64` = 16,384 / 4,096 query cubes but
only `BH/(64·32)` = 512 / 128 cubes owning 32 keys each. Early keys
have the most readers.
Splitting heavy keys over disjoint root groups buys concurrency but costs
ordered FP32 merges. Two 32×64 FP32 partials alone cost 16 KiB per owner.

For attention output Y the ordinary probability gradient is `Z = dY Vᵀ`
(d denotes a loss gradient).
Softmax normalizes exponentials into probabilities. Its reverse subtracts the row sum of `A ⊙ Z` from Z and multiplies by A
(⊙ means entrywise). Dotting dY with stored Y is only approximate: equal
probabilities on 1 and 1+2⁻⁷ give mean 1+2⁻⁸, rounded to BF16 1. A unit
gradient then subtracts the wrong mean. With saved A, four products give
Z, dQ, dK and dV. Joint reverse reconstructing scores costs five. Separate
query and key walks repeating scores and Z cost seven given row corrections;
a fresh correction sweep adds two more.

Finish cross-slot sums before reversing the shared projection and temporal
path. For games longer than B, contiguous groups of roots may share the
complete timeline at unchanged weights. Accumulate slot and parameter
gradients across groups, reverse time once, normalize loss over **all**
real targets in the update, clip and step once. A small last group must
not get extra weight. Report the actual smaller physical work.

## Fusion boundaries

```text
[partner routes] --> [new maps] ----------------------+
       |                                               v
       +--> [all heads] --> [projection] --> [FF] --> [use]
```

**Which memory trips could disappear?** Eliminating one BF16 board
write/read saves `2BU` = 512 / 256 MiB of logical traffic per call at
the first training sizes. Projection could emit QKV in head order and
attention could return a flat row for output projection. But that
projection mixes **every** head, even XL's twelve ordinary heads alongside
four active ones. Splitting this sum requires a join before adding the
skip once. A normalization needs every channel; a pack needs its complete
maximum. Local partials alone cannot supply either.

Proposed boundary: residual sum rounded to BF16, then root-mean-square
normalization from those same rounded values, then pack statistics.
An FF expansion could include the exact Gaussian error linear unit
(GELU), saving or reproducing its input. Reverse could combine the down
projection's dX with GELU's derivative and partial maxima for packing,
merge skip gradients around normalization and reduce gain contributions
over rows. Rebuilding a visit
requires raw exits before reversing normalization. Even the decoder can
trade storage for replay: one global normalization over 20,480 raw scores
per root across five tiles. Five 64² FP32 origin-gradient partials cost as
much as the logits (640 MiB for 8,192 roots); a single owner could sum
locally instead.

For a route, retain a row-centered copy of fresh scores S, including
displacement but **excluding** incoming map E. Softmax sees
S + E/2, not that copy.
[OnlineSoftmax::step](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-tile/src/ops/softmax/online.rs#L103-L140) overwrites scores with
unnormalized exponentials. The [register attention example](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-tile/tests/tile/online_softmax.rs#L253-L292)
casts before the value multiply and normalizes the result. Our board
reference rounds **normalized** probabilities to BF16 for the product,
keeping FP32 probabilities for the analytic derivative. These are not
interchangeable casts.

### Sharing partner work

```text
[my route] ------> [first product] --> [transport] --> [new map]
[partner route] -------------------------^
```

**Is one kernel best?** Not necessarily. Each head transports its old
map (transposed on odd heads) between its column-centered probabilities
and its partner's transposed centered probabilities. That adds two products to
score and value products. Compare three no-save hypotheses in 8 KiB
units per active head (one BF16 64² array), excluding bias, reloads,
scratch and register spills to memory:

- **Paired, 6 units.** Q,K,V,E in; Y and new E out. Two cubes per root,
  each with 256 threads for two heads. Keep E in 16 KiB shared memory,
  reuse 16 KiB for K then V then centered routes. Four planes per head
  publish 64 FP32 column partials each; one owner per column combines
  them in plane order. That's another 2 KiB, **34 KiB** total before
  padding. Centered scores and probabilities alone average 64 registers
  per thread if held together.
- **Duplicate, 9 units.** Four active cubes instead of two. Each reads
  partner Q,K,E too and independently recreates its route, writing only
  its own results. Keep old maps immutable and reductions identical.
  More parallelism for one board costs a fifth 64³ product plus another
  softmax and centering.
- **Split, 14 units.** First stage reads four and writes Y, centered
  probabilities and FP32 centered S (eight total). Second reads both
  centered probabilities, E and centered S, and writes new E (six).
  Map work need not wait for FF; the next active read needs both paths.

[CUDA 13.5 Tables 33–35](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html) give 48 warps, 24 blocks, 65,536
registers and 100 KiB shared per streaming multiprocessor, 255 registers
per thread and 99 KiB per block (dynamic opt-in above 48). The
[Blackwell Tuning Guide 13.5 §1.4.1.1](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) instead lists 32 blocks and 128 KB
shared; Table 35 puts 128 at **unified cache** capacity. Budget the smaller
limits pending device and compiler evidence. Two resident paired cubes
need at most 128 registers per thread before allocation rounding. Extra
staging may reduce occupancy (resident warps) or cause spills.

**Reverse has different lifetimes.** Feedback from use and later visits joins
first. Keeping only maps can require three replay products per head given
Q,K: scores and both transport products. A paired reverse could stage centered
routes, old maps, first products and transport gradients in four BF16 pair
slots (64 KiB, at most one resident cube). The first-product gradient is
needed **with** the old map for the route derivative. All readers must
finish before it overwrites that slot. [sync_cube](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-core/src/frontend/synchronization.rs#L17-L64) can
separate writes, shared reads and reuse within a cube; `sync_plane`
only across a plane. Neither joins cubes; distinct dispatches need real
ordering.

Combine own and partner contributions before column-centering the route
gradient and adding it to Z. Output-dot alone misses this even without
rounding. [DimensionSlices::softmax_gradient](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-tile/src/tile/slices.rs#L303-L359) needs
matching holders and the total row correction. Add the direct centered
score derivative separately; old E needs carry, bias and transport paths.
A separate dispatch could consume FP32 score gradients for Q,K reverse
and displacement sums. SIMT lanes can gather unscaled gradients by offset
(one origin for +7,+7 versus 64 for zero), then merge private chunks across
boards and calls. Ordered merges trade work for reproducibility; changing
split counts can change rounding even without races.

One alternative if pairing spills: for even and odd centered routes C,F
and maps E,Jₒ, the even transport is `C E Fᵀ`; the odd transposed is
`C Jₒ Fᵀ`. A wide product of C with the two maps side by side could give
64×128 values, viewed as 128 alternating rows of 64 for the product with
Fᵀ. This changes odd-head rounding. Its reverse needs its own intermediate
and transposed odd gradient, not the original odd-head first product.

## The long sum

```text
[board subtotal] --> [two rescalings] --> [group sum] --> [shared gradient]
```

**Why is dW different?** With m = 64B and I input and O output channels,
forward and dX have m rows. FF expansion dW has only O×I outputs:
512×256 / 2048×1024 over m = 524,288 / 65,536 at the full-save probes.
Only 8 / 128 unsplit 128² output tiles. Worse, both outer factors change
**inside** that sum. One output multiplier would misweight boards.

Each board needs a fresh zero-seeded subtotal over 64 rows, two separate
FP32 rescalings and an addition to the running sum. For each output,
that's three ordinary FLOPs against 128 useful matrix FLOPs. Below **3/128**
of the matrix rate in available scalar FLOPs/s, even perfect overlap gives
more scalar than matrix time for this fragment. A dependency chain or
memory traffic may dominate instead. CubeCL's lower-level
[MmaDefinition::execute_scaled](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-core/src/frontend/cmma.rs#L994-L1038) exposes manual registers,
not an automatic varying-scale reduction.

Keeping a second independent subtotal might hide some rescaling. For a
64² output over 128 threads, running sum plus two subtotals average 96
FP32 registers per thread. At 128² over 256 threads it's 192 before
operands. Even sharing a kernel does not prove overlap.
[FlashAttention-3 v2 Appendix B.3](https://arxiv.org/html/2407.08608v2) found only one of two expected warpgroup products
overlapped softmax on Hopper. Neither those [Hopper-only LLVM forms](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-llvm/src/nvptx/wgmma.rs#L81-L88)
nor [FlashAttention-4 v1 §3.2.3](https://arxiv.org/html/2603.05451v1)'s B200 two-block technique establishes
an SM120 schedule.

Writing every board's subtotal costs `4BOI` = 4 / 8 GiB for this matrix
alone. Splitting between boards into 32 groups instead costs 16 / 256
MiB plus as much to reread. Each group applies the factors internally;
ordered merges include all tied calls before the update.

Even forward packing can lose on traffic. Ideal BF16 expansion costs
`2(mI+OI+mO)` bytes. Separate activation scan and pack, packed write and
read, prepacked weight read and BF16 output cost
`4mI + (9/16)(2mI+OI) + 2mO`. At B = 1 that's 352 → 218 / 4480 → 1736
KiB. At the training probes it's **768 → 1168 / 388 → 585 MiB** rounded,
before metadata and padding. Producer-side maxima could help. Retaining
just rotated X packs for both FF matrices through XL's 32 middle calls
at B = 4,096 costs `32·64B·3D·9/16` = 13.5 GiB beyond a replay budget
that assumes regeneration.

**One update** follows the full gradient sum and one global clip. Muon
acts separately on logical hidden attention and FF matrices, not joined
QKV. For short and long dimensions a,b its five polynomial iterations
cost `5(4a²b+2a³)` FLOPs with full products (two rectangular and one
square per iteration). Four square and two double-width matrices per
block, plus two H×D and two H×H cross matrices, give `6n+10` = 40 / 100
matrices including the temporal block. Total `220nD³+300H³+40H²D` =
19.25 / 3,551.07 billion FLOPs per update. Equal shapes can batch but
norms stay separate. Charge AdamW, state traffic, synchronization,
workspace and weight refresh too. On one RTX PRO 6000 (2026-12-14, `pilot::live_tests::xl_update_timing`),
the XL update with weight refresh took 2.92 s with scalar FP32 products
and 0.156 s with batched BF16 tensor-core products, about 23 TFLOP/s.

## How to judge a faster schedule

```text
[fixed job] --> [valid change] --> [paired timing] --> [fresh replay]
      ^                                  |
      +--------- another choice ---------+
```

**Faster at what?** Use real supervised decisions divided by total elapsed
training time. A grid processing twice as many slots at half the fill in
the same time gains nothing. Freeze games, offsets, order, physical and
accumulated batches, exit draws, objective, precision, seeds, weights,
optimizer, memory and error limits. Include zeroing, reverse, merges,
update, repacking and transfers. Separate resident-device throughput,
host-fed steady state and end-to-end cost including legal replay,
validation, saving and restarts. Charge cold preparation and tuning, then
state how many uses amortize them.

Serving counts completed decisions at fixed offered load and deadlines,
including batch wait. Interactive latency is one request to verified move,
no batching: report median and 95th and 99th percentiles, separating cold
load, empty cache, appends and undo. Weight lengths, exits, awkward tails
and boundary cases by a declared trace. For serial jobs compare summed
elapsed time, not average speedup. Mixed queues require real replay.

### What invalidates a result

```text
[wide math] --> [decoded packs] --> [native execution] --> [fused replay]
```

**Did the schedule change the player?** Independent wide CubeCL references
and explicitly decoded packs separate quantization error from execution
error. Freeze tolerances by magnitude, format and sum length before
selection: absolute and relative errors, gradient direction, visit drift,
move ranking and margins. Exact codes, stochastic frequencies, replayed
counters, nonfinite values, saturation, cancellation and impulses across
scale, lane, page and split boundaries matter. PTX §9.7.16.5.14 does not
fix accumulation order or subnormal handling.

A concrete rounding trap: column-centered probability rows sum to zero in
real arithmetic. Thus an additive map (row effect plus column effect)
vanishes between two such route factors at fixed probabilities. Give one
row initial entries 40,12,15 and 63 rows 8,8,51, append 61 ones to each
and divide by 128. After centering, the exceptional row begins
`(504,63,−567)/2048` with zeros elsewhere. BF16 rounds −567 to −568 in
these units. The sum becomes −1/2048; identical partners around an all-ones
map now give a transport entry **2⁻²²**, not zero, even with exact products.

Other vetoes: wrong wide directional derivatives, omitted odd-partner or
future-bank terms, tied gradients differing from summed independent uses
before clipping, uneven groups overweighted, state changes after reload or
lost updates. Compare complete games to standalone prefixes and append/undo
to cold. Changing suffixes, padding or batch companions at fixed shape and
seed must not leak into earlier codes or scores; zero future gradients
alone can't detect a discrete leak. Check terminal handling and raw versus
legal choices. Neither faster kernels nor close loss excuses worse rare
defenses, rule reversals, [strategic exceptions](learning.md#rules-and-exceptions) or [opponent responses](learning.md#knowing-the-opponent).
XL time to held-out quality at both exits, over matched seeds including
failures to reach it, is distinct from throughput.

### A local search with limits

```text
[distinct starts] --> [one change] --> [coupled escape] --> [stop]
```

**Where is improvement worth chasing?** If a nonoverlapping fraction f
speeds up by s, total speedup is at most `1/(1−f+f/s)` with the rest
fixed (Amdahl’s law).
Halving 6% saves only 3%. Look for critical-path gaps, memory traffic,
bank conflicts, idle warps and spills, not just matrix utilization.
See [kernel methods](kernel-methods.md) for changes to try on SM120.
[Nsight Compute 2026.4.1, Workload Durations](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) warns that profiling
can serialize launches, lock clocks and flush caches. Rank without it.

One proposed offline hill climb keeps the fastest valid schedule and
starts alternatives from different fusion boundaries and seeded legal
tiles. A neighbor changes tile size, plane count, staging depth, traversal,
layout or split. Keep instruction multiples, alignment, tail masks,
barriers, ownership, storage and capture safety. Impossible launches,
races, excess memory or changed math disqualify; occupancy alone doesn't
rank survivors.

For Pilot FF expansion dW at B = 8,192, a 64×64×64 box with four planes,
two stages and eight splits gives `8·4·8` = 256 cubes, 1,024 boards per
cube, 4 MiB of partials. Sixteen splits give 512 cubes and 8 MiB.
Doubling tile height at eight splits leaves 128 cubes; coupling that
change with sixteen splits restores 256. Faster products can still lose
after merging. Compare the whole region including producers and consumers.

The first repeatable improvement becomes the new starting point. A stalled sweep
can try coupled moves like that one or restart from a distant legal point,
retaining the global best. Example limits: eight diverse starts, 64
attempts per hot shape including failures, last quarter for escapes.
Stop at the time budget, attempt cap, two fruitless restarts or when
expected reuse cannot repay search.

**Noise matters.** Match mutable buffers, caches, optimizer and random
state before each comparison; exclude artificial resets. After warmup,
randomize paired order, watch temperature, power and clocks, and time
through actual completion and error checks on all participating streams.
Repeated windows need realistic inputs, not repeated mutation of one
gradient. A screen might require four wins in five pairs and median time
saved above both 2% and same-schedule noise. That's not confirmation.

Freeze a challenger before untouched whole-graph replay. For example,
start with 30 fresh paired blocks across restarts, enough requests for
tails, and bootstrap by independent runs or games, not kernel repetitions.
Require a lower 95% confidence bound on useful gain above a preset margin
and upper bounds within tail limits. Multiple claims need adjustment or
new confirmation data. Ties favor simpler, smaller variants.

For **saturation only**, vary physical B at fixed workload mix. A proposed
plateau requires the **upper** 95% bound on gain below 3% on each of two
successive doublings. Confirm the smallest feasible batch within 3% of
best sustained rate on fresh mixed traces. A flat host-fed rate with
rising resident throughput suggests a feed limit. Hitting memory first
means capacity-limited, not saturated; wide intervals mean unresolved.
Batch changes also change gradient noise, so quality needs separate evidence.

## What can be reused

```text
[measured schedule]      [compiled binary]      [captured launches]
```

**Does a saved winner eliminate preparation?** No. These are three
different things in CubeCL v0.12.0-pre.3.

1. A **schedule** identifies the actual launch sequence, shapes, pitches,
   precision and rounding, memory cap, trace, device, driver and build.
   [TuneGroup](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-runtime/src/tune/plan/group.rs#L14-L21) may skip later groups;
   [score](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-common/src/benchmark.rs#L126-L156) favors minima and medians, not tails.
   [Checks](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-runtime/src/tune/execute/checks.rs#L8-L32) may use the first success as reference.
   The [candidate checksum](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-runtime/src/tune/set/tunable_set.rs#L23-L33) covers ordered names,
   not bodies, and [execute_winner](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-runtime/src/tune/execute/tune_executor.rs#L242-L270) can substitute
   another choice. Cached selection cannot certify the measured dispatch.
2. A **compiled artifact** needs matching executable, target, flags and
   trusted binary hashes. [Build stamps](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-environment/src/environment/build_stamp.rs#L3-L15) depend on a
   platform build ID. [KernelLoader](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-server/src/compiler/loader.rs#L27-L33) can compile on a
   miss; [CUDA loading](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-cuda/src/compute/modules.rs#L94-L106) can reassemble intermediate
   PTX if the driver rejects a binary (cubin). A zero-runtime-compilation
   claim needs fresh-process proof across exits, lengths and tails, with
   empty driver caches and no tuning, compilation, assembly or linking.
   Missing, corrupt or incompatible artifacts must fail before compilation.
   At most a warmed cache is justified by this design.
3. **Graph capture** records launches, not fusion or concurrency.
   [Client::capture](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-runtime/src/client.rs#L1774-L1815) can repeat planning with
   discarded launches. Retained allocations must be stable; host-side
   mutations would repeat too. [Recording](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-runtime/src/client.rs#L1937-L1950) excludes
   reads, synchronization, profiling, host writes and fresh pool misses.
   [Graph::replay](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-runtime/src/client.rs#L126-L170) is unsafe enqueue, not completion.
   One owner must keep every buffer live and exclusive through completion,
   even during cancellation. Refresh and read on the capture stream.
   No other stream or thread may touch **even shared read-only weights**
   during replay. [sync_buffers](https://github.com/tracel-ai/cubecl/blob/v0.12.0-pre.3/crates/cubecl-runtime/src/client.rs#L1999-L2024) checks outputs and
   mutated state for failures that a bare barrier may miss. Reuse needs
   correct successive results on distinct inputs, not just a fast enqueue.
