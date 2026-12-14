# Tuning Calypso kernels on SM120

```text
[time an update] --> [find the wait] --> [change one thing]
        ^                                        |
        +------- [same answers, less time?] <----+
```

**Why might a faster multiply slow down training?** It might need a
transposed copy, leave 64 MiB of partial sums or tie up registers another
warp needs. Start at the first value both versions consume and stop when
the last result is safe to use. Include both gradients.

These are experiments to try on one full RTX PRO 6000 Blackwell Server
Edition, not measured gains. [Pilot checks the method; XL sets the target](performance.md#counting-useful-work).
Only CubeCL would run model math. Other systems supply ideas, not code paths.
Sources checked 14 December 2026.

[Calypso research library](README.md) ·
[Choosing work](#choosing-work) · [Scheduling](#scheduling) ·
[Moving values](#moving-values) · [Keeping work on chip](#keeping-work-on-chip) ·
[Feeding the card](#feeding-the-card) · [Deciding what to keep](#deciding-what-to-keep)

## Choosing work

```text
[elapsed share] --> [possible saving]      [operations / byte] --> [likely limit]
```

**Where would a win matter?** Trace the baseline. Suppose packing takes
12 ms on the critical path of a 120 ms update. Even free packing leaves
108 ms, above XL's 102.4 ms budget at 1,024 real decisions. That's
[Amdahl's law](performance.md#a-local-search-with-limits). Time overlapping
work once. Don't substitute a fraction of multiply counts for elapsed share.

**More arithmetic or fewer bytes?** A roofline bounds useful operations
per second by the smaller of the applicable compute rate and bytes per
second times useful operations per byte. Match the precision, dense rather
than sparse instructions and memory level. Here's a traffic model for the
XL feedforward expansion, forward only:

- 1,024 boards give `M = 64 × 1024 = 65536` rows. With input width K = 1024
  and output width N = 2048, `2MKN` is 274.88 billion useful operations.
- Read each packed operand once, codes and local scales, and write the
  32-bit floating-point (FP32) result z once. That's
  `(MK + NK) × 9/16 + 4MN` = 549.125 MiB, about 477 operations/byte.
  The output alone takes 512 MiB.
- If all those bytes cross device memory once, even the [advertised bandwidth](performance.md#physical-batches)
  gives about 762 trillion operations/s for that traffic. This omits packing,
  outer factors, status and reloads. Cache hits can also reduce actual traffic.
  Recalculate with measured bytes. Don't compare one product directly with
  a whole-update rate.

**What would distinguish the limits?** Use [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)
for the timeline: line up host calls, copies, kernels and idle intervals.
Then use [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) on a suspect kernel:

| Read together | Next experiment |
|---|---|
| DRAM bytes and throughput high, tensor pipe lightly used | Remove a memory trip before adding arithmetic capacity. |
| Both quiet, few eligible warps, long scoreboard stalls | Look for pending global or local loads. Check spills before prefetching. |
| Short scoreboard stalls and shared-memory bank conflicts | Change shared layout. A short scoreboard alone doesn't name the cause. |
| Achieved occupancy far below predicted, few blocks in the last wave | Balance tiles. If both occupancies are low, inspect register and shared allocations. |
| Tensor pipe busy but few useful operations/s | Count padding, recomputation and discarded tiles. |

A stall matters most when no other warp can issue. Profiling can serialize
kernels, change clocks or flush caches. Diagnose with it; rank without it.

## Scheduling

```text
[output grid] --> [cube tile] --> [warp tile] --> [lane registers]
```

**What actually fits?** A CubeCL cube is a thread block; a plane is a
32-thread warp. The [SM120 path](https://docs.nvidia.com/cutlass/4.8.0/media/docs/cpp/blackwell_functionality.html#blackwell-sm120-gemms)
uses warp `mma.sync` instructions on tensor cores. Our two forms multiply
and accumulate into FP32: block-scaled NVFP4 `16×8×64` and bfloat16
(BF16) `16×8×16`. The dimensions are rows, columns and depth.
[PTX target tables](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) exclude `tcgen05` and its tensor memory (TMEM)
here. The tensor memory **accelerator** (TMA) moves data; it's available
without TMEM. Check [CubeCL v0.12.0-pre.3's LLVM feature filter](https://github.com/tracel-ai/cubecl/blob/aa34f7c626f68175aa5a876af7ddc87e53bd5d95/crates/cubecl-llvm/src/shared/lowered_features.rs#L74-L193),
the actual device and emitted instructions. Use the conservative
[resource limits](performance.md#sharing-partner-work), not B200 tile sizes.

**How much should one warp do?** [The native product `ff_product`](../../crates/calypso-compute/src/expansion.rs)
assigns four warps a 64×64 output tile. Each warp covers 32×32, eight
16×8 pieces, or 32 FP32 answers per lane. [Register blocking](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)
reuses each operand across pieces. Interleave independent pieces or unroll
loads ahead of use for instruction-level parallelism (ILP); don't reorder
one dot product. If extra live values spill into local memory, shorten the
lookahead or shrink the warp tile. Compare issued instructions, local
traffic and time, not just occupancy (resident warps as a fraction of the
limit). [GTC 2026, S81666](https://www.nvidia.com/en-us/on-demand/session/gtc26-s81666/) discusses the trade at 32:40.

**Who waits for the last tile?** If C cubes of this shape can run at once,
`C+1` equal tiles can take two waves with only one cube in the second. That's wave
quantization. Try narrower tiles to fill the last wave; count the extra
operand reads and recompute C for the new resource use. A persistent grid
keeps cubes alive to take successive tiles. It can amortize setup, but
can't divide one long tile by itself. Compare time to the last tile, including
work assignment, against a plain grid.

- **Group small independent products.** [CUTLASS grouped scheduling](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/grouped_scheduler.html)
  suggests sharing a grid across problems. Query, key and value projections
  can share a normalized input but keep distinct weights and gradient draws.
  Try grouping if three short grids underfill the card. Charge indexing and
  the final input-gradient join.
- **Give long rows a head start.** In a causal game the last query reads
  the most slots. In reverse, the earliest key serves the most readers.
  Try those tiles first within groups sharing keys, as in
  [FlashAttention-4 §3.3](https://arxiv.org/html/2603.05451v1). Compare tail time and L2 misses. Reorder
  independent owners, not sums, game boundaries or visible history.
- **Mask the edge.** In [the wide product `ff_wide`](../../crates/calypso-compute/src/wide.rs)
  17 time slots need a second 16-row tile forward and a second depth step
  for the weight gradient. [Check bounds](https://docs.nvidia.com/cutlass/4.8.0/media/docs/cpp/cute/0y_predication.html) before forming an address,
  supply zeros, suppress out-of-range stores and keep all participants
  in warp instructions and barriers. Compare a uniform masked loop with a
  full-tile loop and a guarded last step. Check the last slot both ways.

**What if there are too few answers?** For the expansion weight gradient
dW, the summation axis K spans 64 rows per board. Split-K assigns
contiguous ranges of boards to different cubes and joins their partial sums
with `ff_merge`. Compare one cube per tile doing the same sums through the
merge. For [full batches](performance.md#what-lives-at-once):

| 64×64 tiles | Pilot | XL |
|---|---:|---:|
| Output shape | 512×256 | 2048×1024 |
| One owner per tile | 32 | 512 |
| Eight ranges per tile, separate owners | 256 | 4,096 |
| FP32 partials written, then as much read | 4 MiB | 64 MiB |

A single owner could save that traffic but need board, range and final
sums together: 96 FP32 cells per lane before operands at four warps per cube. Compare spills and
**product plus merge** time. [Stream-K](https://arxiv.org/abs/2301.03598) instead distributes
inner-loop iterations across workers, so only tiles cut by worker boundaries
need joining. Here distribute only complete ordered ranges; arbitrary cuts
change rounding. If no legal cut improves balance, leave it alone.

Always start each board subtotal at zero, apply [both factors separately](performance.md#the-long-sum),
then add. Preserve the original contiguous ranges, board and merge order,
and invalid counts for partials and final results. Atomics alone don't fix
the order of floating-point additions.

## Moving values

```text
[global lines] --> [shared slot A or B] --> [warp registers] --> [answer]
                           ^                       |
                           +---- safe to reuse ----+
```

**Are we fetching the right bytes together?** Coalescing and vectorization
fix different problems. Give neighboring lanes consecutive addresses to
avoid fetching mostly unused 32-byte sectors. Then try naturally aligned
128-bit loads per lane to issue fewer instructions. A full warp reading
32 distinct adjacent 16-byte chunks from a sector boundary needs **16**
sectors, not four. Compare sectors per request at the same width and total
requests. Verify alignment at each row and offset; don't read past a tail.
The same argument applies to stores: a shared transpose can turn scattered
accumulator writes into consecutive ones, at the price of a barrier.

**Do the scales travel with the codes?** For a 64×64×64 native step, two
64×64 panels cost `2 × (2048 + 256)` = 4,608 bytes including scales.
A code row is 32 bytes but its four scales take just four. A fast contiguous
copy for codes doesn't fix strided scale gathers. Try packing weights once
per update in both orientations, arranging scale words in consumer order.
A pre-swizzled copy can spare address work on each use. Measure refresh,
space and all uses together. [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) illustrates separate scale
layouts, not our format. Never transpose rounded codes to make another pack.

**Where is reuse getting lost?**

- Change grid traversal (rasterization or grid swizzle). Visit several
  neighboring row tiles against one weight panel before advancing across N,
  as in [Triton's grouped order](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html). Look for higher L2 hit rate **and**
  fewer DRAM bytes; stop widening the group when input reuse suffers.
- [CUDA L2 persistence](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html) hints that a repeatedly read range should
  stay cached. It doesn't reserve all hits. Check for a supported CubeCL
  control first; none is assumed here. Measure misses across the update.
  Reject a window that evicts other hot data or can't be cleared after use.
- Within shared memory, distinct 32-bit words a stride of 32 words apart
  hit the same bank on [SM120](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html). For a column read try padding to
  stride 33 for scalar loads or an XOR [swizzle](https://docs.nvidia.com/cutlass/4.8.0/media/docs/pythonDSL/cute_dsl_api/cute.html) that permutes columns by row.
  Preserve vector alignment and invert the permutation on read. Check the
  actual warp access: a broadcast of one word isn't this conflict. Undo
  padding if it costs a resident cube and slows the job.

**Can the next panel arrive earlier?** Start with [double buffering](https://tracel.ai/blog/sota-multiplatform-matmul/): fill A,
wait for A, request B while computing from A, wait for B and all readers of A, then
swap. Drain without requesting a nonexistent panel. Two native stages take
9 KiB before padding, barriers and output space. A third can hide a long
copy or just reduce occupancy. Compare wait time and elapsed time.

- For scattered lines, CubeCL's pinned [NVPTX lowering](https://github.com/tracel-ai/cubecl/blob/aa34f7c626f68175aa5a876af7ddc87e53bd5d95/crates/cubecl-llvm/src/nvptx/barrier.rs#L236-L333)
  distinguishes synchronous `memcpy_async` from `copy_async` (`cp.async`,
  4, 8 or 16 bytes). Commit each issuer's copies to a cube barrier and
  wait for that phase before another warp reads the slot.
- For contiguous dW panels try one issuer with `memcpy_async_tx` (bulk copy).
  For regular multidimensional tiles compare a [TMA tensor map](https://github.com/tracel-ai/cubecl/blob/aa34f7c626f68175aa5a876af7ddc87e53bd5d95/crates/cubecl-llvm/src/nvptx/tma.rs).
  Check descriptor and alignment constraints. Publish barrier initialization
  to the async engine, synchronize participants and account for **bytes**
  as well as arrivals before consumption. A thread-copy commit doesn't do
  that. Count setup and check [proxy ordering](https://research.colfax-intl.com/tutorial-hopper-tma/).
- If issuing loads interrupts computation, try warp specialization: a
  producer fills slots, consumers multiply and finish. Compare with all
  warps helping load. [ThunderKittens](https://github.com/HazyResearch/ThunderKittens) separates these jobs. Also try
  two consumer groups alternating tiles so one stores while the other
  multiplies. Drop the extra group if queue waits or registers outweigh
  overlap. Use SM120 warp instructions, not Hopper warpgroup MMA.

## Keeping work on chip

```text
[complete statistics] --> [load and pack] --> [multiply] --> [finish once]
                                                                   |
[one clipped update] <--- [all gradients] <--- [reverse] <--- [needed saves]
```

**Which intermediate could vanish?** Aim for one kernel per stage per
direction. Split only for a reduction across owners or when the work won't
fit on chip. Name the dependency or the resource that forced each split.
For every fusion count removed bytes and launches against extra arithmetic,
scratch, spills and the cost of reverse. Keep the unfused result as the
reference. Revert a loss and try a different tile or owner.

**Projection.** The prologue prepares operands while loading. Once the
whole row's inverse root mean square is known, normalize, apply gain and round
as [the row kernels](../../crates/calypso-compute/src/rows.rs) do. Compute
local scales from 16-value maxima along K and the complete outer factor,
then quantize to four bits.
For the next projection, reduce tile maxima of **rounded** values across all
channels and squares of that board, never across boards. Rotated dW inputs
need their own post-rotation maximum. Keep weight scales on 16×16 blocks.
[NVIDIA's NVFP4 recipe](https://arxiv.org/html/2509.25149v2) motivates the scheme; [our rules](performance.md#three-directions)
fix scales, clipping, underflow, signs and logical random draws. Charge
repeated quantization when many cubes need the same input; count each
logical packing event once.

The epilogue finishes register results. Write BF16 directly where only a
cast follows. Add the skip once in FP32 before rounding. For expansion,
keep z in FP32 for reverse but emit the BF16 Gaussian activation (GELU) too:
that could remove a **512 MiB read**, not the save, in the XL example.
In reverse, combine down's input gradient with the derivative at that same
z, then round for the two up gradients. Keep direct skip feedback and
shared gradient sums in FP32. Don't narrow before position tags or rotation.

**Attention.** For 64 squares try assigning query rows to warps sharing
keys and values ([FlashAttention-2 §3.3](https://arxiv.org/html/2307.08691v1)). Compute scores with
displacement, apply the appropriate map bias and mask, normalize on chip
and immediately read values. Overlap loading the next independent tile
with softmax, borrowing the scheduling idea from [FlashAttention-3](https://arxiv.org/html/2407.08608v2).
For long histories skip entirely hidden tiles. An online softmax tracks a
running maximum and rescales the previous exponential sum when it rises.
Preserve the reference reduction order. Where normalized probabilities
must round before multiplication, retain or rebuild scores after the full
row sum. Multiplying first and dividing later isn't equivalent.

Measure forward **and** reverse with the required saves. Retain FP32
board probabilities for derivatives. A [route](performance.md#fusion-boundaries)
also needs centered fresh scores without map bias. Fuse the probability
gradient with the row correction only after including partner feedback;
a dot with rounded output misses terms. Finish all readers' key and value
gradients before reversing their shared projections. Reject a faster pass
that drops a contribution, changes the mask or silently changes rounding.

**Loss.** If move scores crowd out other work, try chunking as in
[Liger](https://arxiv.org/html/2410.10989v1) or [Unsloth](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/grpo-long-context). Process fewer complete
decisions at once through scores, loss and feedback. Compare peak bytes
and launch cost. Never normalize per
chunk of moves: all 20,480 scores compete per decision, and the loss still
divides by the real target count for the whole update.

**Update.** Emit partial sums of squared gradients while writing final dW. For tied
weights do this only at the last ordered join: contributions +2 and −2
have squared sum zero after addition, not eight. Fold partials in the agreed
order without squaring twice. Include all unique parameters before clipping
once. Compare the saved gradient reread with reduction time.

Fuse each [optimizer group](player.md#where-feedback-goes): AdamW moments
and weights together; for Muon combine momentum and lookahead and batch
equal shapes without sharing norms. Matrix-wide reductions and dependencies
between the five Newton–Schulz steps remain. For `XXᵀ` try
[computing one triangle and mirroring](https://github.com/KellerJordan/modded-nanogpt/pull/109) only if both halves match the reference
including rounding. Measure the copy too. Require the same FP32 master and
state updates, not just similar loss.

**What about a megakernel?** A persistent grid can run ready tiles from
several stages, as in [Mirage](https://arxiv.org/abs/2512.22219) for inference. Compare only if
launch gaps remain. A cube barrier can't join the grid: waiting for an
unscheduled producer while holding every slot can deadlock. Without proven
progress, ordering and bounded storage, stop at stage fusion.

## Feeding the card

```text
[prepare next]       [completed writes] --> [one checked status read]
                               ^
[stable inputs] --> [launch or replay]
```

**Is the host late?** Count submissions, transfers and waits on the timeline.
If each of a thousand launches leaves the card idle for three microseconds,
that costs 3 ms. Don't charge delays hidden by earlier device work.

- **Batch status.** Keep each stage's invalid counts distinct from clipping
  and underflow. Fold on device, then aim for one checked [CubeCL read](https://github.com/tracel-ai/cubecl/blob/aa34f7c626f68175aa5a876af7ddc87e53bd5d95/crates/cubecl-runtime/src/client.rs#L442-L450)
  per update. One host call needn't mean one transfer. Compare stalls and
  bytes. Check all writes for failure before reuse; missing or stale fields,
  a failed dispatch or a bad partial veto the update. Never let an invalid
  update become the next input.
- **Replay stable launches.** Compare CUDA graphs through CubeCL
  [capture and replay](performance.md#what-can-be-reused) with ordinary
  submission. Tune first; keep host reads and side effects outside capture.
  Charge capture and retained storage. Keep every captured buffer live and
  exclusive, even read-only weights, through completion. Refresh and read
  on the capture stream. Verify distinct successive inputs.
- **Overlap independent work.** Stage the next batch in separate storage
  while this one runs. Require a real dependency before consumption and
  completion before slot reuse. Never overlap access to replay buffers.
  Keep a second stream only if the timeline shows overlap and host-fed
  throughput rises within memory limits.

## Deciding what to keep

```text
[valid starting points] --> [local changes] --> [paired screen] --> [fresh replay]
          ^                         |
          +---- [couple or restart] +
```

**How do we climb without chasing noise?** A hill climb starts from one
working schedule, tries its neighbors and moves to a repeatable winner.

1. Freeze the build, device, clock policy, input trace, batches, exit mix,
   weights, draws, memory cap and error bounds. Establish the baseline
   against [independent references](performance.md#what-invalidates-a-result).
   Fast math isn't a scheduling change: no approximate replacement for
   GELU, reassociation of rescalings, unintended contraction or flushing of
   tiny values. Check generated instructions and real answers.
2. Autotune offline over a small legal set. [TileLang's example](https://github.com/tile-ai/tilelang/blob/main/examples/gemm/example_gemm_autotune.py) crosses
   tile sizes, stages, threads and traversal. First eliminate impossible
   instruction shapes, address ranges, alignment, barriers and resource
   use. Try one change at a time. If a larger tile alone spills, try it
   with more warps sharing it to cut the register cost per lane. Restart
   from a different owner layout or fusion boundary. Keep the best valid
   result across starts.
3. Measure cold setup separately. Warm until compilation and allocation
   settle. [CUDA events in CubeCL](https://github.com/tracel-ai/cubecl/blob/aa34f7c626f68175aa5a876af7ddc87e53bd5d95/crates/cubecl-cuda/src/compute/events.rs#L36-L89) bracket a device stream,
   not the host or unrelated streams. Wait for the end event. For elapsed
   time use [Criterion](https://docs.rs/criterion/latest/criterion/struct.Criterion.html) with the wait for **all** outputs and
   error checks inside each iteration. Enqueue time isn't completion.
4. Restore equivalent state, randomize baseline/challenger order in each
   pair. Record every pair, median saving, spread and noise from comparing
   the baseline with itself. Watch temperature, power, clocks and competing work.
   Discard confounded comparisons. Log shape, change, predicted effect,
   correctness, peak bytes, times and **keep or revert, with reason**.
   For example, a swizzle that cuts bank conflicts but leaves elapsed time
   unchanged goes back out.
5. Apply the [paired screen and stopping rules](performance.md#a-local-search-with-limits).
   For example, require four wins in five pairs and a median saving above
   both 2% and repeat noise to advance, not to claim success. Freeze the
   winner before fresh replay. Weight complete regions by actual
   calls; compare total time, not average speedups. Confirm useful decisions
   per second across the whole job. Favor simplicity on ties. [Cache a choice](https://tracel.ai/blog/autotune-for-gpu-kernels/)
   only for matching shapes, layouts, precision, build, device, driver and
   workload. Verify what actually ran; a cached name doesn't identify code.

**Could a model suggest changes?** [KernelBench §5](https://arxiv.org/html/2502.10517v1) and
[AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/) suggest keeping diverse proposals and feeding back
measured failures. Ask for a predicted change in bytes or stalls, then try
to disprove it. Keep the timer, hidden inputs and reference outside the
candidate's control ([Sakana AI](https://sakana.ai/ai-cuda-engineer/)). Reject shortcuts such as
returning a previous answer. Stop when expected reuse can't repay search.
