# The Calypso player

```text
[played moves] ---> [history] -------+
                                     v
[recent boards] --> [squares] --> [root] --> [revisions] --> [move scores]
```

**How could a player reconsider a move without building a tree of replies?**
Calypso would keep evidence for each ordered pair of squares. Later passes
could revise it before one move is chosen. This is a design, not a working
model. Counts and gradients are derived, not measurements.
Primary sources checked 13 December 2026.

[Calypso research library](README.md) ·
[One decision](#one-decision) · [Two sizes](#two-sizes) ·
[Revising relationships](#revising-relationships) ·
[Where feedback goes](#where-feedback-goes) ·
[When more thought hurts](#when-more-thought-hurts)

## One decision

```text
[start and played moves] --> [time slots] --+
                                            v
[board] --> [all squares ask at once] --> [read] --> [player] --> [scores]
                                                                     v
[exact game record] -----------------------------------------> [legal play]
```

**What can it know?** Every move from the standard start or supplied opening
position up to this decision, not the move about to be played. No earlier
moves or snapshots are inferred. One ply is one side's move.
After `1.e4 e5`, White sees the start and two completed plies. Changing
anything after that must not affect the prediction.

**Two views of the same record.** Each square gets the current position and
three preceding snapshots, one ply apart, all from the current mover's
perspective. For Black reflect ranks, never files. A snapshot has 12 bits
(six piece types per side, ours and theirs) and a presence bit. Empty squares
still have presence; a missing snapshot is all zero. Add rank and file in
this frame and the actual side-to-move bit: `4 × 13 + 3 = 55`. A linear
projection plus a learned vector for this mover-relative square feeds one
spatial block.

History never flips. Slot zero is a learned start vector. Slot `j > 0` sums
learned vectors for the actual color, absolute origin, absolute destination
and promotion suffix of ply j. For `T` next-move targets the input slots are
`0…T−1`. The decision at t predicts ply `t+1` from `0…t`. No clocks, names,
ratings, future length, outcome, attack map, rule counters or legal hints.
The snapshots supply the board directly; they don't limit the history.

**What a block does.** A block updates a table, one row per square or time
slot. Attention lets each row ask which rows to read.
Each head projects normalized rows to 64 numbers apiece for queries Q, keys K
and values V. A query scores each visible key. Softmax exponentiates the
scores, then divides by their new row sum. Its weights A give the mixture
`Y = AV`. Heads read in parallel. Join their outputs and project once with O
([scaled attention](https://arxiv.org/html/1706.03762v7), §§3.2.1–3.2.2).

Each block preserves two direct paths called skips. For input X, first
`X₁ = X + O(joined Y)`, then `X₂ = X₁ + down(GELU(up(norm(X₁))))`.
The feedforward part (FF) acts on each row separately: expand to twice its
width, apply the [Gaussian error linear unit](https://arxiv.org/html/1606.08415v5)
(§2), then project back. Exact `GELU(z) = z Φ(z)`; Φ is the standard normal
cumulative probability. Both this norm and the one before attention divide
by a stabilized root mean square (RMS) across channels and multiply by a
learned gain per channel ([RMSNorm](https://arxiv.org/html/1910.07467v1),
Eq. 4, here adding `10⁻⁶` under the square root). Linear projections
have no bias. No units are randomly dropped.

**Joining the views.** One time block lets each slot j read only `0…j` in
its own game, including itself. Then one cross read lets all 64 spatial
rows ask about the same past. Project normalized spatial output to queries
and **then** add a learned tag indexed by the absolute square. Project
normalized time outputs to keys and values, shared across decisions.
In both reads, rotate adjacent pairs in each query and key, not values:
pair `i = 0…31` turns by `ply × 10000^(−2i/64)` radians
([RoFormer](https://arxiv.org/html/2104.09864v5), Eqs. 14–15). Use each
slot's own index; all square queries take time t, not their row numbers.

Scores here are `QKᵀ/8` after rotation (`ᵀ` means transpose, `8 = √64`).
Exclude future, padding and other games before softmax. Each cross
head reads a full `64 × (t+1)` rectangle, no triangle among squares.
Project joined reads back to board width and add to the spatial output.
This skip ends the cross read. Preparation blocks now mix the combined
squares before the repeated work.

**One answer.** After revisions, only squares enter the independent finish.
Normalize its final rows with learned gains. One projection gives each square
one 64-wide origin query and five 64-wide destination keys, one for each
suffix: none, queen, rook, bishop or knight. For origin rows U and the 320
keys W ordered by destination then suffix, `Z = UWᵀ/8`. One softmax over
**all 64 × 64 × 5 = 20,480 scores** gives the raw move probabilities. Even
impossible moves compete. No pair map votes directly.

Targets use the mover frame. Standard castling uses the king's endpoints
(Black e8–g8 becomes e1–g1); en passant uses the moving pawn's landing
square, not the captured pawn's. Both have no suffix. Played events return
to absolute coordinates. Independent replay tracks castling rights, en passant,
halfmove count and repetition history. It checks game end before play;
otherwise choose the highest scoring legal move after raw scoring, undo the
frame change and verify the move. That filter can't earn credit on the raw
task. See the [FIDE Arbiters’ Manual 2026](https://arbiters.fide.com/wp-content/uploads/Publications/Manual/Arbiter-Manual-2026.pdf),
Laws of Chess, Arts. 3 and 9, for the underlying rules.

## Two sizes

```text
[spatial] --> [cross] --> [prepare] --> [middle] --> [finish]
                                           ^  |
                                           +--+
```

**What gets bigger when we think longer?** The number of calls, not the
number of weights. Pilot is for a short check of the whole system; XL is
the training target. A visit runs the entire middle. Blocks have distinct
weights apart from shared geometry. Only the middle repeats, with the same
weights on each visit (tied weights).

| Shape or distinct parameter count | Calypso Pilot | Calypso XL |
|---|---:|---:|
| Board width D / heads b / FF | 256 / 4 / 512 | 1024 / 16 / 2048 |
| Time width H / heads in each time and cross read / time FF | 128 / 2 / 256 | 256 / 4 / 512 |
| Preparation / middle / finish blocks | 1 / 2 / 1 | 3 / 8 / 3 |
| Fast / main visits | 1 / 3 | 1 / 4 |
| Board blocks distinct / fast calls / main calls | 5 / 5 / 9 | 15 / 15 / 39 |
| Four-head map banks | 1 | 4 |
| Board blocks `n(8D² + 2D)` | 2,624,000 | 125,859,840 |
| Inputs and geometry `119D + 225b` | 31,364 | 125,456 |
| History `8H² + 138H` | 148,736 | 559,616 |
| Cross read `2DH + 2H² + D + 65H` | 106,880 | 673,024 |
| Move readout `385D` | 98,560 | 394,240 |
| Recall gain and visit vectors `5D` (XL) | — | 5,120 |
| **Total before optional supervision** | **3,009,540** | **127,617,296** |

Count n distinct board blocks including the spatial one. XL main calls
`1 + 3 + 4 × 8 + 3 = 39`. Each block spends four square matrices on Q, K,
V, O, as many weights again on FF and two gain vectors. Inputs include 55
features, 64 positions and a shared `15 × 15` displacement table per head.
History adds `1 + 2 + 64 + 64 + 5 = 136` event vectors to its block. Cross Q
and O span both widths, K and V stay at H, with gains at D and H plus 64
tags at H. Readout uses `6 × 64` outputs plus one gain per input channel.

Proposed training mix: one random exit per batch, ⅓ fast, ⅔ main,
independent of positions and game lengths. One loss per target, through all
[executed calls](performance.md#counting-useful-work); no intermediate supervision. At inference pick a trained
depth in advance. No board gets extra visits. Both answers cost a second
finish and readout. Weights stay fixed in play; frozen history can grow by
one slot per played ply. Undo invalidates the changed suffix; changed weights
or encoding invalidate cached representations.

**Why these widths?** Pilot fits two pairs of heads. Doubling D gives twice
the heads but four times the projection work per block. Halving head width
at fixed D doubles the score arrays and limits `QKᵀ` to 32 independent rows.
Width 64 can even represent any single `64 × 320` move matrix: use identity
queries and absorb the scores and scale into keys. That doesn't guarantee
useful shared features. Doubling H doubles key and value storage and
quadruples the linear projection work in the time block.

Uniform FF keeps one shape across calls. Narrowing from `2D` to `1.5D`
reduces dense block products from `8D²` to `7D²` per row but shrinks the
nonlinear part; `4D` costs `12D²`. A narrower matrix may still fill the same
number of fixed-size hardware tiles. More distinct layers buy specialization but
cost parameters. Reusing layers costs time too: eight XL blocks can swamp
the input before the next reminder. None of these ratios is an observed optimum.

## Revising relationships

```text
[old map] ---> [route] --> [revised map] --+
                  |                        v
[squares] --------+--------------------> [use] --> [squares]
```

**Why keep pairs?** Consider `1.e4 e5 2.Nf3 d6 3.Bc4 Bg4 4.Nc3 g6`.
Both `5.Nxe5` and `5.Ng5` move the knight from f3, opening the bishop's
g4–f3–e2–d1 diagonal. Suppose Black takes the queen with `5...Bxd1`
and White checks with `6.Bxf7+`. The bishop on f7 attacks e8. Can the king
step to d7, vacated by the d-pawn? From e5 the knight covers d7 (one file,
two ranks); from g5 it's three files away. No other white piece covers d7
here, so that escape survives only the second line. This doesn't force the
queen capture. A static check of attacks could answer the same question.

One square vector at f3 could mix the consequences. A signed map E has
different cells for f3→e5 and f3→g5, and indeed all ordered square pairs,
even empty or identical squares. Each head's map is `64 × 64`. The idea is
to let **both** endpoints consult other squares, then read the old relation
between those squares. Cells have no assigned chess meaning.

**Starting state.** Each board head scores all squares with
`S = QKᵀ/8 + displacement`. The learned offset uses key minus query in
rank and file, each −7 to 7. Ordinary heads use `A = row-softmax(S)`.
Let `C = I − uuᵀ/64`, with I the identity and u a column of ones. Right
multiplication `SC` subtracts each row's mean over keys. Initialize **all**
maps from the last preparation's corresponding scores as `E₀ = tanh(SC)`.
The hyperbolic tangent keeps entries between −1 and 1. The normalized
output of that whole block is the fixed root r and initial square state x.

Each visit k starts with `RMS(x + g ⊙ r + v_k)` and ends with RMS after
its final block, giving the next x. Pilot fixes g at 1/4 and v_k at zero;
XL learns g per channel from 1/4 and one v_k per main visit from zero, and
reuses v_4 past four visits. Here and at root, RMS means the same stabilized
normalization **without** learned gain. The first recall preserves direction
but still has a gradient. These states reset at each real decision.

**Who writes?** The middle consists of ordered pairs of distinct blocks:
route, then use. Each pair owns one bank of four maps, so even one visit
lets a second block act on the revision. Pilot uses heads 0–3. XL pair
`i = 0…3` uses only heads `4i…4i+3` in both blocks. Its other heads are
ordinary. Untouched banks persist. Pairs communicate through squares rather
than overwriting each other's maps.

For each active head h, partner p swaps neighbors (0 with 1, 2 with 3,
and so on). Suppress h on its own quantities:

- Route attention is `A = row-softmax(S + E/2)`. Squares get the usual `AV`.
  Only the map path takes `R = CA`: subtract each column's mean over queries.
  A key equally popular everywhere now gives no contrast.
- Let `orientₕ` transpose on odd heads and do nothing on even heads.
  With `F = orientₕ(E)`, form `U₁ = RF` and `M = U₁ Rₚᵀ`. So a cell at
  `(i,j)` sums `R[i,k] F[k,l] Rₚ[j,l]` over both old endpoints k and l.
  Odd heads reverse the relation being read.
- Write all four maps simultaneously: `T = tanh(SC + M/2)`, `E′ = (E + T)/2`.
  Center **fresh S**, not the incoming bias. The use block immediately takes
  `row-softmax(S + E′/2)` with its **own** fresh S. Carry E′ onward.

Row sums of R vanish because all rows of A sum to one; column sums vanish by
construction. Thus any map of the form `u[k] + v[l]` contributes zero through
M in exact arithmetic: each term is constant along one axis. Bias and
square paths can still exploit shortcuts.

The halves and quarter recall are proposals, not stability guarantees.
XL main has 16 writes but only four **per bank**, leaving direct carry
`(½)⁴ = 1/16`, not `(½)¹⁶`. Pilot main leaves `(½)³ = 1/8`. Neither bounds
the whole derivative.

## Where feedback goes

```text
[target] --> [move error] --> [finish] --> [use] --> [route]
                                                       v
[history and board] <---- [cross] <---- [preparation and recalls]
```

**Can a late error change an early representation?** Yes. A gradient measures
how the loss changes with a quantity. Write `dX` for that gradient, `⊙` for
elementwise multiplication. Where a quantity served several purposes, **add**
the contributions. These are real arithmetic identities. Native four-bit
[NVFP4](performance.md#native-precision) approximates eligible products from step one: forward, input gradients
and weight gradients. We don't differentiate through rounding. Gradient sums
and sensitive reductions use 32-bit floating point (FP32).

**From the move to a block.** For the [played-move objective](learning.md#what-a-game-teaches) the loss is mean
cross entropy: minus the log probability of the actual choice, averaged over
N [real targets in the update](performance.md#physical-batches). For one target let P be the raw probabilities
tabulated like Z and L₀ the indicator of the chosen cell. With
`G = (P − L₀)/(8N)`, the readout gives `dU = GW`, `dW = GᵀU`. Join these
before reversing the projection and final norm. If a long game spans groups
of 100 and 5 targets in an update containing just these, both divide by 105,
not 100 and 5. Otherwise the last five each get twenty times the weight.

For any linear map `Y = XWᵀ` with weights W, `dX = dY W` and
`dW = dYᵀ X`. Reverse a block from its second skip: pass `dX₂` to X₁
directly and also back through down, GELU, up and normalization.
GELU multiplies feedback by `Φ(z) + z φ(z)`,
where φ is the standard normal density. Send the combined `dX₁` to X and
also through O, attention, Q/K/V and their shared input norm.

For one norm row x let `a = 1/√(mean(x²) + 10⁻⁶)`, `z = ax`, `y = z ⊙ γ`
with gain γ (ones if fixed). For `g = dy ⊙ γ`,
`dx = a(g − z mean(g ⊙ z))`; learned `dγ` sums `dy ⊙ z` over rows.
The norm needs its actual input, including any rounding of the skip sum.

**Two ways into a score.** For ordinary and use attention let `Zₐ = dY Vᵀ`,
where Y is the head output before joining.
Softmax subtracts the weighted mean feedback in each visible row:
`B = A ⊙ (Zₐ − rowsum(A ⊙ Zₐ))`. Subtract the same scalar across that row.
Here `dS = B`. For an active use head, add `B/2` to feedback from future
uses of E′ (zero beyond the final visit); call their sum Hₑ.

Reverse the matching route next. Both centerings reverse by the same
centering, since C is symmetric. The write and its two products give:

- `G = Hₑ ⊙ (1 − T²)/2` into the write argument and `L = G/2` into M.
  Use the actual tanh result, not a rounded carry.
- `dU₁ = L Rₚ`; the map receives `J = orientₕ(Rᵀ dU₁)`.
  For head 1 this transposes back. Its R also appears on the right in
  head 0's product, so `dR = dU₁ Fᵀ + Lₚᵀ U₁ₚ` includes that partner.
- Compute the route softmax derivative B with **`Zₐ = dY Vᵀ + C dR`**.
  Thus `dS = B + GC` including the direct score write, and
  `dE = J + (Hₑ + B)/2` including carry and route bias.

The dot product of matching dY and Y rows gives only the ordinary weighted
mean since `Y = AV`, and even that can fail for rounded Y. It misses the map term.
For every head `dV = Aᵀ dY`, `dQ = dS K/8`, `dK = dSᵀ Q/8`. Sum **unscaled**
board dS into each displacement by head, offset, decision and call.

**Back to the start.** For each visit in reverse, undo the exit norm,
reverse block pairs last to first, then undo the entry norm. Send its input
gradient in full to the previous x, times g to r, summed over rows to v_k,
and multiplied by r and summed over rows to g. Add every recall
and the initial x contribution before reversing root normalization. At the
last preparation add
`(dE₀ ⊙ (1 − E₀²)) C` to ordinary dS, using unrounded initialization.
Reverse the remaining preparation normally.

The cross skip sends feedback to spatial output both directly and via
queries. Reverse cross output projection and attention. Undo rotations with
opposite angles. Sum tag gradients by absolute square and reverse query
projection and norm. For slot j accumulate key and value gradients from
all 64 squares at **every** decision `t ≥ j` in that game.
Thus slot zero serves even the last target. Finish summing across groups at
unchanged weights before reversing those projections, time-output norm and
causal block. Inverse rotations apply there too. Hidden future entries get
zero. Sum event gradients into each corresponding embedding, including the
start vector for slot zero. Reverse the spatial block, adding by relative
square for positions; the fixed features need only the input weight gradient.
No disconnected inference cache substitutes for this training path.

**One weight update.** Sum tied calls, never average by visits. Check finite
values, then clip once: shrink the whole gradient proportionally if its
Euclidean norm over unique parameters exceeds the chosen bound. Advance
state once from this clipped gradient g. Master weights and persistent states
are FP32. The optimizer split is fixed; these numerical conventions are
proposals, with rates, hidden decay and clipping bound open by size and batch.

- **Muon** adjusts hidden matrices as wholes. Treat Q, K, V and O separately
  in every board, time and cross read, plus each FF expansion and contraction.
  Never split by head or combine projections. From zero momentum,
  `m′ = 0.95m + 0.05g`; the Nesterov lookahead is `X = 0.05g + 0.95m′`.
  Transpose if tall. Here b is the longer side. Divide by the
  larger of `10⁻⁷` and the square root of the sum of squared entries in FP32.
  Five Newton–Schulz steps push rows toward mutually perpendicular unit
  vectors, not an exact result:
  `A = XXᵀ`, `X′ = 3.4445X + (−4.775A + 2.0315A²)X` each step.
  With X restored to original orientation, rate η and decay λ,
  `W′ = (1 − ηλ)W − η · 0.2√b · X`. The polynomial follows
  [Jordan, Definition](https://kellerjordan.github.io/posts/muon/);
  the gain follows [Moonlight, Eq. 4](https://arxiv.org/html/2502.16982v1).
  We floor the norm instead of adding Jordan's epsilon. For that and
  the momentum convention see `_zeropower_via_newtonschulz` and
  `_single_tensor_muon` in [v2.15.0](https://raw.githubusercontent.com/pytorch/pytorch/v2.15.0/torch/optim/_muon.py),
  for equations only. CubeCL is the sole proposed compute stack.
- **AdamW** adapts individual entries everywhere else: input, positions,
  displacement, event vectors, tags, gains and move projection. From zero,
  average g and its elementwise square exponentially, retaining 0.9 and 0.95
  of the respective old moments and filling the balance with new values.
  At update t starting at one divide each by `1 − retention^t`. Subtract
  `η m̂/(√v̂ + 10⁻⁸)` using these corrected first and second moments, no
  decay here ([AdamW, Algorithm 2](https://arxiv.org/html/1711.05101v3),
  with our settings).

## When more thought hurts

```text
[readable evidence] --> [selective effect] --> [better decisions and play]
```

**Would better-looking maps be enough?** No. Diffuse attention can erase
contrasts. Sharp scores can swamp the bias and saturate tanh. Different
promotions share endpoints. The same queen capture belongs to both knight
lines: a weighted sum can combine evidence from incompatible continuations.
It is neither a tree of replies nor a guarantee of coherent reasoning.

- Ordinary geometry may suffice. [Chessformer §§3.2–3.3](https://arxiv.org/html/2605.19091v1)
  mixes board-dependent geometric templates and uses endpoint scoring.
  A direct player with distinct layers could rediscover defenses each time.
- Remembering scores may suffice. [RealFormer Eq. 1](https://arxiv.org/html/2012.11747v3)
  carries scores before softmax. [Edge-augmented Graph Transformer Eqs. 5–7](https://arxiv.org/html/2108.03348v3)
  links scores and evolving edge features. [Higher Order Transformers Eq. 8](https://arxiv.org/html/2412.02919v2)
  factors attention across axes. None establishes a gain from transporting
  signed chess evidence rather than just retaining it.
- Recall itself may interfere. [Huang et al. §3.4.2, Table 3](https://arxiv.org/html/2610.23036v1)
  report that injecting prepared inputs into repeated middle layers helped
  passage comprehension on DROP but hurt MATH500 versus no injection. That's
  a learned injection in language models, not a test of our quarter recall.

A diagnostic that decodes d7 coverage only shows information is available.
Stronger evidence is a selective change in final preference on unseen
contrasts when only the relevant map cells **inside the products** change.
For example, on visit two add a small amount to opposite corners of a
two-by-two patch and subtract it from the others, preserving row and column
sums. Hold the incoming attention bias fixed. Unrelated patches or adding a
constant along a row should not give comparable effects. Choose the expected
response and cells without seeing the test families.

Even a selective effect needn't win games. Count late repairs **minus** new
blunders. If gains disappear on unfamiliar reversals or in unselected play
against the strongest simpler rival at matched training time and move
deadline, the extra work hasn't earned its place. Sparse evidence leaves
that question open.
