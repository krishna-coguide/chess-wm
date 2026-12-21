# What Calypso could learn from games

```text
[one game so far] --> [likely move]
                  --> [legal move]
                  --> [good move against this opponent]
```

**Would predicting a strong player make Calypso strong?** Not necessarily.
It might predict a risky capture perfectly and do better to decline it.
Calypso is a proposal. None of these tests is a Calypso result.
Public sources checked 13 December 2026.

[Calypso research library](README.md) ·
[What a game teaches](#what-a-game-teaches) · [Sources and limits](#sources-and-limits) ·
[Engine curriculum](#engine-curriculum) · [Conversion cost](#conversion-cost) ·
[Rules and exceptions](#rules-and-exceptions) · [Knowing the opponent](#knowing-the-opponent)

## What a game teaches

```text
[past and board] --> [prediction] --> [compare]
                                         ^
[actual move] ---------------------------+--> [next history]
```

**Why keep both sides in order?** Each move is an answer once and evidence
thereafter. If Black repeatedly declines a trade when given the choice,
noticing that may help predict Black's next decision. The same incentive
applies to White. A forced reply stays in the game but tells us nothing
about preferences.

Take an invented line, `1.e4 e5 2.Nf3 Nc6` (White moves first; N means knight).
After `1.e4 e5`, White's target is `Nf3`. Only after that knight move does it
enter Black's view, with `Nc6` now the target. Replace the continuation with
`2.Bc4 Nf6` (B means bishop). White's target changes, but with the same
model and calculation its scores must not change. Black now sees a different
board. Even choosing a [numerical scale](performance.md#three-directions) using later boards could leak the future.

**Training** minimizes the average negative log probability of the played
move: low probability costs more. [Each prediction](player.md#one-decision) sees every prior move
from the recorded start, piece snapshots and the side to move. No identity,
rating, style, clocks, result, check flag, rights or legal list.
**Raw** scores include impossible moves in the probability total.
**Inference** uses fixed weights. At play an independent rules check handles
endings and permits only legal moves after scoring. No teacher or search
supplies the answer.

Before adding teachers, judge that predictor on unseen games and in play.
The same observations support separate questions without changing its view:

- **Behavior:** How much probability went to the played move? Preserve natural
  frequencies within the selected group. Rechecking after strength training
  can reveal lost forecasting skill.
- **Rules:** Which moves were available? Independent replay can label the full
  legal set. Using it to teach is supervised learning, not discovery from play.
- **Strength:** What does a strong search engine prefer? Compare the played
  move and plausible alternatives offline, each forced first from the same
  history with a fresh equal search budget and the best defense the engine
  finds. Compare outcomes from the mover's side. An unscored move is unknown,
  not a loss. If unrestricted search and these comparisons disagree, withhold
  disputed answers unless independently resolved. Teach consequences, not
  labels like “trade queens.” Agreement measures imitation, not wins.
- **Results:** A final score is a delayed target about these players and this
  continuation, not the value of every earlier move. An engine estimate is
  neither exact truth nor human odds. Self-play could supply fresh outcomes
  where records are thin, but only for the players and strategies involved.
  Claims of discovery without engine labels require no such teaching upstream.

## Sources and limits

```text
[record] --> [eligible game] --> [observed decisions]
[analysis] --------------------> [estimated alternatives]
```

**Which games count?** Train only on engine play. A book may supply a
starting position, even one taken from a human game. Don't guess the missing
moves. Require legal replay from the recorded start. Keep unfinished and
adjudicated games that replay: the moves are targets, not the final score,
the engine analysis or a claim that the last board is terminal.

Use these records privately with attribution; don't redistribute the data or
infer permission to release weights. Retain source credits, notices, licences,
revisions and a record of filtering, cutting and conversion to UCI. Dataset
card tags aren't independent confirmation of upstream rights. Sources
checked 14 December 2026:

- [Stockfish fishtest](https://huggingface.co/datasets/official-stockfish/fishtest_pgns)
  (LGPL-3.0): long time control tests. Start at the supplied position.
  Tests often pair colours; the book can deliberately favour one side.
  Advancing by date also changes books and adjudication, not just strength.
- [LAION strategic game chess](https://huggingface.co/datasets/laion/strategic_game_chess)
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)): Stockfish
  self-play from move one, including added openings of unknown length.
- [Leela Chess Zero matches via groloch](https://huggingface.co/datasets/groloch/lc0_games)
  (mirror tag: [ODbL 1.0](https://opendatacommons.org/licenses/odbl/);
  no explicit licence found in the [match directory](https://storage.lczero.org/files/match_pgns/)):
  another engine family, many draws, no reliable date order. Exclude variants,
  given starts and games of exactly 450 plies, a likely cap that also catches
  some real endings.
- [Thomas Schweich's PAWN Stockfish 100M](https://huggingface.co/datasets/thomas-schweich/pawn-stockfish-100m)
  ([PAWN](https://github.com/thomas-schweich/PAWN), CC BY 4.0): sampled
  Stockfish 18 choices at increasing node budgets. Drop rows marked as
  reaching the ply limit, not every game of that length.
- [Zual chessGPT](https://huggingface.co/datasets/Zual/chessGPT) (MIT tag):
  Stockfish self-play with random legal moves substituted 5% of the time.
- [TCEC Chess S29-final](https://github.com/TCEC-Chess/tcecgames/releases/tag/S29-final)
  ([PGNs](https://github.com/TCEC-Chess/tcecgames/blob/3dd69a40b3cf6ccc74144df7411ef4e8e2140286/README.md)
  under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)):
  traditional competition games from top engines, including book moves.

**What can't they teach?** Human play. A prediction describes choices in
these selected games, not a person's likely reply or the best response.
Even a mistake that gets punished is itself a training target, and the
reply may be weak. Check both colours separately in play, including whether
XL takes mate in one and avoids offering it.

- **Engine analysis.** Running unmodified Stockfish differs from distributing
  its binaries, which brings license and corresponding source obligations.
  The license covers output only if its content itself constitutes a covered
  work ([Stockfish 18, Terms of use](https://raw.githubusercontent.com/official-stockfish/Stockfish/sf_18/README.md);
  [GNU General Public License v3, §§2, 4–6](https://raw.githubusercontent.com/official-stockfish/Stockfish/sf_18/Copying.txt)).
  This does not clear new labels or weights for release.
- **Existing labels.** [Ruoss et al., ChessBench v2, §2.1 and Figure 1](https://arxiv.org/html/2402.04494v2)
  shuffled boards, not whole histories. Best moves come from Stockfish 16
  action estimates (50 milliseconds per action), not the human choices.
  Even across months, 14.7% of test boards from 1,000 March 2023 games
  appeared in training from ten million February games, mostly early positions.
  Dates alone cannot establish novelty. Strong-only selection is unverified.
  The [release terms, revision 90ae0e6, License and disclaimer](https://raw.githubusercontent.com/google-deepmind/searchless_chess/90ae0e6b121673fc3079aaeffa047580bb600c0a/README.md)
  distinguish Apache 2.0 software, CC0 Lichess portions and Creative Commons
  Attribution 4.0 for the remaining data and released weights. When sharing
  covered material, retain supplied credits, notices and applicable links,
  mark changes and include the license or its link
  ([CC BY 4.0, §3](https://creativecommons.org/licenses/by/4.0/legalcode.en)).

## Engine curriculum

```text
[earlier tests + cheap mistakes] --> [later tests + higher node budgets]
[normal openings] ---------------------------------------------------->
```

**How much play?** [XL's target](performance.md#counting-useful-work) is
10,000 real decisions/s. Count both sides: one ply is one decision. Of
24.5 billion plies, reserve about 2% for validation and test. Training once
on the rest takes `24.5 × 0.98 / 0.864` ≈ 27.8 days **if** the target holds.
Treat the stages as difficulty pools: draw each game's stage at random by
weights the lead sets, starting mostly with S1 and shifting weight to
harder pools when progress stalls. Read each pool's files in order and
every game at most once. Stop training when XL reaches about 2500 Elo
against Stockfish set to `UCI_Elo 2500`, not after a fixed time. If XL needs
more data after S4, add stages of new games. Never train on test games.

Initial budget by stage, including held-out sets. Games in millions; normal
and mistakes are shares of games, not plies or rates of incorrect play.

```text
stage  plies  fishtest dates    fish  LAION    Lc0  PAWN nodes noise  TCEC  games normal mistakes
S1     2.45B  2018-05..2019-12  7.43   2.58   2.70  3.07     1  0.30     -  16.08    33%      21%
S2     5.39B  2020-01..2021-12 18.82   5.67   6.74  4.04   128  0.15     -  35.42    35%      12%
S3     6.86B  2022-01..2023-12 24.43   7.22   9.08  4.73   256  0.15     -  45.61    36%      11%
S4     9.80B  2024-01..2026-12 35.67  10.83  15.85  1.69   256     - 0.033  64.07    42%       3%
```

- **Normal:** LAION, Lc0 and TCEC teach play from move one. They show
  mainstream, book-like choices, not necessarily free engine choices.
- **Mistakes:** PAWN and noise enter after ten plies. Replay those moves,
  then use the resulting FEN as the start. This avoids teaching sampled
  openings but loses those ten plies of history, including repetitions.
  It isn't a loss mask. Both players' remaining moves are targets.
- Plan on mean plies of 151 for fishtest, 190 LAION, 136 Lc0, 145 TCEC,
  97 noise and 143.8/133.5/116.1 for the three PAWN tiers after cutting.
  Replace means with measured yields. Keep the ply budget, not the game
  count. Fishtest fills the remaining plies, with up to one file extra.

[Stream](../../README.md#stream-one-stage) in that order of stages. Start
with fishtest strides around 6/13/13/14 respectively, adjusting for measured
yield with approval. Use `nodes_0001`, `nodes_0128` and `nodes_0256`
under PAWN's `train/` in the indicated stages. For noise take data rows
1–300,000, then 300,001–450,000 and 450,001–600,000. Never repeat a game.

Before mixing, sum each source's train plies. If over 2% short of its
budget (98% of games × mean plies), add the next rows or files from that
source and window. Stop for fresh approval if the window runs out, a
source differs by over 10% from plan, normal games fall below 25% or
mistakes are missing from S1–S3. Review the real S1 report and common
opening replies and obtain lead approval before S2. The ramp is a
hypothesis, not an Elo measurement.

### Conversion cost

```text
[download] --> [one ordered prepare] --> [parallel replay] --> [mixed files]
```

**Could conversion keep up with XL's target?** In a small six-source trial, yes.
On 14 December 2026 on a Linux x86-64 development machine (Xeon Platinum
8488C, release build, DuckDB 1.5.2), two May 2018 tests, TCEC, 10,000 noise
rows, LAION shard 0070, the first 500,000 Lc0 rows and the last 2,000-row
one-node PAWN shard yielded 753,850 games and 112,572,422 plies. Counting
one deliberate repeated batch (all valid games dropped), serial download,
preparation, replay and compression took 654 s. The largest process reached
590 MiB. Outputs averaged 750 bytes/game plain and 274 compressed; LAION
averaged 948 and 345. Allow for larger files, accumulated keys and skips.

- LAION and Lc0 prepared about 7,600 and 11,100 input games/s, including
  decoding and output, but one `records check` replayed only about 1,090
  and 1,590 kept games/s respectively. Hence eight concurrent finishes;
  only preparation must follow the global duplicate order.
- Mean kept plies were 189.5 LAION, 135.6 Lc0, 144.7 TCEC, 96.9 noise and
  139.0 PAWN. The two early tests averaged just **119.4** (88 duplicates in
  20,165 frames, 0.44%). At that yield S1 would need about 9.4M fishtest
  games rather than 7.43M, enough to require a new decision. Two tests
  don't establish a window mean.
- Fetching two files ahead while checking earlier batches took 404 s in all
  (279,000 plies/s). All eight batch manifests matched the serial run byte
  for byte. Each run fetched 1.84 GB. From launch to the start of `prepare`,
  including verification and counts, the serial LAION and Lc0 batches read
  about 56 and 97 MB/s respectively.
- Mixing into four training files took another 270 s including replay of
  all 16 outputs and six overlap checks. All per-source and per-set counts
  matched. With 24 CPUs available, sampled peak process RSS summed to about
  1 GB during conversion and 0.71 GB during mixing. Additional disk use
  peaked around 1.91 GB and 0.97 GB respectively in those samples.

What if that overlapped rate held? Hours below cover the batches, **not**
the stage mix, review or copying. These are scale estimates, not deadlines:
the trial had more UCI than PGN, almost no previous keys and smaller files.

```text
stage             S1    S2    S3    S4
fetch, GB         43    63    76    70
convert, hours   2.4   5.4   6.8   9.8
```

Downloads assume about 0.89/0.77/0.97/1.17 kB per fishtest game (early
sample, then each window's compressed archive bytes over estimated game
counts). Charge whole files including repeated downloads across stages:
2/4/4/7 LAION shards at 525 MB, 1/3/4/6 Lc0 at 1.34 GB, 54/68/72/27 PAWN
at 620 MB, 360 MB noise each in S1–S3 and 27 MB TCEC in S4. Recalculate
from the actual list and accepted plies, including any extra files.

## Rules and exceptions

```text
[same pieces] --> [different rights] --> [different legal moves]
[same legal moves] --> [different race] --> [different good moves]
```

**Can legal play hide failure?** Yes. In [Marosi and Antal, v1, §§2.2, 4.1–2, 4.8, Figure 2](https://arxiv.org/html/2611.24844v1),
chess models with about 64 million parameters saw replies to check in context.
Without training targets for these replies, the final model put 48% of its
probability on moves that would be legal but for the check, versus 2% with
full supervision. That was over 8,313 in-check positions from 2,000 held-out
games. Where at least two legal replies existed, the top **legal** prediction
still matched the played move 64% versus 68% of the time. Different vocabulary
and 2024 Lichess pool (both ratings at least 1,500); neither a proposed cutoff
nor a Calypso result. The comparison does not specify device or precision.

**Which rook moved?** Try this hand example. R means rook, Q queen, K king;
`O-O` is short castling. Start with
`1.Nc3 Nf6 2.d4 d5 3.Bf4 e6 4.Qd2 Be7 5.Nf3 O-O 6.e3 c6 7.Bd3 a6`.

- `8.Rg1 Nbd7 9.Rh1 b5` returns the h-rook; only long castling remains.
- `8.Rb1 Nbd7 9.Ra1 b5` returns the a-rook; only short castling remains.

In both, Black's b-knight went to d7. Continue `10.h3 h6 11.a3 a5`.
The last four board views coincide across histories. Both corridors are
empty and the king's paths safe, but returning a rook never restores its
right ([International Chess Federation, Arbiters’ Manual 2026, Laws, Art. 3.8.2](https://arbiters.fide.com/wp-content/uploads/Publications/Manual/Arbiter-Manual-2026.pdf)).
The raw scores should favor e1–c1 over e1–g1 in the first game and reverse
in the second. A board-only guess cannot do that. Filtering out the illegal
castle hides a wrong ranking. Neither castle need be best.
Report raw illegal probability and illegal first choices separately.
The [XL run](../../README.md#xl-run) reports both at each held-out save.
A probe, a separate test trained to read rights from frozen internal states,
can show information is available, not that the player used it.

**Block or chase?** In two composed endings Black has only a king on c8 and
moves first. White has a king on b5 and one pawn. With the pawn on c5 or g5,
Black can move to b8, b7, c7, d7 or d8. None is attacked. A plus means check,
x means capture.

- **c5:** `Kb7` faces White's king across one square, denying its advance
  (opposition). A push can lead to `c6+ Kc7 Kc5 Kc8 Kb6 Kb8 c7+ Kc8 Kc6`,
  stalemate: the pawn covers b8 and d8, the king covers b7 through d7,
  and Black is not in check. Instead `Kd7` allows `Kb6`, escorting the pawn.
- **g5:** The pawn can run alone. After `Kb7 g6 Kc7 g7 Kd7 g8=Q`, White has
  a new queen. But `Kd7 g6 Ke7 g7 Kf7 g8=Q+ Kxg8` catches it.
  Moving White's king to d5 with that pawn should still favor the chase:
  a control against switching on every edit.

These lines suggest a reversal. They prove neither reachability nor best play
and omit replies. Evidence needs legal histories with the game still live.
Verify every legal move's result independently from Black's perspective.
Account for stalemate, repetition history and moves since a pawn move or
capture. A third occurrence can support a claim, even by intended move;
a fifth draws automatically (same Laws, Arts. 5 and 9). A predicted draw
doesn't establish immediate repetition. Exclude unresolved cases.

Require disjoint sets of best moves: otherwise a common third move can pass
both boards. Count a pair only with both strict rankings correct, the favored
candidate optimal on each, and both unfiltered first choices optimal. Allow
ties among best moves on controls. Compare against shortcuts like chasing
all g-pawns. Hold out whole games and families, reflections, transpositions
(different paths to the same position), alternatives and descendants across
all sources, including probe fitting. Reserve opportunities even when refused,
such as a returned rook with clear castling paths. Keep these examples out of
scoring. Assess uncertainty by independent family, not by position.
Unknown exposure, including through teachers, limits transfer claims.

## Knowing the opponent

```text
[earlier choices] --> [reply forecast] --> [our choice] --> [game points]
```

**Does a better forecast earn points?** Only if it changes our decision to
our advantage. An opening plan or a broad guess at strength may explain the
forecast. Even fresh games can reward recognizing familiar opponents.
In [Park et al., v1, §2, Figures 2–3](https://arxiv.org/html/2412.01003v1),
training on fresh sequences from a fixed pool of random transition rules
first reduced error in predicted transition probabilities on familiar and
new rules. Then error rose only on new ones in Figure 3c. These were
synthetic sequences, not chess. A new game need not test a new opponent.

Imagine equally strong, unseen computer opponents A and B. Look for different
voluntary choices in legal histories both could produce.
Match our moves, turn number, recent moves and boards, side, castling rights,
legal en passant captures (special pawn captures after a double step), clocks
and all future repetition possibilities.
A common pawn advance after convergence rules out returning to earlier boards.
For example, take `1.d4 Nf6 2.Nf3 d5` or `1.d4 d5 2.Nf3 Nf6`, then
`3.c4 e6 4.Nc3 Be7 5.e3 O-O 6.Bd3 c5`. For board-only responders, assigning
Black's early order at random independently of the opponent makes a negative
control: the order tells us nothing. A change alone proves little.

- **Forecast:** Cross each informative history with each actual responder.
  Given the same next move by us, score reply probabilities before revealing
  the reply. Evidence for A should help against A and the reverse against B,
  beyond a board-based forecast and a simple strength estimate. Hold early
  clues fixed; vary later voluntary choices at a second convergence. Does
  contrary evidence change the forecast again?
- **Decision:** Back at our turn, change only which past Calypso sees for one
  decision. For each actual responder keep its state, clocks and randomness
  fixed across the pair. Restore the true history immediately afterward,
  with identical continuation policies. Identical choices must replay
  identically. Measure whether changed choices help selectively.
- **Points:** Score one for a win, half for a draw and zero for a loss.
  Human records cannot say what an unplayed move would earn.
  Even successful crossings in simulation can mislead.

Suppose A and B are equally likely and show cue X with probabilities 0.51
and 0.49 respectively. Move x earns expected points 0.90 and 0.40 against
A and B; y earns 0.30 and 0.80. Assume these payoffs depend on the opponent,
not the cue. Choose x after X and y otherwise. Selecting only correct matches
gives (0.90 + 0.80)/2 = **0.85**. In reality:

- Against A: 0.51 × 0.90 + 0.49 × 0.30 = 0.606.
- Against B: 0.49 × 0.40 + 0.51 × 0.80 = 0.604.
- Overall: (0.606 + 0.604)/2 = **0.605**, below (0.90 + 0.40)/2 = **0.65**
  for always choosing x.

Demand gains on paired, unselected games at natural frequencies over both a
strong fixed baseline and the best simple history-blind rival at equal time.
Report coverage and harm against switching or reactive opponents separately.
Uncertainty belongs to independent opponents and opening families, not
individual moves. Sparse matches or gains compatible with zero settle nothing.
