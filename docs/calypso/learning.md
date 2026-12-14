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

**Which games count?** For human learning, both players must have established
high strength in their own pool and time control. Exclude weak or uncertain
seats even for behavior. Pre-game ratings and quality checks select games;
they are not inputs. Ratings cannot certify quality or rule out bots and
hidden assistance. Selection costs examples and variety. Neither usable
yield nor transfer to unfamiliar opposition is known.

Require a complete legal history from the standard start or a supplied
opening position, not an isolated board, a guessed opening or a line with
missing moves. Reject inconsistent records. Resignation or adjudication can
end a game before mate; a recording cut short supplies no draw label. Imposed
opening moves are not evidence of voluntary expert choice.

- **Human records.** [Lichess open database](https://database.lichess.org/)
  (header, Chess games, Known issues) offers monthly standard rated exports
  under Creative Commons CC0, including commercial reuse, and flags erroneous
  results on 12 March 2021. That dedication concerns the exports, not everything
  on the site. [CC0 1.0, Other Information](https://creativecommons.org/publicdomain/zero/1.0/)
  leaves third-party privacy and publicity rights intact. Removing names does
  not guarantee anonymity: [McIlroy-Young et al., v1, §4.3, Table 2](https://arxiv.org/html/2208.01366v1)
  matched players using 100 query and 100 reference games each, not one game.
  Keep records private. Without separately authorized identity checks,
  overlap between training and test players remains unknown.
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

A million generated games averaging 100 searched moves each (counting each
side separately) cost **100 million searches** at one call per move before
retries or audits. If both sides always choose the same moves in the same
situations, restarting can repeat one game. Varying choices may cover more
positions without teaching anything about different human opponents.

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
