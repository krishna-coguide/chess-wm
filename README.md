# chess-wm

A Rust 2024 workspace for a chess world model. The
[game library](crates/game/src/lib.rs) replays standard chess from the initial
position or a supplied FEN and selects legal moves from supplied scores.
There is no trained player. The `chess-wm` binary only starts, logs and stops.

```text
 crates/chess-wm/     the composition root (main.rs -> lib.rs::run)
 crates/game/         checked replay, decision inputs and legal move selection
 crates/game-records/ private fishtest conversion and whole-game replay
 crates/calypso-compute/
                      CubeCL kernels and opt-in Pilot scoring and training
 libs/                every direct dependency, a git submodule at a release tag
 nix/                 the dev shells' tools: Prime Agent, the Firecrawl CLI
 skills/              agent skills: planner, orchestrator, orchestration-lead, ...
 docs/conventions.md  the binding code conventions
 AGENTS.md            how agents (and people) work in this repository
```

[Calypso research library](docs/calypso/README.md): a proposed chess player.

## Setup

The repository is used as a bare clone with one worktree per piece of work
(`AGENTS.md`, "Repository layout"):

```bash
git clone --bare https://github.com/krishna-coguide/chess-wm.git ~/chess-wm.git
git -C ~/chess-wm.git config remote.origin.fetch '+refs/heads/*:refs/remotes/origin/*'
git -C ~/chess-wm.git worktree add main main
git -C ~/chess-wm.git/main submodule update --init --recursive
mkdir -p ~/chess-wm.git/.prime/agent && ln -s ../../main/skills ~/chess-wm.git/.prime/agent/skills
```

Then, from a worktree, with Nix (flakes enabled):

```bash
nix develop            # nightly Rust (default); nix develop .#stable for stable
just                   # the gate: fmt, clippy -D warnings, tests, nixfmt, git diff --check
cargo run -p chess-wm  # runs until SIGINT or SIGTERM
nix build              # the package, built with stable Rust
```

## Private game records

Get separate lead approval before obtaining or processing real data. Use one
[Stockfish fishtest PGN](https://huggingface.co/datasets/official-stockfish/fishtest_pgns)
(dataset card: LGPL-3.0, revision `a11434f5ccdc5b7ad9ce4266b5cf6aa1dc4e29d0`).
Record its path and compressed SHA-256 (`lfs.oid` from the tree API at that
revision) in a private manifest. Use standard chess only: check the matching
test `.json` at that revision and exclude `args.book` containing `FRC` or
`960` (case insensitive). Keep source, work, reports and records private
outside Git. No unprotected swap, tracing, raw diagnostics or competing writers.

Use `records prepare <pgn|san|lines> <seen-keys> [10]` with LF-terminated input:

- `pgn`: tag lines, a blank line, then movetext through a result token
  (including `*`) and a blank line or EOF. Missing frames or broken framing
  abort the run. Append `0 1` to four-field PGN starts.
- `san`: one game per line from the standard start, numbered SAN (`1.e4 e5`
  or `1. e4 e5`), optional result including `0.5-0.5`.
- `lines`: one game per line in the reader's UCI form below, with or without FEN.
  Both line forms require at least one valid game before checking earlier keys.

The [converter](crates/game-records/src/archive.rs) applies these rules:

- Count and skip whole games for a variant other than Standard or normal,
  invalid start, failed move replay or length outside 2–599 plies. Omit the
  standard initial FEN. Ignore SAN comments, check suffixes and results;
  keep adjudicated and unfinished games that replay.
- Optional `10` requires input without FEN. After full replay, skip games
  shorter than 12 plies; write the rest from the FEN after ten plies,
  discarding earlier history. This does not change the set.
- Supply concatenated `keys` files from earlier runs, or `/dev/null` for
  the first. Limit: 536,870,912 little-endian u64 values (4 GiB). Hash the
  complete canonical line and the emitted line without LF using FNV-1a 64.
  Drop a game if either hash was seen earlier. Within the run deduplicate
  by full hash then emitted hash; order by emitted hash. Write their sorted
  unique union for kept games to `keys`. If every valid game was seen,
  preparation succeeds with empty sets and empty `keys`. Hash collisions
  can cost games (about 0.001 expected false drops over 170 million games).
- Split by supplied start or, without FEN, the position after ten plies
  (final position if shorter). Hash the first four canonical FEN fields,
  writing `-` for en passant unless a legal capture exists. Take the high
  64 bits of the FNV-1a 64 hash times 100: 0 validation, 1 test, otherwise
  train (98/1/1 target shares, not quotas). Never train on test. Equal keys
  stay together, but other positions can overlap. See [source limits](docs/calypso/learning.md#sources-and-limits).

**Prepare one file.** Build from the worktree with
`nix develop -c cargo build --locked --release -p game-records --example records`.
Record the exact code revision privately. Check for Bash, GNU grep, cmp,
gzip and coreutils supporting the `mv` options below. Allow space for all
outputs and memory for all retained lines: at most 4,194,304 games before
deduplication, with a 256 KiB input frame or line budget.

In a private directory on one filesystem with immutable `source.pgn.gz` and no
`ready`, supply trusted variables: `tool` absolute path to `target/release/examples/records`,
`path` the manifest path and `digest` the published lowercase SHA-256.
Use standalone noninteractive Bash with no inherited traps, never sourced or
conditional (`if`, `&&`, `||` can disable error handling). Check exit status.

```bash
exec 3>&2 2>/dev/null
trap 'echo "Private record preparation failed" >&3' ERR
set -euo pipefail
umask 077
ulimit -c 0
[[ $digest =~ ^[0-9a-f]{64}$ ]]
printf '%s  source.pgn.gz\n' "$digest" | sha256sum --check --strict --status
stage=$(mktemp -d ./pending.XXXXXXXX)
(
  cd "$stage"
  gzip -dc < ../source.pgn.gz | "$tool" prepare pgn /dev/null > report
  head -n 3 report > expected
  "$tool" check | cmp -s expected -
  cat report
  printf 'a11434f5ccdc5b7ad9ce4266b5cf6aa1dc4e29d0 %s %s\n' "$path" "$digest" > source
  sha256sum source report keys train.uci validation.uci test.uci > hashes
  sha256sum source report keys train.uci validation.uci test.uci | cmp -s hashes -
  ok=$(grep -c ' ok$' expected)
  test "$ok" = 3
  rm -- expected
)
mv -T --no-copy --update=none-fail "$stage" ready
```

`prepare` streams decompressed input into `read_write_games`; `check` calls
`read_sets` to replay; `cmp` compares counts. Each set reports
filename, games, decisions and status. Check the arithmetic: frames equal
skips plus duplicates plus seen plus saved games. Empty sets report `shortfall`
even with successful tool exit. For this one-file recipe reject a shortfall.
On any failure (producer, limits, storage or interruption), reject the run. Never
use pending files; retry from verified input in fresh space. No crash durability
or protection against hostile filesystem changes.

The last report line covers only games kept in this run:

- `starts` counts distinct split keys. `top` is the most common key's share
  of games. `effective` is the number of equally common keys with the same
  entropy: `exp(-sum(f ln f))` for key shares `f`, or zero without games.
- `positions_10`, `positions_20` and `positions_40` count distinct board
  hashes over games reaching that ply, counting from the emitted start.
- `overlap_20` and `overlap_40` estimate how often a test game's board at
  that ply appeared anywhere in train, including starts and final boards.
  Count matches over sampled test games at each ply within this run only.
  Both measures use Zobrist hashes; overlap samples hashes divisible by 16
  (limit 67,108,864 sampled train positions, 512 MiB). Empty ratios read `0/0`.
- `mate_white` and `mate_black` count mates delivered by each side.
  `draw_rule` counts forced draws detected by `game::ending`; `unfinished`
  counts remaining games regardless of the recorded result.

**Check before reuse.** At publication, keep a trusted private copy of
`ready/hashes` separately. Before use, even without the archive, run inside
`ready` under the same shell rules with the approved variables and `trusted`
set to its absolute path. Replay alone can't prove provenance or completeness.

```bash
exec 3>&2 2>/dev/null
trap 'echo "Private record preparation failed" >&3' ERR
set -euo pipefail
umask 077
ulimit -c 0
cmp -s hashes "$trusted"
printf 'a11434f5ccdc5b7ad9ce4266b5cf6aa1dc4e29d0 %s %s\n' "$path" "$digest" | cmp -s source -
sha256sum source report keys train.uci validation.uci test.uci | cmp -s hashes -
expected=$(mktemp ../expected.XXXXXXXX)
head -n 3 report > "$expected"
"$tool" check | cmp -s "$expected" -
rm -- "$expected"
```

[`game_records::read_game`](crates/game-records/src/lib.rs) reads one game per
LF-terminated line (up to 3,691 bytes including LF). Use `UCI_MOVES` for the
standard start or `FEN<TAB>UCI_MOVES` with one ASCII tab. The FEN must match
owlchess's six-field standard chess rendering, with fullmove number 1–49,710
to leave room for replay. History starts there. Give 2–599 lowercase absolute
UCI plies separated by single ASCII spaces (promotion suffix `q`, `r`, `b` or
`n`). No padding, comments or results. Discard on error.
For every ply `t` from zero, including forced and last moves, use only
`&record.events[..t]` (absolute history after implicit start) and
`record.decisions[t].rows` (current and up to three previous boards in mover
frame, actual side). The mover-frame `target` is for loss only. No future
length, other games, metadata or legal hints. See [one decision](docs/calypso/player.md#one-decision).

## Pilot scoring

With separate approval, use the [SM120 package and device checks](AGENTS.md#development-environment)
on one isolated full RTX PRO 6000 Blackwell Server Edition. This is a finite
score run, not training. Use the lead's verified, frozen Stockfish self-play
samples outside Git: 4,096 whole training games and 64 different games from
validation, in the one-game-per-line UCI format above. Leave test untouched.
Check private hashes before reuse; the scorer cannot prove provenance.

Use a clean, private working directory and environment, warnings enabled,
no optional CubeCL logging, unprotected swap or core dumps. With `out` the
verified package path, run separately under external deadlines:

```bash
"$out/bin/train" score sample.uci
"$out/bin/train" score reserved.uci
```

Each run scores the first 64 games at three visits. It prints the decision
count, total loss in nats and mean per decision across all 20,480 move choices.
Require the approved device at CUDA index zero, matching PCI address, finite
results, successful drain and shutdown, clean diagnostics, exit and device
release. Reject the run on failure or missing evidence.

## Pilot training

With separate approval, run the [step check](AGENTS.md#development-environment)
first. Use the same device, deadlines, privacy and exit checks as for
[scoring](#pilot-scoring). Freeze and privately hash the exact build and
both samples together. Use 4,096 games from `train.uci` in the same order
on each pass and 64 disjoint games from `validation.uci` for scoring only.
Do not train on validation or read `test.uci`.

Run each command in a **new empty directory** on private persistent storage
outside Git (`umask 077`, `ulimit -c 0`). Use absolute paths. First run:

```bash
"$out/bin/train" start "$sample" "$reserved"
```

This scores both windows before training and after two complete passes.
Require clean shutdown and exit, verify `checkpoint` and `loss.csv`, then
sync and publish the whole directory by same-filesystem rename without
replacement (`mv -T --no-copy --update=none-fail`). Sync the parent as
well. Pin this generation with the trusted private hashes. Recheck those
hashes before continuing from that immutable directory in a fresh process:

```bash
"$out/bin/train" resume "$sample" "$reserved" "$prior"
```

Resume checks the pass-two training count and mean (absolute difference
at most 0.00001 nats), then trains passes three and four. Verify and publish
as above. The pass-four checkpoint is final. On any failure, discard the
unpublished directory and keep the last verified generation. Never reuse
partial files.

Each CSV row gives `pass,step,visits,roots,loss,reserved_loss`. Updates use
one or three visits and leave the final column blank. Comparison rows use
three visits on the first 64 training games and on validation. Standard
output gives both decision counts and mean losses. Check consecutive updates
across both files, both depths trained, equal comparison counts per window
and all finite results. Require strictly lower training loss at pass four
than at pass zero; do not select the best pass. Record elapsed time, batch
fill and peak host and device memory. This [training check](docs/calypso/performance.md#what-cubecl-supplies)
measures neither playing strength nor generalization.

## Skills

`skills/` holds the Prime Agent skills, loaded through
`.prime/agent/skills` when Prime Agent starts from the bare repo root:

- `planner`, `orchestrator`, `orchestration-lead`: plan an initiative, run
  its plan in waves of worker/reviewer lanes, and lead several at once;
  `compaction-instructions.md` is the summary format every role compacts with.
- `productivity-tools`: driving `gh` from an agent.
- `ponytail`, `ponytail-audit`, `ponytail-debt`, `ponytail-gain`,
  `ponytail-help`, `ponytail-review`: from
  [DietrichGebert/ponytail](https://github.com/DietrichGebert/ponytail),
  under its MIT license (`skills/ponytail/LICENSE`).
