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
                      CubeCL kernels and opt-in Pilot scoring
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

- The [reader](crates/game-records/src/archive.rs) expects LF-terminated tag
  lines, a blank line, then movetext through a result token (including `*`)
  and a blank line or EOF. Missing frames or broken framing abort the run.
- Count and skip whole games for a variant other than Standard or normal,
  invalid start, failed move replay or length outside 2–599 plies. Append
  `0 1` to four-field FENs. Omit the standard initial FEN. Ignore comments,
  check suffixes and results; keep adjudicated and unfinished games that
  replay. Drop duplicate lines within this file. Order by FNV-1a 64 of the
  line without LF, breaking ties by line.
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
deduplication, with a 256 KiB input frame budget.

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
  gzip -dc < ../source.pgn.gz | "$tool" prepare pgn > report
  head -n 3 report > expected
  "$tool" check | cmp -s expected -
  cat report
  printf 'a11434f5ccdc5b7ad9ce4266b5cf6aa1dc4e29d0 %s %s\n' "$path" "$digest" > source
  sha256sum source report train.uci validation.uci test.uci > hashes
  sha256sum source report train.uci validation.uci test.uci | cmp -s hashes -
  ok=$(grep -c ' ok$' expected)
  test "$ok" = 3
  rm -- expected
)
mv -T --no-copy --update=none-fail "$stage" ready
```

`prepare` streams decompressed input into `read_write_games`; `check` calls
`read_sets` to replay; `cmp` compares counts. Each set reports
filename, games, decisions and status. Check the arithmetic: frames equal
skips plus duplicates plus saved games. Empty sets report `shortfall`
even with successful tool exit. Never relax selection. On any failure (including
producer, limits, storage, interruption or shortfall), reject the run. Never
use pending files; retry from verified input in fresh space. No crash durability
or protection against hostile filesystem changes.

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
sha256sum source report train.uci validation.uci test.uci | cmp -s hashes -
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
