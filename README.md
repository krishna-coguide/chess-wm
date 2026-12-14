# chess-wm

A Rust 2024 workspace for a chess world model. The
[game library](crates/game/src/lib.rs) replays standard chess from the initial
position or a supplied FEN and selects legal moves from supplied scores.
There is no trained player. The `chess-wm` binary only starts, logs and stops.

```text
 crates/chess-wm/     the composition root (main.rs -> lib.rs::run)
 crates/game/         checked replay, decision inputs and legal move selection
 crates/game-records/ private monthly selection and whole-game replay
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
intact recent Lichess rated standard monthly export (2025 onward). Keep
source, work, reports and records private outside Git. Moves can identify
players. Match accounts only in memory for this run. No unprotected swap,
tracing, raw diagnostic capture or competing writers.

- Ordinary `Rated Blitz game`, standard start, `180+2`, `Normal` finish.
  Both pregame ratings 2400–4000, distinct named seats (case ignored),
  no unknowns, BOT title, tournament or setup. Titles and rating changes cannot qualify
  a seat. Only the [ordered export subset](crates/game-records/src/archive.rs):
  headers, blank line, one movetext line, blank line, all LF terminated.
- Require matching UTC dates and valid time, 2–599 plies (possible
  source cutoff at 600), exact legal SAN throughout and matching results
  consistent with `game::ending`. Resignation or agreement can end live play.
  Each seat's first displayed clock must be 180 seconds, then 2 through its
  previous reading plus 2, even on a live last ply. Only a forced final ply
  uses 0 through previous instead. Compression and rounding can show +3;
  we reject it. A low final clock on a source draw at 100 reversible plies
  can also fail: local automatic draw at 150, not 100 (mate first).
- Count and skip whole bad games, never salvage prefixes. Count matching
  copies once by case-sensitive Site key. Broken framing or a candidate key
  conflicting with another candidate or a recognized rejected claim aborts.
- Each seat needs ≥20 distinct such games across ≥7 UTC start days in days
  1–14, either color. Freeze that evidence regardless of archive order. Only
  later games passing both seats supply targets: days 15–24 train, 25–26
  validation, 27–end test. For identical complete moves regardless of result,
  keep all distinct games in the earliest eligible set only. Sort by move line.

Yield is unknown. Active players and normal finishes are favored. No proof of
official non-provisional status or unaided human play. Don't pool months or assume unseen
players, positions or families. See [source limits](docs/calypso/learning.md#sources-and-limits).

**Prepare one month (rules v1).** Build from the worktree with
`nix develop -c cargo build --locked --release -p game-records --example records`.
Record the exact code revision privately. Check for Bash, GNU grep, cmp and
coreutils supporting the `mv` options below, and zstd with `--no-pass-through`;
don't assume the dev shell supplies them all. Budget 24 GiB available RAM
including decoder (not a guarantee) and ≥5 GiB extra disk above safety margins
after input. Limits: 64 KiB each for headers with separator and movetext line
including LF, 134,217,728 rejected keys, 1,048,576 candidates before deduplication.

In a private directory on one filesystem with immutable `source.zst` and no
`ready`, supply trusted variables: `tool` absolute path to `target/release/examples/records`,
`month` as YYYY-MM and `digest` the published lowercase SHA-256 for that month.
Use standalone noninteractive Bash with no inherited traps, never sourced or
conditional (`if`, `&&`, `||` can disable error handling). Check exit status.

```bash
exec 3>&2 2>/dev/null
trap 'echo "Private record preparation failed" >&3' ERR
set -euo pipefail
umask 077
ulimit -c 0
[[ $digest =~ ^[0-9a-f]{64}$ ]]
printf '%s  source.zst\n' "$digest" | sha256sum --check --strict --status
stage=$(mktemp -d ./pending.XXXXXXXX)
(
  cd "$stage"
  zstd -dc --no-pass-through < ../source.zst | "$tool" prepare "$month" > report
  head -n 3 report > expected
  "$tool" check | cmp -s expected -
  cat report
  printf 'v1 %s %s\n' "$month" "$digest" > source
  sha256sum source report train.uci validation.uci test.uci > hashes
  sha256sum source report train.uci validation.uci test.uci | cmp -s hashes -
  ok=$(grep -c ' ok$' expected)
  test "$ok" = 3
  rm -- expected
)
mv -T --no-copy --update=none-fail "$stage" ready
```

`prepare` streams decompressed input into `read_write_month`; `check` calls
`read_sets` to replay; `cmp` compares counts. Each set reports
filename, games, decisions and status. Check the arithmetic: frames equal
all first rejections plus duplicates, early and the three later counts;
`later_both` equals omitted plus all saved games. Empty sets report `shortfall`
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
printf 'v1 %s %s\n' "$month" "$digest" | cmp -s source -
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
