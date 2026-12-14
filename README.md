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

## XL run

```text
stage reports + archives -> verified local files -> trainer -> sealed saves
                                                            -> bucket copies
```

**Lead only, with separate approval.** On the [GPU system](AGENTS.md#development-environment),
verify `/run/opengl-driver/lib/libcuda.so.1` after the switch. The system
no longer runs the initial user data at boot. Check the approved build
supports `train xl run`, then as root run `nix-env -p /nix/var/nix/profiles/calypso-train --set "$out"`.
Use `umask 077`, no tracing or core dumps, and persistent private storage.
Work from `/var/lib/calypso-xl` (root only). Keep `env`, `run.list` and
`run/` (including saves) on the root EBS volume.

Stage games in `/data/calypso-xl/data` on the instance-store NVMe.
Boot can continue without `/data`, but training and prefetch require the
mount. Keep the host up: a reboot preserves the NVMe, an instance stop
erases it. After a stop the lead must recreate the ext4 filesystem with
label `calypso-data`, mount it at `/data` and let prefetch restage from
the last sealed cursor before resuming.

**Trainer.** The service runs this command from `run/`. Use a separate
private directory and list for probes. The caller verifies every file first.

```text
train xl run <run.list> <data> <multiplier> <pass_roots> <update_moves> [stop_after|decay=D]
```

Use a positive, finite rate multiplier. Set the physical pass limit to
599–4,096 real moves and the update limit to at least that many. Actual
counts can be smaller. Pack whole games in file order,
close each update before the next game would overflow, and drain the tail of
each file. Within an update, sort each pass shortest first. One attempt
covers all its passes. A numeric veto before the optimizer skips and counts
those games instead of updating. The fourth veto within an hour seals a
save and stops. Errors after mutation discard all work since the last save.
See [XL rates and batches](docs/calypso/performance.md#xl-rates-and-batches).

A fresh run starts from seed zero. Otherwise resume the largest ten-digit
`saves/<attempt>/`, never `.staging`. Both limits must match. `stop_after`
is an absolute positive attempt number (optimizer steps plus skipped
updates). Exit 0 at that limit or completion, 65 for invalid input or data
or a full disk, 1 for other errors. The command reports both the saved and
requested multipliers on resume. Change rate only on an approved rollback.

**When to finish.** Use every staged training file once in report order,
weakest stage first. The target is about 50% of the points over a few
hundred games against Stockfish with `UCI_LimitStrength` enabled and
`UCI_Elo` set to 2500. Calypso plays the highest-scored legal move without
search. The lead uses matches on separate copies to decide when to stop.
The main run keeps the steady rate after warmup. Sum each stage's report
rows for the per-source totals.
The trainer checks consumed games and plies (including skips) at each EOF;
individual skips have no source label.

Use LF-terminated lines and single spaces in `run.list`. Stages `S<k>`
have positive decimal numbers without leading zeros, in nondecreasing
order. For each stage list all validation sources first (lowercase letters
and digits), then unique training basenames with four decimal digits.
Use `S<k>/train-NNNN.uci` and `heldout/S<k>-<source>.uci` under the data
directory. Never list tests. Append only. An optional final `end` means
no more files and forbids further changes. Leave it off the main run.

```text
heldout S<k> <source>
S<k> train-NNNN.uci <games> <plies>
end
```

The trainer polls every minute for missing data or, without `end`, more
files. A stage needs all its nonempty validation files. At each
save, score the first 512 games (all if fewer) per available stage and
source at main depth. Three consecutive rises in the move-weighted mean
over cells common to adjacent saves set `heldout-rising` in `status`.
It also gives the committed game count, moves/s over up to 100 updates,
and the last save's optimizer step and Unix time in milliseconds.

Save after an hour at an update boundary, at stage end, before waiting and
on a requested stop or completion, only after progress. Each save holds
`state` (version 2, including the list and optimizer), `cursor` (stage,
basename, number of committed lines), a `kept` marker for stage ends or
the first save of a UTC day, and these CSVs:

```text
loss.csv     attempt,step,stage,file,games,moves,passes,visits,loss_per_move,factor,multiplier,norm,unix_ms,feed_ms,passes_ms,update_ms,save_ms,skipped
heldout.csv  attempt,stage,source,games,moves,loss_per_move,score_ms
```

Losses are nats per move. Each loss segment starts after the preceding
save. `skipped=1` leaves loss and gradient norm empty. Time feed, passes
and optimizer separately; the last update row's `save_ms` covers scoring
through state sync. Each save logs mean milliseconds per attempt for that
segment, from game feed through the checked update. Use wall time for
end-to-end rates.

**Decay copy (lead only).** In a new private root, copy the list and the
latest complete `run/saves/<attempt>/` including `state`, `cursor` and both
CSVs. Stage verified validation files and enough unseen training games
from the cursor onward. Do not copy `go`, use the service directories or
share writable files with the main run. In the copy's `run/`, use the
same sizes and multiplier, replacing `stop_after` with `decay=2000` (the
lead's choice, not an implicit default). For `D` positive, the next `D`
optimizer steps use fractions `D/D` down to `1/D` of the usual rates.
Vetoes do not count toward `D`. The copy seals its last save and exits 0;
an explicit `end` too early is an error. If interrupted, start again from a
clean copy of the original save, not a partially decayed save. The main run
never reads the copy.

**Elo check (lead only).** Measure each finished decay copy's last
`state` against Stockfish on the GPU system, from a fresh directory:

```text
match <state> <elo> <pairs> [<book> [<concurrency>]]
```

Each pair plays one opening with both colors; without a book both games
start from the initial position. An empty `<state>` plays seed-zero
weights, for smoke tests only. Stockfish uses one thread, 16 MB hash,
`UCI_LimitStrength` and `UCI_Elo` at 120 s plus 1 s per move, the time
control its `UCI_Elo` is calibrated at (anchored to CCRL 40/4, see the
[Stockfish UCI wiki](https://official-stockfish.github.io/docs/stockfish-wiki/UCI-Protocol-and-Stockfish-Commands.html)).
Calypso gets a day plus a minute per move and never needs it. Concurrency
defaults to 6 games. The result lines (wins, draws, losses, points and Elo
difference with a 95% interval) go to stdout, the games to `match.pgn`
and all engine traffic to `match.log` (about 0.5 GB per 400 games).
Calypso uses CUDA device 0: run matches on a card the training run does
not use.

Ladder: 20 pairs at `UCI_Elo` 1500, 2000 and 2500 with the ladder book.
When the 2500 score is at least 40%, play 200 pairs at 2500 with the
confirmation book. Stop the main run when those 400 games score at least
50%; report the Elo difference and its interval.

Stage the two disjoint books once from the pinned fishtest book and check
both hashes:

```bash
curl -fLO https://github.com/official-stockfish/books/raw/37751b08db745aa02babfa74056dd1168b9da803/8moves_v3.pgn.zip
echo '7e1e9dd118b4bb97d8a8b5b8a790c86e21f8509d59a27d2883767d94477be02e  8moves_v3.pgn.zip' | sha256sum -c
unzip -p 8moves_v3.pgn.zip | tr -d '\r' > book.pgn
awk -v RS= -v ORS='\n\n' 'NR % 2 { tags = $0; next } { n = NR / 2 } n % 100 == 1 && n <= 2000 { print tags; print }' book.pgn > ladder.pgn
awk -v RS= -v ORS='\n\n' 'NR % 2 { tags = $0; next } { n = NR / 2 } n % 100 == 51 && n <= 20000 { print tags; print }' book.pgn > confirm.pgn
sha256sum -c <<'EOF'
46c2adb480d1146d58c2f8b2ee3324524fa546ae7b8218a80d2fc217bbd86670  ladder.pgn
88329c5c03b982a2a8426979b30d921472ea4872f1e7da7953514a01da7dfa4d  confirm.pgn
EOF
```

**Before a restore, rollback or production start after drills or probes,**
stop training, both timers and both copy jobs before switching `run`,
`run.list` or `env`. Keep prior run history intact. Resolve any `.bad`
markers, then start with fresh, empty `/data/calypso-xl/data/` and its `heldout/`
(root, mode 0700). A cached file beyond the new pair would escape the
startup hash check. Once the new run is in place, let prefetch stage from
its sealed cursor (or the list start) before starting training.

Write `env` privately (root, mode 0600), one `NAME=value` per line:

- `BUCKET`: S3 URL of the data root, no trailing slash. `PREFIX`: a fresh,
  relative output path under that root. Use simple names (letters, digits,
  dots, underscores and hyphens), no wildcards. Keep scratch and production
  separate. Never put these values in Git, the Nix store or logs.
- `MULTIPLIER`: approved rate multiplier (1 for the first measurement).
  `PASS_ROOTS` and `UPDATE_MOVES`: approved sizes, fixed on resume.
- `CAP_GB`: reserve on `/data` in whole GiB, at least 10. Download only with that
  much plus 4 GiB free, over 100 GiB free and under 90% used.

Check host and bucket regions, read access to the stages, read/write access
and `s3:ListBucket` for the run prefix. Disable versioning or expire old
versions, and expire incomplete multipart uploads. Only the upload service
writes this prefix. It never deletes objects.

Two timers run every ten minutes, even with training stopped. Prefetch
waits for `env` and `run.list`. Add one approved stage at a time: write
`run.list.new` with the unchanged old text followed by the stage block,
then `mv run.list.new run.list`. Keep a private copy for recovery.
Use only immutable stages: `S<k>/report` arrives last,
with `file <basename.uci.zst> <sha256> <games> <plies>` followed by any
source counts. Prefetch checks the compressed hash, decodes and checks
the plain copy before publishing it. It keeps the current and next training
file from the last sealed cursor, plus validation files in
`/data/calypso-xl/data/heldout`.
The trainer checks markers and the list prefix at each file boundary and
save. A marker on a later training file or a held-out file, or a changed
prefix, seals the work since the last save before exit 65; a marker on a
file already read stops without a save.
A `.bad` marker needs investigation. Stop training and check the stage
with the data team. Remove the bad local file, its `.sha256` and marker,
then let prefetch verify a fresh copy before resuming.

```bash
touch run/go && systemctl start calypso-xl                          # start
systemctl status calypso-xl; cat run/status; calypso-xl-lag         # inspect
rm run/go && systemctl stop calypso-xl                              # stop
systemctl reset-failed calypso-xl && touch run/go && systemctl start calypso-xl  # resume after repair
```

Stopping loses work since the last save. Boot starts training only with
`run/go`; completion or a pause removes it. A crash retries after 60 seconds.
Three starts are allowed in a fixed 24-hour window, including manual starts;
reboot resets the count. Hitting the limit or exiting 65 pauses training.
The lead's watcher must read `<prefix>/status` at least every 30 minutes.
Treat `paused`, missing, unreadable or 30-minute-old status as an alert.
Check rising held-out loss and the last upload's attempt and time too.

Upload keeps the newest three local states and every unuploaded state. It
checks free space on the root volume. Below 2 × 1.1 GB plus 5 GiB free,
`run/disk-low` stops training before the next save. An outage with hourly saves
costs about 1.03 GB/hour: 31 GB above the reserve gives about 30 hours,
less with extra saves or other disk use. Failed copies retry next tick.

**Restore.** Read `slot-0/index` through `slot-2/index` under the prefix.
Each gives a ten-digit attempt and SHA-256 of that slot's `state`. Choose
the largest attempt whose downloaded state matches. Recover `csv/<attempt>/`
(`cursor`, `loss.csv`, `heldout.csv`) through that attempt. In a new `run`,
restore the chosen save under `saves/<attempt>/` with its matching files;
keep prior CSV history separately. Restore the exact list, sizes and rate.
Resume the same prefix only at its verified tip, never over newer history.

**Rollback (lead only).** Keep the old run and prefix intact. In a new
`run` copy just the chosen verified save (no `.uploaded` marker), using a
local state or an archived `kept/<attempt>/state` for a day or stage end.
Set a new `PREFIX` and the approved `MULTIPLIER`. For either recovery,
start `calypso-xl-prefetch.timer` and `calypso-xl-upload.timer` with
`systemctl start`, check space and staging, then resume as above.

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
