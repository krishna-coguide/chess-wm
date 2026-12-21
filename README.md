# chess-wm

A Rust 2024 workspace for a chess world model. The
[game library](crates/game/src/lib.rs) replays standard chess from the initial
position or a supplied FEN and selects legal moves from supplied scores.
There is no trained player. The `chess-wm` binary only starts, logs and stops.

```text
 crates/chess-wm/     the composition root (main.rs -> lib.rs::run)
 crates/game/         checked replay, decision inputs and legal move selection
 crates/game-records/ private engine game conversion and whole-game replay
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

- `pgn`: tag lines, an optional blank line, then movetext through a result token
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

### Stream one stage

Prepare the [engine curriculum](docs/calypso/learning.md#engine-curriculum) stage by stage. Training draws from the stages as weighted [pools](#xl-run).
Keep a private, approved `list` and a separate trusted copy. Append only;
never edit a sealed row. One LF line per batch, single spaces, no header:

```text
NNNNN Sx source URL SHA256 bytes offset count form cut
```

Start at `00001`, no gaps. Use decimal byte and row counts (no padding),
`offset` rows skipped, then `count` rows in file order **before** filtering;
`0 0` means the whole file for PGN only. Count CSV rows after its header.
Use `-` for no cut. Download a split file again for each range; keep splits
within one tier. Pin these Hugging Face datasets (repository, revision, path):

```text
fishtest pgn   -  official-stockfish/fishtest_pgns       a11434f5ccdc5b7ad9ce4266b5cf6aa1dc4e29d0 YY-MM-DD/id/id.pgn.gz
laion    lines -  laion/strategic_game_chess              2895b6e29b40eaa88d5eb603d29aafc90058b740 chess_game_NNNN.parquet
lc0      lines -  groloch/lc0_games                      86f5088085f16a94192bae1de4dce29a366c3fc1 data/train-NNNNN-of-00050.parquet
pawn     lines 10 thomas-schweich/pawn-stockfish-100m    7836c4977e5cb878c0d50d559d9662bdf0004598 train/tier/data-NNNNN-of-MMMMM.parquet
noise    san   10 Zual/chessGPT                          566de15e297d53b6b138a157312520201e69382a chess_games_with_5noise.csv
```

- Page `https://huggingface.co/api/datasets/REPO/tree/REV?recursive=true`
  with `curl -q -fsS -o page -w '%header{link}'`, following `rel="next"`
  within that tree to exhaustion. Take `.path`, `.size`, `.lfs.oid` (not
  `.oid` or `.xetHash`) via `jq`, sorted by path in the C locale. Use
  `https://huggingface.co/datasets/REPO/resolve/REV/PATH`; skip files
  without a published SHA-256. For fishtest, sample every k-th file by
  directory date then id. Fetch its matching `id.json` at the same revision;
  check `git hash-object` against that Git blob's tree `.oid` and require
  `jq -e '.args.book | test("FRC|960";"i") | not'` before listing the PGN.
- For `tcec pgn -` take `TCEC-everything-compact.zip` from the
  [S29-final release](https://github.com/TCEC-Chess/tcecgames/releases/tag/S29-final).
  Record the asset's `browser_download_url`, `size` and `digest` (remove
  `sha256:`) from `https://api.github.com/repos/TCEC-Chess/tcecgames/releases/tags/S29-final`.
  Keep only traditional competition games. Leave uncertain licences or
  origins out pending lead review.

Use the one-file shell rules and release tool above. Also require Linux
`flock`, `curl`, `jq`, `unzip`, GNU awk, sed and findutils, OpenSSL, zstd
and the dev shell's DuckDB. Record versions. In a dedicated private directory
with `list` through the current stage and an initially empty `batches/`, save
both following blocks together as `stream` and export `tool`. Run through
the **last** approved row number, e.g. `bash stream 00008` for rows 1–8.
To work serially, advance by just one row per invocation. Review every exit
and report. Confirm the current stage before appending the next.

The directory lock excludes other writers. Fetch up to two files ahead.
Prepare strictly in list order: include **every** earlier row's checked keys,
even while it finishes. Allow eight concurrent replays and compressions;
only the parent seals, in order. On a failed check discard that batch **and
all later work** because its keys informed their decisions. Never skip over
an unsealed row. After failure or interruption wait for children to stop,
verify the approved list and retained manifests, then repeat the command:
it keeps the sealed prefix, removes unsealed scratch and starts there.

Before each fetch `space` charges all outstanding batches again against
`df -B1`: keep over 100 GiB available and usage below 90% even after rounding.
Allow each download plus 11 GiB (4 GiB earlier keys, 4.2M games × 1,500 bytes
for plain, compressed and new keys, plus slack). For mixing allow 750 bytes
per game for compressed parts and outputs together, 6 GiB for a split or
overlap run and seeds, plus 2 GiB per concurrent replay. These are
[sample-based estimates](docs/calypso/learning.md#conversion-cost), not bounds.
Reprice if measured sizes exceed them. Budget RAM for earlier keys, retained
lines and position samples, or three simultaneous in-memory shuffles of about
1 GB each plus compressors. Limit the run to 24 CPUs, including children.

```bash
exec 3>&2 2>/dev/null
trap 'echo "Private stream failed" >&3' ERR
set -euo pipefail
umask 077
ulimit -c 0
export LC_ALL=C
exec 9<.
flock -n 9

space() {
  local used free
  df -B1 --output=used,avail . | tail -1 | (
    read -r used free
    (( free - $1 > 100 * 1024**3 && 100 * (used + $1) <= 89 * (used + free) ))
  )
}

# Match the entire sealed prefix to the list before using any keys.
shopt -s nullglob
sealed=(batches/[0-9]*)
shopt -u nullglob
mapfile -t rows < list
keys=()
for i in "${!rows[@]}"; do
  read -r id stage src url sha bytes off n form cut <<< "${rows[i]}"
  printf -v want '%05d' "$((i+1))"
  [[ $id == "$want" && $stage =~ ^S[0-4]$ ]]
  dir=batches/$id-$stage-$src
  dirs[i]=$dir
  if (( i >= ${#sealed[@]} )); then continue; fi
  [[ ${sealed[i]} == "$dir" ]]
  read -r line < "$dir/source"
  [[ $line == "${rows[i]}" ]]
  keys+=("$dir/keys")
done
(( ${#keys[@]} == ${#sealed[@]} ))
verify() {
  if (( ${#keys[@]} )); then
    gawk 'BEGIN {split("keys source report", names)}
          FNR <= 3 {if ($2 != names[FNR]) exit 1; print $1 "  " gensub(/SHA256SUMS$/,$2,1,FILENAME)}
          ENDFILE {if (FNR < 3) exit 1}' "${keys[@]/%keys/SHA256SUMS}" |
      sha256sum --check --strict --status
  fi
}
verify

if [[ $1 =~ ^[0-9]{5}$ ]]; then
  first=${#keys[@]}
  end=$((10#$1))
  (( end > 0 && end <= ${#rows[@]} ))
  if (( end <= first )); then exit 0; fi
  rm -rf -- batches/pending.*
  tmp=$(mktemp -d batches/pending.XXXXXXXX)
  trap 'wait; rm -rf -- "$tmp"' EXIT
  mkdir "$tmp/downloads"
  ahead=2 behind=8 reserved=0
  for ((step=first; step<end+ahead+behind; step++)); do
    # Only the parent can publish, in order, after each check succeeds.
    j=$((step-ahead-behind))
    if (( j >= first )); then
      wait "${finish[j]}"
      mv -T --no-copy --update=none-fail "$tmp/$j" "${dirs[j]}"
      keys[j]=${dirs[j]}/keys
      reserved=$((reserved-price[j]))
    fi
    if (( step < end )); then
      read -r id stage src url sha bytes off n form cut <<< "${rows[step]}"
      [[ ! -e $stage && $sha =~ ^[a-f0-9]{64}$ && $bytes =~ ^[1-9][0-9]*$ ]]
      price[step]=$((bytes + 11 * 1024**3))
      reserved=$((reserved+price[step]))
      space "$reserved"
      (
        cd "$tmp/downloads"
        curl -q -fsSL --max-filesize "$bytes" -o "$step" "$url"
        printf '%s  %s\n' "$sha" "$step" | sha256sum --check --strict --status
      ) &
      fetch[step]=$!
    fi
    i=$((step-ahead))
    if (( i < first || i >= end )); then continue; fi
    wait "${fetch[i]}"
    read -r id stage src url sha bytes off n form cut <<< "${rows[i]}"
    mkdir "$tmp/$i"
    mv "$tmp/downloads/$i" "$tmp/$i/input"
    verify
    cat "${keys[@]}" </dev/null > "$tmp/$i/seen"
    (
      cd "$tmp/$i"
      printf '%s\n' "${rows[i]}" > source
      case $src in
        fishtest) decode=(gzip -dc input) ;;
        tcec) decode=(unzip -p input TCEC-everything-compet-traditional.pgn) ;;
        noise)
          csv() { tail -n +2 input | sed -n "$((off+1)),$((off+n))p" | tr -d ';\r'; }
          decode=(csv) ;;
        laion|lc0|pawn)
          case $src in
            laion) moves="array_to_string(Moves,' ')"; reason="'keep'" ;;
            pawn) moves="array_to_string(uci,' ')"
                  reason="CASE WHEN outcome_token <> 1973 THEN 'keep' ELSE 'cap' END" ;;
            lc0) moves=moves
                 reason="CASE WHEN variant IS DISTINCT FROM 'normal' THEN 'variant'
                       WHEN coalesce(start_fen,'') <> '' THEN 'start'
                       WHEN len(string_split(moves,' ')) = 450 THEN 'cap'
                       ELSE 'keep' END" ;;
          esac
          query="SET threads=1; CREATE VIEW games AS SELECT $moves AS line, $reason AS reason
               FROM read_parquet('input') LIMIT $n OFFSET $off;"
          counts="$query SELECT reason,count(*) FROM games GROUP BY reason ORDER BY reason;"
          printf '%s\n' "$counts" >> source
          duckdb -init /dev/null -csv -c "$counts" >> source
          decode=(duckdb -init /dev/null -c "$query COPY (SELECT line FROM games WHERE reason='keep')
                  TO '/dev/stdout' (FORMAT csv, HEADER false, QUOTE '', ESCAPE '')") ;;
        *) false ;;
      esac
      args=("$form" "$PWD/seen")
      if [[ $cut != - ]]; then args+=("$cut"); fi
      "${decode[@]}" | "$tool" prepare "${args[@]}" > report
      rm -- input seen
      sha256sum keys source report > SHA256SUMS
    )
    keys+=("$tmp/$i/keys")
    (
      cd "$tmp/$i"
      head -n 3 report > expected
      "$tool" check | cmp -s expected -
      rm -- expected
      zstd -q -T1 --rm *.uci
      sha256sum *.uci.zst >> SHA256SUMS
      sha256sum --check --strict --status SHA256SUMS
    ) &
    finish[i]=$!
  done
  exit 0
fi
```

`source` records the row and, for Parquet, the filter counts (`cap` means
PAWN's length-limit token 1973 or exactly 450 plies for Lc0; unlisted
reasons count as zero). For Lc0, exclude variants first, then supplied
starts, then the cap; don't filter by result. Check `keep` against `frames`.
For CSV check `frames` against `count`. Empty sets and an all-`seen` batch
are valid. Stop and report broken files, any unexplained count difference,
`seen` above 1% or skip or duplicate rates over twice the sample. Don't
move past a missing or changed seal. Keep `keys`, `source`, `report` and
`SHA256SUMS` even if approved to retire set files after a stage is secure.

### Mix a stage

Confirm [source totals and shares](docs/calypso/learning.md#engine-curriculum)
before mixing. Use `bash stream S1` for stage one, and similarly through S4.
Split intact train lines round-robin per batch into approximately million-game
parts. Compress scratch pieces serially, then shuffle three parts at once.
Replay up to eight files concurrently with separate scratch directories.
For each output use 32 MiB of AES-256-CTR keystream with zero IV and key
SHA-256 of `stage/name` (e.g. `S1/train-0000`, no LF). Keep the same tool
versions, sort order and part count for repeatability.

```bash
# Mix only the last stage, after sealing its entire approved list.
[[ $1 == "$stage" && ${#keys[@]} == ${#rows[@]} ]]
if [[ -d $stage ]]; then exit 0; fi
rm -rf -- "pending-$stage"
batches=(batches/*-"$stage"-*)
games=$(gawk 'FNR<=3 {g+=$2} END {print g}' "${batches[@]/%//report}")
parts=$(((games+999999)/1000000))
checks=8
space "$((games * 750 + (6 + 2 * checks) * 1024**3))"
mkdir "pending-$stage"
(
  cd "pending-$stage"
  mkdir work
  for b in ../batches/*-"$stage"-*; do
    (cd "$b"; sha256sum keys source report *.uci.zst | cmp -s SHA256SUMS -)
    src=${b##*-}
    gawk -v s="$src" 'NR<=3 {sub(/\.uci$/,"",$1); print s,$1,$2,$3}' "$b/report" >> work/before
    tail -2 "$b/report" >> "work/funnel-$src"
    zstdcat "$b/train.uci.zst" | split -d -a 4 -n r/"$parts" - work/plain-
    for plain in work/plain-*; do
      part=train-${plain##*-}
      mkdir -p "work/$part"
      gawk -v s="$src" '{p+=NF-(index($0,"\t") ? 6 : 0)} END {print s,NR,p+0}' \
        "$plain" >> "work/$part.counts"
      zstd -q -c -T4 "$plain" >> "work/$part/$src.zst"
      rm -- "$plain"
    done
  done

  shuffle() {
    local file=$1 hash
    shift
    hash=$(printf '%s' "$stage/$file" | sha256sum)
    head -c 32M /dev/zero | openssl enc -aes-256-ctr -nosalt -K "${hash%% *}" \
      -iv 00000000000000000000000000000000 > "work/$file.seed"
    zstdcat "$@" | shuf --random-source="work/$file.seed" | zstd -q -T4 > "$file.uci.zst"
    rm -- "work/$file.seed"
  }
  export stage
  export -f shuffle
  printf '%s\n' work/train-*.counts | xargs -P 3 -n 1 bash -c '
    set -euo pipefail
    part=${1%.counts}
    shuffle "${part#work/}" "$part"/*.zst' _

  for f in work/funnel-*; do
    src=${f#work/funnel-}
    for set in validation test; do
      gawk -v s="$src" -v t="$set" '$1==s && $2==t {g+=$3;p+=$4} END {print s,g,p}' \
        work/before > "work/$set-$src.counts"
      shuffle "$set-$src" ../batches/*-"$stage"-"$src"/"$set.uci.zst"
    done
  done

  export tool
  printf '%s\n' *.uci.zst | xargs -P "$checks" -n 1 bash -c '
    set -euo pipefail
    mkdir "work/$1"
    cd "work/$1"
    touch train.uci validation.uci test.uci
    zstdcat "../../$1" > "${1%%-*}.uci"
    "$tool" check > "../$1.replay"
    rm -- *.uci' _
  for path in *.uci.zst; do
    name=${path%.uci.zst}
    sha=$(sha256sum "$path")
    gawk -v file="$path" -v sha="${sha%% *}" -v set="${name%%-*}" '
      NR==FNR {if ($1==set".uci") {games=$2; plies=$3}; next}
      {g[$1]+=$2; p[$1]+=$3; G+=$2; P+=$3}
      END {
        if (G!=games || P!=plies) exit 1
        printf "file %s %s %d %d", file,sha,G,P
        PROCINFO["sorted_in"]="@ind_str_asc"
        for (s in g) {
          printf " %s %d %d", s,g[s],p[s]
          print s,set,g[s],p[s] >> "work/after"
        }
        print ""
      }' "work/$path.replay" "work/$name.counts" >> work/totals
  done
  for side in before after; do
    gawk '{k=$1" "$2; g[k]+=$3; p[k]+=$4}
          END {for(k in g) print k,g[k],p[k]}' "work/$side" | sort > "work/$side.sum"
  done
  cmp -s work/before.sum work/after.sum
  sed 's/^/set /' work/after.sum >> work/totals
  gawk '{g+=$3; if ($1~/^(laion|lc0|tcec)$/) n+=$3; if ($1~/^(noise|pawn)$/) m+=$3}
        END {printf "shares normal %.4f mistakes %.4f\n", n/g,m/g}' work/after.sum >> work/totals
  for f in work/funnel-*; do
    src=${f#work/funnel-}
    gawk -v s="$src" '
      NR==FNR {if ($1==s) {g+=$3;p+=$4}; next}
      {for (i=($1=="frames" ? 1 : 17); i<=NF; i+=2) a[$i]+=$(i+1)}
      END {printf "source %s %d %d",s,g,p; for (k in a) printf " %s %d",k,a[k]; print ""}' \
      work/after.sum "$f" >> work/totals
    (
      cd work
      zstdcat ../train-0000.uci.zst "../validation-$src.uci.zst" "../test-$src.uci.zst" |
        "$tool" prepare lines /dev/null > sample
      gawk -v s="$src" 'NR==5 {print "overlap",s,"vs train-0000 only",$13,$14,$15,$16}' sample >> totals
      rm -- *.uci keys
    )
  done
  mv work/totals report
  rm -r -- work
)
mv -T --no-copy --update=none-fail "pending-$stage" "$stage"
```

Each file is decompressed and replayed as its named set, with two empty
siblings (`shortfall` is expected). Match each file's games and decisions,
then compare totals before and after per source **and** set. The last output
is `report`. One single-spaced row per stored file:

```text
file basename sha256 games plies source games plies [source games plies]...
```

The digest covers the stored `.zst`; plies are `records check` decisions.
Read `train-NNNN.uci.zst` in order from 0000. Keep `validation-SOURCE.uci.zst`
and `test-SOURCE.uci.zst` separate. Compare `shares` to the table. For each
source, `overlap` uses its held-out sets against **train-0000 only**, not
all training files or other stages. Each stage reports sampled numbers;
also compute one full count for S1. Expect common lines at ply 20: report
that overlap without stopping. Stop for review if any source exceeds 15%
at ply 40. Repeated positions all enter or all miss, so the estimate can
vary sharply.
In one LAION batch 65/157 sampled test positions matched at ply 20, but
40 hits came from one position. An exhaustive comparison found 404/2,813.

Keep trusted reports separately; verify each stored file against the report
before reuse. Only with separate approval, copy the stage privately, verify
remote sizes and SHA-256, then copy `report` last to mark completion. Stop
on any difference from a complete remote stage. Never publish records.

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
train xl run <run.list> <data> <multiplier> <pass_roots> <update_moves> [stop_after|decay=D] [depths=W1,...,WK] [pools=S<k>:W,...] [qkclip=<cap>] [skipnorm=<cap>] [sphere=on] [alldepths=W1,...,WK] [env=<file>]
```

Use a positive, finite rate multiplier. Set the physical pass limit to
599–4,096 real moves and the update limit to at least that many. Actual
counts can be smaller. Pack whole games in draw order and close each
update before the next game would overflow; an update can span files.
Within an update, sort each pass shortest first. One attempt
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
`depths=W1,...,WK` gives whole-number weights for 1 to K visits (K at
most 4, WK positive). Each update draws its depth d with probability
Wd / (W1 + ... + WK), exactly and fixed per attempt. A fresh run requires
it; a resume without it keeps the saved weights. Each save records them;
the start line shows the requested and saved weights and the status line
the ones in use. At a plateau (held-out loss flat over about six hourly
saves, or two flat Elo checks) the lead moves one step deeper at a save
(50/20/15/15, then 35/20/20/25, 25/20/25/30, 15/15/30/40 and
so on), keeps some one-visit weight, and holds while four visits do not
beat one on held-out loss. This follows recurrent networks trained at random depths with recall of
their input, which then improve with more iterations at test time
([Schwarzschild et al. 2021](https://arxiv.org/abs/2106.04537),
[Bansal et al. 2022](https://arxiv.org/abs/2202.05826)). Four is the
limit: gradient draws encode four visits. Visit k starts from
`RMS(x + g ⊙ r + v_k)`: XL learns the per-channel recall gain g (from
Pilot's fixed 0.25) and one vector v_k per visit (from zero, as the
[Universal Transformer](https://arxiv.org/abs/1807.03819) marks its steps)
with AdamW at the rate of the other gains and no decay. Scoring past four
visits reuses v_4.
`alldepths=W1,...,WK` (same rules, not saved) instead trains every visit
in every update, as in [Ouro](https://arxiv.org/abs/2510.25741): the tied
middle runs K visits once, after each visit k with Wk positive the finish
blocks and readout (the same weights) score the same moves, and the update's
loss is (W1 L1 + ... + WK LK) / (W1 + ... + WK). Backpropagation runs
through every exit; each exit's finish gradient joins its visit's output
gradient, and shared weights sum their gradients over exits as over
visits. Clip, Muon, QK-Clip, `SKIPNORM` (on the summed gradient's norm, so
a skip drops every exit) and MuonH are unchanged. `depths=` is not drawn
while it is set; `visits` shows K. Each extra exit keeps one more set of
finish and readout activations.

`pools=S1:9,S2:1` gives whole-number weights for difficulty pools. A pool
is the training files of one stage; pools with weight 0 or not named are
not read. Game n of an update comes from pool `S<k>` with probability
W / (sum of weights), drawn exactly from the attempt number and n, so a
resume from the same save reads the same games. Each pool reads its own
files in list order and keeps its own cursor. When the drawn pool has no
staged file, the run seals a save and waits with the update partly
filled; it never skips ahead or repeats a game. Weights and stages follow the
`depths=` rules: a fresh run or a version 2 or 3 save requires them, a
resume without them keeps the saved weights, the start line shows the
requested and saved weights and the status line the ones in use. The
lead starts at `S1:9,S2:1` and, at the same kind of plateau as for
depths, moves weight to the next harder pool at a save.

**When to finish.** Use every staged training game at most once. The target is about 50% of the points over a few
hundred games against Stockfish with `UCI_LimitStrength` enabled and
`UCI_Elo` set to 2500. Calypso plays the highest-scored legal move without
search. The lead uses matches on separate copies to decide when to stop.
The main run keeps the steady rate after warmup. Sum each stage's report
rows for the per-source totals.
The trainer checks consumed games and plies (including skips) at each EOF;
individual skips have no source label.

Use LF-terminated lines and single spaces in `run.list`. Stages `S<k>`
have positive decimal numbers without leading zeros, in any order: files
of different stages may interleave. List all validation sources of a stage
(lowercase letters and digits) before its first training file, then unique
training basenames with four decimal digits.
Use `S<k>/train-NNNN.uci` and `heldout/S<k>-<source>.uci` under the data
directory. Never list tests. Append only. An optional final `end` means
no more files and forbids further changes. Drawing a weighted pool with
no listed file left then completes the run; the run never reweights
itself. Leave `end` off the main run.

```text
heldout S<k> <source>
S<k> train-NNNN.uci <games> <plies>
end
```

The trainer polls every minute for missing data or, without `end`, more
files. A stage needs all its nonempty validation files. At each
save, score 1,472 validation games at four visits and again at one,
split evenly over the available stage and source cells: the first
`1472 / cells` games of each (all if fewer). Three consecutive rises in
the move-weighted mean over cells scored on the same games in adjacent
saves set `heldout-rising` in `status`. A new stage shrinks every share;
a save with no comparable cell keeps the count. The first 8 games of each
cell are also checked at both depths for illegal choices: `illegal_mass`
is the mean raw probability (softmax over all 20,480 scores, no mask) on
moves illegal in that position, and `illegal_top` the share of decisions
whose top raw score is illegal (a tie counts as legal).
It also gives the committed game count, moves/s over up to 100 updates,
the depth and pool weights, the last save's optimizer step and Unix time in
milliseconds and, after a save in this process, `gap_main_fast`: the
move-weighted mean held-out loss at four visits minus one (negative when
the extra visits help), then `illegal_mass_main`, `illegal_mass_fast`,
`illegal_top_main` and `illegal_top_fast` over all checked decisions at
four visits and at one. The save log line repeats them.

Save after an hour at an update boundary, before waiting and on a
requested stop or completion, only after progress. Each save holds
`state` (version 5 with the depth and pool weights and one cursor per
started pool, including the list and optimizer; a version 4 save loads
with the learned recall at its start, gain 0.25 and visit vectors -0.0, with
zero moments, so its first forward is the old one bit for bit; version 3 and 2 saves
load their one cursor as one pool and every other stage's files before it
as read, and version 2 resumes as
`depths=1,0,0,2`), `cursor` (one line per started pool: stage, basename,
number of committed lines), a `kept` marker for the first save of a UTC
day, and these CSVs:

```text
loss.csv     attempt,step,stage,file,games,moves,passes,visits,loss_per_move,factor,multiplier,norm,unix_ms,feed_ms,passes_ms,update_ms,save_ms,skipped,pool_loss_per_move,norm_middle,norm_rest,qk_max,gain_rms,log_z,visit_loss,pool_v1,pool_v4
heldout.csv  attempt,stage,source,games,moves,loss_per_move,fast_loss_per_move,score_ms,illegal_mass,illegal_top,fast_illegal_mass,fast_illegal_top
```

Losses are nats per move. Held-out rows score the same games at four
visits and at one; `score_ms` covers both and the illegal-choice check,
and `heldout-rising` reads four visits only. Saves before the check have
no illegal columns. Each loss segment starts after the preceding save.
In `loss.csv`, `stage` and `file` list each file the update read,
space-separated in first-read order, the stage with its game count
(`S1:50 S2:6` with `train-0003.uci train-0000.uci`).
`pool_loss_per_move` splits the update's loss by pool, by ascending stage
(`S1:2.1034 S2:2.3511`), from the same per-move losses; saves before it
have no such column.
The five columns after it are stability logs; training is the same without
them. `norm_middle` and `norm_rest` split the pre-clip `norm` into the
tied middle blocks and all other weights, from the same group sums;
`norm_rest` gives the input side (embeddings, history, spatial, time and
prepare blocks, recall gain and visit vectors), the finish blocks and the readout (final gain and
policy) as `in:x fin:y out:z`. Rows before the split hold one number.
`qk_max` lists the largest |Q·K|/8 of each middle block over the update's
boards, before displacement and map bias, visit by visit (eight per visit).
The middle attention kernels keep it as they form the scores, only on
attempts that are multiples of 8; other rows leave it empty.
`gain_rms` gives each middle block's attention and feed-forward norm gain
RMS after the update, in block order. `log_z` is the mean log-sum-exp of
the 20,480 move scores over the update's decisions at its deepest exit.
With `alldepths=`, `loss_per_move` and `pool_loss_per_move` hold the
weighted loss, `visit_loss` each exit's loss on the same moves
(`v1:2.1034 v4:2.0127`), and `pool_v1` and `pool_v4` split exits one and
four by pool like `pool_loss_per_move`; otherwise these three are empty.
Saves before them have no such columns. A veto (`skipped=1`) leaves
losses, gradient norm and these columns empty; a `SKIPNORM` skip leaves
only `gain_rms` empty. Time feed, passes and
optimizer separately; the last update row's `save_ms` covers scoring
through state sync. Each save logs mean milliseconds per attempt for that
segment, from game feed through the checked update, then `recall=` the
mean/min/max of the recall gain and `visit_rms=` each visit vector's RMS. Use wall time for
end-to-end rates. Each update row not sealed in a save at once is also
appended to `run/loss.live`, which holds only the header after each save
and at start; the trainer never reads it.

**Decay copy (lead only).** In a new private root, copy the list and the
latest complete `run/saves/<attempt>/` including `state`, `cursor` and both
CSVs. Stage verified validation files and enough unseen training games
from each weighted pool's cursor line onward, plus the first files of a
weighted pool without a cursor line yet. Do not copy `go`, use the service directories or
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
match <state> <visits> <elo> <pairs> [<book> [<concurrency> [<tc>]]]
```

Calypso plays at 1 to 8 visits, as `train uci <state> <visits>` does
(without it, the deepest weighted depth of the state). Play every
checkpoint at one and four visits against the same ladder. Each pair
plays one opening with both colors; without a book both games start
from the initial position. An empty `<state>` plays seed-zero weights,
for smoke tests only. Stockfish uses one thread, 16 MB hash,
`UCI_LimitStrength` and `UCI_Elo` at 120 s plus 1 s per move, the time
control its `UCI_Elo` is calibrated at (anchored to CCRL 40/4, see the
[Stockfish UCI wiki](https://official-stockfish.github.io/docs/stockfish-wiki/UCI-Protocol-and-Stockfish-Commands.html)).
`<tc>` replaces Stockfish's time control in fastchess form (default
`120+1`). Routine checks use `10+0.1` with 10 pairs per depth, so their
absolute numbers are approximate and only the trend counts; the
calibrated `120+1` check is for the final decision.
Calypso gets 120 s per move and never needs it. If a Calypso engine dies
(for example out of card memory), it loses that game after at most 120 s,
fastchess restarts it (`-recover`) and the match goes on. The last line,
`match: calypso crashes=<n> time_losses=<m>`, counts Calypso's games lost
by a crash or stall and on time; any nonzero count biases the result
against Calypso. `match` exits with fastchess's code. Concurrency
defaults to 6 games. The result lines (wins, draws, losses, points and
Elo difference with a 95% interval) go to stdout, the games to
`match.pgn` and all engine traffic to `match.log` (about 0.5 GB per 400
games).
Calypso uses CUDA device 0: run matches on a card the training run does
not use. Each move reads the move history of the game so far, then runs
the rest of the model on the current board only, so an engine's card
memory barely grows with the length of the game.

The illegal-choice check of the [XL run](#xl-run) also works offline on
any `state`, at 1 to 4 visits over the first `<games>` games of a UCI game
file, in forwards of whole games up to 1,024 real moves:

```text
train xl legal <state> <games.uci> <depth> <games>
```

It prints `decisions`, `illegal_mass` and `illegal_top` to stdout.

The held-out loss of any `state` at 1 to 8 visits, scored as each save
scores its cells: the same first games of every listed cell whose stage has
all its held-out files under `<data>/heldout/` (the save's share of 1,472
games, or `<games>` per cell), in forwards of whole games up to the state's
`pass_roots`. Up to four visits the numbers match the save's `heldout.csv`
for the same list. Each visit keeps its activations until the loss, so
above four visits a forward holds `pass_roots × 4 / visits` real moves, at
least 599 (one longest game); a move's loss does not depend on the other
games of its forward.

```text
train xl heldout <state> <run.list> <data> <visits> [<games>]
```

It prints `visits`, `games` and `roots`, then one line
`S<k> <source> <games> <moves> <loss_per_move>` per cell in list order,
then `total` and `strong` (fishtest, lc0, laion and tcec cells) in the same
form, weighted by moves.

The weight norms of XL `state` files, on the CPU, one save at a time (about
1.5 GB of host memory each), show whether weight growth shrinks Muon's
relative step:

```text
train xl norms <state>...
```

Per state it prints the path, optimizer step and multiplier, then one row
per class (embeddings and feature matrix, gains, cross, readout, spatial and
time blocks, prepare, middle and finish matrices): its values, their RMS
and, for Muon matrices, the median over matrices of `0.2 × rate ×
multiplier / RMS(W)`. An orthogonalized Muon update has RMS about 0.2 times
its scheduled rate; the factor is 1 past warmup. Then the Q, K, V, O, up and
down RMS of each tied middle block.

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
stop training, both timers, `calypso-xl-upload.path` and both copy jobs
before switching `run`, `run.list` or `env`. Keep prior run history intact. Resolve any `.bad`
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
- `DEPTHS`: approved depth weights such as `50,20,15,15`, passed as
  `depths=`; required for a fresh run. To change them, edit `DEPTHS`: the
  service passes `env=` with this file, and the trainer re-reads
  `DEPTHS=` and `POOLS=` at each save, without a restart. The save records
  valid new weights and the run draws with them from the next attempt,
  exactly as a resume from that save would; the save log line shows old and
  new. An invalid or missing value keeps the old weights and logs one line,
  but the same invalid value makes the next restart exit 65 and pause, so
  check the save log line after editing `env`. Write values unquoted. A restart applies them too; the start line logs
  the old and new weights.
- `POOLS`: approved pool weights such as `S1:9,S2:1`, passed as `pools=`;
  required for a fresh run and for the first resume from a version 2 or 3
  save. Change them the same way as `DEPTHS`. Prefetch reads it too.
  Without `env=` (decay copies, drills, probes) weights change only at a
  restart.
- `QKCLIP`: optional cap such as `400` on each tied middle block's largest
  sampled |Q·K|/8 (`qk_max`), passed as `qkclip=` and re-read at each save
  like `DEPTHS`. Unset is off and no save records it. An invalid value keeps
  the current cap and logs one line, but makes the next restart exit 65 and
  pause, as for `DEPTHS`. On every eighth attempt, after the update, a block
  above the cap gets its Q and K weights each scaled by sqrt(cap / peak)
  (QK-Clip, as in MuonClip of [Kimi K2](https://arxiv.org/abs/2507.20534));
  the next sampled `qk_max` shows it.
- `SKIPNORM`: optional cap such as `10` on an update's pre-clip `norm`,
  passed as `skipnorm=` and re-read at each save like `QKCLIP`, with the
  same restart warning. Unset is off and no save records it. An update
  above the cap is skipped like a veto (no optimizer step or QK-Clip; its
  games count as skipped, `skipped=1`) but keeps its loss, norm and
  stability columns and logs `skipped attempt=<n> visits=<d> norm=<x>
  in:<a> fin:<b> out:<c>`. It does not count toward the veto limit.
- `SPHERE`: optional `on`, passed as `sphere=on` and re-read at each save
  like `QKCLIP`, with the same restart warning. Unset is off and no save
  records it. On, each Muon matrix goes back to its Frobenius norm from
  before every step, and Muon has no decay (MuonH of
  [Hyperball](https://arxiv.org/abs/2606.16899)): the weights do not change
  at the switch, and the relative step stops shrinking as weights grow.
  QK-Clip still scales Q and K after it. Each save then logs
  `sphere_projected=<n> sphere_drift=<x>`: the matrix updates projected
  since the last save and their mean |scale − 1|.
- `ALLDEPTHS`: optional exit weights such as `1,1,1,1`, passed as
  `alldepths=` and re-read at each save like `QKCLIP`, with the same
  restart warning. Unset is off and no save records it; `DEPTHS` stays
  required and is used again once it is unset.
- `CAP_GB`: reserve on `/data` in whole GiB, at least 10. Download only with that
  much plus 4 GiB free, over 100 GiB free and under 90% used.

Check host and bucket regions, read access to the stages, read/write access
and `s3:ListBucket` for the run prefix. Disable versioning or expire old
versions, and expire incomplete multipart uploads. Only the upload service
writes this prefix. It never deletes objects.

Two timers run every ten minutes, even with training stopped. A new save
also starts an upload at once: saves appear by rename, and
`calypso-xl-upload.path` watches `run/saves`. The upload timer retries
failed copies, uploads a save sealed while another upload ran, and
refreshes `status` and `live/loss.csv` (a copy of `run/loss.live`, so
per-update loss arrives within about ten minutes). Prefetch
waits for `env` and `run.list`. Add one approved stage at a time: write
`run.list.new` with the unchanged old text followed by the stage block,
then `mv run.list.new run.list`. Keep a private copy for recovery.
Use only immutable stages: `S<k>/report` arrives last,
with `file <basename.uci.zst> <sha256> <games> <plies>` followed by any
source counts. Prefetch checks the compressed hash, decodes and checks
the plain copy before publishing it. It keeps the current and next training
file of every pool weighted in `POOLS` (every listed pool without it) from
the last sealed cursor, plus validation files in
`/data/calypso-xl/data/heldout`.
The trainer checks markers and the list prefix whenever a pool opens a
file and at each save. A marker on a later training file or a held-out file, or a changed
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
local state or an archived `kept/<attempt>/state` for a day.
Set a new `PREFIX` and the approved `MULTIPLIER`. For either recovery,
start `calypso-xl-prefetch.timer`, `calypso-xl-upload.timer` and
`calypso-xl-upload.path` with `systemctl start`, check space and
staging, then resume as above.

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
