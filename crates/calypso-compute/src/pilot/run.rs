use super::*;
use checkpoint::{Cursor, Progress};
use std::collections::VecDeque;
use std::fs;

const BAD: ErrorKind = ErrorKind::InvalidData;
// Held-out games per save over all active cells, each scored at four
// visits and at one: 96 s (<3%/h) at 47 ms/game at four visits. A game
// costs about 0.9 + d visits (XL 8.25 / 21.36 billion forward MACs at one /
// four, docs/calypso/performance.md): 2,048 * 4.9 / (1.9 + 4.9) games.
const SAMPLE: usize = 1_472;
// The first games of each active cell, also checked for illegal choices at
// four visits and at one: about 0.7 s per cell (docs/calypso/performance.md).
const LEGAL: usize = 8;
const HOUR: u64 = 3_600_000;
const DAY: u64 = 24 * HOUR;
const WINDOW: usize = 100;
const RISES: u64 = 3;
const WARMUP: u64 = 1 << 21;
const LOSS: &str = "attempt,step,stage,file,games,moves,passes,visits,loss_per_move,factor,multiplier,norm,unix_ms,feed_ms,passes_ms,update_ms,save_ms,skipped,pool_loss_per_move,norm_middle,norm_rest,qk_max,gain_rms,log_z,visit_loss,pool_v1,pool_v4";

struct Entry {
    stage: u64,
    name: String,
    games: u64,
    plies: u64,
}

#[derive(Default)]
struct List {
    files: Vec<Entry>,
    cells: Vec<(u64, String)>,
    end: bool,
}

fn parse_list(p: &mut Progress, text: String) -> io::Result<List> {
    if !text.starts_with(&p.list) || (!text.is_empty() && !text.ends_with('\n')) {
        return Err(BAD.into());
    }
    let mut list = List::default();
    for line in text.lines() {
        if list.end {
            return Err(BAD.into());
        }
        let fields = line.split(' ').collect::<Vec<_>>();
        let stage = |s: &str| {
            let k = s.strip_prefix('S')?.parse::<u64>().ok()?;
            (k > 0 && s == format!("S{k}")).then_some(k)
        };
        match fields.as_slice() {
            ["heldout", s, source] => {
                let k = stage(s).ok_or(BAD)?;
                let cell = (k, String::from(*source));
                if !source
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
                    || source.is_empty()
                    || list.cells.contains(&cell)
                    || list.files.iter().any(|f| f.stage == k)
                {
                    return Err(BAD.into());
                }
                list.cells.push(cell);
            }
            [s, name, count, plies] => {
                let k = stage(s).ok_or(BAD)?;
                let digits = name
                    .strip_prefix("train-")
                    .and_then(|n| n.strip_suffix(".uci"))
                    .ok_or(BAD)?;
                if digits.len() != 4
                    || !digits.bytes().all(|b| b.is_ascii_digit())
                    || list.files.iter().any(|f| f.stage == k && f.name == *name)
                    || !list.cells.iter().any(|(stage, _)| *stage == k)
                {
                    return Err(BAD.into());
                }
                let n = count.parse::<u64>().map_err(|_| BAD)?;
                let plies = plies.parse::<u64>().map_err(|_| BAD)?;
                if n == 0 || plies == 0 {
                    return Err(BAD.into());
                }
                list.files.push(Entry {
                    stage: k,
                    name: String::from(*name),
                    games: n,
                    plies,
                });
            }
            ["end"] if !list.files.is_empty() => list.end = true,
            _ => return Err(BAD.into()),
        }
    }
    p.list = text;
    return Ok(list);
}

/// Optional absolute attempt limit or linear cooldown in applied updates.
#[derive(Clone, Copy)]
pub enum RunLimit {
    Open,
    Stop(u32),
    Decay(u32),
}

fn factor(moves: u64, k: u32, limit: RunLimit) -> (f64, bool) {
    let stable = moves.min(WARMUP) as f64 / WARMUP as f64;
    let RunLimit::Decay(d) = limit else {
        return (stable, false);
    };
    let remaining = d.strict_sub(k);
    return (stable * f64::from(remaining) / f64::from(d), remaining == 1);
}

// SKIPNORM: an update whose pre-clip gradient norm exceeds the cap is
// skipped. Clip-to-1 would still take a full unit step in its direction.
fn capped(norm: f32, cap: Option<f32>) -> bool {
    return cap.is_some_and(|cap| norm > cap);
}

fn veto(times: &mut [u64; 3], now: u64) -> bool {
    let [first, b, c] = *times;
    *times = [b, c, now];
    return first != 0 && now.saturating_sub(first) < HOUR;
}

// A pool file open at its cursor, and a game read past the cursor that did
// not fit the previous update.
struct Open {
    stage: u64,
    input: BufReader<File>,
    pending: Option<Record>,
}

// The update being filled and the pools it reads. `next` runs ahead of the
// committed cursors by the games in `games`, each with its stage; `files`
// counts them per listed file in first-read order.
struct Pools {
    shares: Vec<u32>,
    next: Vec<Cursor>,
    open: Vec<Open>,
    games: Vec<(u64, Record)>,
    moves: usize,
    files: Vec<(usize, u64)>,
}

enum Fill {
    Full,
    Dry,
    Done,
    Halt(&'static str),
}

// The listed file a pool reads next: its cursor's file until every game is
// committed, then the next listed file of its stage.
fn upcoming(list: &List, cursors: &[Cursor], stage: u64) -> Option<usize> {
    let cursor = cursors.iter().find(|c| list.files[c.file].stage == stage);
    if let Some(c) = cursor
        && c.line < list.files[c.file].games
    {
        return Some(c.file);
    }
    let after = cursor.map_or(0, |c| c.file.strict_add(1));
    return (after..list.files.len()).find(|&i| list.files[i].stage == stage);
}

// The update a resume from the committed cursors starts with.
fn fresh(p: &Progress) -> Pools {
    return Pools {
        shares: p.pools.iter().map(|&(_, w)| w).collect(),
        next: p.cursors.clone(),
        open: Vec::new(),
        games: Vec::new(),
        moves: 0,
        files: Vec::new(),
    };
}

// Fills the update with whole games until the next drawn game would pass
// `limit` real moves (Full). Game n of the attempt comes from the pool drawn
// in lane n + 1 (pilot.rs::draw), so the same cursors give the same games.
// A pool reads its stage's files in list order and opens one only after the
// list and markers are re-read, with its stage's held-out files present and
// the file staged; otherwise the update waits for it (Dry), or the list is
// complete (Done). Never skips ahead.
fn read_fill(
    pools: &mut Pools,
    p: &mut Progress,
    list: &mut List,
    path: &Path,
    data: &Path,
    attempt: u32,
    limit: usize,
) -> io::Result<Fill> {
    loop {
        let lane = u32::try_from(pools.games.len()).map_err(io::Error::other)?;
        let stage = p.pools[draw(attempt, lane.strict_add(1), &pools.shares).strict_sub(1)].0;
        let index = if let Some(i) = pools.open.iter().position(|o| o.stage == stage) {
            i
        } else {
            // A marked later file or a broken list prefix seals the work since
            // the last save before exit 65; the saved list stays the old one.
            let Ok(fresh) = parse_list(p, fs::read_to_string(path)?) else {
                return Ok(Fill::Halt("stopped: list changed"));
            };
            *list = fresh;
            let (missing, bad) = read_missing(data, list, &pools.next)?;
            if bad {
                return Ok(Fill::Halt("stopped: bad file"));
            }
            let Some(i) = upcoming(list, &pools.next, stage) else {
                return Ok(if list.end { Fill::Done } else { Fill::Dry });
            };
            let file = data.join(format!("S{stage}/{}", list.files[i].name));
            if missing.contains(&stage) || !file.try_exists()? {
                return Ok(Fill::Dry);
            }
            let mut input = BufReader::new(File::open(file)?);
            match pools
                .next
                .iter_mut()
                .find(|c| list.files[c.file].stage == stage)
            {
                Some(c) if c.file == i => {
                    for _ in 0..c.line {
                        if input.skip_until(b'\n')? == 0 {
                            return Err(BAD.into());
                        }
                    }
                }
                Some(c) => {
                    *c = Cursor {
                        file: i,
                        line: 0,
                        plies: 0,
                    }
                }
                None => pools.next.push(Cursor {
                    file: i,
                    line: 0,
                    plies: 0,
                }),
            }
            pools.open.push(Open {
                stage,
                input,
                pending: None,
            });
            pools.open.len().strict_sub(1)
        };
        let open = &mut pools.open[index];
        let game = match open.pending.take() {
            Some(game) => game,
            None => read_game(&mut open.input)?.ok_or(BAD)?,
        };
        let n = game.decisions.len();
        if pools.moves.strict_add(n) > limit {
            open.pending = Some(game);
            return Ok(Fill::Full);
        }
        let c = pools
            .next
            .iter_mut()
            .find(|c| list.files[c.file].stage == stage)
            .expect("an open pool has a cursor");
        let f = &list.files[c.file];
        c.line = c.line.strict_add(1);
        c.plies = c.plies.strict_add(u64::try_from(n).expect("plies fit"));
        let last = c.line == f.games;
        // The listed counts must end exactly at EOF.
        if c.plies > f.plies || (last && (c.plies != f.plies || !open.input.fill_buf()?.is_empty()))
        {
            return Err(BAD.into());
        }
        if last {
            pools.open.swap_remove(index);
        }
        match pools.files.iter_mut().find(|(i, _)| *i == c.file) {
            Some((_, games)) => *games = games.strict_add(1),
            None => pools.files.push((c.file, 1)),
        }
        pools.moves = pools.moves.strict_add(n);
        pools.games.push((stage, game));
    }
}

// Each game's stage and real moves, in packed order.
type Order = Vec<(u64, usize)>;

// Whole games in draw order, split into passes of at most `roots` real moves,
// each sorted shortest first as read_batch does, and their Order. The sort
// moves each Record but not its decisions buffer, so the buffer address names
// the game; sorting only the Records keeps the packed order, and so the
// update, as it was.
fn split(games: Vec<(u64, Record)>, roots: usize) -> io::Result<(Vec<Batch>, Order)> {
    let stages = games
        .iter()
        .map(|(stage, game)| (game.decisions.as_ptr(), *stage))
        .collect::<Vec<_>>();
    let mut passes: Vec<(Vec<Record>, usize)> = Vec::new();
    for (_, game) in games {
        let n = game.decisions.len();
        match passes.last_mut() {
            Some((pass, moves)) if moves.strict_add(n) <= roots => {
                pass.push(game);
                *moves = moves.strict_add(n);
            }
            _ => passes.push((vec![game], n)),
        }
    }
    let mut order = Vec::new();
    let batches = passes
        .into_iter()
        .filter_map(|(mut pass, moves)| {
            pass.sort_unstable_by_key(|game| game.decisions.len());
            order.extend(pass.iter().map(|game| {
                let key = game.decisions.as_ptr();
                let (_, stage) = stages
                    .iter()
                    .find(|(p, _)| *p == key)
                    .expect("a split game");
                (*stage, game.decisions.len())
            }));
            pack(pass, moves).transpose()
        })
        .collect::<io::Result<_>>()?;
    return Ok((batches, order));
}

// Each pool's mean loss per move, by ascending stage, from per-move losses
// in packed order (`S1:2.1034 S2:2.3511`).
fn pool_losses(games: &[(u64, usize)], losses: &[f32]) -> String {
    let mut pools: Vec<(u64, f64, u32)> = Vec::new();
    let mut start = 0usize;
    for &(stage, n) in games {
        let end = start.strict_add(n);
        let sum = losses[start..end]
            .iter()
            .map(|&x| f64::from(x))
            .sum::<f64>();
        start = end;
        let n = u32::try_from(n).expect("an update's moves fit in u32");
        match pools.iter_mut().find(|(s, ..)| *s == stage) {
            Some((_, total, count)) => {
                *total += sum;
                *count = count.strict_add(n);
            }
            None => pools.push((stage, sum, n)),
        }
    }
    pools.sort_unstable_by_key(|&(stage, ..)| stage);
    let means = pools
        .iter()
        .map(|&(stage, sum, n)| format!("S{stage}:{:.4}", sum / f64::from(n)));
    return means.collect::<Vec<_>>().join(" ");
}

// The update's stability columns (Diagnostics), each list space-separated.
fn diagnostics(diag: &Diagnostics, gains: &[f64]) -> String {
    let peaks = diag.peaks.iter().map(|x| format!("{x:.3}"));
    let gains = gains.iter().map(|x| format!("{x:.4}"));
    return format!(
        "{:.4},in:{:.4} fin:{:.4} out:{:.4},{},{},{:.4}",
        diag.middle,
        diag.rest[0],
        diag.rest[1],
        diag.rest[2],
        peaks.collect::<Vec<_>>().join(" "),
        gains.collect::<Vec<_>>().join(" "),
        diag.log_z
    );
}

// Save line field: the recall gain's mean/min/max and each visit vector's RMS.
fn recall_field(gain: &[f32], visits: &[f32]) -> String {
    let mean = |values: Vec<f64>| {
        let n = u32::try_from(values.len()).expect("recall length fits in u32");
        values.iter().sum::<f64>() / f64::from(n)
    };
    let (low, high) = gain
        .iter()
        .fold((f32::MAX, f32::MIN), |(l, h), &x| (l.min(x), h.max(x)));
    let rms = visits
        .chunks(gain.len())
        .map(|row| row.iter().map(|&x| f64::from(x).powi(2)).collect())
        .map(|squares| format!("{:.3e}", mean(squares).sqrt()));
    return format!(
        " recall={:.4}/{low:.4}/{high:.4} visit_rms={}",
        mean(gain.iter().map(|&x| f64::from(x)).collect()),
        rms.collect::<Vec<_>>().join(",")
    );
}

// The ALLDEPTHS columns from each exit's (visit, mean, losses in packed
// order): visit_loss (`v1:2.1034 v4:2.0127`), then pool_v1 and pool_v4 as
// pool_loss_per_move for exits one and four (empty without that exit).
fn exit_losses(exits: &[(usize, f64, Vec<f32>)], games: &[(u64, usize)]) -> String {
    let means = exits
        .iter()
        .map(|(visit, mean, _)| format!("v{visit}:{mean:.4}"));
    let [first, fourth] = [1, 4].map(|visit| {
        let exit = exits.iter().find(|(v, ..)| *v == visit);
        exit.map_or_else(String::new, |(.., losses)| pool_losses(games, losses))
    });
    return format!("{},{first},{fourth}", means.collect::<Vec<_>>().join(" "));
}

// Stages without every held-out file usable, and whether a later train file
// or a held-out file is marked bad. A marked train file at or before its
// pool's cursor fails at once: unsaved updates may hold its games.
fn read_missing(data: &Path, list: &List, cursors: &[Cursor]) -> io::Result<(Vec<u64>, bool)> {
    let mut missing = Vec::new();
    let mut bad = false;
    for (i, entry) in (0..).zip(&list.files) {
        let path = data.join(format!("S{}/{}", entry.stage, entry.name));
        if path.with_added_extension("bad").try_exists()? {
            if cursors
                .iter()
                .any(|c| c.file >= i && list.files[c.file].stage == entry.stage)
            {
                return Err(BAD.into());
            }
            bad = true;
        }
    }
    for (stage, source) in &list.cells {
        let path = data.join(format!("heldout/S{stage}-{source}.uci"));
        let marked = path.with_added_extension("bad").try_exists()?;
        if marked || !path.try_exists()? || File::open(path)?.metadata()?.len() == 0 {
            missing.push(*stage);
        }
        bad |= marked;
    }
    return Ok((missing, bad));
}

pub(crate) fn write_file(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>,
) -> io::Result<()> {
    let mut out = BufWriter::new(File::create_new(path)?);
    write(&mut out)?;
    out.flush()?;
    return out.get_ref().sync_all();
}

// The rows since the last save, for upload only: the trainer never reads
// them, and a resume redoes them.
fn write_live(path: &Path) -> io::Result<BufWriter<File>> {
    if path.try_exists()? {
        fs::remove_file(path)?;
    }
    let mut out = BufWriter::new(File::create_new(path)?);
    writeln!(out, "{LOSS}")?;
    out.flush()?;
    return Ok(out);
}

fn write_status(text: &str) -> io::Result<()> {
    let path = Path::new("status.new");
    if path.try_exists()? {
        fs::remove_file(path)?;
    }
    write_file(path, |out| writeln!(out, "{text}"))?;
    return fs::rename(path, "status");
}

// Only cells scored on the same games compare. A new stage shrinks every
// cell's share of SAMPLE; with nothing comparable the streak carries over.
fn streak(previous: &str, current: &str, count: u64) -> io::Result<u64> {
    let mut rise = None;
    for row in current.lines().skip(1) {
        let fields = row.split(',').collect::<Vec<_>>();
        let [_, stage, source, games, moves, mean, ..] = fields.as_slice() else {
            return Err(BAD.into());
        };
        for old in previous.lines().skip(1) {
            let parts = old.split(',').collect::<Vec<_>>();
            let [_, s, key, g, n, loss, ..] = parts.as_slice() else {
                return Err(BAD.into());
            };
            if (stage, source, games) == (s, key, g) {
                if moves != n {
                    return Err(BAD.into());
                }
                let number = |x: &str| x.parse::<f64>().map_err(|_| BAD);
                *rise.get_or_insert(0.0) += number(moves)? * (number(mean)? - number(loss)?);
            }
        }
    }
    let Some(change) = rise else {
        return Ok(count);
    };
    return Ok(if change > 0.0 { count.strict_add(1) } else { 0 });
}

// A version 2 or 3 save read the list in order up to its one cursor, so
// every other stage's files before it are done.
fn finish_earlier(list: &List, cursors: &mut Vec<Cursor>) {
    let [c] = cursors[..] else {
        return;
    };
    let stage = list.files[c.file].stage;
    let earlier = (0..)
        .zip(&list.files[..c.file])
        .filter(|(_, f)| f.stage != stage);
    for (file, f) in earlier {
        let done = Cursor {
            file,
            line: f.games,
            plies: f.plies,
        };
        match cursors
            .iter_mut()
            .find(|d| list.files[d.file].stage == f.stage)
        {
            Some(d) => *d = done,
            None => cursors.push(done),
        }
    }
}

// The lead's pool weights without zero entries: distinct positive stages
// and a total from 1 to 2^32, which one draw covers (pilot.rs::draw).
fn weighted(pools: Vec<(u64, u32)>) -> Option<Vec<(u64, u32)>> {
    let pools = pools
        .into_iter()
        .filter(|&(_, w)| w > 0)
        .collect::<Vec<_>>();
    let total = pools
        .iter()
        .map(|&(_, w)| u64::from(w))
        .fold(0, u64::strict_add);
    let distinct = (1..pools.len()).all(|i| pools[..i].iter().all(|q| q.0 != pools[i].0));
    let valid = distinct && pools.iter().all(|&(stage, _)| stage > 0);
    return (valid && (1..=1 << 32).contains(&total)).then_some(pools);
}

// Held-out cells of engine-strength play (docs/calypso/learning.md).
const STRONG: [&str; 4] = ["fishtest", "lc0", "laion", "tcec"];
// read_game's longest game in plies: the least pass that holds every game.
const LONGEST: usize = 599;

// Roots per scoring forward: the run's pass up to main depth; beyond it, a
// share that keeps the activations every visit holds near main depth's,
// never below one whole longest game. Each move's loss does not depend on
// the other games of its forward (scans per board, time attention per
// game), so only the FP64 summation order changes.
fn scoring_roots(pass: usize, visits: usize, main: usize) -> usize {
    if visits <= main {
        return pass;
    }
    return (pass.strict_mul(main) / visits).max(LONGEST);
}

/// Held-out loss of a version 2 to 5 XL state at `visits` (1 to 8), as each
/// save scores it: the first `games` games (else the save's share of SAMPLE)
/// of every held-out cell of the list at `path` whose stage has all its
/// held-out files under `data`, in forwards of whole games up to the state's
/// pass roots (fewer above four visits). Returns a header line, one line
/// `S<k> <source> <games> <moves> <loss_per_move>` (nats) per cell in list order,
/// then the move-weighted `total` and `strong` (fishtest, Lc0, LAION and TCEC
/// cells) lines in the same form. The caller owns and drains the client.
pub fn read_heldout(
    client: &Client,
    state: &Path,
    path: &Path,
    data: &Path,
    visits: usize,
    games: Option<usize>,
    memory: impl Fn(bool) -> io::Result<()>,
) -> io::Result<String> {
    let list = parse_list(&mut Progress::default(), fs::read_to_string(path)?)?;
    let (missing, _) = read_missing(data, &list, &[])?;
    let cells = list
        .cells
        .iter()
        .filter(|(stage, _)| !missing.contains(stage));
    let cells = cells.collect::<Vec<_>>();
    if cells.is_empty() || !(1..=uci::VISITS).contains(&visits) {
        return Err(ErrorKind::InvalidInput.into());
    }
    let games = games.unwrap_or(SAMPLE / cells.len());
    let (mut d, model, _, pass) = uci::read_xl(client, Some(state))?;
    memory(true)?;
    let roots = scoring_roots(pass, visits, d.size.shape().4);
    let mut lines = vec![format!("visits={visits} games={games} roots={roots}")];
    let mut sums = [("total", 0usize, 0u32, 0.0f64), ("strong", 0, 0, 0.0)];
    for (stage, source) in cells {
        let file = data.join(format!("heldout/S{stage}-{source}.uci"));
        let (n, moves, total, loss) = d.read_window(&model, &file, games, roots, visits)?;
        memory(false)?;
        lines.push(format!("S{stage} {source} {n} {moves} {loss}"));
        let strong = STRONG.contains(&source.as_str());
        for (_, g, m, t) in sums.iter_mut().take(1 + usize::from(strong)) {
            (*g, *m, *t) = (g.strict_add(n), m.strict_add(moves), *t + total);
        }
    }
    let sums = sums.iter().filter(|(.., moves, _)| *moves > 0);
    lines.extend(sums.map(|(name, n, m, t)| format!("{name} {n} {m} {}", t / f64::from(*m))));
    return Ok(lines.join("\n"));
}

/// Run XL with fixed pass and update limits in real moves (docs/calypso/performance.md).
/// Each update draws its visit depth d with weight `depths[d - 1]` (at most
/// four, the last nonzero). A fresh run needs them; a resume without them
/// keeps the saved weights. `alldepths` (same rules, unsaved; None is off)
/// instead trains every update at K = its length visits with an exit after
/// each visit k of nonzero weight W_k: loss sum W_k L_k / sum W. Each game
/// comes from a pool drawn by `pools` weights: (stage, weight) pairs, needed when no weights are saved, else
/// kept as saved. `qkclip` caps each tied middle block's sampled |Q·K|/8 by
/// QK-Clip after the update; None is off. `skipnorm` skips and counts an
/// update whose pre-clip gradient norm exceeds it, outside the veto limit;
/// None is off. `sphere` keeps each hidden matrix at its norm before every
/// Muon step, without decay (MuonH). No save records these three. At
/// each save `reread` may give new depth and pool weights (None: no source;
/// an invalid or missing value keeps the old one) and new caps, sphere and
/// exit weights (None: off; an error keeps the old one): the save records the
/// depth and pool weights and the run
/// continues as a resume from it would. The caller
/// owns the working directory, device, Unix millisecond clock, one-minute
/// wait, memory checks and startup report.
pub fn read_write_run(
    client: &Client,
    path: &Path,
    data: &Path,
    multiplier: f64,
    pass: u32,
    update: u32,
    until: RunLimit,
    depths: Option<Vec<u32>>,
    pools: Option<Vec<(u64, u32)>>,
    mut qkclip: Option<f32>,
    mut skipnorm: Option<f32>,
    mut sphere: bool,
    mut alldepths: Option<Vec<u32>>,
    clock: impl Fn() -> u64,
    wait: impl Fn(),
    reread: impl Fn() -> Option<(
        Option<Vec<u32>>,
        Option<Vec<(u64, u32)>>,
        Result<Option<f32>, ErrorKind>,
        Result<Option<f32>, ErrorKind>,
        Result<bool, ErrorKind>,
        Result<Option<Vec<u32>>, ErrorKind>,
    )>,
    memory: impl Fn(bool) -> io::Result<()>,
    report: impl Fn(String),
) -> io::Result<String> {
    let saves = Path::new("saves");
    let staging = Path::new("saves/.staging");
    let rows_since_save = Path::new("loss.live");
    if !saves.try_exists()? {
        fs::create_dir(saves)?;
    }
    if staging.try_exists()? {
        fs::remove_dir_all(staging)?;
    }
    let mut newest = None;
    for item in fs::read_dir(saves)? {
        let name = item?.file_name();
        if let Some(name) = name.to_str()
            && name.len() == 10
            && name.bytes().all(|b| b.is_ascii_digit())
        {
            newest = newest.max(Some(name.parse::<u32>().map_err(|_| BAD)?));
        }
    }
    if newest.is_none() && matches!(until, RunLimit::Decay(_)) {
        return Err(BAD.into());
    }
    let text = fs::read_to_string(path)?;
    let mut previous = String::new();
    let (mut p, step, old, saved, values) = if let Some(id) = newest {
        let dir = saves.join(format!("{id:010}"));
        previous = fs::read_to_string(dir.join("heldout.csv"))?;
        let mut input = BufReader::new(File::open(dir.join("state"))?);
        let (p, [version, roots, moves, step], rate, weights) =
            checkpoint::read_header(&mut input, text.len())?;
        if [roots, moves] != [pass, update]
            || u64::from(step).checked_add(p.skips) != Some(u64::from(id))
        {
            return Err(BAD.into());
        }
        let payload = checkpoint::read_slabs(&mut input, version)?;
        (p, step, rate, Some(weights), Some(payload))
    } else {
        (Progress::default(), 0, multiplier, None, None)
    };
    let shown = |w: &[u32]| w.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
    let previous_depths = saved.as_deref().map_or_else(String::new, shown);
    let mut depths = depths.or(saved).ok_or(ErrorKind::InvalidInput)?;
    if !drawable(&depths) || alldepths.as_deref().is_some_and(|w| !drawable(w)) {
        return Err(ErrorKind::InvalidInput.into());
    }
    let mut weights = shown(&depths);
    let listed = |pools: &[(u64, u32)]| {
        let pools = pools.iter().map(|(stage, w)| format!("S{stage}:{w}"));
        pools.collect::<Vec<_>>().join(",")
    };
    let previous_pools = listed(&p.pools);
    let unweighted = p.pools.is_empty();
    let pools = pools.unwrap_or_else(|| std::mem::take(&mut p.pools));
    p.pools = weighted(pools).ok_or(ErrorKind::InvalidInput)?;
    let mut mix = listed(&p.pools);
    let cap = |tau: Option<f32>| tau.map_or_else(|| String::from("off"), |t| t.to_string());
    let switch = |on: bool| if on { "on" } else { "off" };
    let all = |w: Option<&[u32]>| w.map_or_else(|| String::from("off"), shown);
    let mut list = parse_list(&mut p, text)?;
    if !p.cursors.iter().all(|c| {
        let f = list.files.get(c.file);
        f.is_some_and(|f| c.line <= f.games && c.plies <= f.plies)
    }) {
        return Err(BAD.into());
    }
    if unweighted {
        finish_earlier(&list, &mut p.cursors);
    }
    let roots = usize::try_from(pass).expect("u32 fits");
    let limit = usize::try_from(update).expect("u32 fits");
    let mut d = Dispatch::new(client, Size::Xl)?;
    let (mut state, mut model) = read_training(&mut d, step, values)?;
    // One |scale - 1| sum per hidden matrix over the sphere updates since the save.
    let matrices = state.layout.hidden.iter().map(|h| h.2).sum::<usize>();
    let mut drift = sphere.then(|| d.zeros(matrices)).transpose()?;
    let mut sphered = 0u32;
    d.read_totals()?;
    let (width, h, blocks, pairs, main) = d.size.shape();
    report(format!(
        "XL D={width} H={h} heads={}/{} blocks={blocks}/{}/{blocks} values={} pass_roots={pass} update_moves={update} multiplier={multiplier} previous={old} depths={weights} previous_depths={previous_depths} pools={mix} previous_pools={previous_pools} qkclip={} skipnorm={} sphere={} alldepths={}",
        width / 64,
        h / 64,
        pairs.strict_mul(2),
        state.layout.values,
        cap(qkclip),
        cap(skipnorm),
        switch(sphere),
        all(alldepths.as_deref())
    ));
    memory(true)?;
    let mut pools = fresh(&p);
    let mut rows = Vec::new();
    let mut live = write_live(rows_since_save)?;
    let mut work_ms = 0.0;
    let mut recent = VecDeque::new();
    let mut saved_step = step;
    let mut gap = String::new();
    let mut timer = clock();
    let mut tick = timer;
    loop {
        let mut attempt = state
            .step
            .strict_add(u32::try_from(p.skips).map_err(io::Error::other)?);
        let mut stop = matches!(until, RunLimit::Stop(n) if n <= attempt);
        let start = clock();
        let fill = if stop {
            Fill::Dry
        } else {
            let next = attempt.strict_add(1);
            read_fill(&mut pools, &mut p, &mut list, path, data, next, limit)?
        };
        let mut halt = match fill {
            Fill::Halt(reason) => Some(reason),
            _ => None,
        };
        let complete = matches!(fill, Fill::Done);
        let waiting = matches!(fill, Fill::Dry) && !stop;
        if matches!(fill, Fill::Full) {
            let games = u64::try_from(pools.games.len()).expect("game count fits");
            let moves = u64::try_from(pools.moves).expect("move count fits");
            let (passes, order) = split(std::mem::take(&mut pools.games), roots)?;
            let (scale, last) = factor(
                p.moves.strict_add(p.skipped_moves).strict_add(moves),
                state.step.strict_sub(step),
                until,
            );
            let batches = passes.len();
            attempt = attempt.strict_add(1);
            let fed = clock();
            let exits = alldepths
                .clone()
                .unwrap_or_else(|| deepest(draw(attempt, 0, &depths)));
            let depth = exits.len();
            let outcome = d.read_accumulation(&state, &model, passes, attempt, &exits)?;
            let passed = clock();
            let skipped = outcome.as_ref().is_none_or(|o| capped(o.2, skipnorm));
            let (loss, norm, tail) = if let Some((gradient, mean, norm, losses, diag)) = outcome {
                // Over the cap: no update, and the row keeps its finite values.
                let gains = if skipped {
                    let [a, b, c] = diag.rest;
                    report(format!(
                        "skipped attempt={attempt} visits={depth} norm={norm} in:{a:.4} fin:{b:.4} out:{c:.4}"
                    ));
                    Vec::new()
                } else {
                    drop(model);
                    let clips =
                        qkclip.map_or_else(Vec::new, |tau| qk_clips(&diag.peaks, d.size, tau));
                    model = d.read_update(
                        &mut state,
                        gradient,
                        scale,
                        multiplier,
                        &clips,
                        drift.as_ref(),
                        1.0,
                    )?;
                    sphered = sphered.strict_add(u32::from(drift.is_some()));
                    let gains = d.read_gains(&model)?;
                    p.trained = p.trained.strict_add(games);
                    p.moves = p.moves.strict_add(moves);
                    gains
                };
                let pools = pool_losses(&order, &losses);
                let exits = if alldepths.is_some() {
                    exit_losses(&diag.exits, &order)
                } else {
                    String::from(",,")
                };
                (
                    mean.to_string(),
                    norm.to_string(),
                    format!("{pools},{},{exits}", diagnostics(&diag, &gains)),
                )
            } else {
                if veto(&mut p.vetoes, passed) {
                    halt = Some("stopped: veto limit");
                }
                (String::new(), String::new(), String::from(",,,,,,,,"))
            };
            if skipped {
                p.skips = p.skips.strict_add(1);
                p.skipped = p.skipped.strict_add(games);
                p.skipped_moves = p.skipped_moves.strict_add(moves);
            }
            let skipped = u8::from(skipped);
            p.cursors = pools.next.clone();
            memory(attempt == newest.unwrap_or(0).strict_add(1))?;
            let now = clock();
            let feed_ms = fed.saturating_sub(start);
            let passes_ms = passed.saturating_sub(fed);
            let update_ms = now.saturating_sub(passed);
            work_ms += now.saturating_sub(start) as f64;
            let files = pools
                .files
                .iter()
                .map(|&(i, games)| (&list.files[i], games));
            let stages = files
                .clone()
                .map(|(f, games)| format!("S{}:{games}", f.stage));
            let names = files.map(|(f, _)| f.name.as_str());
            let row = format!(
                "{attempt},{},{},{},{games},{moves},{batches},{depth},{loss},{scale},{multiplier},{norm},{now},{feed_ms},{passes_ms},{update_ms}",
                state.step,
                stages.collect::<Vec<_>>().join(" "),
                names.collect::<Vec<_>>().join(" ")
            );
            pools.files.clear();
            pools.moves = 0;
            rows.push((row, skipped, tail));
            if recent.len() == WINDOW {
                recent.pop_front();
            }
            recent.push_back((tick, moves));
            if start < tick || fed < start || passed < fed || now < passed {
                timer = now;
            }
            tick = now;
            stop = matches!(until, RunLimit::Stop(n) if n == attempt) || (last && skipped == 0);
        }
        let now = clock();
        if now < tick {
            timer = now;
        }
        if !rows.is_empty()
            && (now.saturating_sub(timer) >= HOUR || waiting || complete || stop || halt.is_some())
        {
            if Path::new("disk-low").try_exists()? {
                return Err(ErrorKind::StorageFull.into());
            }
            let (missing, bad) = read_missing(data, &list, &pools.next)?;
            if bad {
                halt = Some("stopped: bad file");
            }
            let mut scores = String::from(
                "attempt,stage,source,games,moves,loss_per_move,fast_loss_per_move,score_ms,illegal_mass,illegal_top,fast_illegal_mass,fast_illegal_top\n",
            );
            // Move-weighted mean of four-visit minus one-visit loss over the
            // same games, and decisions, illegal probability and illegal top
            // choices summed over cells at four visits and at one.
            let (mut sum, mut weight) = (0.0, 0.0);
            let mut illegal = [(0.0, 0.0, 0.0); 2];
            let active = list
                .cells
                .iter()
                .filter(|(stage, _)| !missing.contains(stage))
                .count();
            for (stage, source) in &list.cells {
                if !missing.contains(stage) {
                    use std::fmt::Write;
                    let start = clock();
                    let file = data.join(format!("heldout/S{stage}-{source}.uci"));
                    let (games, moves, _, loss) =
                        d.read_window(&model, &file, SAMPLE / active, roots, main)?;
                    let (_, _, _, fast_loss) =
                        d.read_window(&model, &file, SAMPLE / active, roots, 1)?;
                    let mut shares = String::new();
                    for (depth, totals) in [main, 1].into_iter().zip(&mut illegal) {
                        let mut input = BufReader::new(File::open(&file)?);
                        let (n, mass, top) =
                            d.read_illegal(&model, &mut input, LEGAL, roots, depth)?;
                        let (n, top) = (f64::from(n), f64::from(top));
                        write!(shares, ",{},{}", mass / n, top / n).expect("string write");
                        *totals = (totals.0 + n, totals.1 + mass, totals.2 + top);
                    }
                    let ms = clock().saturating_sub(start);
                    sum += f64::from(moves) * (loss - fast_loss);
                    weight += f64::from(moves);
                    writeln!(
                        scores,
                        "{attempt},S{stage},{source},{games},{moves},{loss},{fast_loss},{ms}{shares}"
                    )
                    .expect("string write");
                }
            }
            memory(true)?;
            let [(n, mass, top), (fast_n, fast_mass, fast_top)] = illegal;
            gap = if weight > 0.0 {
                format!(
                    " gap_main_fast={:.4} illegal_mass_main={:.6} illegal_mass_fast={:.6} illegal_top_main={:.6} illegal_top_fast={:.6}",
                    sum / weight,
                    mass / n,
                    fast_mass / fast_n,
                    top / n,
                    fast_top / fast_n
                )
            } else {
                String::new()
            };
            let mut projected = String::new();
            if let Some(drift) = &drift
                && sphered > 0
            {
                let n = sphered.strict_mul(u32::try_from(matrices).expect("matrix count fits"));
                let sum = d
                    .read_values(drift)?
                    .into_iter()
                    .map(f64::from)
                    .sum::<f64>();
                let mean = sum / f64::from(n);
                projected = format!(" sphere_projected={n} sphere_drift={mean:e}");
            }
            let recall = recall_field(
                &d.read_values(&model.recall)?,
                &d.read_values(&model.visits)?,
            );
            let mut change = String::new();
            if let Some((new_depths, new_pools, new_qkclip, new_skipnorm, new_sphere, new_all)) =
                reread()
            {
                let tau = new_qkclip.unwrap_or_else(|_| {
                    report(String::from("qkclip kept an invalid value"));
                    qkclip
                });
                if tau != qkclip {
                    change = format!(" qkclip={}->{}", cap(qkclip), cap(tau));
                    qkclip = tau;
                }
                let limit = new_skipnorm.unwrap_or_else(|_| {
                    report(String::from("skipnorm kept an invalid value"));
                    skipnorm
                });
                if limit != skipnorm {
                    change = format!("{change} skipnorm={}->{}", cap(skipnorm), cap(limit));
                    skipnorm = limit;
                }
                let on = new_sphere.unwrap_or_else(|_| {
                    report(String::from("sphere kept an invalid value"));
                    sphere
                });
                if on != sphere {
                    change = format!("{change} sphere={}->{}", switch(sphere), switch(on));
                    sphere = on;
                }
                let exits = new_all
                    .ok()
                    .filter(|w| w.as_deref().is_none_or(drawable))
                    .unwrap_or_else(|| {
                        report(String::from("alldepths kept an invalid value"));
                        alldepths.clone()
                    });
                if exits != alldepths {
                    let (old, new) = (all(alldepths.as_deref()), all(exits.as_deref()));
                    change = format!("{change} alldepths={old}->{new}");
                    alldepths = exits;
                }
                let new_depths = new_depths.filter(|w| drawable(w));
                let new_pools = new_pools.and_then(weighted);
                if new_depths.is_none() || new_pools.is_none() {
                    report(String::from("reweigh kept invalid or missing weights"));
                }
                let new_depths = new_depths.unwrap_or_else(|| depths.clone());
                let new_pools = new_pools.unwrap_or_else(|| p.pools.clone());
                if (&new_depths, &new_pools) != (&depths, &p.pools) {
                    let (now_depths, now_mix) = (shown(&new_depths), listed(&new_pools));
                    change =
                        format!("{change} depths={weights}->{now_depths} pools={mix}->{now_mix}");
                    (depths, p.pools, weights, mix) = (new_depths, new_pools, now_depths, now_mix);
                    // Games drawn with the old weights past the committed
                    // cursors are read again, as a resume from this save does.
                    pools = fresh(&p);
                }
            }
            drift = sphere.then(|| d.zeros(matrices)).transpose()?;
            sphered = 0;
            p.streak = streak(&previous, &scores, p.streak)?;
            previous = scores;
            fs::create_dir(staging)?;
            write_file(&staging.join("cursor"), |out| {
                p.cursors.iter().try_for_each(|c| {
                    let f = &list.files[c.file];
                    writeln!(out, "S{} {} {}", f.stage, f.name, c.line)
                })
            })?;
            write_file(&staging.join("heldout.csv"), |out| {
                out.write_all(previous.as_bytes())
            })?;
            if p.saved / DAY != now / DAY {
                write_file(&staging.join("kept"), |_| Ok(()))?;
            }
            saved_step = state.step;
            p.saved = now;
            write_file(&staging.join("state"), |out| {
                p.write_header(out, pass, update, multiplier, saved_step, &depths)?;
                for slab in [&state.master, &state.first, &state.second] {
                    checkpoint::write_values(out, &d.read_values(slab)?)?;
                }
                Ok(())
            })?;
            let elapsed = clock().saturating_sub(now);
            let n = rows.len();
            write_file(&staging.join("loss.csv"), |out| {
                writeln!(out, "{LOSS}")?;
                for (i, (row, skipped, tail)) in (1..).zip(rows.drain(..)) {
                    let ms = if i == n { elapsed } else { 0 };
                    writeln!(out, "{row},{ms},{skipped},{tail}")?;
                }
                Ok(())
            })?;
            File::open(staging)?.sync_all()?;
            fs::rename(staging, saves.join(format!("{attempt:010}")))?;
            File::open(saves)?.sync_all()?;
            live = write_live(rows_since_save)?;
            let mean = work_ms / f64::from(u32::try_from(n).expect("attempt count fits"));
            report(format!(
                "saved attempt={attempt} mean_ms_per_update={mean:.3}{gap}{projected}{recall}{change}"
            ));
            work_ms = 0.0;
            timer = now;
        }
        // Every update that waits, stops or completes the run seals a save
        // that drains `rows`, so a row left is this update's, unsaved.
        if let Some((row, skipped, tail)) = rows.last() {
            writeln!(live, "{row},0,{skipped},{tail}")?;
            live.flush()?;
        }
        let short = complete && !stop && matches!(until, RunLimit::Decay(_));
        let mode = match (halt, complete, stop, waiting) {
            (Some(mode), ..) => mode,
            (_, true, ..) if short => "stopped: insufficient data",
            (_, true, ..) => "complete",
            (_, _, true, _) => "stopped: requested",
            (_, _, _, true) => "waiting for data",
            _ => "training",
        };
        let flag = match p.streak {
            RISES.. => " heldout-rising",
            _ => "",
        };
        let location = p.cursors.iter().fold(String::new(), |text, c| {
            let f = &list.files[c.file];
            format!("{text} S{} {}", f.stage, f.name)
        });
        let mut rate = 0;
        if let Some(&(start, _)) = recent.front()
            && tick > start
        {
            let sum = recent.iter().map(|(_, m)| *m).fold(0, u64::strict_add);
            rate = sum.strict_mul(1000) / tick.strict_sub(start);
        }
        let games = p.trained.strict_add(p.skipped);
        write_status(&format!(
            "{mode}{location} attempt={attempt} games={games} skipped={} moves/s={rate} depths={weights} pools={mix} save_step={saved_step} saved_unix_ms={}{gap}{}",
            p.skipped, p.saved, flag
        ))?;
        if halt.is_some() || short {
            return Err(BAD.into());
        }
        if complete || stop {
            return Ok(format!("{mode} attempt={attempt}"));
        }
        if waiting {
            wait();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_list() {
        let prefix = "heldout S4 pawn\nS4 train-0000.uci 50 150\nheldout S10 pawn\nS10 train-0000.uci 50 150\n";
        let mut p = Progress::default();
        parse_list(&mut p, prefix.to_owned()).unwrap();
        assert!(parse_list(&mut p, String::new()).is_err());
        for (text, ok) in [
            ("heldout S10 noise\n", false),
            ("heldout S4 noise\n", false),
            ("S10 train-0000.uci 1 2\n", false),
            ("S10 test-pawn.uci 1 2\n", false),
            ("S9 train-0000.uci 1 2\n", false),
            ("heldout S9 noise\nS9 train-0000.uci 1 2\n", true),
            ("S4 train-0001.uci 1 2\n", true),
            ("heldout S011 pawn\n", false),
            ("end\n", true),
            ("end\nend\n", false),
        ] {
            p.list = prefix.to_owned();
            let parsed = parse_list(&mut p, format!("{prefix}{text}"));
            assert_eq!(parsed.is_ok(), ok, "{text}");
        }
    }

    // A version 3 cursor in S2 marks S1 done: S1 is never read again, S2
    // continues at its cursor and S3 starts at its first file.
    #[test]
    fn earlier_stages_done() {
        let mut p = Progress::default();
        let text = "heldout S1 a\nS1 train-0000.uci 2 4\nS1 train-0001.uci 3 6\nheldout S2 a\nS2 train-0000.uci 2 4\nS2 train-0001.uci 5 10\nheldout S3 a\nS3 train-0000.uci 1 2\n";
        let list = parse_list(&mut p, text.to_owned()).unwrap();
        for (file, line, next) in [
            (3, 2, [None, Some(3), Some(4)]),
            (1, 1, [Some(1), Some(2), Some(4)]),
        ] {
            let mut cursors = vec![Cursor {
                file,
                line,
                plies: 4,
            }];
            finish_earlier(&list, &mut cursors);
            let read = [1, 2, 3].map(|stage| upcoming(&list, &cursors, stage));
            assert_eq!(read, next, "{file} {line}");
        }
    }

    // Each save and each start leave only the header; appended rows follow it.
    #[test]
    fn live_rows() {
        let path = std::env::temp_dir().join(format!("live_rows-{}", std::process::id()));
        for prior in [None, Some("header\n1,old\n")] {
            if let Some(text) = prior {
                write_file(&path, |out| out.write_all(text.as_bytes())).unwrap();
            }
            let mut live = write_live(&path).unwrap();
            assert_eq!(
                fs::read_to_string(&path).unwrap(),
                format!("{LOSS}\n"),
                "{prior:?}"
            );
            writeln!(live, "2,new").unwrap();
            live.flush().unwrap();
            assert_eq!(
                fs::read_to_string(&path).unwrap(),
                format!("{LOSS}\n2,new\n"),
                "{prior:?}"
            );
            fs::remove_file(&path).unwrap();
        }
    }

    #[test]
    fn pool_weights() {
        for (pools, kept) in [
            (&[(1, 9), (2, 1)][..], Some(&[(1, 9), (2, 1)][..])),
            (&[(1, 9), (2, 0)], Some(&[(1, 9)])),
            (&[(2, 1), (1, 3), (2, 1)], None),
            (&[(0, 1)], None),
            (&[(1, 0)], None),
            (&[], None),
            (&[(1, u32::MAX), (2, 1)], Some(&[(1, u32::MAX), (2, 1)])),
            (&[(1, u32::MAX), (2, 2)], None),
        ] {
            let weights = weighted(pools.to_vec());
            assert_eq!(weights.as_deref(), kept, "{pools:?}");
        }
    }

    #[test]
    fn whole_passes() {
        let mut input = "e2e4 e7e5 g1f3\ne2e4 e7e5\nd2d4 d7d5\nd2d4 d7d5 c2c4\n".as_bytes();
        let games = (1..5)
            .map(|stage| (stage, read_game(&mut input).unwrap().unwrap()))
            .collect();
        let (passes, order) = split(games, 5).unwrap();
        let sizes = passes.iter().map(|b| (b.games, b.targets.len()));
        assert_eq!(sizes.collect::<Vec<_>>(), [(2, 5), (2, 5)]);
        assert_eq!(passes[0].bounds[..4], [0, 2, 0, 2]);
        assert_eq!(order, [(2, 2), (1, 3), (3, 2), (4, 3)]);
    }

    #[test]
    fn losses_by_pool() {
        for (games, losses, expected) in [
            (
                &[(2, 2), (1, 3)][..],
                &[1.0, 2.0, 3.0, 4.0, 5.0][..],
                "S1:4.0000 S2:1.5000",
            ),
            (&[(1, 1), (1, 2)], &[0.5, 1.0, 2.0], "S1:1.1667"),
            (&[(10, 1), (2, 1)], &[1.0, 2.0], "S2:2.0000 S10:1.0000"),
            (&[], &[], ""),
        ] {
            assert_eq!(pool_losses(games, losses), expected, "{games:?}");
        }
    }

    // Two pools at equal weight, four real moves (two games) per update. S2
    // runs dry, waits, gets a second file and later `end`. A run resumed from
    // the committed cursors at the wait reads the same games in the same
    // attempts: the partial update is redone, nothing is read twice.
    #[test]
    fn pooled_games() {
        let root = std::env::temp_dir().join(format!("pooled_games-{}", std::process::id()));
        if root.try_exists().unwrap() {
            fs::remove_dir_all(&root).unwrap();
        }
        fs::create_dir(&root).unwrap();
        let files = [
            (
                "S1/train-0000.uci",
                "a2a3 a7a6\nb2b3 b7b6\nc2c3 c7c6\nd2d3 d7d6\ne2e3 e7e6\n",
            ),
            ("S2/train-0000.uci", "g1f3 g8f6\nb1c3 b8c6\nh2h3 h7h6\n"),
            ("heldout/S1-a.uci", "e2e4 e7e5\n"),
            ("heldout/S2-a.uci", "d2d4 d7d5\n"),
        ];
        for dir in ["S1", "S2", "heldout"] {
            fs::create_dir(root.join(dir)).unwrap();
        }
        let write = |name: &str, text: &str| {
            let path = root.join(name);
            if path.try_exists().unwrap() {
                fs::remove_file(&path).unwrap();
            }
            write_file(&path, |out| out.write_all(text.as_bytes())).unwrap();
        };
        for (name, text) in files {
            write(name, text);
        }
        let path = root.join("run.list");
        let list_text =
            "heldout S1 a\nS1 train-0000.uci 5 10\nheldout S2 a\nS2 train-0000.uci 3 6\n";
        write("run.list", list_text);
        let even = [(1, 1), (2, 1)];
        let start = |cursors: &[Cursor], weights: &[(u64, u32)]| {
            let p = Progress {
                pools: weights.to_vec(),
                cursors: cursors.to_vec(),
                ..Progress::default()
            };
            let pools = fresh(&p);
            (p, pools, List::default())
        };
        // Fills and commits updates until one does not fill.
        let run = |state: &mut (Progress, Pools, List), attempt: &mut u32, seen: &mut Vec<_>| loop {
            let (p, pools, list) = state;
            match read_fill(pools, p, list, &path, &root, *attempt, 4).unwrap() {
                Fill::Full => {
                    seen.extend(
                        pools
                            .games
                            .drain(..)
                            .map(|(_, g)| (*attempt, format!("{:?}", g.events))),
                    );
                    p.cursors = pools.next.clone();
                    (pools.moves, pools.files) = (0, Vec::new());
                    *attempt = attempt.strict_add(1);
                }
                fill => return fill,
            }
        };
        let (mut first, mut attempt, mut seen) = (start(&[], &even), 1, Vec::new());
        assert!(matches!(
            run(&mut first, &mut attempt, &mut seen),
            Fill::Dry
        ));
        let (cursors, at, committed) = (first.0.cursors.clone(), attempt, seen.len());
        let line = |c: &Cursor| (first.2.files[c.file].stage, c.file, c.line);
        let mut lines = cursors.iter().map(line).collect::<Vec<_>>();
        lines.sort_unstable();
        // S2's only file is done; S1 has two games left.
        assert_eq!((lines, committed), (vec![(1, 0, 3), (2, 1, 3)], 6));
        write("S2/train-0001.uci", "a2a4 a7a5\nh2h4 h7h5\n");
        write("run.list", &format!("{list_text}S2 train-0001.uci 2 4\n"));
        assert!(matches!(
            run(&mut first, &mut attempt, &mut seen),
            Fill::Dry
        ));
        write(
            "run.list",
            &format!("{list_text}S2 train-0001.uci 2 4\nend\n"),
        );
        assert!(matches!(
            run(&mut first, &mut attempt, &mut seen),
            Fill::Done
        ));

        let (mut again, mut resumed, mut tail) = (start(&cursors, &even), at, Vec::new());
        assert!(matches!(
            run(&mut again, &mut resumed, &mut tail),
            Fill::Done
        ));
        assert_eq!((&seen[committed..], resumed), (&tail[..], attempt));
        let mut unique = seen.iter().map(|(_, game)| game).collect::<Vec<_>>();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), seen.len());
        // The update waiting at `end` is never committed.
        assert_eq!(seen.len(), 8);

        // New weights at the save before a wait drop the partial update's
        // games drawn with the old ones (here an S1 game, now unweighted): the
        // run then reads what a resume from that save with them reads.
        write("run.list", list_text);
        let only = [(2, 1)];
        let (mut changed, mut next, mut read) = (start(&[], &[(1, 1), (2, 3)]), 1, Vec::new());
        assert!(matches!(run(&mut changed, &mut next, &mut read), Fill::Dry));
        let (saved, at, before) = (changed.0.cursors.clone(), next, read.len());
        assert!(!changed.1.games.is_empty());
        changed.0.pools = only.to_vec();
        changed.1 = fresh(&changed.0);
        write(
            "run.list",
            &format!("{list_text}S2 train-0001.uci 2 4\nend\n"),
        );
        let (mut resumed, mut again, mut tail) = (start(&saved, &only), at, Vec::new());
        for (state, attempt, games) in [
            (&mut changed, &mut next, &mut read),
            (&mut resumed, &mut again, &mut tail),
        ] {
            assert!(matches!(run(state, attempt, games), Fill::Done));
        }
        assert_eq!((&read[before..], next), (&tail[..], again));
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn diagnostic_columns() {
        let diag = Diagnostics {
            middle: 2.5,
            rest: [0.125, 3.0, 0.5],
            peaks: vec![12.0, 7.25],
            log_z: 9.927_204,
            exits: Vec::new(),
            soft: Vec::new(),
        };
        assert_eq!(
            diagnostics(&diag, &[1.0, 0.996_26]),
            "2.5000,in:0.1250 fin:3.0000 out:0.5000,12.000 7.250,1.0000 0.9963,9.9272"
        );
    }

    #[test]
    fn recall_line() {
        for (gain, visits, expected) in [
            (
                &[0.25f32, 0.25][..],
                &[-0.0f32, 0.0, 0.0, 0.0][..],
                " recall=0.2500/0.2500/0.2500 visit_rms=0.000e0,0.000e0",
            ),
            (
                &[0.5, 0.25],
                &[3.0, 4.0, 1.0, -1.0],
                " recall=0.3750/0.2500/0.5000 visit_rms=3.536e0,1.000e0",
            ),
        ] {
            assert_eq!(recall_field(gain, visits), expected, "{gain:?}");
        }
    }

    #[test]
    fn exit_columns() {
        let games = [(2, 1), (1, 1)];
        for (exits, expected) in [
            (
                vec![(1, 2.5, vec![2.0, 3.0]), (4, 1.25, vec![1.0, 1.5])],
                "v1:2.5000 v4:1.2500,S1:3.0000 S2:2.0000,S1:1.5000 S2:1.0000",
            ),
            (vec![(2, 0.5, vec![0.5, 0.5])], "v2:0.5000,,"),
        ] {
            assert_eq!(exit_losses(&exits, &games), expected, "{exits:?}");
        }
    }

    #[test]
    fn schedule() {
        use RunLimit::{Decay, Open};
        for (moves, k, limit, expected, stop) in [
            (8192, 0, Open, 1.0f64 / 256.0, false),
            (WARMUP, 100, Open, 1.0, false),
            (WARMUP + 1, 2000, Open, 1.0, false),
            (WARMUP, 0, Decay(2000), 1.0, false),
            (WARMUP, 1000, Decay(2000), 0.5, false),
            (WARMUP, 1999, Decay(2000), 1.0 / 2000.0, true),
        ] {
            let (scale, last) = factor(moves, k, limit);
            assert_eq!(
                (scale.to_bits(), last),
                (expected.to_bits(), stop),
                "{moves} {k}"
            );
        }
    }

    #[test]
    fn scoring_pass() {
        for (pass, visits, roots) in [
            (1088, 1, 1088),
            (1088, 4, 1088),
            (1088, 5, 870),
            (1088, 6, 725),
            (1088, 8, 599),
            (4096, 8, 2048),
        ] {
            assert_eq!(scoring_roots(pass, visits, 4), roots, "{pass} {visits}");
        }
    }

    #[test]
    fn skips_over_cap() {
        for (norm, cap, skip) in [
            (43.7, None, false),
            (2.7, Some(10.0), false),
            (10.0, Some(10.0), false),
            (10.5, Some(10.0), true),
        ] {
            assert_eq!(capped(norm, cap), skip, "{norm} {cap:?}");
        }
    }

    #[test]
    fn veto_limit() {
        let mut times = [0; 3];
        let times_ms = [1, 2, 3, 4, HOUR + 2];
        for (t, stop) in times_ms.into_iter().zip([false, false, false, true, false]) {
            assert_eq!(veto(&mut times, t), stop, "{t}");
        }
    }

    #[test]
    fn rising() {
        let prev = "header\n1,S1,a,1,5,2,1\n1,S1,b,1,2,2,1\n";
        for (games, moves, loss, n) in [
            (1, 5, 3, Some(3)),
            (1, 5, 2, Some(0)),
            (2, 9, 3, Some(2)),
            (1, 6, 3, None),
        ] {
            let current = format!(
                "header\n2,S1,a,{games},{moves},{loss},1\n2,S1,b,{games},2,1,1\n2,S2,c,1,10,5,1\n"
            );
            assert_eq!(streak(prev, &current, 2).ok(), n, "{games} {moves} {loss}");
        }
    }
}
