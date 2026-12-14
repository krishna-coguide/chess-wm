use super::*;
use checkpoint::Progress;
use std::collections::VecDeque;
use std::fs;

const BAD: ErrorKind = ErrorKind::InvalidData;
// Held-out games per save over all active cells, each scored at four
// visits and at one: 96 s (<3%/h) at 47 ms/game at four visits. A game
// costs about 0.9 + d visits (XL 8.25 / 21.36 billion forward MACs at one /
// four, docs/calypso/performance.md): 2,048 * 4.9 / (1.9 + 4.9) games.
const SAMPLE: usize = 1_472;
const HOUR: u64 = 3_600_000;
const DAY: u64 = 24 * HOUR;
const WINDOW: usize = 100;
const RISES: u64 = 3;
const WARMUP: u64 = 1 << 21;
const LOSS: &str = "attempt,step,stage,file,games,moves,passes,visits,loss_per_move,factor,multiplier,norm,unix_ms,feed_ms,passes_ms,update_ms,save_ms,skipped";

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
    let mut last = 0;
    for line in text.lines() {
        if list.end {
            return Err(BAD.into());
        }
        let fields = line.split(' ').collect::<Vec<_>>();
        let stage = |s: &str| {
            let k = s.strip_prefix('S')?.parse::<u64>().ok()?;
            (k > 0 && s == format!("S{k}")).then_some(k)
        };
        let k = match fields.as_slice() {
            ["heldout", s, source] => {
                let k = stage(s).ok_or(BAD)?;
                let cell = (k, String::from(*source));
                if !source
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
                    || source.is_empty()
                    || list.cells.contains(&cell)
                    || list.files.last().is_some_and(|f| f.stage == k)
                {
                    return Err(BAD.into());
                }
                list.cells.push(cell);
                k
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
                k
            }
            ["end"] if list.files.last().is_some_and(|f| f.stage == last) => {
                list.end = true;
                last
            }
            _ => return Err(BAD.into()),
        };
        if k < last {
            return Err(BAD.into());
        }
        last = k;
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

fn veto(times: &mut [u64; 3], now: u64) -> bool {
    let [first, b, c] = *times;
    *times = [b, c, now];
    return first != 0 && now.saturating_sub(first) < HOUR;
}

// A non-fitting game stays pending even when the shorter limit is the
// remaining update budget rather than the remaining room in a pass.
fn read_passes(
    input: &mut impl BufRead,
    pending: &mut Option<Record>,
    roots: usize,
    limit: usize,
) -> io::Result<(Vec<Batch>, usize, usize, bool)> {
    let mut passes = Vec::new();
    let (mut games, mut moves) = (0usize, 0usize);
    let capacity = |n| roots.min(limit.strict_sub(n));
    while let Some(batch) = read_batch(input, pending, usize::MAX, capacity(moves))? {
        games = games.strict_add(batch.games);
        moves = moves.strict_add(batch.targets.len());
        passes.push(batch);
    }
    let eof = pending.is_none() && input.fill_buf()?.is_empty();
    return Ok((passes, games, moves, eof));
}

// Stages without every held-out file usable, and whether a later train file
// or a held-out file is marked bad. A marked train file at or before the
// cursor fails at once: unsaved updates may hold its games.
fn read_missing(data: &Path, list: &List, file: usize) -> io::Result<(Vec<u64>, bool)> {
    let mut missing = Vec::new();
    let mut bad = false;
    for (i, entry) in (0..).zip(&list.files) {
        let path = data.join(format!("S{}/{}", entry.stage, entry.name));
        if path.with_added_extension("bad").try_exists()? {
            if i <= file {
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

fn write_file(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>,
) -> io::Result<()> {
    let mut out = BufWriter::new(File::create_new(path)?);
    write(&mut out)?;
    out.flush()?;
    return out.get_ref().sync_all();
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

/// Run XL with fixed pass and update limits in real moves (docs/calypso/performance.md).
/// Each update draws its visit depth d with weight `depths[d - 1]` (at most
/// four, the last nonzero). A fresh run needs them; a resume without them
/// keeps the saved weights. The caller owns the working directory, device,
/// Unix millisecond clock, one-minute wait, memory checks and startup report.
pub fn read_write_run(
    client: &Client,
    path: &Path,
    data: &Path,
    multiplier: f64,
    pass: u32,
    update: u32,
    until: RunLimit,
    depths: Option<Vec<u32>>,
    clock: impl Fn() -> u64,
    wait: impl Fn(),
    memory: impl Fn(bool) -> io::Result<()>,
    report: impl Fn(String),
) -> io::Result<String> {
    let saves = Path::new("saves");
    let staging = Path::new("saves/.staging");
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
        let (p, [roots, moves, step], rate, weights) =
            checkpoint::read_header(&mut input, text.len())?;
        if [roots, moves] != [pass, update]
            || u64::from(step).checked_add(p.skips) != Some(u64::from(id))
        {
            return Err(BAD.into());
        }
        let payload = checkpoint::read_payload(&mut input, Size::Xl)?;
        (p, step, rate, Some(weights), Some(payload))
    } else {
        (Progress::default(), 0, multiplier, None, None)
    };
    let shown = |w: &[u32]| w.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
    let previous_depths = saved.as_deref().map_or_else(String::new, shown);
    let depths = depths.or(saved).ok_or(ErrorKind::InvalidInput)?;
    if !drawable(&depths) {
        return Err(ErrorKind::InvalidInput.into());
    }
    let weights = shown(&depths);
    let mut list = parse_list(&mut p, text)?;
    let roots = usize::try_from(pass).expect("u32 fits");
    let limit = usize::try_from(update).expect("u32 fits");
    let mut d = Dispatch::new(client, Size::Xl)?;
    let (mut state, mut model) = read_training(&mut d, step, values)?;
    d.read_totals()?;
    let (width, h, blocks, pairs, main) = d.size.shape();
    report(format!(
        "XL D={width} H={h} heads={}/{} blocks={blocks}/{}/{blocks} values={} pass_roots={pass} update_moves={update} multiplier={multiplier} previous={old} depths={weights} previous_depths={previous_depths}",
        width / 64,
        h / 64,
        pairs.strict_mul(2),
        state.layout.values
    ));
    memory(true)?;
    let mut input = None;
    let mut pending = None;
    let mut rows = Vec::new();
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
        let mut complete = false;
        let mut stage_end = false;
        let mut halt = None;
        if input.is_none() {
            // A marked later file or a broken list prefix seals the work since
            // the last save before exit 65; the saved list stays the old one.
            match parse_list(&mut p, fs::read_to_string(path)?) {
                Ok(fresh) => list = fresh,
                Err(_) => halt = Some("stopped: list changed"),
            }
            let (missing, bad) = read_missing(data, &list, p.file)?;
            if bad {
                halt = Some("stopped: bad file");
            }
            let done = list.files.get(p.file).is_some_and(|f| p.line == f.games);
            let index = p.file.strict_add(usize::from(done));
            complete = index == list.files.len() && list.end;
            if let Some(f) = list.files.get(index)
                && !missing.contains(&f.stage)
                && !stop
                && halt.is_none()
            {
                let file = data.join(format!("S{}/{}", f.stage, f.name));
                if file.try_exists()? {
                    let mut stream = BufReader::new(File::open(file)?);
                    if done {
                        (p.file, p.line, p.plies) = (index, 0, 0);
                    }
                    for _ in 0..p.line {
                        if stream.skip_until(b'\n')? == 0 {
                            return Err(BAD.into());
                        }
                    }
                    input = Some(stream);
                }
            }
        }
        let waiting = input.is_none();
        if let Some(stream) = input.as_mut() {
            let f = &list.files[p.file];
            let start = clock();
            let (passes, games, moves, eof) = read_passes(stream, &mut pending, roots, limit)?;
            let games = u64::try_from(games).expect("game count fits");
            let moves = u64::try_from(moves).expect("move count fits");
            let line = p.line.strict_add(games);
            let plies = p.plies.strict_add(moves);
            if games == 0
                || line > f.games
                || plies > f.plies
                || (line == f.games) != eof
                || (plies == f.plies) != eof
            {
                return Err(BAD.into());
            }
            let (scale, last) = factor(
                p.moves.strict_add(p.skipped_moves).strict_add(moves),
                state.step.strict_sub(step),
                until,
            );
            let batches = passes.len();
            attempt = attempt.strict_add(1);
            let fed = clock();
            let depth = visits(attempt, &depths);
            let outcome = d.read_accumulation(&state, &model, passes, attempt, depth)?;
            let passed = clock();
            let skipped = u8::from(outcome.is_none());
            let (loss, norm) = if let Some((gradient, mean, norm)) = outcome {
                drop(model);
                model = d.read_update(&mut state, gradient, scale, multiplier)?;
                p.trained = p.trained.strict_add(games);
                p.moves = p.moves.strict_add(moves);
                (mean.to_string(), norm.to_string())
            } else {
                p.skips = p.skips.strict_add(1);
                p.skipped = p.skipped.strict_add(games);
                p.skipped_moves = p.skipped_moves.strict_add(moves);
                if veto(&mut p.vetoes, passed) {
                    halt = Some("stopped: veto limit");
                }
                (String::new(), String::new())
            };
            (p.line, p.plies) = (line, plies);
            memory(attempt == newest.unwrap_or(0).strict_add(1))?;
            let now = clock();
            let feed_ms = fed.saturating_sub(start);
            let passes_ms = passed.saturating_sub(fed);
            let update_ms = now.saturating_sub(passed);
            work_ms += now.saturating_sub(start) as f64;
            let row = format!(
                "{attempt},{},S{},{},{games},{moves},{batches},{depth},{loss},{scale},{multiplier},{norm},{now},{feed_ms},{passes_ms},{update_ms}",
                state.step, f.stage, f.name
            );
            rows.push((row, skipped));
            if recent.len() == WINDOW {
                recent.pop_front();
            }
            recent.push_back((tick, moves));
            if start < tick || fed < start || passed < fed || now < passed {
                timer = now;
            }
            tick = now;
            if eof {
                input = None;
                stage_end = list
                    .files
                    .get(p.file.strict_add(1))
                    .is_none_or(|next| next.stage != f.stage);
                complete = list.end && p.file.strict_add(1) == list.files.len();
            }
            stop = matches!(until, RunLimit::Stop(n) if n == attempt) || (last && skipped == 0);
        }
        let now = clock();
        if now < tick {
            timer = now;
        }
        if !rows.is_empty()
            && (now.saturating_sub(timer) >= HOUR || waiting || stage_end || stop || halt.is_some())
        {
            if Path::new("disk-low").try_exists()? {
                return Err(ErrorKind::StorageFull.into());
            }
            let (missing, bad) = read_missing(data, &list, p.file)?;
            if bad {
                halt = Some("stopped: bad file");
            }
            let mut scores = String::from(
                "attempt,stage,source,games,moves,loss_per_move,fast_loss_per_move,score_ms\n",
            );
            // Move-weighted mean of four-visit minus one-visit loss over the
            // same games.
            let (mut sum, mut weight) = (0.0, 0.0);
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
                    let ms = clock().saturating_sub(start);
                    sum += f64::from(moves) * (loss - fast_loss);
                    weight += f64::from(moves);
                    writeln!(
                        scores,
                        "{attempt},S{stage},{source},{games},{moves},{loss},{fast_loss},{ms}"
                    )
                    .expect("string write");
                }
            }
            memory(true)?;
            gap = if weight > 0.0 {
                format!(" gap_main_fast={:.4}", sum / weight)
            } else {
                String::new()
            };
            p.streak = streak(&previous, &scores, p.streak)?;
            previous = scores;
            fs::create_dir(staging)?;
            let f = &list.files[p.file];
            write_file(&staging.join("cursor"), |out| {
                writeln!(out, "S{} {} {}", f.stage, f.name, p.line)
            })?;
            write_file(&staging.join("heldout.csv"), |out| {
                out.write_all(previous.as_bytes())
            })?;
            if stage_end || p.saved / DAY != now / DAY {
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
                for (i, (row, skipped)) in (1..).zip(rows.drain(..)) {
                    let ms = if i == n { elapsed } else { 0 };
                    writeln!(out, "{row},{ms},{skipped}")?;
                }
                Ok(())
            })?;
            File::open(staging)?.sync_all()?;
            fs::rename(staging, saves.join(format!("{attempt:010}")))?;
            File::open(saves)?.sync_all()?;
            let mean = work_ms / f64::from(u32::try_from(n).expect("attempt count fits"));
            report(format!(
                "saved attempt={attempt} mean_ms_per_update={mean:.3}{gap}"
            ));
            work_ms = 0.0;
            timer = now;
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
        let location = list
            .files
            .get(p.file)
            .map_or_else(String::new, |f| format!(" S{} {}", f.stage, f.name));
        let mut rate = 0;
        if let Some(&(start, _)) = recent.front()
            && tick > start
        {
            let sum = recent.iter().map(|(_, m)| *m).fold(0, u64::strict_add);
            rate = sum.strict_mul(1000) / tick.strict_sub(start);
        }
        let games = p.trained.strict_add(p.skipped);
        write_status(&format!(
            "{mode}{location} attempt={attempt} games={games} skipped={} moves/s={rate} depths={weights} save_step={saved_step} saved_unix_ms={}{gap}{}",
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
            ("S10 train-0000.uci 1 2\n", false),
            ("S10 test-pawn.uci 1 2\n", false),
            ("heldout S9 noise\n", false),
            ("heldout S011 pawn\n", false),
            ("end\n", true),
            ("end\nend\n", false),
        ] {
            let parsed = parse_list(&mut p, format!("{prefix}{text}"));
            assert_eq!(parsed.is_ok(), ok, "{text}");
        }
    }

    #[test]
    fn whole_passes() {
        let mut input = "e2e4 e7e5 g1f3\ne2e4 e7e5\nd2d4 d7d5\nd2d4 d7d5 c2c4\n".as_bytes();
        let mut pending = None;
        for expected in [(2, 3, 7, false), (1, 1, 3, true)] {
            let (v, g, m, eof) = read_passes(&mut input, &mut pending, 5, 8).unwrap();
            assert_eq!((v.len(), g, m, eof), expected, "{expected:?}");
            if !eof {
                assert_eq!(v[0].bounds[..4], [0, 2, 0, 2]);
            }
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
