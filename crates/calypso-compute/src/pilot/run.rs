use super::*;
use checkpoint::Progress;
use std::collections::VecDeque;
use std::fs;

const BAD: ErrorKind = ErrorKind::InvalidData;
const SAMPLE: usize = 512;
const HOUR: u64 = 3_600_000;
const DAY: u64 = 24 * HOUR;
const WINDOW: usize = 100;
const RISES: u64 = 3;
const DECAY: f64 = 0.85;
const WARMUP: u64 = 1 << 21;
const LOSS: &str = "attempt,step,stage,file,games,moves,passes,visits,loss_per_move,factor,multiplier,norm,unix_ms,feed_ms,passes_ms,update_ms,save_ms,skipped";

struct Entry {
    stage: u8,
    name: String,
    games: u64,
    plies: u64,
}

#[derive(Default)]
struct List {
    files: Vec<Entry>,
    cells: Vec<(u8, String)>,
}

fn parse_list(p: &mut Progress, text: String) -> io::Result<List> {
    if !text.starts_with(&p.list)
        || (p.total != 0 && p.list != text)
        || (!text.is_empty() && !text.ends_with('\n'))
    {
        return Err(BAD.into());
    }
    let mut list = List::default();
    let mut games = 0u64;
    let mut last = 0;
    let mut end = false;
    for line in text.lines() {
        if end {
            return Err(BAD.into());
        }
        let fields = line.split(' ').collect::<Vec<_>>();
        let stage = |s: &str| match s.as_bytes() {
            [b'S', k @ b'1'..=b'4'] => Ok(k.strict_sub(b'0')),
            _ => Err(BAD),
        };
        let k = match fields.as_slice() {
            ["heldout", s, source] => {
                let k = stage(s)?;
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
                let k = stage(s)?;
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
                games = games.checked_add(n).ok_or(BAD)?;
                list.files.push(Entry {
                    stage: k,
                    name: String::from(*name),
                    games: n,
                    plies,
                });
                k
            }
            ["end"] if games > 0 && list.files.last().is_some_and(|f| f.stage == last) => {
                end = true;
                last
            }
            _ => return Err(BAD.into()),
        };
        if k < last {
            return Err(BAD.into());
        }
        last = k;
    }
    if end && p.total == 0 {
        if p.trained.strict_add(p.skipped) as f64 / games as f64 > DECAY {
            return Err(BAD.into());
        }
        p.total = games;
    }
    p.list = text;
    return Ok(list);
}

fn factor(moves: u64, games: u64, total: u64) -> f64 {
    if moves < WARMUP {
        return moves as f64 / WARMUP as f64;
    }
    if total != 0 && games as f64 / total as f64 > DECAY {
        return 1.0 - (2.0 / 3.0) * ((games as f64 / total as f64 - DECAY) / (1.0 - DECAY)).sqrt();
    }
    return 1.0;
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

fn read_ready(data: &Path, list: &List) -> io::Result<[bool; 5]> {
    let mut ready = [true; 5];
    for entry in &list.files {
        let path = data.join(format!("S{}/{}", entry.stage, entry.name));
        if path.with_added_extension("bad").try_exists()? {
            return Err(BAD.into());
        }
    }
    for (stage, source) in &list.cells {
        let path = data.join(format!("heldout/S{stage}-{source}.uci"));
        if path.with_added_extension("bad").try_exists()? {
            return Err(BAD.into());
        }
        if !path.try_exists()? || File::open(path)?.metadata()?.len() == 0 {
            ready[usize::from(*stage)] = false;
        }
    }
    return Ok(ready);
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

fn streak(previous: &str, current: &str, count: u64) -> io::Result<u64> {
    let mut change = 0.0;
    for row in current.lines().skip(1) {
        let fields = row.split(',').collect::<Vec<_>>();
        let [_, stage, source, _, moves, mean, _] = fields.as_slice() else {
            return Err(BAD.into());
        };
        for old in previous.lines().skip(1) {
            let parts = old.split(',').collect::<Vec<_>>();
            let [_, s, key, _, n, loss, _] = parts.as_slice() else {
                return Err(BAD.into());
            };
            if (stage, source) == (s, key) {
                if moves != n {
                    return Err(BAD.into());
                }
                let number = |x: &str| x.parse::<f64>().map_err(|_| BAD);
                change += number(moves)? * (number(mean)? - number(loss)?);
            }
        }
    }
    return Ok(if change > 0.0 { count.strict_add(1) } else { 0 });
}

/// Run XL with fixed pass and update limits in real moves (docs/calypso/performance.md).
/// The caller owns the working directory, device, Unix millisecond clock,
/// one-minute wait, memory checks and startup report.
pub fn read_write_run(
    client: &Client,
    path: &Path,
    data: &Path,
    multiplier: f64,
    pass: u32,
    update: u32,
    stop_after: Option<u32>,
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
    let text = fs::read_to_string(path)?;
    let mut previous = String::new();
    let (mut p, step, old, values) = if let Some(id) = newest {
        let dir = saves.join(format!("{id:010}"));
        previous = fs::read_to_string(dir.join("heldout.csv"))?;
        let mut input = BufReader::new(File::open(dir.join("state"))?);
        let (p, step, rate) = checkpoint::read_header(&mut input, pass, update, &text)?;
        if u64::from(step).checked_add(p.skips) != Some(u64::from(id)) {
            return Err(BAD.into());
        }
        let payload = checkpoint::read_payload(&mut input, Size::Xl)?;
        (p, step, rate, Some(payload))
    } else {
        (Progress::default(), 0, multiplier, None)
    };
    let mut list = parse_list(&mut p, text)?;
    let roots = usize::try_from(pass).expect("u32 fits");
    let limit = usize::try_from(update).expect("u32 fits");
    let mut d = Dispatch::new(client, Size::Xl)?;
    let (mut state, mut model) = read_training(&mut d, step, values)?;
    d.read_totals()?;
    let (width, h, blocks, pairs, main) = d.size.shape();
    report(format!(
        "XL D={width} H={h} heads={}/{} blocks={blocks}/{}/{blocks} visits=1/{main} values={} pass_roots={pass} update_moves={update} multiplier={multiplier} previous={old}",
        width / 64,
        h / 64,
        pairs.strict_mul(2),
        state.layout.values
    ));
    memory(true)?;
    let mut input = None;
    let mut pending = None;
    let mut rows = Vec::new();
    let mut recent = VecDeque::new();
    let mut saved_step = step;
    let mut timer = clock();
    let mut tick = timer;
    loop {
        let mut attempt = state
            .step
            .strict_add(u32::try_from(p.skips).map_err(io::Error::other)?);
        let mut stop = stop_after.is_some_and(|n| n <= attempt);
        let mut complete = false;
        let mut stage_end = false;
        let mut failed = false;
        if input.is_none() {
            let ready = read_ready(data, &list)?;
            let done = list.files.get(p.file).is_some_and(|f| p.line == f.games);
            let index = p.file.strict_add(usize::from(done));
            complete = index == list.files.len() && p.total != 0;
            if let Some(f) = list.files.get(index)
                && ready[usize::from(f.stage)]
                && (f.stage != 4 || p.total != 0)
                && !stop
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
            let scale = factor(
                p.moves.strict_add(p.skipped_moves).strict_add(moves),
                p.trained.strict_add(p.skipped).strict_add(games),
                p.total,
            );
            let batches = passes.len();
            attempt = attempt.strict_add(1);
            let fed = clock();
            let outcome = d.read_accumulation(&state, &model, passes, attempt)?;
            let passed = clock();
            let skipped = u8::from(outcome.is_none());
            let (depth, loss, norm) = if let Some((gradient, depth, mean, norm)) = outcome {
                drop(model);
                model = d.read_update(&mut state, gradient, scale, multiplier)?;
                p.trained = p.trained.strict_add(games);
                p.moves = p.moves.strict_add(moves);
                (depth, mean.to_string(), norm.to_string())
            } else {
                p.skips = p.skips.strict_add(1);
                p.skipped = p.skipped.strict_add(games);
                p.skipped_moves = p.skipped_moves.strict_add(moves);
                failed = veto(&mut p.vetoes, passed);
                (visits(d.size, attempt), String::new(), String::new())
            };
            (p.line, p.plies) = (line, plies);
            memory(attempt == newest.unwrap_or(0).strict_add(1))?;
            let now = clock();
            let feed_ms = fed.saturating_sub(start);
            let passes_ms = passed.saturating_sub(fed);
            let update_ms = now.saturating_sub(passed);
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
                complete = p.total != 0 && p.trained.strict_add(p.skipped) == p.total;
            }
            stop = stop_after == Some(attempt);
        }
        let now = clock();
        if now < tick {
            timer = now;
        }
        if !rows.is_empty()
            && (now.saturating_sub(timer) >= HOUR || waiting || stage_end || stop || failed)
        {
            if Path::new("disk-low").try_exists()? {
                return Err(ErrorKind::StorageFull.into());
            }
            let ready = read_ready(data, &list)?;
            let mut scores =
                String::from("attempt,stage,source,games,moves,loss_per_move,score_ms\n");
            for (stage, source) in &list.cells {
                if ready[usize::from(*stage)] {
                    use std::fmt::Write;
                    let start = clock();
                    let file = data.join(format!("heldout/S{stage}-{source}.uci"));
                    let (games, moves, _, loss) = d.read_window(&model, &file, SAMPLE, roots)?;
                    let ms = clock().saturating_sub(start);
                    writeln!(
                        scores,
                        "{attempt},S{stage},{source},{games},{moves},{loss},{ms}"
                    )
                    .expect("string write");
                }
            }
            memory(true)?;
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
                p.write_header(out, pass, update, multiplier, saved_step)?;
                for slab in [&state.master, &state.first, &state.second] {
                    checkpoint::write_values(out, &d.read_values(slab)?)?;
                }
                Ok(())
            })?;
            let elapsed = clock().saturating_sub(now);
            write_file(&staging.join("loss.csv"), |out| {
                writeln!(out, "{LOSS}")?;
                let n = rows.len();
                for (i, (row, skipped)) in (1..).zip(rows.drain(..)) {
                    let ms = if i == n { elapsed } else { 0 };
                    writeln!(out, "{row},{ms},{skipped}")?;
                }
                Ok(())
            })?;
            File::open(staging)?.sync_all()?;
            fs::rename(staging, saves.join(format!("{attempt:010}")))?;
            File::open(saves)?.sync_all()?;
            timer = now;
        }
        let mode = match (failed, complete, stop, waiting) {
            (true, ..) => "stopped: veto limit",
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
            "{mode}{location} attempt={attempt} games={games} skipped={} moves/s={rate} save_step={saved_step} save_ms={}{}",
            p.skipped, p.saved, flag
        ))?;
        if failed {
            return Err(BAD.into());
        }
        if complete || stop {
            return Ok(format!("{mode} attempt={attempt}"));
        }
        if waiting {
            wait();
        }
        if input.is_none() {
            list = parse_list(&mut p, fs::read_to_string(path)?)?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_list() {
        let prefix = "heldout S1 pawn\nS1 train-0000.uci 100 300\n";
        let mut p = Progress::default();
        parse_list(&mut p, prefix.to_owned()).unwrap();
        assert!(parse_list(&mut p, String::new()).is_err());
        for (text, n, ok) in [
            ("heldout S1 pawn\n", 0, false),
            ("S1 train-0000.uci 1 2\n", 0, false),
            ("S2 test-pawn.uci 1 2\n", 0, false),
            ("heldout S2 pawn\nheldout S1 noise\n", 0, false),
            ("end\n", 86, false),
            ("end\n", 85, true),
            ("end\n", 96, true),
            ("end\nend\n", 96, false),
        ] {
            p.trained = n;
            let parsed = parse_list(&mut p, format!("{prefix}{text}"));
            assert_eq!(parsed.is_ok(), ok, "{text} {n}");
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
        for (moves, games, total, expected) in [
            (8192, 1, 0, 1.0 / 256.0),
            (WARMUP, 10, 100, 1.0),
            (WARMUP + 1, 40, 100, 1.0),
            (WARMUP, 85, 100, 1.0),
            (WARMUP, 355, 400, 2.0 / 3.0),
            (WARMUP, 100, 100, 1.0 / 3.0),
            (WARMUP, 100, 0, 1.0),
        ] {
            // Decimal progress and the square root each round in f64.
            let error = (factor(moves, games, total) - expected).abs();
            assert!(error < 5.0 * f64::EPSILON, "{moves} {games} {total}");
        }
    }

    #[test]
    fn veto_limit() {
        let mut times = [0; 3];
        for (t, stop) in [
            (1, false),
            (2, false),
            (3, false),
            (4, true),
            (HOUR + 2, false),
        ] {
            assert_eq!(veto(&mut times, t), stop, "{t}");
        }
    }

    #[test]
    fn rising() {
        let prev = "header\n1,S1,a,1,5,2,1\n1,S1,b,1,2,2,1\n";
        for (loss, n) in [(3, 3), (2, 0)] {
            let current = format!("header\n2,S1,a,1,5,{loss},1\n2,S1,b,1,2,1,1\n2,S2,c,1,10,5,1\n");
            assert_eq!(streak(prev, &current, 2).unwrap(), n, "{loss}");
        }
    }
}
