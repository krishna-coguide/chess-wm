use super::*;
use game::Game;
use game_records::Decision;

// "position startpos moves " and five UCI bytes plus a space per ply, up to
// the forward's root limit. Longer lines are invalid input.
const LINE: usize = BATCH_ROOTS.strict_mul(6).strict_add(24);
// Real moves per offline forward of whole games, the size of a run's pass.
const ROOTS: usize = 1_024;
// Forward-only visits. The training draws encode at most Size::shape's main
// depth; a forward loops over any count.
pub(super) const VISITS: usize = 8;
// Boards per save-free forward of read_legal_scores; slots are bounded by
// the norm's row limit.
const BOARDS: usize = 4_096;
const SLOTS: usize = BATCH_ROOTS.strict_mul(KEYS);

// One root per board so far, the current one last, as read_game builds
// them. The current board has no played move: forward reads targets only
// for the root count and for loss, which this path never runs, so its
// zero target cannot reach the scores.
fn replay(moves: &[&str]) -> Option<(Game, Record)> {
    let mut game = game::initial();
    let mut decisions = Vec::new();
    for text in moves {
        let mv = game::parse_uci(&game, text)?;
        let rows = game::square_rows(&game);
        let target = game::play(&mut game, mv)?;
        decisions.push(Decision { rows, target });
    }
    let rows = game::square_rows(&game);
    decisions.push(Decision { rows, target: 0 });
    let record = Record {
        events: game.events.clone(),
        decisions,
    };
    return Some((game, record));
}

// One decision's raw softmax probability on illegal cells, and whether an
// illegal cell scores highest (a tie goes to the legal move). Sums run in
// FP64 over all finite raw scores, for reporting only.
fn illegal(scores: &[f32], legal: &[usize]) -> (f64, bool) {
    let top = scores.iter().copied().fold(f32::MIN, f32::max);
    let best = legal
        .iter()
        .map(|&cell| scores[cell])
        .fold(f32::MIN, f32::max);
    let weight = |score: &f32| (f64::from(*score) - f64::from(top)).exp();
    let total = scores.iter().map(weight).sum::<f64>();
    let allowed = legal.iter().map(|&cell| weight(&scores[cell])).sum::<f64>();
    return (1.0 - allowed / total, best < top);
}

// One game line as read_game reads it, with the target cells of the legal
// moves before each ply, numbered as `play` returns them.
fn read_legal_game(input: &mut impl BufRead) -> io::Result<Option<(Record, Vec<Vec<usize>>)>> {
    let limit = u64::try_from(LINE.strict_add(1)).expect("line limit fits in u64");
    let mut line = Vec::new();
    if io::Read::take(&mut *input, limit).read_until(b'\n', &mut line)? == 0 {
        return Ok(None);
    }
    // LINE bounds the read; read_game checks the length, start and moves.
    let record = read_game(&mut line.as_slice())?.ok_or(ErrorKind::InvalidData)?;
    let text = str::from_utf8(&line).expect("read_game checked UTF-8");
    let text = text.strip_suffix('\n').expect("read_game checked LF");
    let (mut game, moves) = match text.split_once('\t') {
        Some((fen, moves)) => (game::from_fen(fen).expect("read_game checked FEN"), moves),
        None => (game::initial(), text),
    };
    let legal = moves
        .split(' ')
        .map(|text| {
            let options = game::legal_moves(&game);
            let cells = options.iter().map(|&mv| game::play(&mut game.clone(), mv));
            let cells = cells.collect::<Option<Vec<_>>>().expect("legal moves play");
            let mv = game::parse_uci(&game, text).expect("read_game checked moves");
            game::play(&mut game, mv).expect("read_game checked moves");
            cells
        })
        .collect();
    return Ok(Some((record, legal)));
}

// XL with the masters of a version 2 to 5 state, its deepest weighted
// depth and pass roots, else seed-zero weights, depth 1 and ROOTS.
pub(super) fn read_xl(
    client: &Client,
    state: Option<&Path>,
) -> io::Result<(Dispatch, Model<Projection>, usize, usize)> {
    let mut d = Dispatch::new(client, Size::Xl)?;
    let layout = layout(d.size);
    let (master, saved, roots) = if let Some(path) = state {
        let (values, k, roots, ..) = checkpoint::read_masters(path)?;
        (d.upload(values)?, k, roots)
    } else {
        let offsets = d.upload(layout.offsets.clone())?;
        (d.read_initial(&layout, &offsets, SEED)?, 1, ROOTS)
    };
    let model = d.read_model(&layout, &master)?;
    d.read_totals()?;
    return Ok((d, model, saved, roots));
}

impl Dispatch {
    // The first `games` games of `input` in forwards of whole games up to
    // `roots` real moves: decisions, their summed illegal probability and how
    // many have an illegal top score.
    pub(super) fn read_illegal(
        &mut self,
        model: &Model<Projection>,
        input: &mut impl BufRead,
        games: usize,
        roots: usize,
        depth: usize,
    ) -> io::Result<(u32, f64, u32)> {
        let mut sums = (0u32, 0.0f64, 0u32);
        let mut legal: Vec<Vec<usize>> = Vec::new();
        let (mut records, mut moves) = (Vec::new(), 0usize);
        for game in 0..=games {
            let next = if game < games {
                read_legal_game(input)?
            } else {
                None
            };
            let n = next
                .as_ref()
                .map_or(0, |(record, _)| record.decisions.len());
            if !records.is_empty() && (next.is_none() || moves.strict_add(n) > roots) {
                let batch = pack(std::mem::take(&mut records), moves)?.expect("games were read");
                let logits = self
                    .forward(model, batch, &deepest(depth), true, 0.0)?
                    .head
                    .logits;
                let scores = self.read_phase(&[logits])?.ok_or(ErrorKind::InvalidData)?;
                let (rows, _) = scores.as_chunks::<MOVE_COUNT>();
                for (row, cells) in rows.iter().zip(legal.drain(..)) {
                    let (mass, top) = illegal(row, &cells);
                    sums = (
                        sums.0.strict_add(1),
                        sums.1 + mass,
                        sums.2.strict_add(u32::from(top)),
                    );
                }
                moves = 0;
            }
            let Some((record, cells)) = next else {
                break;
            };
            moves = moves.strict_add(n);
            records.push(record);
            legal.extend(cells);
        }
        if sums.0 == 0 {
            return Err(ErrorKind::UnexpectedEof.into());
        }
        return Ok(sums);
    }

    // The training forward at the given depth over the whole game's history
    // and the current board only: a root's scores read other roots only
    // through the history, so they match the forward over every board. Read
    // and check the current board's raw scores.
    fn read_scores(
        &mut self,
        model: &Model<Projection>,
        record: Record,
        depth: usize,
    ) -> io::Result<Vec<f32>> {
        let roots = record.decisions.len();
        let mut batch = pack(vec![record], roots)?.ok_or(ErrorKind::InvalidInput)?;
        let earlier = roots.strict_sub(1);
        let width = batch.features.len() / roots;
        batch.features.drain(..earlier.strict_mul(width));
        batch.absolute.drain(..earlier.strict_mul(KEYS));
        batch.targets.drain(..earlier);
        let logits = self
            .forward(model, batch, &deepest(depth), true, 0.0)?
            .head
            .logits;
        let scores = self.read_phase(&[logits])?.ok_or(ErrorKind::InvalidData)?;
        return Ok(scores);
    }

    // The current board's raw scores at the given legal cells of every game,
    // [weighted exit in visit order][game][cell], as read_scores reads them
    // one game at a time. Each game has a legal cell. Save-free forwards of
    // at most BOARDS games and SLOTS slots pack games by history length,
    // which keeps cross slabs tight, with only the current boards' rows.
    pub(crate) fn read_legal_scores(
        &mut self,
        model: &Model<Projection>,
        games: &[&Game],
        cells: &[Vec<u32>],
        exits: &[u32],
        omega: f32,
    ) -> io::Result<Vec<Vec<Vec<f32>>>> {
        let index = |i: usize| u32::try_from(i).expect("batch slots and game indices fit in u32");
        let mut order = (0..games.len()).collect::<Vec<_>>();
        order.sort_by_key(|&i| games[i].events.len());
        let weighted = exits.iter().filter(|&&w| w > 0).count();
        let mut result = vec![vec![Vec::new(); games.len()]; weighted];
        let mut rest = order.as_slice();
        while !rest.is_empty() {
            let count = rest
                .iter()
                .take(BOARDS)
                .scan(0usize, |slots, &i| {
                    *slots = slots.strict_add(games[i].events.len()).strict_add(1);
                    Some(*slots)
                })
                .take_while(|&slots| slots <= SLOTS)
                .count();
            let (chunk, next) = rest.split_at(count);
            rest = next;
            let mut batch = Batch {
                games: chunk.len(),
                features: Vec::new(),
                absolute: Vec::new(),
                bounds: Vec::new(),
                events: Vec::new(),
                targets: vec![0; chunk.len()],
                asks: Vec::new(),
                soft: None,
            };
            let (mut roots, mut flat) = (Vec::new(), Vec::<u32>::new());
            for (root, &i) in (0u32..).zip(chunk) {
                push_slots(&mut batch, &games[i].events);
                batch.asks.push(index(batch.bounds.len() / 2).strict_sub(1));
                for row in game::square_rows(games[i]) {
                    batch.absolute.push(index(row.absolute));
                    batch.features.extend(row.features);
                }
                roots.extend(std::iter::repeat_n(root, cells[i].len()));
                flat.extend(&cells[i]);
            }
            let saved = self.forward(model, batch, exits, false, omega)?;
            let roots = self.upload(roots)?;
            let flat = self.upload(flat)?;
            let outs = saved
                .scores
                .iter()
                .map(|logits| self.legal_scores(logits, &roots, &flat))
                .collect::<io::Result<Vec<_>>>()?;
            drop(saved);
            let values = self.read_phase(&outs)?.ok_or(ErrorKind::InvalidData)?;
            let mut values = values.into_iter();
            for exit in &mut result {
                for &i in chunk {
                    exit[i] = values.by_ref().take(cells[i].len()).collect();
                }
            }
        }
        return Ok(result);
    }
}

/// Play UCI with the top-scored legal move of XL for the whole game so far,
/// without search or sampling (docs/calypso/player.md, One decision), at
/// `depth` visits (1 to 8), else the state's deepest weighted depth (1
/// without a state). Load
/// the masters of a version 2 or 3 XL state, or seed-zero weights without one.
/// Answer `uci`, `isready`, `ucinewgame`, `position startpos [moves ...]`,
/// `go ...` (clocks ignored) and `quit`; ignore other commands. Write only
/// UCI to `output`. Illegal or other positions are errors. The caller owns
/// and drains the client.
pub fn read_write_uci(
    client: &Client,
    state: Option<&Path>,
    depth: Option<usize>,
    input: &mut impl BufRead,
    output: &mut impl Write,
    memory: impl Fn(bool) -> io::Result<()>,
) -> io::Result<()> {
    let (mut d, model, saved, _) = read_xl(client, state)?;
    memory(true)?;
    let depth = depth.unwrap_or(saved);
    if !(1..=VISITS).contains(&depth) {
        return Err(ErrorKind::InvalidInput.into());
    }
    let limit = u64::try_from(LINE.strict_add(1)).expect("line limit fits in u64");
    let mut position = None;
    let mut line = Vec::new();
    loop {
        line.clear();
        if io::Read::take(&mut *input, limit).read_until(b'\n', &mut line)? == 0 {
            return Ok(());
        }
        if line.len() > LINE || line.pop() != Some(b'\n') {
            return Err(ErrorKind::InvalidData.into());
        }
        let text = str::from_utf8(&line).map_err(|_| ErrorKind::InvalidData)?;
        match text.split_whitespace().collect::<Vec<_>>().as_slice() {
            ["uci"] => writeln!(output, "id name Calypso XL\nid author chess-wm\nuciok")?,
            ["isready"] => writeln!(output, "readyok")?,
            ["ucinewgame"] => position = None,
            ["position", "startpos"] => position = replay(&[]),
            ["position", "startpos", "moves", moves @ ..] => {
                position = Some(replay(moves).ok_or(ErrorKind::InvalidData)?);
            }
            ["position", ..] => return Err(ErrorKind::InvalidData.into()),
            ["go", ..] => {
                let (game, record) = position.take().ok_or(ErrorKind::InvalidInput)?;
                let scores = d.read_scores(&model, record, depth)?;
                memory(false)?;
                // Scores are checked finite, so None means no legal move.
                match game::choose(&game, &scores) {
                    Some(mv) => writeln!(output, "bestmove {mv}")?,
                    None => writeln!(output, "bestmove 0000")?,
                }
            }
            ["quit"] => return Ok(()),
            _ => {}
        }
        output.flush()?;
    }
}

/// Illegal-move check of a version 2 to 5 XL state at `depth` visits (1 to
/// 4) over the first `games` games of a UCI game file, as at each held-out
/// save (docs/calypso/learning.md, Which rook moved?). Returns decisions,
/// the mean raw softmax probability on illegal moves and the share of
/// decisions whose top raw score is illegal. The caller owns and drains the
/// client.
pub fn read_legal(
    client: &Client,
    state: &Path,
    path: &Path,
    depth: usize,
    games: usize,
    memory: impl Fn(bool) -> io::Result<()>,
) -> io::Result<String> {
    let (mut d, model, ..) = read_xl(client, Some(state))?;
    memory(true)?;
    if !(1..=d.size.shape().4).contains(&depth) {
        return Err(ErrorKind::InvalidInput.into());
    }
    let mut input = BufReader::new(File::open(path)?);
    let (decisions, mass, top) = d.read_illegal(&model, &mut input, games, ROOTS, depth)?;
    let n = f64::from(decisions);
    return Ok(format!(
        "decisions={decisions} illegal_mass={} illegal_top={}",
        mass / n,
        f64::from(top) / n
    ));
}

#[cfg(test)]
mod live_tests {
    use super::*;
    use cubecl::MemoryScope;
    use std::fmt::Write;
    use std::time::SystemTime;

    // Captures, castling and underpromotions, then 302 plies without check,
    // capture or automatic draw: knight tours with one pawn pair, so no
    // position occurs five times and 150 plies never pass without a pawn move.
    fn games() -> [String; 3] {
        let mut long = String::from("f2f3 d7d5 g2g4 e7e5");
        let white = "b1a3 a3c4 c4e3 e3g2 g2f4 f4d3 d3f2 f2e4 e4c3 c3b1";
        let black = "b8a6 a6c5 c5d7 d7b8";
        let mut pairs = white.split(' ').cycle().zip(black.split(' ').cycle());
        for tour in [" h2h3 h7h6", ""] {
            for (w, b) in pairs.by_ref().take(74) {
                write!(long, " {w} {b}").unwrap();
            }
            long.push_str(tour);
        }
        return [
            String::from("e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5c6 d7c6 e1g1 f7f6"),
            String::from("a2a4 h7h5 a4a5 h5h4 a5a6 h4h3 a6b7 h3g2 b7a8n g2h1n"),
            long,
        ];
    }

    // The current board's raw scores from the training forward over every
    // board of the game.
    fn read_every(
        d: &mut Dispatch,
        model: &Model<Projection>,
        record: Record,
        depth: usize,
    ) -> Vec<f32> {
        let roots = record.decisions.len();
        let batch = pack(vec![record], roots).unwrap().unwrap();
        let logits = d
            .forward(model, batch, &deepest(depth), true, 0.0)
            .unwrap()
            .head
            .logits;
        let start = roots.strict_sub(1).strict_mul(MOVE_COUNT);
        let last = d.view::<f32>(&logits, start, MOVE_COUNT).unwrap();
        return d.read_phase(&[last]).unwrap().unwrap();
    }

    // One path's scores after `moves`, its wall time to the checked read, the
    // bytes in use before it (the model) and the pool's reserved bytes after
    // it: after a cleanup, the call's high-water mark.
    fn timed(
        d: &mut Dispatch,
        model: &Model<Projection>,
        moves: &[&str],
        depth: usize,
        every: bool,
    ) -> (Vec<f32>, f64, u64, u64) {
        d.client.memory_cleanup().unwrap();
        let usage = |d: &Dispatch| d.client.memory_report(MemoryScope::CurrentStream).usage();
        let base = usage(d).in_use_bytes;
        let start = SystemTime::now();
        let (_, record) = replay(moves).unwrap();
        let scores = if every {
            read_every(d, model, record, depth)
        } else {
            d.read_scores(model, record, depth).unwrap()
        };
        let end = SystemTime::now().duration_since(start).unwrap();
        let ms = 1000.0 * end.as_secs_f64();
        return (scores, ms, base, usage(d).reserved_bytes);
    }

    // Both paths give the same bits after every prefix of the short games
    // and after 150 and 302 plies of the long one, at one and four visits.
    // Long calls run once to compile before the timed call.
    #[test]
    #[ignore = "requires an SM120 GPU"]
    fn scores() {
        super::super::live_tests::check(|d| {
            if d.size == Size::Pilot {
                return;
            }
            let layout = layout(d.size);
            let offsets = d.upload(layout.offsets.clone()).unwrap();
            let master = d.read_initial(&layout, &offsets, SEED).unwrap();
            let model = d.read_model(&layout, &master).unwrap();
            drop((master, offsets));
            d.read_totals().unwrap();
            for depth in [1, d.size.shape().4] {
                for line in games() {
                    let moves = line.split(' ').collect::<Vec<_>>();
                    let long = moves.len() > 20;
                    let ends = if long {
                        vec![150, moves.len()]
                    } else {
                        (0..=moves.len()).collect()
                    };
                    for end in ends {
                        let [current, every] = [false, true].map(|every| {
                            if long {
                                timed(d, &model, &moves[..end], depth, every);
                            }
                            timed(d, &model, &moves[..end], depth, every)
                        });
                        assert_eq!(current.0.len(), MOVE_COUNT);
                        for (i, (a, b)) in (0..).zip(current.0.iter().zip(&every.0)) {
                            assert_eq!(a.to_bits(), b.to_bits(), "{depth} {end} {i}");
                        }
                        if long {
                            println!(
                                "XL uci plies={end} visits={depth} in_use={} current_ms={:.1} current_reserved={} every_ms={:.1} every_reserved={}",
                                current.2, current.1, current.3, every.1, every.3
                            );
                        }
                    }
                }
            }
        });
    }
    // One batched save-free read of three games, unsorted and two with Black
    // to move, gives each game's legal cells exactly as read_scores on that
    // game alone, for every weighted exit. Saving or not, the forward over
    // every board of a game gives the same bits. LoopCD changes nothing at one visit.
    #[test]
    #[ignore = "requires an SM120 GPU"]
    fn legal_scores() {
        super::super::live_tests::check(|d| {
            if d.size == Size::Pilot {
                return;
            }
            let layout = layout(d.size);
            let offsets = d.upload(layout.offsets.clone()).unwrap();
            let master = d.read_initial(&layout, &offsets, SEED).unwrap();
            let model = d.read_model(&layout, &master).unwrap();
            drop((master, offsets));
            d.read_totals().unwrap();
            let [short, promoting, long] = games();
            let lines = [(&long, 151), (&short, 5), (&promoting, 10)]
                .map(|(line, plies)| line.split(' ').take(plies).collect::<Vec<_>>());
            let positions = lines.each_ref().map(|moves| replay(moves).unwrap().0);
            let cells = positions.each_ref().map(|game| {
                let moves = game::legal_moves(game);
                let cells = moves
                    .iter()
                    .map(|&mv| game::play(&mut game.clone(), mv).unwrap());
                cells
                    .map(|cell| u32::try_from(cell).unwrap())
                    .collect::<Vec<_>>()
            });
            let refs = positions.each_ref();
            let main = d.size.shape().4;
            for exits in [deepest(1), deepest(main), vec![1, 0, 0, 1]] {
                let batched = d
                    .read_legal_scores(&model, &refs, &cells, &exits, 0.0)
                    .unwrap();
                let visits = (1..).zip(&exits).filter(|&(_, &w)| w > 0);
                for ((visit, _), exit) in visits.zip(&batched) {
                    for ((moves, cells), scores) in lines.iter().zip(&cells).zip(exit) {
                        let record = replay(moves).unwrap().1;
                        let alone = d.read_scores(&model, record, visit).unwrap();
                        let expected = cells
                            .iter()
                            .map(|&cell| alone[usize::try_from(cell).unwrap()].to_bits())
                            .collect::<Vec<_>>();
                        let found = scores.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                        assert_eq!(found, expected, "{exits:?} {visit} {}", moves.len());
                    }
                }
                let extrapolated = d
                    .read_legal_scores(&model, &refs, &cells, &exits, 0.5)
                    .unwrap();
                let last = |scores: Vec<Vec<Vec<f32>>>| {
                    let last = scores.last().unwrap().concat();
                    last.into_iter().map(f32::to_bits).collect::<Vec<_>>()
                };
                let same = last(extrapolated) == last(batched);
                assert_eq!(same, exits.len() == 1, "{exits:?}");
            }
            let [kept, free] = [true, false].map(|keep| {
                let record = replay(&lines[1]).unwrap().1;
                let roots = record.decisions.len();
                let batch = pack(vec![record], roots).unwrap().unwrap();
                let forward = d.forward(&model, batch, &deepest(main), keep, 0.0);
                let logits = forward.unwrap().head.logits;
                let scores = d.read_phase(&[logits]).unwrap().unwrap();
                scores.into_iter().map(f32::to_bits).collect::<Vec<_>>()
            });
            assert_eq!(kept, free);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn illegal_choices() {
        let e = std::f64::consts::E;
        for (scores, legal, mass, top) in [
            (&[0.0, 0.0, 0.0, 0.0][..], &[1][..], 0.75, false),
            (&[0.0, 0.0, 0.0, 0.0], &[0, 1, 2, 3], 0.0, false),
            (&[0.0, 0.0, 0.0, 1.0], &[3], 3.0 / (3.0 + e), false),
            (&[0.0, 0.0, 0.0, 1.0], &[0, 2], (1.0 + e) / (3.0 + e), true),
            (&[-200.0, 0.0, 0.0], &[1], 0.5, false),
        ] {
            // A few FP64 roundings; e^-200 is far below one ulp of 0.5.
            let (got, illegal_top) = illegal(scores, legal);
            assert!(
                (got - mass).abs() <= 1e-15 && illegal_top == top,
                "{scores:?} {legal:?}: {got} {illegal_top}"
            );
        }
    }
}
