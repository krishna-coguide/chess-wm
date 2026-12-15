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

// XL with the masters of a version 2 to 4 state, its deepest weighted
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
                let Forward { logits, .. } = self.forward(model, batch, depth)?;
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

    // The unchanged training forward at the given depth over the whole game.
    // Read and check only the current board's raw scores.
    fn read_scores(
        &mut self,
        model: &Model<Projection>,
        record: Record,
        depth: usize,
    ) -> io::Result<Vec<f32>> {
        let roots = record.decisions.len();
        let batch = pack(vec![record], roots)?.ok_or(ErrorKind::InvalidInput)?;
        let Forward { logits, .. } = self.forward(model, batch, depth)?;
        let start = roots.strict_sub(1).strict_mul(MOVE_COUNT);
        let last = self.view::<f32>(&logits, start, MOVE_COUNT)?;
        let scores = self.read_phase(&[last])?.ok_or(ErrorKind::InvalidData)?;
        return Ok(scores);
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

/// Illegal-move check of a version 2 to 4 XL state at `depth` visits (1 to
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
