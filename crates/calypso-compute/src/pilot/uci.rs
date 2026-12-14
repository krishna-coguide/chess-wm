use super::*;
use game::Game;
use game_records::Decision;

// "position startpos moves " and five UCI bytes plus a space per ply, up to
// the forward's root limit. Longer lines are invalid input.
const LINE: usize = BATCH_ROOTS.strict_mul(6).strict_add(24);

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

impl Dispatch {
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
/// `depth` visits (1 to 4), else the state's deepest weighted depth (1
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
    let mut d = Dispatch::new(client, Size::Xl)?;
    let layout = layout(d.size);
    let (master, saved) = if let Some(path) = state {
        let (values, k) = checkpoint::read_masters(path)?;
        (d.upload(values)?, k)
    } else {
        let offsets = d.upload(layout.offsets.clone())?;
        (d.read_initial(&layout, &offsets, SEED)?, 1)
    };
    let model = d.read_model(&layout, &master)?;
    d.read_totals()?;
    memory(true)?;
    let depth = depth.unwrap_or(saved);
    if !(1..=d.size.shape().4).contains(&depth) {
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
