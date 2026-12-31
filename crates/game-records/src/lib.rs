//! Select and replay private whole-game records (docs/calypso/learning.md, What a game teaches).

mod archive;
pub mod lc0;

use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, ErrorKind, Read, Write};
use std::ops::RangeInclusive;
use std::path::Path;

const PLIES: RangeInclusive<usize> = 2..=599;
// Up to 96 FEN bytes and a tab, then five UCI bytes and a space or LF per ply.
const RECORD_BYTES: usize = PLIES.end().strict_mul(6).strict_add(97);

/// One replayed game (docs/calypso/player.md, One decision). At zero-based ply
/// `t` the only inputs are `&events[..t]` and `decisions[t].rows`. Slot zero
/// is the implicit start. The last event is never input to its own prediction.
pub struct Record {
    /// Absolute moves, one per completed ply.
    pub events: Vec<game::Event>,
    /// One pre-move view and target per ply, in play order.
    pub decisions: Vec<Decision>,
}

/// One next-move example (docs/calypso/player.md, One decision).
pub struct Decision {
    /// 64 mover-frame square rows before play, including the actual side to move.
    pub rows: Vec<game::SquareRow>,
    /// Mover-frame score cell, zero-based. Only for the loss.
    pub target: usize,
}

// The byte limit includes LF. Read one more so the limit cannot look like EOF.
fn read_line(input: &mut impl BufRead, line: &mut Vec<u8>, limit: usize) -> io::Result<bool> {
    line.clear();
    let probe = u64::try_from(limit.strict_add(1)).expect("line limit fits in u64");
    let bytes = input.take(probe).read_until(b'\n', line)?;
    if bytes == 0 {
        return Ok(false);
    }
    if bytes > limit {
        return Err(ErrorKind::InvalidData.into());
    }
    if line.pop() != Some(b'\n') {
        return Err(ErrorKind::UnexpectedEof.into());
    }
    return Ok(true);
}

/// Read one LF-terminated game of 2–599 absolute UCI plies separated by single
/// spaces. An optional canonical FEN and tab replace the standard start.
/// None means EOF between games. On error discard the set. Replay checks moves,
/// not the provenance or completeness of the source game.
pub fn read_game(input: &mut impl BufRead) -> io::Result<Option<Record>> {
    let mut line = Vec::new();
    if !read_line(input, &mut line, RECORD_BYTES)? {
        return Ok(None);
    }
    let text = str::from_utf8(&line).map_err(|_| ErrorKind::InvalidData)?;
    let (mut game, moves) = match text.split_once('\t') {
        Some((fen, moves)) => (game::from_fen(fen).ok_or(ErrorKind::InvalidData)?, moves),
        None => (game::initial(), text),
    };
    let moves = moves.split(' ');
    if !PLIES.contains(&moves.clone().count()) {
        return Err(ErrorKind::InvalidData.into());
    }
    let decisions = moves
        .map(|token| {
            let mv = game::parse_uci(&game, token).ok_or(ErrorKind::InvalidData)?;
            let rows = game::square_rows(&game);
            let target = game::play(&mut game, mv).ok_or(ErrorKind::InvalidData)?;
            Ok(Decision { rows, target })
        })
        .collect::<io::Result<Vec<_>>>()?;
    return Ok(Some(Record {
        events: game.events,
        decisions,
    }));
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Set {
    Train,
    Validation,
    Test,
}

impl Set {
    pub const ALL: [Self; 3] = [Self::Train, Self::Validation, Self::Test];

    pub const fn as_str(self) -> &'static str {
        return match self {
            Self::Train => "train.uci",
            Self::Validation => "validation.uci",
            Self::Test => "test.uci",
        };
    }
}

fn write_totals(
    report: &mut impl Write,
    set: Set,
    games: usize,
    decisions: usize,
) -> io::Result<()> {
    let name = set.as_str();
    let status = if games == 0 { "shortfall" } else { "ok" };
    return writeln!(report, "{name} {games} {decisions} {status}");
}

/// Replay train, validation and test in order. Report filename, game count,
/// decision count and status per set. Empty sets are shortfalls. Discard the
/// whole report on error.
pub fn read_sets(directory: &Path, report: &mut impl Write) -> io::Result<()> {
    for set in Set::ALL {
        let mut input = BufReader::new(File::open(directory.join(set.as_str()))?);
        let mut games = 0usize;
        let mut decisions = 0usize;
        while let Some(record) = read_game(&mut input)? {
            games = games.strict_add(1);
            decisions = decisions.strict_add(record.decisions.len());
        }
        write_totals(report, set, games, decisions)?;
    }
    return report.flush();
}

/// Input framing and move notation for one batch of games.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Form {
    Pgn,
    San,
    Lines,
}

impl Form {
    /// Accepted forms for `prepare`.
    pub const ALL: [Self; 3] = [Self::Pgn, Self::San, Self::Lines];

    /// Command-line name of this form.
    pub const fn as_str(self) -> &'static str {
        return match self {
            Self::Pgn => "pgn",
            Self::San => "san",
            Self::Lines => "lines",
        };
    }
}

/// Read one verified batch and earlier little-endian u64 keys. Write new keys
/// and private LF-terminated UCI games to a fresh staging directory, optionally
/// cutting the first ten plies. Report games and plies per set plus frame counts.
/// Discard staging on any error or producer failure; replay before publication.
pub fn read_write_games(
    input: &mut impl BufRead,
    form: Form,
    seen: &Path,
    cut: bool,
    directory: &Path,
    report: &mut impl Write,
) -> io::Result<()> {
    let (sets, funnel, keys) = archive::read_games(input, form, &archive::read_keys(seen)?, cut)?;
    let mut output = BufWriter::new(File::create_new(directory.join("keys"))?);
    for key in keys {
        output.write_all(&key.to_le_bytes())?;
    }
    output.flush()?;
    output.get_ref().sync_all()?;
    for (set, games) in Set::ALL.into_iter().zip(sets) {
        let file = File::create_new(directory.join(set.as_str()))?;
        let mut output = BufWriter::new(file);
        let mut decisions = 0usize;
        for line in &games {
            writeln!(output, "{line}")?;
            let moves = line
                .split_once('\t')
                .map_or(line.as_str(), |(_, moves)| moves);
            decisions = decisions.strict_add(moves.split(' ').count());
        }
        output.flush()?;
        output.get_ref().sync_all()?;
        write_totals(report, set, games.len(), decisions)?;
    }
    writeln!(report, "{funnel}")?;
    return report.flush();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fen_totals() {
        let directory = std::env::temp_dir().join(format!("fen_totals-{}", std::process::id()));
        std::fs::create_dir(&directory).unwrap();
        let input = "[FEN \"7k/8/8/8/3Pp3/8/8/K7 b - d3 0 9\"]\n\n9... exd3 10. Kb2 *\n\n\
            [Event \"normal\"]\n\n1. e4 e5 *\n";
        let mut report = Vec::new();
        let mut checked = Vec::new();
        let seen = directory.join("seen");
        File::create_new(&seen).unwrap();
        read_write_games(
            &mut input.as_bytes(),
            Form::Pgn,
            &seen,
            false,
            &directory,
            &mut report,
        )
        .unwrap();
        read_sets(&directory, &mut checked).unwrap();
        std::fs::remove_dir_all(directory).unwrap();
        assert!(checked.starts_with(b"train.uci 2 4 ok\n"));
        assert!(report.starts_with(&checked));
    }

    #[test]
    fn saved_game() {
        let [knight, bishop, forced] = [
            "e2e4 e7e5 g1f3 b8c6\n",
            "e2e4 e7e5 f1c4 g8f6\n",
            "e2e4 f7f5 d1h5 g7g6\n",
        ]
        .map(|line| {
            let mut input = line.as_bytes();
            let record = read_game(&mut input).unwrap().unwrap();
            assert_eq!(record.events.len(), 4, "{line}");
            assert_eq!(record.decisions.len(), 4, "{line}");
            assert!(read_game(&mut input).unwrap().is_none(), "{line}");
            record
        });
        let a = &knight.decisions;
        let b = &bishop.decisions;
        assert_eq!((a[0].target, a[1].target), (3980, 3980));
        assert_eq!(knight.events[..2], bishop.events[..2]);
        assert_eq!(a[2].rows, b[2].rows);
        assert_eq!((a[2].target, b[2].target), (2025, 1730));
        assert_ne!(knight.events[..3], bishop.events[..3]);
        assert_ne!(a[3].rows, b[3].rows);
        assert_eq!(forced.decisions[3].target, 4590);
        assert_eq!(forced.events[3].origin, 54);
        // Before the forced reply the pawn is still on g7 (Black's g2).
        let pawn = &forced.decisions[3].rows[14];
        assert_eq!(pawn.absolute, 54);
        assert_eq!(pawn.features[0].to_bits(), 1.0f32.to_bits());

        // Black can take en passant on the very first ply of the record.
        let line = "7k/8/8/8/3Pp3/8/8/K7 b - d3 0 9\te4d3 a1b2\n";
        let record = read_game(&mut line.as_bytes()).unwrap().unwrap();
        assert_eq!(record.events.len(), 2);
        assert!(record.events[0].black);
        assert_eq!(record.events[0].origin, 28);
        let first = &record.decisions[0];
        assert_eq!(first.target, 11735);
        assert_eq!(first.rows[36].absolute, 28);
        assert_eq!(first.rows[36].features[13..52], [0.0; 39]);
        let prior = &record.decisions[1].rows[28];
        assert_eq!(prior.features[19].to_bits(), 1.0f32.to_bits());

        for line in [
            "7k/8/8/8/3Pp3/8/8/K7 b - d3\te4d3 a1b2\n",
            "7k/8/8/8/3Pp3/8/8/K7 b k d3 0 9\te4d3 a1b2\n",
            "7k/8/8/8/3Pp3/8/8/K7 b - d3 0 0\te4d3 a1b2\n",
            "7k/8/8/8/3Pp3/8/8/K7 b - d3 0 65535\te4d3 a1b2\n",
            "7k/8/8/8/3Pp3/8/8/K7 b - - 65535 9\th8g8 a1b2\n",
            "7k/8/8/8/3Pp3/8/8/K7 b - d3 0 9\t\te4d3 a1b2\n",
            "\n",
            "e2e4\n",
            " e2e4 e7e5\n",
            "e2e4 e7e5 \n",
            "e2e4  e7e5\n",
            "e2e4\te7e5\n",
            "e2e4 e7e5\r\n",
            "E2e4 e7e5\n",
            "e2e4 0000\n",
            "e2e4 e7e5 g1f3 a8a5\n",
            "f2f3 e7e5 g2g4 d8h4 a2a3\n",
        ] {
            let error = read_game(&mut line.as_bytes()).err().unwrap();
            assert_eq!(error.kind(), ErrorKind::InvalidData, "{line:?}");
        }
        let partial = read_game(&mut &b"e2e4 e7e5"[..]).err().unwrap();
        assert_eq!(partial.kind(), ErrorKind::UnexpectedEof);
        let long = "x".repeat(RECORD_BYTES.strict_add(2));
        let mut input = long.as_bytes();
        let error = read_game(&mut input).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::InvalidData);
        assert_eq!(input, b"x");
    }
}
