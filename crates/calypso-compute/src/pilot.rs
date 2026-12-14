mod dispatch;

use game_records::{Record, read_game};
use std::io::{self, BufRead};

const BATCH_GAMES: usize = 64;
const BATCH_ROOTS: usize = 8192;

// One slot per real target. Each slot owns 64 mover-frame rows, in play order
// within its game. Only the loss reads targets.
struct Batch {
    games: usize,
    features: Vec<f32>,
    absolute: Vec<u32>,
    bounds: Vec<u32>,
    events: Vec<u32>,
    targets: Vec<u32>,
}

// Stop at the sample boundary before sorting. Every single read_game record
// fits, so only the first game of the next batch can be pending.
fn read_batch(
    input: &mut impl BufRead,
    pending: &mut Option<Record>,
    remaining: usize,
) -> io::Result<Option<Batch>> {
    let mut games = Vec::new();
    let mut roots = 0usize;
    while games.len() < remaining.min(BATCH_GAMES) && roots < BATCH_ROOTS {
        if pending.is_none() {
            *pending = read_game(input)?;
        }
        let Some(game) = pending.take() else {
            break;
        };
        let next = roots.strict_add(game.decisions.len());
        if next > BATCH_ROOTS {
            *pending = Some(game);
            break;
        }
        games.push(game);
        roots = next;
    }
    games.sort_unstable_by_key(|game| game.decisions.len());
    let Some(first) = games.first() else {
        return Ok(None);
    };
    let mut batch = Batch {
        games: games.len(),
        features: Vec::new(),
        absolute: Vec::new(),
        bounds: Vec::new(),
        events: Vec::new(),
        targets: Vec::new(),
    };
    let rows = &first.decisions[0].rows;
    let squares = roots.strict_mul(rows.len());
    batch
        .features
        .try_reserve(squares.strict_mul(rows[0].features.len()))?;
    batch.absolute.try_reserve(squares)?;
    batch.bounds.try_reserve(roots.strict_mul(2))?;
    batch.events.try_reserve(roots.strict_mul(4))?;
    batch.targets.try_reserve(roots)?;

    let index = |i: usize| u32::try_from(i).expect("batch slots and game indices fit in u32");
    for game in games {
        let start = batch.targets.len();
        let end = start.strict_add(game.decisions.len());
        // Slot start uses only the learned start vector. Zip ends before
        // the final move: each later slot sees the preceding absolute move.
        let moves = game.events.into_iter().map(|event: game::Event| {
            [
                usize::from(event.black),
                event.origin,
                event.destination,
                event.suffix,
            ]
        });
        let history = std::iter::once([0; 4]).chain(moves);
        for (decision, event) in game.decisions.into_iter().zip(history) {
            batch.bounds.extend([index(start), index(end)]);
            batch.events.extend(event.map(index));
            batch.targets.push(index(decision.target));
            for row in decision.rows {
                batch.absolute.push(index(row.absolute));
                batch.features.extend(row.features);
            }
        }
    }
    return Ok(Some(batch));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write;
    use std::io::ErrorKind;

    #[test]
    fn packed_decisions() {
        let [a, b] = ["e2e4 e7e5 g1f3 b8c6\n", "e2e4 e7e5 f1c4 g8f6\n"].map(|line| {
            read_batch(&mut line.as_bytes(), &mut None, 1)
                .unwrap()
                .unwrap()
        });
        assert_eq!(a.targets, [3980, 3980, 2025, 410]);
        assert_eq!(b.targets[2], 1730);
        assert_eq!(a.events[..12], [0, 0, 0, 0, 0, 12, 28, 0, 1, 52, 36, 0]);
        assert_eq!(a.events[..12], b.events[..12]);
        assert_ne!(a.events[12..], b.events[12..]);
        let prefix = 3usize.strict_mul(64).strict_mul(55);
        assert_eq!(a.features[..prefix], b.features[..prefix]);
        assert_ne!(a.features[prefix..], b.features[prefix..]);

        let mut input = "a2a4 h7h5 a4a5 h5h4 a5a6 h4h3 a6b7 h3g2 b7a8n g2h1n\n\
                         e2e4 f7f5 d1h5 g7g6\n"
            .as_bytes();
        let batch = read_batch(&mut input, &mut None, 2).unwrap().unwrap();
        let (bounds, _) = batch.bounds.as_chunks::<2>();
        let (events, _) = batch.events.as_chunks::<4>();
        for (slot, range, event, target) in [
            (3, [0, 4], [0, 3, 39, 0], 4590),
            (4, [4, 14], [0; 4], 2680),
            (13, [4, 14], [0, 49, 56, 4], 17599),
        ] {
            assert_eq!(bounds[slot], range, "{slot}");
            assert_eq!(events[slot], event, "{slot}");
            assert_eq!(batch.targets[slot], target, "{slot}");
        }
        let cells = u32::try_from(game::MOVE_COUNT).unwrap();
        assert!(batch.targets.iter().all(|&target| target < cells));
        // Before the forced g7-g6 the pawn is still on g7, Black's g2.
        let square = 3usize.strict_mul(64).strict_add(14);
        assert_eq!(batch.absolute[square], 54);
        let (rows, _) = batch.features.as_chunks::<55>();
        assert_eq!(rows[square][0].to_bits(), 1.0f32.to_bits());
    }

    #[test]
    fn whole_game_batches() {
        // The knights return together only every 40 plies. 63 games of 130
        // leave room for two plies, so the three-ply game must carry over.
        let mut long = String::from("f2f3 d7d5 g2g4 e7e5");
        let white = "b1a3 a3c4 c4e3 e3g2 g2f4 f4d3 d3f2 f2e4 e4c3 c3b1";
        let black = "b8a6 a6c5 c5d7 d7b8";
        let pairs = white.split(' ').cycle().zip(black.split(' ').cycle());
        for (w, b) in pairs.take(63) {
            write!(long, " {w} {b}").unwrap();
        }
        long.push('\n');
        let lines = format!(
            "{}e2e4 e7e5 g1f3\n{}",
            long.repeat(63),
            "d2d4 d7d5\n".repeat(65)
        );
        let mut input = lines.as_bytes();
        let mut pending = None;
        for (remaining, games, roots) in [(64, 63, 8190), (1, 1, 3), (65, 64, 128), (1, 1, 2)] {
            let batch = read_batch(&mut input, &mut pending, remaining)
                .unwrap()
                .unwrap();
            assert_eq!(
                (batch.games, batch.targets.len()),
                (games, roots),
                "{roots}"
            );
        }
        assert!(read_batch(&mut input, &mut pending, 1).unwrap().is_none());

        for (lines, kind) in [
            ("e2e4 e7e5\ne2e4 a8a5\n", ErrorKind::InvalidData),
            ("e2e4 e7e5\ne2e4 e7e5", ErrorKind::UnexpectedEof),
        ] {
            let error = read_batch(&mut lines.as_bytes(), &mut None, 2)
                .err()
                .unwrap();
            assert_eq!(error.kind(), kind, "{kind:?}");
        }
    }
}
