//! One legal argmax per UCI request. The caller owns the model and stream.

use super::model::read_net;
use cubecl::prelude::*;
use game::Game;
use game::v2::encode_game;
use std::io::{self, BufRead, ErrorKind, Write};
use std::path::Path;

// A canonical six-field FEN and up to 6 bytes per ply, including separators.
const LINE: usize = 128usize.strict_add(8_192usize.strict_mul(6));

fn position(words: &[&str]) -> Option<Game> {
    let (mut game, rest) = match words {
        ["startpos", rest @ ..] => (game::initial(), rest),
        ["fen", board, side, rights, ep, clock, number, rest @ ..] => {
            let fen = format!("{board} {side} {rights} {ep} {clock} {number}");
            (game::from_fen(&fen)?, rest)
        }
        _ => return None,
    };
    if !rest.is_empty() {
        for text in rest.strip_prefix(&["moves"])? {
            let mv = game::parse_uci(&game, text)?;
            game::play(&mut game, mv)?;
        }
    }
    return Some(game);
}

/// Plays the net of a save over UCI, one search-free pass per move. The
/// caller owns and drains the client.
pub fn read_write_v2_uci(
    client: &Client,
    state: &Path,
    input: &mut impl BufRead,
    output: &mut impl Write,
) -> io::Result<()> {
    let (mut d, model) = read_net(client, state)?;
    let mut score =
        |planes: &[u16], boards| d.forward_policy_logits(&model, planes.to_vec(), boards);
    // Compiles the kernels off the clock.
    score(&encode_game(&game::initial()), 1)?;
    return read_write_uci(input, output, score);
}

// Play one search-free move per `go`. Score one BF16 board in mover frame
// and return `MOVE_COUNT` finite raw logits. Clocks and other options are ignored.
fn read_write_uci(
    input: &mut impl BufRead,
    output: &mut impl Write,
    mut score: impl FnMut(&[u16], usize) -> io::Result<Vec<f32>>,
) -> io::Result<()> {
    let mut current = None;
    let mut line = Vec::new();
    let limit = u64::try_from(LINE.strict_add(1)).map_err(io::Error::other)?;
    loop {
        line.clear();
        if io::Read::take(&mut *input, limit).read_until(b'\n', &mut line)? == 0 {
            return Ok(());
        }
        if line.len() > LINE || line.pop() != Some(b'\n') {
            return Err(ErrorKind::InvalidData.into());
        }
        let text = str::from_utf8(&line).ok().ok_or(ErrorKind::InvalidData)?;
        match text.split_whitespace().collect::<Vec<_>>().as_slice() {
            ["uci"] => writeln!(output, "id name Calypso v2\nid author chess-wm\nuciok")?,
            ["isready"] => writeln!(output, "readyok")?,
            ["ucinewgame"] => current = None,
            ["position", words @ ..] => {
                current = Some(position(words).ok_or(ErrorKind::InvalidData)?)
            }
            ["go", ..] => {
                let game = current.as_ref().ok_or(ErrorKind::InvalidInput)?;
                if game::ending(game).is_some() {
                    writeln!(output, "bestmove 0000")?;
                } else {
                    let scores = score(&encode_game(game), 1)?;
                    let mv = game::choose(game, &scores).ok_or(ErrorKind::InvalidData)?;
                    writeln!(output, "bestmove {mv}")?;
                }
            }
            ["quit"] => return Ok(()),
            _ => {}
        }
        output.flush()?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use game::MOVE_COUNT;
    use game::v2::RepeatMark::{DrawsNow, SeenOnce};

    #[test]
    fn replays_repetition_planes_for_both_movers() {
        let mut input = b"uci\nisready\nucinewgame\n\
            position startpos moves g1f3 g8f6 f3g1\ngo wtime 1000 btime 1000\n\
            position startpos moves g1f3 g8f6 f3g1 f6g8\ngo\n\
            position fen rnbqkbnr/1ppppppp/p7/8/8/P7/1PPPPPPP/RNBQKBNR w KQkq - 0 2 moves g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1\ngo\n\
            position startpos moves f2f3 e7e5 g2g4 d8h4\ngo\nquit\ngo\n".as_slice();
        // After 3 plies Black can return to the start. At 4 White can
        // repeat ply 1. At 7 Black can force the third occurrence.
        let mut cases = [
            (3, "f6g8", false, SeenOnce),
            (4, "g1f3", true, SeenOnce),
            (7, "f6g8", true, DrawsNow),
        ]
        .into_iter();
        let score = |planes: &[u16], n| {
            assert_eq!(n, 1);
            let (plies, choice, seen, mark) = cases.next().unwrap();
            let mut game = if plies == 7 {
                game::from_fen("rnbqkbnr/1ppppppp/p7/8/8/P7/1PPPPPPP/RNBQKBNR w KQkq - 0 2")
                    .unwrap()
            } else {
                game::initial()
            };
            let moves = ["g1f3", "g8f6", "f3g1", "f6g8"];
            for text in moves.into_iter().cycle().take(plies) {
                let mv = game::parse_uci(&game, text).unwrap();
                game::play(&mut game, mv).unwrap();
            }
            let mv = game::parse_uci(&game, choice).unwrap();
            let expected = game::v2::encode_position(&game.board, seen, &[(mv, mark)]);
            assert_eq!(planes, expected, "ply {plies}");
            let mut scores = vec![0.0; MOVE_COUNT];
            scores[0] = 2.0;
            scores[game::play(&mut game, mv).unwrap()] = 1.0;
            return Ok(scores);
        };
        let mut output = Vec::new();
        read_write_uci(&mut input, &mut output, score).unwrap();
        assert_eq!(cases.next(), None);
        let text = str::from_utf8(&output).unwrap();
        assert!(
            text.ends_with(
                "uciok\nreadyok\nbestmove f6g8\nbestmove g1f3\nbestmove f6g8\nbestmove 0000\n"
            ),
            "{text}"
        );
    }

    #[test]
    fn rejects_stale_positions_and_nonfinite_scores() {
        for text in [
            "position startpos\nucinewgame\ngo\n",
            "position startpos moves e2e5\ngo\n",
            "position fen bad\ngo\n",
        ] {
            assert!(
                read_write_uci(&mut text.as_bytes(), &mut Vec::new(), |_, _| unreachable!())
                    .is_err(),
                "{text}"
            );
        }
        let mut output = Vec::new();
        let bad = |_: &[u16], _| Ok(vec![f32::NAN; MOVE_COUNT]);
        assert!(
            read_write_uci(&mut b"position startpos\ngo\n".as_slice(), &mut output, bad).is_err()
        );
        assert!(output.is_empty());
    }
}
