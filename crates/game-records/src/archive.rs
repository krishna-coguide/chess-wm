//! Fishtest PGN files (official-stockfish/fishtest_pgns), not a general PGN reader.

use crate::{PLIES, Set, read_line};
use std::fmt::Write;
use std::io::{self, BufRead, ErrorKind};

const FRAME_BYTES: usize = 262_144;
const GAMES: usize = 4_194_304;
const OPENING_PLIES: usize = 10;

enum Skip {
    Variant,
    Start,
    Moves,
    Length,
}

fn read_frame(
    input: &mut impl BufRead,
    header: &mut Vec<u8>,
    moves: &mut Vec<u8>,
) -> io::Result<bool> {
    header.clear();
    moves.clear();
    let mut line = Vec::new();
    loop {
        if !read_line(input, &mut line, FRAME_BYTES.strict_sub(header.len()))? {
            if header.is_empty() {
                return Ok(false);
            }
            return Err(ErrorKind::UnexpectedEof.into());
        }
        if line.trim_ascii().is_empty() && !header.is_empty() {
            break;
        }
        if !line.starts_with(b"[") {
            return Err(ErrorKind::InvalidData.into());
        }
        header.extend_from_slice(&line);
        header.push(b'\n');
    }
    let limit = FRAME_BYTES.strict_sub(header.len());
    while read_line(input, &mut line, limit.strict_sub(moves.len()))? {
        if line.trim_ascii().is_empty() {
            break;
        }
        if line.starts_with(b"[") {
            return Err(ErrorKind::InvalidData.into());
        }
        moves.extend_from_slice(&line);
        moves.push(b'\n');
    }
    // A cut file can replay perfectly up to the last recorded move.
    let text = moves.trim_ascii_end();
    let result = text.rsplit(|b| b.is_ascii_whitespace()).next().unwrap();
    let last_brace = text.iter().rfind(|&&b| matches!(b, b'{' | b'}'));
    if last_brace == Some(&b'{') || !matches!(result, b"1-0" | b"0-1" | b"1/2-1/2" | b"*") {
        return Err(ErrorKind::UnexpectedEof.into());
    }
    moves.truncate(text.len().strict_sub(result.len()));
    return Ok(true);
}

fn start(header: &[u8]) -> Result<game::Game, Skip> {
    let mut fen = None;
    for tag in str::from_utf8(header).map_err(|_| Skip::Start)?.lines() {
        let Some((name, value)) = tag.split_once(char::is_whitespace) else {
            return Err(Skip::Start);
        };
        let value = value
            .trim()
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix("\"]"))
            .ok_or(Skip::Start)?;
        match name {
            "[Variant"
                if !value.eq_ignore_ascii_case("standard")
                    && !value.eq_ignore_ascii_case("normal") =>
            {
                return Err(Skip::Variant);
            }
            "[FEN" if fen.is_some() => return Err(Skip::Start),
            "[FEN" => fen = Some(value),
            _ => {}
        }
    }
    let Some(fen) = fen else {
        return Ok(game::initial());
    };
    if fen.split(' ').count() == 4 {
        return game::from_fen(&format!("{fen} 0 1")).ok_or(Skip::Start);
    }
    return game::from_fen(fen).ok_or(Skip::Start);
}

// Render legal moves instead of parsing arbitrary SAN: the upstream parser
// assumes enough bytes remain after stripping a piece and suffix.
fn resolve(game: &game::Game, token: &str) -> Option<game::Move> {
    // Some checking castles lack the check suffix in the archive.
    let san = token.trim_end_matches(['+', '#']);
    for &mv in &game::legal_moves(game) {
        let rendered = mv.san(&game.board).ok()?.to_string();
        if rendered.trim_end_matches(['+', '#']) == san {
            return Some(mv);
        }
    }
    return None;
}

fn fnv(bytes: &[u8]) -> u64 {
    return bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
}

fn split_key(game: &game::Game) -> String {
    let fen = game.board.to_string();
    let (key, _) = fen.rsplit_once(' ').unwrap();
    let (key, _) = key.rsplit_once(' ').unwrap();
    let (position, ep) = key.rsplit_once(' ').unwrap();
    // Erasing the marker removes only legal en passant captures.
    if ep != "-" {
        let plain = game::from_fen(&format!("{position} - 0 1")).unwrap();
        if game::legal_moves(game).len() == game::legal_moves(&plain).len() {
            return format!("{position} -");
        }
    }
    return key.to_owned();
}

fn set_of(key: &str) -> Set {
    return match u128::from(fnv(key.as_bytes())).strict_mul(100) >> 64 {
        0 => Set::Validation,
        1 => Set::Test,
        _ => Set::Train,
    };
}

fn replay(mut game: game::Game, moves: &[u8]) -> Result<(String, Set), Skip> {
    let mut line = String::new();
    let mut key = None;
    if game.board != game::initial().board {
        write!(line, "{}\t", game.board).expect("writing to a string");
        key = Some(split_key(&game));
    }
    let text = str::from_utf8(moves).map_err(|_| Skip::Moves)?;
    for (i, part) in text.split('{').enumerate() {
        let mut part = part;
        if i != 0 {
            (_, part) = part.split_once('}').ok_or(Skip::Moves)?;
        }
        for token in part.split_ascii_whitespace() {
            let number = token.trim_end_matches('.');
            if number != token && !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            if game.events.len() == *PLIES.end() {
                return Err(Skip::Length);
            }
            let mv = resolve(&game, token).ok_or(Skip::Moves)?;
            game::play(&mut game, mv).ok_or(Skip::Moves)?;
            if game.events.len() == OPENING_PLIES && key.is_none() {
                key = Some(split_key(&game));
            }
            if game.events.len() > 1 {
                line.push(' ');
            }
            write!(line, "{}", mv.uci()).expect("writing to a string");
        }
    }
    if !PLIES.contains(&game.events.len()) {
        return Err(Skip::Length);
    }
    return Ok((line, set_of(&key.unwrap_or_else(|| split_key(&game)))));
}

pub(crate) fn read_games(input: &mut impl BufRead) -> io::Result<([Vec<String>; 3], String)> {
    let mut lines = Vec::new();
    let (mut header, mut moves) = (Vec::new(), Vec::new());
    let (mut frames, mut variant, mut starts, mut illegal, mut length) =
        (0u64, 0u64, 0u64, 0u64, 0u64);
    while read_frame(input, &mut header, &mut moves)? {
        frames = frames.strict_add(1);
        match start(&header).and_then(|game| replay(game, &moves)) {
            Err(Skip::Variant) => variant = variant.strict_add(1),
            Err(Skip::Start) => starts = starts.strict_add(1),
            Err(Skip::Moves) => illegal = illegal.strict_add(1),
            Err(Skip::Length) => length = length.strict_add(1),
            Ok((line, set)) => {
                if lines.len() == GAMES {
                    return Err(ErrorKind::OutOfMemory.into());
                }
                lines.try_reserve(1)?;
                lines.push((fnv(line.as_bytes()), line, set));
            }
        }
    }
    if frames == 0 {
        return Err(ErrorKind::UnexpectedEof.into());
    }
    let count = lines.len();
    lines.sort_unstable();
    lines.dedup();
    let duplicates = count.strict_sub(lines.len());
    let mut sets = Set::ALL.map(|_| Vec::new());
    let [train, validation, test] = &mut sets;
    for (_, line, set) in lines {
        let output = match set {
            Set::Train => &mut *train,
            Set::Validation => &mut *validation,
            Set::Test => &mut *test,
        };
        output.try_reserve(1)?;
        output.push(line);
    }
    let funnel = format!(
        "frames {frames} skipped_variant {variant} skipped_start {starts} skipped_moves {illegal} skipped_length {length} duplicates {duplicates}"
    );
    return Ok((sets, funnel));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fishtest_frames() {
        let initial = game::initial().board;
        let input = format!(
            "[SetUp \"1\"]\n[FEN \"7k/8/8/8/3Pp3/8/8/K7 b - d3 0 7\"]\n\n\
            7... exd3 {{+0.80/26 8.126s}}\n8. Kb2 {{Draw by\nadjudication}} 1/2-1/2\n\n\
            [FEN \"5k2/8/8/8/8/8/8/4K2R w K -\"]\n\n1. O-O Ke7 1-0\n\n\
            [Variant \"fischerandom\"]\n\n1. e4 e5 0-1\n\n\
            [FEN \"bad\"]\n\n1. e4 e5 1-0\n\n\
            [Event \"bad move\"]\n\n1. e4 e5 2. Nf8 0-1\n\n\
            [Event \"short\"]\n\n1. d4 *\n\n\
            [Variant \"normal\"]\n\n1. e4 e5 *\n\n\
            [FEN \"{initial}\"]\n\n1. e4 e5 1-0\n"
        );
        let ([train, validation, test], funnel) = read_games(&mut input.as_bytes()).unwrap();
        assert_eq!(
            train,
            [
                "7k/8/8/8/3Pp3/8/8/K7 b - d3 0 7\te4d3 a1b2",
                "5k2/8/8/8/8/8/8/4K2R w K - 0 1\te1g1 f8e7",
                "e2e4 e7e5",
            ]
        );
        assert!(validation.is_empty() && test.is_empty());
        assert_eq!(
            funnel,
            "frames 8 skipped_variant 1 skipped_start 1 skipped_moves 1 skipped_length 1 duplicates 1"
        );
    }

    #[test]
    fn broken_files() {
        let long = "[".repeat(FRAME_BYTES.strict_add(1));
        for (input, kind) in [
            ("", ErrorKind::UnexpectedEof),
            ("<html>\n", ErrorKind::InvalidData),
            ("[Event \"x\"]\n\n", ErrorKind::UnexpectedEof),
            ("[Event \"x\"]\n\n1. e4 e5\n", ErrorKind::UnexpectedEof),
            (
                "[Event \"ok\"]\n\n1. e4 e5 *\n\n[Variant \"fischerandom\"]\n\n1. d4 d5 {White wins 1-0\n",
                ErrorKind::UnexpectedEof,
            ),
            (long.as_str(), ErrorKind::InvalidData),
        ] {
            let error = read_games(&mut input.as_bytes()).unwrap_err();
            assert_eq!(error.kind(), kind, "{input:?}");
        }
    }

    #[test]
    fn stable_split() {
        assert_eq!(fnv(b"a"), 0xaf63_dc4c_8601_ec8c);
        for (key, set) in [
            ("7k/8/8/8/3Pp3/8/8/K7 b - d3", Set::Train),
            (
                "rnbqkbnr/pppp1ppp/8/4p3/2P5/8/PP1PPPPP/RNBQKBNR w KQkq -",
                Set::Validation,
            ),
            (
                "rnbqkbnr/ppppp1pp/5p2/8/P7/8/1PPPPPPP/RNBQKBNR w KQkq -",
                Set::Test,
            ),
        ] {
            let game = game::from_fen(&format!("{key} 0 1")).unwrap();
            assert_eq!(split_key(&game), key, "{key}");
            assert_eq!(set_of(key).as_str(), set.as_str(), "{key}");
        }
        let position = "7k/8/8/8/3P4/8/8/K7 b -";
        for suffix in ["d3 0 9", "- 4 12"] {
            let game = game::from_fen(&format!("{position} {suffix}")).unwrap();
            assert_eq!(split_key(&game), format!("{position} -"), "{suffix}");
        }
        // Two knight cycles before c4 e5 give the same key at ply ten.
        let input = "[Event \"short\"]\n\n1. a4 f6 *\n\n\
            [Event \"long\"]\n\n1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6 4. Ng1 Ng8 5. c4 e5 6. Nc3 *\n";
        let ([train, validation, test], _) = read_games(&mut input.as_bytes()).unwrap();
        assert!(train.is_empty());
        assert_eq!(
            validation,
            ["g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8 c2c4 e7e5 b1c3"]
        );
        assert_eq!(test, ["a2a4 f7f6"]);
    }
}
