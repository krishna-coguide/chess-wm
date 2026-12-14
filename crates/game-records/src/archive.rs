//! Engine PGN frames and single-game SAN or UCI lines.

use crate::{Form, PLIES, Set, read_line};
use std::fmt::Write;
use std::fs::File;
use std::io::{self, BufRead, BufReader, ErrorKind, Read};
use std::path::Path;

const SEEN_KEYS: u64 = 536_870_912;

const FRAME_BYTES: usize = 262_144;
const POSITIONS: usize = 67_108_864;
const SAMPLE: u64 = 16;
const CHECKPOINTS: [usize; 3] = [OPENING_PLIES, 20, 40];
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
        if !line.starts_with(b"[") {
            if header.is_empty() {
                return Err(ErrorKind::InvalidData.into());
            }
            if !line.trim_ascii().is_empty() {
                moves.extend_from_slice(&line);
                moves.push(b'\n');
            }
            break;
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

fn replay(header: &[u8], moves: &[u8], form: Form, cut: bool) -> Result<(u64, String, Set), Skip> {
    let mut text = str::from_utf8(moves).map_err(|_| Skip::Moves)?;
    let mut game = match form {
        Form::Pgn => start(header)?,
        Form::Lines if let Some((fen, rest)) = text.split_once('\t') => {
            text = rest;
            game::from_fen(fen).ok_or(Skip::Start)?
        }
        Form::San | Form::Lines => game::initial(),
    };
    if form == Form::Lines && text.split(' ').count() > *PLIES.end() {
        return Err(Skip::Length);
    }
    if form == Form::San
        && let Some((rest, result)) = text.trim_ascii_end().rsplit_once(char::is_whitespace)
        && matches!(result, "1-0" | "0-1" | "1/2-1/2" | "0.5-0.5" | "*")
    {
        text = rest;
    }
    let mut opening = None;
    let mut line = String::new();
    let mut key = None;
    if game.board != game::initial().board {
        write!(line, "{}\t", game.board).expect("writing to a string");
        key = Some(split_key(&game));
    }
    let prefix = line.len();
    for (i, part) in text.split('{').enumerate() {
        let mut part = part;
        if i != 0 {
            (_, part) = part.split_once('}').ok_or(Skip::Moves)?;
        }
        for token in part.split_ascii_whitespace() {
            let mut token = token;
            if form != Form::Lines
                && let Some((number, rest)) = token.split_once('.')
                && !number.is_empty()
                && number.bytes().all(|b| b.is_ascii_digit())
            {
                token = rest.strip_prefix("..").unwrap_or(rest);
                if token.is_empty() {
                    continue;
                }
            }
            if game.events.len() == *PLIES.end() {
                return Err(Skip::Length);
            }
            let mv = match form {
                Form::Pgn | Form::San => resolve(&game, token),
                Form::Lines => game::parse_uci(&game, token),
            }
            .ok_or(Skip::Moves)?;
            game::play(&mut game, mv).ok_or(Skip::Moves)?;
            if game.events.len() > 1 {
                line.push(' ');
            }
            write!(line, "{}", mv.uci()).expect("writing to a string");
            if game.events.len() == OPENING_PLIES && key.is_none() {
                key = Some(split_key(&game));
                if cut {
                    opening = Some((game.board.to_string(), line.len()));
                }
            }
        }
    }
    if !PLIES.contains(&game.events.len()) {
        return Err(Skip::Length);
    }
    if form == Form::Lines && &line[prefix..] != text {
        return Err(Skip::Moves);
    }
    let identity = fnv(line.as_bytes());
    if cut {
        if game.events.len() < OPENING_PLIES.strict_add(*PLIES.start()) {
            return Err(Skip::Length);
        }
        let (fen, end) = opening.expect("cut games start without FEN and reach ply ten");
        line = format!("{fen}\t{}", &line[end.strict_add(1)..]);
    }
    return Ok((
        identity,
        line,
        set_of(&key.unwrap_or_else(|| split_key(&game))),
    ));
}

pub(crate) fn read_keys(path: &Path) -> io::Result<Vec<u64>> {
    let file = File::open(path)?;
    let bytes = file.metadata()?.len();
    if !bytes.is_multiple_of(8) {
        return Err(ErrorKind::InvalidData.into());
    }
    let count = bytes / 8;
    if count > SEEN_KEYS {
        return Err(ErrorKind::OutOfMemory.into());
    }
    let mut input = BufReader::new(file);
    let mut keys = Vec::new();
    keys.try_reserve(usize::try_from(count).expect("key limit fits in usize"))?;
    for _ in 0..count {
        let mut key = [0; 8];
        input.read_exact(&mut key)?;
        keys.push(u64::from_le_bytes(key));
    }
    if !input.fill_buf()?.is_empty() {
        return Err(ErrorKind::InvalidData.into());
    }
    keys.sort_unstable();
    return Ok(keys);
}

// Replay only kept lines, so a cut also resets the history used for endings.
fn variety(sets: &[Vec<String>; 3]) -> io::Result<String> {
    let mut starts = Vec::new();
    let mut train = Vec::new();
    let mut positions = [Vec::new(), Vec::new(), Vec::new()];
    let mut overlap = [(0usize, 0usize); 2];
    let (mut white, mut black, mut draw, mut unfinished) = (0usize, 0usize, 0usize, 0usize);
    for (set, lines) in Set::ALL.into_iter().zip(sets) {
        starts.try_reserve(lines.len())?;
        for line in lines {
            let (mut game, moves, start) = match line.split_once('\t') {
                Some((fen, moves)) => (game::from_fen(fen).unwrap(), moves, 0),
                None => (game::initial(), line.as_str(), OPENING_PLIES),
            };
            let mut tokens = moves.split(' ');
            let start = tokens.clone().take(start).count();
            loop {
                let ply = game.events.len();
                let key = game.board.zobrist_hash();
                let sampled = key.is_multiple_of(SAMPLE);
                if set == Set::Train && sampled {
                    if train.len() == POSITIONS {
                        return Err(ErrorKind::OutOfMemory.into());
                    }
                    train.try_reserve(1)?;
                    train.push(key);
                }
                if ply == start {
                    starts.push(split_key(&game));
                }
                if let Some(i) = CHECKPOINTS.iter().position(|&p| p == ply) {
                    positions[i].try_reserve(1)?;
                    positions[i].push(key);
                    if set == Set::Test && i > 0 && sampled {
                        let (hits, total) = &mut overlap[i.strict_sub(1)];
                        *total = total.strict_add(1);
                        *hits = hits.strict_add(usize::from(train.binary_search(&key).is_ok()));
                    }
                }
                let Some(token) = tokens.next() else {
                    break;
                };
                let mv = game::parse_uci(&game, token).unwrap();
                game::play(&mut game, mv).unwrap();
            }
            let count = match game::ending(&game) {
                Some(game::Outcome::Win { .. }) if game.events.last().unwrap().black => &mut black,
                Some(game::Outcome::Win { .. }) => &mut white,
                Some(game::Outcome::Draw(_)) => &mut draw,
                None => &mut unfinished,
            };
            *count = count.strict_add(1);
        }
        if set == Set::Train {
            train.sort_unstable();
        }
    }
    starts.sort_unstable();
    let games = starts.len();
    let (mut distinct, mut top, mut entropy) = (0usize, 0usize, 0.0);
    for group in starts.chunk_by(|a, b| a == b) {
        distinct = distinct.strict_add(1);
        top = top.max(group.len());
        let share = group.len() as f64 / games as f64;
        entropy -= share * share.ln();
    }
    let effective = if games == 0 { 0.0 } else { entropy.exp() };
    let mut report = format!("starts {distinct} top {top}/{games} effective {effective:.2}");
    for (ply, mut keys) in CHECKPOINTS.into_iter().zip(positions) {
        let reached = keys.len();
        keys.sort_unstable();
        keys.dedup();
        write!(report, " positions_{ply} {}/{reached}", keys.len()).expect("writing to a string");
    }
    for (ply, (hits, sampled)) in CHECKPOINTS[1..].iter().zip(overlap) {
        write!(report, " overlap_{ply} {hits}/{sampled}").expect("writing to a string");
    }
    write!(
        report,
        " mate_white {white} mate_black {black} draw_rule {draw} unfinished {unfinished}"
    )
    .expect("writing to a string");
    return Ok(report);
}

pub(crate) fn read_games(
    input: &mut impl BufRead,
    form: Form,
    prior: &[u64],
    cut: bool,
) -> io::Result<([Vec<String>; 3], String, Vec<u64>)> {
    let mut lines = Vec::new();
    let (mut header, mut moves) = (Vec::new(), Vec::new());
    let (mut frames, mut variant, mut starts, mut illegal, mut length) =
        (0u64, 0u64, 0u64, 0u64, 0u64);
    let mut seen = 0u64;
    while match form {
        Form::Pgn => read_frame(input, &mut header, &mut moves)?,
        Form::Lines | Form::San => read_line(input, &mut moves, FRAME_BYTES)?,
    } {
        if cut
            && ((form == Form::Lines && moves.contains(&b'\t'))
                || header
                    .split(|&b| b == b'\n')
                    .any(|tag| tag.starts_with(b"[FEN")))
        {
            return Err(ErrorKind::InvalidInput.into());
        }
        frames = frames.strict_add(1);
        match replay(&header, &moves, form, cut) {
            Err(Skip::Variant) => variant = variant.strict_add(1),
            Err(Skip::Start) => starts = starts.strict_add(1),
            Err(Skip::Moves) => illegal = illegal.strict_add(1),
            Err(Skip::Length) => length = length.strict_add(1),
            Ok((identity, line, set)) => {
                let emitted = if cut { fnv(line.as_bytes()) } else { identity };
                if prior.binary_search(&identity).is_ok()
                    || (cut && prior.binary_search(&emitted).is_ok())
                {
                    seen = seen.strict_add(1);
                    continue;
                }
                if lines.len() == GAMES {
                    return Err(ErrorKind::OutOfMemory.into());
                }
                lines.try_reserve(1)?;
                lines.push((emitted, line, set, identity));
            }
        }
    }
    if frames == 0 {
        return Err(ErrorKind::UnexpectedEof.into());
    }
    if form != Form::Pgn && lines.is_empty() && seen == 0 {
        return Err(ErrorKind::InvalidData.into());
    }
    let count = lines.len();
    if cut {
        lines.sort_unstable_by_key(|row| row.3);
        lines.dedup_by_key(|row| row.3);
    }
    lines.sort_unstable();
    lines.dedup_by_key(|row| row.0);
    let duplicates = count.strict_sub(lines.len());
    let mut sets = Set::ALL.map(|_| Vec::new());
    let [train, validation, test] = &mut sets;
    let mut keys = Vec::new();
    keys.try_reserve(if cut {
        lines.len().strict_mul(2)
    } else {
        lines.len()
    })?;
    for (emitted, line, set, identity) in lines {
        keys.push(emitted);
        if cut {
            keys.push(identity);
        }
        let output = match set {
            Set::Train => &mut *train,
            Set::Validation => &mut *validation,
            Set::Test => &mut *test,
        };
        output.try_reserve(1)?;
        output.push(line);
    }
    if cut {
        keys.sort_unstable();
        keys.dedup();
    }
    let variety = variety(&sets)?;
    let funnel = format!(
        "frames {frames} skipped_variant {variant} skipped_start {starts} skipped_moves {illegal} skipped_length {length} duplicates {duplicates} seen {seen}\n{variety}"
    );
    return Ok((sets, funnel, keys));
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
            [Termination \"abandoned\"]\n 1-0\n\n\
            [Variant \"normal\"]\n\n1. e4 e5 *\n\n\
            [FEN \"{initial}\"]\n\n1. e4 e5 1-0\n"
        );
        let ([train, validation, test], funnel, _) =
            read_games(&mut input.as_bytes(), Form::Pgn, &[], false).unwrap();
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
            funnel.lines().next().unwrap(),
            "frames 9 skipped_variant 1 skipped_start 1 skipped_moves 1 skipped_length 2 duplicates 1 seen 0"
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
            let error = read_games(&mut input.as_bytes(), Form::Pgn, &[], false).unwrap_err();
            assert_eq!(error.kind(), kind, "{input:?}");
        }
    }

    const OPEN: &str = "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8 c2c4 e7e5";
    const REST: &str = "b1c3 g8f6 g2g3 d7d5 c4d5 f6d5 f1g2 d5b6 g1f3 b8c6 e1g1 f8e7 \
        d2d3 e8g8 c1e3 c8e6 a1c1 f7f5 d1d2 d8d7";

    #[test]
    fn line_forms() {
        let long = "e2e4 ".repeat(800);
        let lines = format!(
            "{long}\ne2e4 e7e5\na2a5 a7a6\n5k2/8/8/8/8/8/8/4K2R w K - 0 1\te1h1 f8e7\nd2d4 d7d5\n"
        );
        let pgn = "[Event \"x\"]\n\n1. e4 e5 *\n\n[Event \"y\"]\n\n1. d4 d5 *\n";
        let (expected, _, _) = read_games(&mut pgn.as_bytes(), Form::Pgn, &[], false).unwrap();
        assert_eq!(expected.iter().map(Vec::len).sum::<usize>(), 2);
        for (form, input) in [
            (Form::San, "1.e4 e5 0.5-0.5\n1. d4 d5\n"),
            (Form::Lines, lines.as_str()),
        ] {
            let (sets, funnel, _) = read_games(&mut input.as_bytes(), form, &[], false).unwrap();
            assert_eq!(sets, expected, "{input}");
            if form == Form::Lines {
                assert!(
                    funnel.contains("skipped_moves 2 skipped_length 1"),
                    "{funnel}"
                );
            }
            let error = read_games(&mut &b"<html>\n"[..], form, &[], false).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidData, "{input}");
        }
    }

    #[test]
    fn cut_and_key() {
        let fen = "rnbqkbnr/pppp1ppp/8/4p3/2P5/8/PP1PPPPP/RNBQKBNR w KQkq e6 0 6";
        let full = format!("{OPEN} {REST}");
        let cut = format!("{fen}\t{REST}");
        for (input, trim, expected) in [
            (format!("{full}\n"), false, &full),
            (format!("{OPEN} b1c3\n{full}\n"), true, &cut),
        ] {
            let ([_, validation, _], report, _) =
                read_games(&mut input.as_bytes(), Form::Lines, &[], trim).unwrap();
            assert_eq!(validation, [expected.as_str()], "{input}");
            if trim {
                assert!(report.contains("skipped_length 1"), "{report}");
            }
        }
        let input = format!("{cut}\n");
        let error = read_games(&mut input.as_bytes(), Form::Lines, &[], true).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }

    #[test]
    fn seen_and_keys() {
        let input = format!("{OPEN} {REST}\n");
        for cut in [true, false] {
            let (_, _, keys) = read_games(&mut input.as_bytes(), Form::Lines, &[], cut).unwrap();
            assert_eq!(keys.len(), if cut { 2 } else { 1 }, "{cut}");
            assert!(keys.array_windows().all(|[a, b]| a < b), "{cut}");
            let (sets, report, next) =
                read_games(&mut input.as_bytes(), Form::Lines, &keys, !cut).unwrap();
            assert!(sets.iter().all(Vec::is_empty) && next.is_empty(), "{cut}");
            assert!(
                report.contains("seen 1\nstarts 0 top 0/0 effective 0.00"),
                "{report}"
            );
        }
        let input = format!("{input}b1c3 b8c6 c3b1 c6b8 g1f3 g8f6 f3g1 f6g8 c2c4 e7e5 {REST}\n");
        let ([_, validation, _], _, keys) =
            read_games(&mut input.as_bytes(), Form::Lines, &[], true).unwrap();
        assert_eq!(validation.len(), 1);
        assert_eq!(keys.len(), 2);
    }

    #[test]
    fn report_counts() {
        let train = "rnbqkbnr/pppp1ppp/8/4p3/P7/8/1PPPPPPP/RNBQKBNR w KQkq - 0 2";
        let test = "rnbqkbnr/ppppp1pp/5p2/8/P7/8/1PPPPPPP/RNBQKBNR w KQkq - 0 2";
        let rest = "b1c3 b8c6 g1f3 g8h6 d2d3 d7d6 c1e3 c8e6 a1b1 a8b8 h2h3 h6f7 \
            f1e2 f8e7 e1g1 e8g8 f3h4 h7h6";
        let input = format!(
            "{train}\tf2f3 b8c6 g2g4 d8h4\n{train}\te2e4 f7f6 {rest}\n\
             {test}\te2e4 e7e5 {rest}\n{test}\td2d4 d7d5\n"
        );
        let (_, report, _) = read_games(&mut input.as_bytes(), Form::Lines, &[], false).unwrap();
        assert_eq!(
            report.lines().last().unwrap(),
            "starts 2 top 2/4 effective 2.00 positions_10 1/2 positions_20 1/2 positions_40 0/0 \
             overlap_20 1/1 overlap_40 0/0 mate_white 0 mate_black 1 draw_rule 0 unfinished 3"
        );
    }

    #[test]
    fn seen_file() {
        let path = std::env::temp_dir().join(format!("seen_file-{}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        let file = path.join("keys");
        io::Write::write_all(&mut File::create_new(&file).unwrap(), b"short").unwrap();
        let error = read_keys(&file).unwrap_err();
        std::fs::remove_dir_all(path).unwrap();
        assert_eq!(error.kind(), ErrorKind::InvalidData);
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
        let ([train, validation, test], _, _) =
            read_games(&mut input.as_bytes(), Form::Pgn, &[], false).unwrap();
        assert!(train.is_empty());
        assert_eq!(
            validation,
            ["g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8 c2c4 e7e5 b1c3"]
        );
        assert_eq!(test, ["a2a4 f7f6"]);
    }
}
