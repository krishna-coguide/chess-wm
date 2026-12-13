//! One narrow Lichess monthly export, not a general PGN reader.

use crate::{PLIES, Set, read_line};
use std::collections::HashMap;
use std::fmt::Write;
use std::io::{self, BufRead, ErrorKind};

const BLOCK_BYTES: usize = 65_536;
const REJECTED_KEYS: usize = 134_217_728;
const CANDIDATES: usize = 1_048_576;
const FIRST_YEAR: u16 = 2025;
const RATINGS: std::ops::RangeInclusive<u16> = 2400..=4000;
const MAX_DELTA: u16 = 1000;
const NAME_BYTES: std::ops::RangeInclusive<usize> = 2..=30;
const INITIAL: u16 = 180;
const INCREMENT: u16 = 2;
const EARLY_END: u16 = 14;
const MIN_GAMES: usize = 20;
const MIN_DAYS: u32 = 7;

#[derive(Clone, Copy, PartialEq)]
enum GameResult {
    WhiteWins,
    BlackWins,
    Draw,
}

impl GameResult {
    pub const ALL: [Self; 3] = [Self::WhiteWins, Self::BlackWins, Self::Draw];

    pub const fn as_str(self) -> &'static str {
        return match self {
            Self::WhiteWins => "1-0",
            Self::BlackWins => "0-1",
            Self::Draw => "1/2-1/2",
        };
    }

    pub fn from_str_value(value: &str) -> Option<Self> {
        return Self::ALL.into_iter().find(|x| x.as_str() == value);
    }
}

// Only evidence that must agree across copies. No printable private data.
#[derive(PartialEq)]
struct Candidate {
    key: [u8; 8],
    day: u16,
    seconds: u32,
    names: [String; 2],
    ratings: [u16; 2],
    result: GameResult,
    clocks: Vec<u16>,
    line: String,
}

#[derive(Debug)]
enum Reject {
    Source,
    Seats,
    Clock,
    Game,
}

fn identifier(byte: u8) -> bool {
    return byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-';
}

fn site(url: &[u8]) -> Option<[u8; 8]> {
    let path = url.strip_prefix(b"https://lichess.org/")?;
    let key = path.strip_prefix(b"game/").unwrap_or(path);
    let key: [u8; 8] = key.try_into().ok()?;
    return key.into_iter().all(identifier).then_some(key);
}

fn tag_name_len(tag: &[u8]) -> usize {
    return tag
        .iter()
        .take_while(|b| b.is_ascii_alphanumeric() || **b == b'_')
        .count();
}

// Only a complete non-Site field can shelter literal brackets. The next
// named field's opening quote also stops this lookahead on malformed input.
fn metadata_end(line: &[u8]) -> Option<usize> {
    let tag = line.strip_prefix(b"[")?.trim_ascii_start();
    let name = tag_name_len(tag);
    if name == 0 || &tag[..name] == b"Site" {
        return None;
    }
    let value = tag[name..].trim_ascii_start().strip_prefix(b"\"")?;
    let mut escaped = false;
    let end = value
        .iter()
        .take_while(|&&b| {
            let close = b == b'"' && !escaped;
            escaped = b == b'\\' && !escaped;
            !close
        })
        .count();
    let rest = value[end..].strip_prefix(b"\"]")?;
    return metadata(str::from_utf8(&value[..end]).ok()?)
        .then_some(line.len().strict_sub(rest.len()));
}

fn read_frame(
    input: &mut impl BufRead,
    header: &mut Vec<u8>,
    line: &mut Vec<u8>,
    month: &str,
    last: u16,
    rejected: &mut Vec<[u8; 8]>,
) -> io::Result<Option<Result<Candidate, Reject>>> {
    header.clear();
    if !read_line(input, line, BLOCK_BYTES)? {
        return Ok(None);
    }
    if line.is_empty() {
        return Err(ErrorKind::InvalidData.into());
    }
    while !line.is_empty() {
        header.extend_from_slice(line);
        header.push(b'\n');
        if !read_line(input, line, BLOCK_BYTES.strict_sub(header.len()))? {
            return Err(ErrorKind::UnexpectedEof.into());
        }
    }
    if !read_line(input, line, BLOCK_BYTES)? {
        return Err(ErrorKind::UnexpectedEof.into());
    }
    let mut separator = [0];
    input.read_exact(&mut separator)?;
    let header_in_moves = line
        .trim_ascii_start()
        .strip_prefix(b"[")
        .is_some_and(|tag| {
            let tag = tag.trim_ascii_start();
            let name = tag_name_len(tag);
            name > 0 && tag[name..].trim_ascii_start().starts_with(b"\"")
        });
    if separator != *b"\n" || header_in_moves {
        return Err(ErrorKind::InvalidData.into());
    }
    let row = candidate(header, line, month, last);
    if row.is_err() {
        // A bad field (including UTF-8) must not hide a competing Site,
        // including a repeated claim later in the same header block.
        // Recover at LF (even without '[') and every unproven '['.
        for mut rest in header.split(|&b| b == b'\n') {
            while !rest.is_empty() {
                if let Some(end) = metadata_end(rest) {
                    rest = &rest[end..];
                    continue;
                }
                let tag = rest.strip_prefix(b"[").unwrap_or(rest).trim_ascii_start();
                let end = tag.iter().take_while(|&&b| b != b'[').count();
                rest = &tag[end..];
                let Some(value) = tag[..end].strip_prefix(b"Site").filter(|value| {
                    value
                        .first()
                        .is_some_and(|b| b.is_ascii_whitespace() || *b == b'"')
                }) else {
                    continue;
                };
                for key in value
                    .split(|b| b.is_ascii_whitespace() || matches!(b, b'"' | b']'))
                    .filter_map(site)
                {
                    if rejected.len() == REJECTED_KEYS {
                        return Err(ErrorKind::OutOfMemory.into());
                    }
                    rejected.try_reserve(1)?;
                    rejected.push(key);
                }
            }
        }
    }
    return Ok(Some(row));
}

fn digits(value: &str) -> bool {
    return !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit());
}

fn decimal(value: &str, width: usize) -> Option<u16> {
    if value.len() != width || !digits(value) {
        return None;
    }
    return value.parse().ok();
}

fn calendar(month: &str) -> Option<(String, u16)> {
    let (year, month) = month.split_once('-')?;
    let year = decimal(year, 4)?;
    if year < FIRST_YEAR {
        return None;
    }
    let leap = year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
    let last = match decimal(month, 2)? {
        2 if leap => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        _ => return None,
    };
    return Some((format!("{year}.{month}."), last));
}

fn minute_seconds(time: &str) -> Option<u16> {
    let (minutes, seconds) = time.split_once(':')?;
    let minutes = decimal(minutes, 2)?;
    let seconds = decimal(seconds, 2)?;
    return (minutes < 60 && seconds < 60).then_some(minutes.strict_mul(60).strict_add(seconds));
}

fn metadata(value: &str) -> bool {
    let mut chars = value.chars();
    while let Some(c) = chars.next() {
        if c == '"' || c.is_control() || (c == '\\' && !matches!(chars.next(), Some('"' | '\\'))) {
            return false;
        }
    }
    return !value.is_empty();
}

fn candidate(header: &[u8], line: &[u8], month: &str, last: u16) -> Result<Candidate, Reject> {
    use Reject::{Seats, Source};

    let mut tags = str::from_utf8(header)
        .map_err(|_| Source)?
        .split_terminator('\n')
        .map(|line| {
            line.strip_prefix('[')?
                .strip_suffix("\"]")?
                .split_once(" \"")
        })
        .peekable();
    let mut field = |name: &str| {
        tags.next_if(|pair| pair.is_some_and(|(tag, _)| tag == name))
            .flatten()
            .map(|(_, value)| value)
    };
    if field("Event") != Some("Rated Blitz game") {
        return Err(Source);
    }
    let key = site(field("Site").ok_or(Source)?.as_bytes()).ok_or(Source)?;
    let date = field("Date").ok_or(Source)?;
    let day = decimal(date.strip_prefix(month).ok_or(Source)?, 2).ok_or(Source)?;
    if !(1..=last).contains(&day) || field("Round") != Some("-") {
        return Err(Source);
    }
    let names = [field("White").ok_or(Seats)?, field("Black").ok_or(Seats)?];
    let result = field("Result")
        .and_then(GameResult::from_str_value)
        .ok_or(Source)?;
    if field("UTCDate") != Some(date) {
        return Err(Source);
    }
    let (hour, rest) = field("UTCTime")
        .and_then(|t| t.split_once(':'))
        .ok_or(Source)?;
    let hour = decimal(hour, 2).filter(|&h| h < 24).ok_or(Source)?;
    let seconds = u32::from(hour)
        .strict_mul(3600)
        .strict_add(u32::from(minute_seconds(rest).ok_or(Source)?));
    for name in names {
        if !NAME_BYTES.contains(&name.len()) || !name.bytes().all(identifier) {
            return Err(Seats);
        }
    }
    let names = names.map(str::to_ascii_lowercase);
    if names[0] == names[1]
        || names.iter().any(|n| {
            matches!(
                n.as_str(),
                "ghost" | "anonymous" | "undefined" | "ai" | "unknown"
            )
        })
    {
        return Err(Seats);
    }
    let [white, black] = ["WhiteElo", "BlackElo"].map(|tag| {
        field(tag)
            .and_then(|s| decimal(s, 4))
            .filter(|rating| RATINGS.contains(rating))
            .ok_or(Seats)
    });
    let ratings = [white?, black?];
    for delta in [field("WhiteRatingDiff"), field("BlackRatingDiff")]
        .into_iter()
        .flatten()
    {
        let number = delta.strip_prefix(['+', '-']).ok_or(Seats)?;
        if !digits(number) || number.parse::<u16>().map_err(|_| Seats)? > MAX_DELTA {
            return Err(Seats);
        }
    }
    for title in [field("WhiteTitle"), field("BlackTitle")]
        .into_iter()
        .flatten()
    {
        if !matches!(
            title,
            "GM" | "WGM" | "IM" | "WIM" | "FM" | "WFM" | "NM" | "WNM" | "CM" | "WCM" | "LM"
        ) {
            return Err(Seats);
        }
    }
    if !field("ECO").is_some_and(metadata)
        || !field("Opening").is_some_and(metadata)
        || field("TimeControl") != Some("180+2")
        || field("Termination") != Some("Normal")
        || tags.next().is_some()
    {
        return Err(Source);
    }
    let (line, clocks) = replay(str::from_utf8(line).map_err(|_| Reject::Game)?, result)?;
    return Ok(Candidate {
        key,
        day,
        seconds,
        names,
        ratings,
        result,
        clocks,
        line,
    });
}

fn evaluation(token: &str) -> bool {
    let Some(value) = token.strip_suffix(']') else {
        return false;
    };
    if let Some(mate) = value.strip_prefix('#') {
        return digits(mate.strip_prefix('-').unwrap_or(mate)) && mate.parse::<i32>().is_ok();
    }
    let score = value.strip_prefix('-').unwrap_or(value);
    let valid = score
        .split_once('.')
        .map_or_else(|| digits(score), |(a, b)| digits(a) && digits(b));
    return valid && score.parse::<f64>().is_ok_and(f64::is_finite);
}

// Render legal moves instead of parsing arbitrary SAN: the upstream parser
// assumes enough bytes remain after stripping a piece and suffix.
fn resolve(game: &game::Game, token: &str) -> Option<game::Move> {
    let san = ["?!", "??", "?"]
        .into_iter()
        .find_map(|suffix| token.strip_suffix(suffix))
        .unwrap_or(token);
    for &mv in &game::legal_moves(game) {
        if mv.san(&game.board).ok()?.to_string() == san {
            return Some(mv);
        }
    }
    return None;
}

fn replay(text: &str, result: GameResult) -> Result<(String, Vec<u16>), Reject> {
    use Reject::{Clock, Game};

    let (moves, end) = text.rsplit_once(' ').ok_or(Game)?;
    if result.as_str() != end {
        return Err(Game);
    }
    let mut game = game::initial();
    let mut line = String::new();
    let mut clocks = Vec::new();
    let mut tokens = moves.split(' ').peekable();
    while let Some(number) = tokens.next() {
        let ply = clocks.len().strict_add(1);
        let (dots, color) = if ply.is_multiple_of(2) {
            ("...", "Black")
        } else {
            (".", "White")
        };
        if ply > *PLIES.end() || number != format!("{}{dots}", ply.div_ceil(2)) {
            return Err(Game);
        }
        let mv = resolve(&game, tokens.next().ok_or(Game)?).ok_or(Game)?;
        game::play(&mut game, mv).ok_or(Game)?;
        if !line.is_empty() {
            line.push(' ');
        }
        write!(line, "{}", mv.uci()).expect("writing to a string");
        if tokens.next() != Some("{") {
            return Err(Clock);
        }
        if tokens.next_if_eq(&color).is_some()
            && tokens.by_ref().take(4).ne(["offers", "draw", "}", "{"])
        {
            return Err(Game);
        }
        if tokens.next_if_eq(&"[%eval").is_some() && !tokens.next().is_some_and(evaluation) {
            return Err(Game);
        }
        if tokens.next() != Some("[%clk") {
            return Err(Clock);
        }
        let seconds = tokens
            .next()
            .and_then(|t| t.strip_prefix("0:")?.strip_suffix(']'))
            .and_then(minute_seconds)
            .ok_or(Clock)?;
        if tokens.next() != Some("}") {
            return Err(Clock);
        }
        clocks.push(seconds);
    }
    if !PLIES.contains(&clocks.len()) {
        return Err(Game);
    }
    let ending = game::ending(&game);
    let consistent = match ending {
        Some(game::Outcome::Draw(_)) => result == GameResult::Draw,
        Some(game::Outcome::Win { .. }) => {
            let black = game.events.last().expect("both sides moved").black;
            result
                == if black {
                    GameResult::BlackWins
                } else {
                    GameResult::WhiteWins
                }
        }
        None => true,
    };
    if !consistent {
        return Err(Game);
    }
    if clocks[..2] != [INITIAL; 2] {
        return Err(Clock);
    }
    // Same-seat samples are two plies apart. Only a forced finish can
    // omit the increment; a resignation can follow an active last move.
    for (ply, &[previous, _, current]) in (3..).zip(clocks.array_windows()) {
        let increment = if ply == clocks.len() && ending.is_some() {
            0
        } else {
            INCREMENT
        };
        if !(increment..=previous.strict_add(increment)).contains(&current) {
            return Err(Clock);
        }
    }
    return Ok((line, clocks));
}

pub(crate) fn read_month(
    month: &str,
    input: &mut impl BufRead,
) -> io::Result<([Vec<String>; 3], String)> {
    let (prefix, last) = calendar(month).ok_or(ErrorKind::InvalidInput)?;
    let mut rejected = Vec::new();
    let mut candidates = Vec::new();
    let (mut header, mut moves) = (Vec::new(), Vec::new());
    let (mut frames, mut source, mut seats, mut clocks, mut game) = (0u64, 0u64, 0u64, 0u64, 0u64);
    while let Some(row) = read_frame(input, &mut header, &mut moves, &prefix, last, &mut rejected)?
    {
        frames = frames.strict_add(1);
        match row {
            Err(Reject::Source) => source = source.strict_add(1),
            Err(Reject::Seats) => seats = seats.strict_add(1),
            Err(Reject::Clock) => clocks = clocks.strict_add(1),
            Err(Reject::Game) => game = game.strict_add(1),
            Ok(candidate) => {
                if candidates.len() == CANDIDATES {
                    return Err(ErrorKind::OutOfMemory.into());
                }
                candidates.try_reserve(1)?;
                candidates.push(candidate);
            }
        }
    }
    if frames == 0 {
        return Err(ErrorKind::UnexpectedEof.into());
    }
    rejected.sort_unstable();
    candidates.sort_unstable_by_key(|row| row.key);
    if candidates
        .iter()
        .any(|row| rejected.binary_search(&row.key).is_ok())
        || candidates
            .array_windows()
            .any(|[a, b]| a.key == b.key && a != b)
    {
        return Err(ErrorKind::InvalidData.into());
    }
    drop(rejected);
    let count = candidates.len();
    candidates.dedup_by(|a, b| a.key == b.key);
    let extras = count.strict_sub(candidates.len());

    // Archive order is not time order. Freeze all pre-cutoff evidence first.
    let mut prior = HashMap::new();
    let mut early = 0usize;
    for row in candidates.extract_if(.., |row| row.day <= EARLY_END) {
        early = early.strict_add(1);
        prior.try_reserve(2)?;
        for name in row.names {
            let (games, days) = prior.entry(name).or_insert((0usize, 0u16));
            *games = games.strict_add(1);
            *days |= 1u16.strict_shl(u32::from(row.day.strict_sub(1)));
        }
    }
    let mut later = [0usize; 3];
    let mut lines = Vec::new();
    for row in candidates {
        let pass = row
            .names
            .iter()
            .filter(|name| {
                prior.get(*name).is_some_and(|&(games, days)| {
                    games >= MIN_GAMES && days.count_ones() >= MIN_DAYS
                })
            })
            .count();
        later[pass] = later[pass].strict_add(1);
        if pass == 2 {
            let set = match row.day {
                ..=24 => Set::Train,
                25..=26 => Set::Validation,
                _ => Set::Test,
            };
            lines.try_reserve(1)?;
            lines.push((row.line, set));
        }
    }
    drop(prior);
    let [zero, one, both] = later;
    // Sorting by (complete line, set) keeps the earliest set adjacent to
    // every later copy, including after a removal. Keep its multiplicity.
    lines.sort_unstable();
    lines.dedup_by(|(line, set), (prev, first)| line == prev && set != first);
    let omitted = both.strict_sub(lines.len());
    let mut sets = Set::ALL.map(|_| Vec::new());
    let [train, validation, test] = &mut sets;
    for (line, set) in lines {
        let output = match set {
            Set::Train => &mut *train,
            Set::Validation => &mut *validation,
            Set::Test => &mut *test,
        };
        output.try_reserve(1)?;
        output.push(line);
    }
    let funnel = format!(
        "frames {frames} rejected_source {source} rejected_seats {seats} rejected_clock {clocks} rejected_game {game}\n\
        duplicates {extras} early {early} later_zero {zero} later_one {one} later_both {both} omitted {omitted}"
    );
    return Ok((sets, funnel));
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPEN: &str = "1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 1-0";

    fn frame(key: u16, day: u16, white: &str, black: &str) -> String {
        return format!(
            "[Event \"Rated Blitz game\"]\n\
            [Site \"https://lichess.org/game/____{key:04}\"]\n\
            [Date \"2028.02.{day:02}\"]\n[Round \"-\"]\n\
            [White \"{white}\"]\n[Black \"{black}\"]\n[Result \"1-0\"]\n\
            [UTCDate \"2028.02.{day:02}\"]\n[UTCTime \"23:59:59\"]\n\
            [WhiteElo \"2400\"]\n[BlackElo \"2400\"]\n\
            [ECO \"?\"]\n[Opening \"?\"]\n[TimeControl \"180+2\"]\n\
            [Termination \"Normal\"]\n\n{OPEN}\n\n"
        );
    }

    fn counts(totals: &str) -> Vec<u16> {
        return totals
            .split_ascii_whitespace()
            .skip(1)
            .step_by(2)
            .map(|n| n.parse().unwrap())
            .collect();
    }

    #[test]
    fn select_month() {
        let mut frames = Vec::new();
        for i in 0u16..20 {
            let day = (i % 7).strict_add(8);
            let (a, b) = if i.is_multiple_of(2) {
                ("_a", "_B")
            } else {
                ("_b", "_A")
            };
            frames.push(frame(i, day, a, b));
            frames.push(frame(i.strict_add(20), (i % 6).strict_add(1), "_E", "_F"));
            if i < 19 {
                frames.push(frame(i.strict_add(40), day, "_C", "_D"));
            }
        }
        let c_pawns = |game: String| game.replace("e4", "c4").replace("e5", "c5");
        let first = frame(60, 15, "_A", "_B");
        frames.extend([
            frame(40, 8, "_C", "_D"),
            frame(59, 14, "_C", "_D").replacen("2400", "2399", 1),
            first.replace("game/", ""),
            first,
            frame(61, 24, "_B", "_A").replace("1-0", "1/2-1/2"),
            frame(62, 25, "_A", "_B"),
            frame(63, 27, "_B", "_A"),
            c_pawns(frame(64, 15, "_C", "_A")),
            c_pawns(frame(65, 26, "_A", "_B")),
            frame(66, 29, "_A", "_B")
                .replace("e4", "d4")
                .replace("e5", "d5"),
            frame(67, 28, "_B", "_D"),
            frame(68, 15, "_E", "_A"),
            frame(69, 24, "_B", "_F"),
            frame(70, 24, "_C", "_E"),
        ]);
        let (sets, totals) = read_month("2028-02", &mut frames.concat().as_bytes()).unwrap();
        let [train, validation, test] = &sets;
        assert_eq!(train, &["e2e4 e7e5", "e2e4 e7e5"]);
        assert_eq!(validation, &["c2c4 c7c5"]);
        assert_eq!(test, &["d2d4 d7d5"]);
        for line in sets.iter().flatten() {
            let saved = format!("{line}\n");
            let game = crate::read_game(&mut saved.as_bytes()).unwrap().unwrap();
            assert_eq!(game.decisions.len(), 2);
        }
        assert_eq!(counts(&totals), [73, 0, 1, 0, 0, 2, 59, 1, 4, 6, 2]);
        frames.reverse();
        let reversed = frames.concat();
        let second = read_month("2028-02", &mut reversed.as_bytes()).unwrap();
        assert_eq!(second, (sets, totals));

        let extra = frame(71, 25, "_A", "_B").replace(" 1-0\n", " 2. Nf3 { [%clk 0:03:02] } 1-0\n");
        for conflict in [
            extra.replace("03:02", "03:01"),
            extra.replace("23:59:59", "00:00:00"),
            extra.replace("2400", "2401"),
            extra.replace("1-0", "0-1"),
            extra.replace("_B", "_A"),
            extra.replace("Nf3", "Q"),
            extra
                .replace("Rated", "Casual")
                .replace("[Site", "[Site \"?\"]\n[Site"),
        ] {
            let input = format!("{extra}{reversed}{conflict}");
            let error = read_month("2028-02", &mut input.as_bytes()).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidData, "{conflict}");
        }
    }

    #[test]
    fn headers() {
        let good = frame(1, 1, "_A", "_B");

        let site = r#"[Site "https://lichess.org/game/____0001"]"#;
        let other = frame(2, 1, "_B", "_A");
        for bad in [
            good.replace("[Site", "Site"),
            other.replace(OPEN, &format!(" {site}")),
            other.replace("[Date", &format!("{site}[Date")),
            other.replace("[Date", &format!("\"{site}[Date")),
            other.replace("[Date", &format!("[Other \"bad]{site}[Date")),
            other.replace("[Date", &format!("[Site \"bad]{site}[Date")),
            other.replace("[Date", &format!("[Other \"ok\"]{site}[Date")),
            other.replace(
                "[Date",
                r#"[Other "bad][Site https://lichess.org/____0001][Date"#,
            ),
        ] {
            for input in [format!("{bad}{good}"), format!("{good}{bad}")] {
                let error = read_month("2028-02", &mut input.as_bytes()).unwrap_err();
                assert_eq!(error.kind(), ErrorKind::InvalidData, "{bad}");
            }
        }
        for (bad, category) in [
            (
                other.replace(
                    "[Date",
                    &format!("{}\n[Date", site.replace("Site", "SiteExtra")),
                ),
                1,
            ),
            (other.replace(OPEN, r#"[%eval "invalid"] 1-0"#), 4),
            (
                other.replace(
                    "[Opening \"?",
                    r#"[Other "[Site \"https://lichess.org/____0001\"] and [Site https://lichess.org/game/____0001]"][Other "ok"#,
                ),
                1,
            ),
        ] {
            for input in [format!("{bad}{good}"), format!("{good}{bad}")] {
                let (_, totals) = read_month("2028-02", &mut input.as_bytes()).unwrap();
                let actual = counts(&totals);
                assert_eq!((actual[0], actual[category], actual[6]), (2, 1, 1), "{bad}");
            }
        }
        for month in [
            "2024-01", "2028-2", "2028-00", "2028-13", "2028-+2", "2028-02 ", "10000-01",
        ] {
            let mut input = good.as_bytes();
            let error = read_month(month, &mut input).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidInput, "{month}");
            assert_eq!(input, good.as_bytes());
        }
        let leap = frame(2, 29, "_B", "_A").replace("[ECO", "[WhiteRatingDiff \"+0\"]\n[BlackRatingDiff \"-1000\"]\n[WhiteTitle \"WGM\"]\n[BlackTitle \"LM\"]\n[ECO").replace("Opening \"?", r#"Opening "é \\"#);
        for (year, accepted) in [(2028, true), (2100, false), (2400, true)] {
            let input = leap.replace("2028", &year.to_string());
            let (_, totals) = read_month(&format!("{year}-02"), &mut input.as_bytes()).unwrap();
            assert_eq!(counts(&totals)[7], u16::from(accepted), "{year}");
        }
        for (old, new) in [
            ("Rated Blitz", "Rated tournament"),
            ("game/", "other/"),
            ("____0002", "___"),
            ("____0002", "____0002x"),
            ("02.29", "02.30"),
            ("02.29", "03.01"),
            ("UTCDate \"2028.02.29", "UTCDate \"2028.02.28"),
            ("23:59", "24:00"),
            ("59:59", "59:60"),
            ("59:59", "+1:01"),
            ("_B", "_a"),
            ("_B", "Ghost"),
            ("_A", "Anonymous"),
            ("_A", "?"),
            ("_B", "AI"),
            ("_B", "Unknown"),
            ("[WhiteElo \"2400\"]\n", ""),
            ("2400", "-400"),
            ("2400", "4001"),
            ("+0", "100"),
            ("-1000", "+1001"),
            ("-1000", "-99999999999"),
            ("LM", "BOT"),
            ("WGM", "X"),
            ("ECO", "SetUp \"1\"]\n[ECO"),
            ("ECO", "Variant \"Standard\"]\n[ECO"),
            ("Opening", "ECO"),
            ("é", "\\x"),
            ("é", "\""),
            ("180+2", "180+0"),
            ("Normal", "Time forfeit"),
            ("1-0", "*"),
            (OPEN, ""),
            (OPEN, " 1-0"),
        ] {
            let bad = leap.replace(old, new);
            let (_, totals) = read_month("2028-02", &mut bad.as_bytes()).unwrap();
            assert_eq!(counts(&totals)[7], 0, "{old} to {new}");
        }
        let mut invalid = leap.replace(OPEN, "").into_bytes();
        invalid.push(0xff);
        invalid.extend_from_slice(leap.as_bytes());
        invalid.extend_from_slice(good.as_bytes());
        let (_, totals) = read_month("2028-02", &mut invalid.as_slice()).unwrap();
        assert_eq!(counts(&totals), [3, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0]);
        let limit = "x".repeat(BLOCK_BYTES.strict_sub(2));
        let exact = format!("{limit}\n\n{limit}x\n\n");
        assert!(read_month("2028-02", &mut exact.as_bytes()).is_ok());
        for input in [
            String::new(),
            format!("{good}\n"),
            format!("x{exact}"),
            format!("x\n\n{limit}xx\n\n"),
            good.trim_end().to_owned(),
            format!("{}\n", good.trim_end()),
            good.replace(OPEN, "[Event \"Rated Blitz game\"]"),
            format!("{}\n{leap}", good.trim_end()),
        ] {
            assert!(
                read_month("2028-02", &mut input.as_bytes()).is_err(),
                "{} bytes",
                input.len()
            );
        }
    }

    #[test]
    fn moves() {
        use GameResult::{BlackWins, Draw, WhiteWins};

        let clock = "{ [%clk 0:03:00] }";
        let annotated = "1. e4?! { White offers draw } { [%eval -0.23] [%clk 0:03:00] } 1... e5?? { [%eval #-2] [%clk 0:03:00] } 2. Nf3? { [%clk 0:00:02] } 2... Nc6 { [%clk 0:03:02] } 1-0";
        let (line, clocks) = replay(annotated, WhiteWins).unwrap();
        assert_eq!(line, "e2e4 e7e5 g1f3 b8c6");
        assert_eq!(clocks, [180, 180, 2, 182]);
        for (old, new) in [
            ("?!", "?!?"),
            ("??", "$4"),
            ("White", "Black"),
            ("draw } {", "draw"),
            ("-0.23", "NaN"),
            ("-0.23", "1e3"),
            ("#-2", "#2.1"),
            ("#-2", "#"),
            ("03:02", "03:03"),
            ("03:02", "02:60"),
            ("03:02", "-1:30"),
            ("03:02", "3:02"),
            ("0:03:02", "1:03:02"),
            ("03:00", "02:59"),
            ("0:03:02]", "0:03:02] [%clk 0:03:00]"),
            ("2...", "2."),
            ("2.", "3."),
            ("Nc6", "Nc6+"),
            ("Nc6", "Q"),
            ("Nc6", "N++"),
            ("Nc6", "Rx"),
            ("Nc6", "Ñc6"),
            ("Nc6", "b8c6"),
            ("Nc6", "--"),
            ("Nc6", "(Nc6)"),
            ("Nc6", "Nc6 "),
            ("Nc6", "Nc6\t"),
            ("1-0", "1-0 junk"),
            ("1-0", "0-1"),
        ] {
            assert!(
                replay(&annotated.replace(old, new), WhiteWins).is_err(),
                "{old} to {new}"
            );
        }
        let pair = OPEN.strip_suffix(" 1-0").unwrap();
        for seconds in [0, 1, 2, 182, 183] {
            let line = format!(
                "{pair} 2. Nf3 {{ [%clk 0:{:02}:{:02}] }} 1-0",
                seconds / 60,
                seconds % 60
            );
            assert_eq!(
                replay(&line, WhiteWins).is_ok(),
                (2..=182).contains(&seconds),
                "{seconds}"
            );
        }
        assert!(replay(&format!("{pair} 1/2-1/2"), Draw).is_ok());
        assert!(replay(&format!("1. e4 {clock} 1-0"), WhiteWins).is_err());
        assert!(replay(&format!("1. e4 {clock} 1... e5 1-0"), WhiteWins).is_err());
        let mate = format!(
            "1. f3 {clock} 1... e5 {clock} 2. g4 {clock} 2... Qh4# {{ [%clk 0:00:00] }} 0-1"
        );
        assert!(replay(&mate, BlackWins).is_ok());
        assert!(replay(&mate.replace("00:00", "03:01"), BlackWins).is_err());
        assert!(replay(&mate.replace("0-1", "1-0"), WhiteWins).is_err());
        assert!(replay(&mate.replace('#', ""), BlackWins).is_err());
        assert!(
            replay(
                &mate.replace("0-1", &format!("3. a3 {clock} 0-1")),
                BlackWins
            )
            .is_err()
        );
        let knights = format!(
            "1. d4 {clock} 1... d5 {clock} 2. Nf3 {clock} 2... Nf6 {clock} 3. Nbd2 {clock} 1-0"
        );
        assert!(replay(&knights, WhiteWins).is_ok());
        assert!(replay(&knights.replace("Nbd2", "Nd2"), WhiteWins).is_err());

        // The knights return together every 40 plies. A pawn pair after
        // three cycles prevents fivefold repetition and a forced 75-move draw.
        let white = "Na3 Nc4 Ne3 Ng2 Nf4 Nd3 Nf2 Ne4 Nc3 Nb1";
        let black = "Na6 Nc5 Nd7 Nb8";
        let cycles = white.split(' ').cycle().zip(black.split(' ').cycle());
        let pairs = [
            ("g4", "e5"),
            ("h3", "h6"),
            ("h4", "h5"),
            ("a4", "a5"),
            ("b3", "b6"),
        ];
        let mut long = format!("1. f3 {clock} 1... d5 {clock}");
        let moves = pairs
            .into_iter()
            .flat_map(|pair| std::iter::once(pair).chain(cycles.clone().take(60)));
        for (n, (w, b)) in (2..=300).zip(moves) {
            write!(long, " {n}. {w} {clock}").unwrap();
            if n == 300 {
                assert!(replay(&format!("{long} 1-0"), WhiteWins).is_ok());
            }
            write!(long, " {n}... {b} {clock}").unwrap();
        }
        assert!(replay(&format!("{long} 1-0"), WhiteWins).is_err());
    }
}
