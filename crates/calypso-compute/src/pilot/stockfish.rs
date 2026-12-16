//! Stockfish 19 as a UCI child process over pipes: leaf values, opponent
//! moves (stage 1 design (d) leaf backend A and (e) ladder opponent) and
//! oracle moves for RL targets.

use std::io::{self, BufRead, BufReader, ErrorKind, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdout, Command, Stdio};

/// Default leaf temperature T of `read_jobs`.
pub const TEMPERATURE: f64 = 4.0;
// Half a WDL step (D/2 per mille): keeps won and lost leaves finite under
// the logit and every reported step distinct.
const EDGE: f64 = 0.000_25;
// Far above any line Stockfish writes for these commands.
const LINE: u64 = 4_096;
// Two-sided 95% normal quantile.
const Z95: f64 = 1.959_963_984_540_054;

/// One search limit, sent as `go nodes N` or `go depth D`.
#[derive(Debug, Clone, Copy)]
pub enum Limit {
    Nodes(u64),
    Depth(u32),
}

/// One request to a pool process.
pub enum Job {
    /// Value of a FEN for its side to move, searched in the hash and
    /// histories earlier jobs left. Never send a finished position.
    Leaf { fen: String, limit: Limit },
    /// Stockfish's move after UCI `moves` from the start position, after
    /// `ucinewgame` when `fresh`.
    Reply {
        moves: Vec<String>,
        nodes: u64,
        fresh: bool,
    },
    /// Stockfish's move and score after UCI `moves` from the start
    /// position, searched in the hash and histories earlier jobs left.
    Oracle { moves: Vec<String>, nodes: u64 },
}

/// The answer to one `Job`, same variant.
#[derive(Debug)]
pub enum Answer {
    /// Expected score for the side to move: exactly 1/0 for a mate for or
    /// against it, else σ(logit(E)/T) for E = (W + D/2)/1000 clamped to
    /// [0.00025, 0.99975]; and the depth and nodes Stockfish reported.
    Leaf {
        expected: f64,
        depth: u32,
        nodes: u64,
    },
    /// The UCI `bestmove`.
    Reply(String),
    /// The UCI `bestmove` and the raw score of its search for the side to
    /// move: centipawns, or 0 and the moves to mate, above 0 when the mover
    /// mates.
    Oracle {
        mv: String,
        cp: i32,
        mate: Option<i32>,
    },
}

/// One Stockfish process at Threads 1, Hash 1 and UCI_ShowWDL. Dropping it
/// closes its input, which quits the engine, and waits for it to exit.
pub struct Stockfish {
    child: Child,
    output: BufReader<ChildStdout>,
}

impl Drop for Stockfish {
    fn drop(&mut self) {
        // EOF quits Stockfish even mid-search. A failed wait has no reader.
        drop(self.child.stdin.take());
        self.child.wait().ok();
    }
}

fn invalid(text: &'static str) -> io::Error {
    return io::Error::new(ErrorKind::InvalidData, text);
}

fn write_command(stockfish: &mut Stockfish, text: &str) -> io::Result<()> {
    let input = stockfish
        .child
        .stdin
        .as_mut()
        .expect("stdin is piped until drop");
    return input.write_all(text.as_bytes());
}

// Lines up to and including the first whose first word is `last`.
fn read_lines(stockfish: &mut Stockfish, last: &str) -> io::Result<Vec<String>> {
    let mut lines = Vec::new();
    loop {
        let mut line = Vec::new();
        if (&mut stockfish.output)
            .take(LINE)
            .read_until(b'\n', &mut line)?
            == 0
        {
            return Err(io::Error::new(
                ErrorKind::UnexpectedEof,
                "stockfish closed its output",
            ));
        }
        if line.pop() != Some(b'\n') {
            return Err(invalid("stockfish line is unterminated or too long"));
        }
        let text = String::from_utf8(line).map_err(|_| invalid("stockfish line is not UTF-8"))?;
        let done = text.split_whitespace().next() == Some(last);
        lines.push(text);
        if done {
            return Ok(lines);
        }
    }
}

/// Start Stockfish at `path` (a bare name searches PATH) and wait until it
/// is ready.
pub fn open_stockfish(path: &Path) -> io::Result<Stockfish> {
    let mut child = Command::new(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let output = BufReader::new(child.stdout.take().expect("stdout is piped"));
    let mut stockfish = Stockfish { child, output };
    write_command(&mut stockfish, "uci\n")?;
    read_lines(&mut stockfish, "uciok")?;
    write_command(
        &mut stockfish,
        "setoption name Threads value 1\nsetoption name Hash value 1\n\
         setoption name UCI_ShowWDL value true\nisready\n",
    )?;
    read_lines(&mut stockfish, "readyok")?;
    return Ok(stockfish);
}

// σ(logit(E)/T) = 1 / (1 + ((1 - E)/E)^(1/T)).
fn calibrate(expected: f64, temperature: f64) -> f64 {
    let e = expected.clamp(EDGE, 1.0 - EDGE);
    return 1.0 / (1.0 + ((1.0 - e) / e).powf(temperature.recip()));
}

// The `score` of an `info` line, bound tokens after it ignored:
// centipawns, or 0 and the moves to mate.
fn read_score(line: &str) -> Option<(i32, Option<i32>)> {
    let words = line.split_whitespace().collect::<Vec<_>>();
    let at = words.iter().position(|word| *word == "score")?;
    return match words.get(at.strict_add(1)..)? {
        ["cp", centipawns, ..] => Some((centipawns.parse().ok()?, None)),
        ["mate", moves, ..] => Some((0, Some(moves.parse().ok()?))),
        _ => None,
    };
}

// One `info` line with depth, nodes, score and wdl, else None.
fn read_info(line: &str, temperature: f64) -> Option<Answer> {
    let words = line.split_whitespace().collect::<Vec<_>>();
    let field = |name: &str| {
        let at = words.iter().position(|word| *word == name)?;
        words.get(at.strict_add(1)..)
    };
    let depth = field("depth")?.first()?.parse().ok()?;
    let nodes = field("nodes")?.first()?.parse().ok()?;
    let [win, draw, _, ..] = field("wdl")? else {
        return None;
    };
    let (win, draw) = (win.parse::<u16>().ok()?, draw.parse::<u16>().ok()?);
    let expected = match read_score(line)? {
        (_, Some(moves)) if moves > 0 => 1.0,
        (_, Some(_)) => 0.0,
        (_, None) => calibrate(
            (f64::from(win) + f64::from(draw) / 2.0) / 1000.0,
            temperature,
        ),
    };
    return Some(Answer::Leaf {
        expected,
        depth,
        nodes,
    });
}

fn read_job(stockfish: &mut Stockfish, job: &Job, temperature: f64) -> io::Result<Answer> {
    // ucinewgame clears the hash and histories, about 12 ms. Only fresh
    // replies send it, so other answers depend on earlier jobs of the same
    // process: the hash only reorders a search, and the clear would cost
    // more than an oracle search of a few thousand nodes.
    let commands = match job {
        Job::Leaf {
            fen,
            limit: Limit::Nodes(n),
        } => format!("position fen {fen}\ngo nodes {n}\n"),
        Job::Leaf {
            fen,
            limit: Limit::Depth(d),
        } => format!("position fen {fen}\ngo depth {d}\n"),
        // The full move list, never a FEN, so Stockfish sees repetitions.
        Job::Reply {
            moves,
            nodes,
            fresh,
        } => {
            let clear = if *fresh { "ucinewgame\n" } else { "" };
            format!(
                "{clear}position startpos moves {}\ngo nodes {nodes}\n",
                moves.join(" ")
            )
        }
        Job::Oracle { moves, nodes } => {
            format!(
                "position startpos moves {}\ngo nodes {nodes}\n",
                moves.join(" ")
            )
        }
    };
    write_command(stockfish, &commands)?;
    let lines = read_lines(stockfish, "bestmove")?;
    let scored = || {
        lines
            .iter()
            .rev()
            .find(|line| line.starts_with("info ") && line.contains(" score "))
    };
    let leaf = || {
        scored()
            .and_then(|line| read_info(line, temperature))
            .ok_or_else(|| invalid("stockfish gave no info line with depth, nodes, score and wdl"))
    };
    let best = || {
        lines
            .last()
            .and_then(|line| line.split_whitespace().nth(1))
            .map(String::from)
            .ok_or_else(|| invalid("stockfish gave no move after bestmove"))
    };
    return match job {
        Job::Leaf { .. } => leaf(),
        Job::Reply { .. } => best().map(Answer::Reply),
        Job::Oracle { .. } => {
            let (cp, mate) = scored()
                .and_then(|line| read_score(line))
                .ok_or_else(|| invalid("stockfish gave no info line with a score"))?;
            Ok(Answer::Oracle {
                mv: best()?,
                cp,
                mate,
            })
        }
    };
}

/// Answers to `jobs` in job order, at leaf temperature T = `temperature`.
/// Each process of the non-empty `pool` runs one contiguous run of jobs on
/// its own scoped thread, all joined before return. After an error, drop
/// the pool: a process may still be searching.
pub fn read_jobs(
    pool: &mut [Stockfish],
    jobs: &[Job],
    temperature: f64,
) -> io::Result<Vec<Answer>> {
    let run = jobs.len().div_ceil(pool.len()).max(1);
    let runs = std::thread::scope(|scope| {
        // Spawn every run before joining any.
        let threads = pool
            .iter_mut()
            .zip(jobs.chunks(run))
            .map(|(stockfish, chunk)| {
                scope.spawn(move || {
                    let answers = chunk
                        .iter()
                        .map(|job| read_job(stockfish, job, temperature));
                    answers.collect::<io::Result<Vec<_>>>()
                })
            })
            .collect::<Vec<_>>();
        threads
            .into_iter()
            .map(|thread| thread.join().expect("stockfish jobs do not panic"))
            .collect::<io::Result<Vec<_>>>()
    })?;
    return Ok(runs.into_iter().flatten().collect());
}

/// Match score, Elo and 95% Elo margin from pentanomial pair counts: pairs
/// scoring 0, ½, 1, 1½ and 2 points over their two games. Elo =
/// −400·log10(1/s − 1) for mean game score s; the margin applies the delta
/// method to the per-pair variance. None without pairs or at s = 0 or 1.
pub fn pentanomial_elo(counts: [u32; 5]) -> Option<(f64, f64, f64)> {
    let pairs = f64::from(counts.iter().sum::<u32>());
    let rows = counts
        .map(f64::from)
        .into_iter()
        .zip([0.0, 0.25, 0.5, 0.75, 1.0]);
    let s = rows.clone().map(|(n, share)| n * share).sum::<f64>() / pairs;
    // Also false for the NaN of zero pairs.
    let inside = s > 0.0 && s < 1.0;
    if !inside {
        return None;
    }
    let variance = rows.map(|(n, share)| n * (share - s).powi(2)).sum::<f64>() / pairs;
    let slope = 400.0 / (std::f64::consts::LN_10 * s * (1.0 - s));
    let elo = -400.0 * (1.0 / s - 1.0).log10();
    return Some((s, elo, Z95 * (variance / pairs).sqrt() * slope));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::assert_matches;

    #[test]
    fn reads_info_lines() {
        let line = |score: &str, wdl: &str| {
            format!("info depth 1 seldepth 2 score {score} wdl {wdl} nodes 20 time 1 pv e2e4")
        };
        for (score, wdl, temperature, value) in [
            ("cp 20", "50 900 50", 4.0, 0.5),
            ("cp 300", "900 100 0", 4.0, 0.676_144_579_454_606),
            ("cp 300", "900 100 0", 1.0, 0.95),
            ("cp 900", "1000 0 0", 4.0, 0.888_295_741_720_777_6),
            ("mate 1", "1000 0 0", 4.0, 1.0),
            ("mate -2", "0 0 1000", 4.0, 0.0),
        ] {
            let text = line(score, wdl);
            // One pow, one division and a few roundings near 0.5.
            assert_matches!(
                read_info(&text, temperature),
                Some(Answer::Leaf { expected, depth: 1, nodes: 20 })
                    if (expected - value).abs() <= 1e-15,
                "{text}"
            );
        }
        for text in [
            line("cp x", "50 900 50"),
            line("cp 20", "50"),
            line("mate", "1000 0 0"),
            String::from("info depth 1 score cp 20 nodes 20"),
            String::from("info depth 1 wdl 50 900 50 nodes 20"),
        ] {
            assert_matches!(read_info(&text, TEMPERATURE), None, "{text}");
        }
    }

    #[test]
    fn reads_scores() {
        for (score, expected) in [
            ("cp 854", Some((854, None))),
            ("cp -1065", Some((-1065, None))),
            ("mate 3", Some((0, Some(3)))),
            ("mate -2", Some((0, Some(-2)))),
            ("cp x", None),
            ("mate", None),
        ] {
            for bound in ["", " lowerbound", " upperbound"] {
                let text = format!("info depth 9 score {score}{bound} wdl 0 0 1000 nodes 9");
                assert_eq!(read_score(&text), expected, "{text}");
            }
        }
    }

    #[test]
    fn pentanomial() {
        for (counts, expected) in [
            ([10, 20, 40, 20, 10], Some((0.5, 0.0, 37.297_782_896_158_8))),
            (
                [5, 10, 30, 30, 25],
                Some((0.65, 107.538_124_917_032_04, 41.664_084_552_945_866)),
            ),
            ([0, 0, 0, 0, 7], None),
            ([0; 5], None),
        ] {
            let got = pentanomial_elo(counts);
            let Some((s, elo, margin)) = expected else {
                assert_eq!(got, None, "{counts:?}");
                continue;
            };
            let (a, b, c) = got.unwrap();
            // Sums of five exact-ish terms, a log and a square root.
            for (x, y) in [(a, s), (b, elo), (c, margin)] {
                assert!((x - y).abs() <= 1e-12, "{counts:?}: {got:?}");
            }
        }
    }
}

#[cfg(test)]
mod live_tests {
    use super::*;
    use std::time::SystemTime;

    const LEAVES: u32 = 50;
    const MATE_IN_ONE: &str = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1";
    const POSITIONS: [&str; 5] = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        MATE_IN_ONE,
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/8/4k3/8/2p5/2P5/4K3/8 w - - 0 1",
    ];

    fn leaves(limit: Limit, count: usize) -> Vec<Job> {
        let fens = POSITIONS.iter().cycle().take(count);
        return fens
            .map(|fen| Job::Leaf {
                fen: String::from(*fen),
                limit,
            })
            .collect();
    }

    // Mates answer exactly 1 at their job indices on both processes, so the
    // answers come back in job order. Prints what Stockfish reports under
    // each limit for the first (cold) and last (warm) of repeated leaves, and
    // the wall time per leaf of one process (one search thread, so about its
    // CPU time).
    #[test]
    #[ignore = "requires stockfish on PATH"]
    fn pool() {
        let open = || open_stockfish(Path::new("stockfish")).unwrap();
        let mut pool = [open(), open()];
        let mut jobs = leaves(Limit::Depth(1), 2 * POSITIONS.len());
        let moves = ["e2e4", "e7e5", "g1f3"].map(String::from).to_vec();
        jobs.push(Job::Reply {
            moves,
            nodes: 100,
            fresh: true,
        });
        let answers = read_jobs(&mut pool, &jobs, TEMPERATURE).unwrap();
        for (i, (job, answer)) in jobs.iter().zip(&answers).enumerate() {
            match (job, answer) {
                (Job::Leaf { fen, .. }, Answer::Leaf { expected, .. }) => {
                    let mate = fen == MATE_IN_ONE;
                    assert_eq!(
                        expected.to_bits() == 1.0f64.to_bits(),
                        mate,
                        "{i} {fen} {expected}"
                    );
                }
                (Job::Reply { .. }, Answer::Reply(reply)) => {
                    assert!((4..=5).contains(&reply.len()), "{reply}");
                }
                _ => panic!("{i}: {answer:?}"),
            }
        }

        for limit in [Limit::Nodes(1), Limit::Depth(1)] {
            for fen in POSITIONS {
                let jobs = (0..LEAVES)
                    .map(|_| Job::Leaf {
                        fen: String::from(fen),
                        limit,
                    })
                    .collect::<Vec<_>>();
                let mut fresh = [open()];
                let start = SystemTime::now();
                let answers = read_jobs(&mut fresh, &jobs, TEMPERATURE).unwrap();
                let elapsed = SystemTime::now().duration_since(start).unwrap();
                let ms = 1000.0 * elapsed.as_secs_f64() / f64::from(LEAVES);
                let (first, last) = (&answers[0], &answers[answers.len() - 1]);
                println!("{limit:?} {fen} first={first:?} last={last:?} ms_per_leaf={ms:.3}");
            }
        }
    }

    // After the fool's mate opening Black mates in one with d8h4. After
    // 2…Qh4?? 3.Nxh4 Black is a queen down; after 3…Nc6 White is a queen up.
    #[test]
    #[ignore = "requires stockfish on PATH"]
    fn oracle() {
        let mut pool = [open_stockfish(Path::new("stockfish")).unwrap()];
        let lines = [
            "f2f3 e7e5 g2g4",
            "e2e4 e7e5 g1f3 d8h4 f3h4",
            "e2e4 e7e5 g1f3 d8h4 f3h4 b8c6",
        ];
        let jobs = lines.map(|line| Job::Oracle {
            moves: line.split(' ').map(String::from).collect(),
            nodes: 2000,
        });
        let answers = read_jobs(&mut pool, &jobs, TEMPERATURE).unwrap();
        let [
            Answer::Oracle { mv, cp: 0, mate },
            Answer::Oracle {
                cp: down,
                mate: None,
                ..
            },
            Answer::Oracle {
                cp: up, mate: None, ..
            },
        ] = answers.as_slice()
        else {
            panic!("{answers:?}");
        };
        assert_eq!((mv.as_str(), *mate), ("d8h4", Some(1)));
        assert!(*down < -500 && *up > 500, "{answers:?}");
    }
}
