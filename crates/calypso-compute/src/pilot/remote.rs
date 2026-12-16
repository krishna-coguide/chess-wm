//! A remote Stockfish leaf worker over TCP. The worker dials the trainer,
//! which listens; the token travels as plaintext, so the trainer's port
//! belongs behind a tunnel or an allowlist. Every frame is little-endian:
//!
//! - hello, worker to trainer: `CLW4`, token text, pool u32; the trainer
//!   answers `OK\n` or closes;
//! - request: temperature f64, count u32, then per job tag u8 0 (leaf: FEN
//!   text, limit tag u8 0 nodes or 1 depth, limit u64), 1 (reply: moves
//!   text joined by spaces, nodes u64, fresh u8 0 or 1), 2 (oracle: moves
//!   text, nodes u64), 3 (multipv: moves text, nodes u64, lines u32 from 1
//!   to MAX_MULTIPV) or 4 (search: moves text, nodes u64, move text);
//! - response: count u32, then per answer tag u8 0 (leaf: expected f64,
//!   depth u32, nodes u64), 1 (reply: move text), 2 (oracle: move text,
//!   score), 3 (multipv: count u32 from 1 to the job's lines, then per line
//!   move text and score) or 4 (search: score), where a score is cp i32,
//!   mate flag u8 0 or 1 and mate i32.
//!
//! Text is a length u32 and that many UTF-8 bytes. One frame at a time is in
//! flight, so a reader buffered per frame loses nothing.

use super::stockfish::{Answer, Job, Limit, MAX_MULTIPV, open_stockfish, read_jobs};
use std::convert::Infallible;
use std::io::{self, BufReader, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::time::Duration;

const HELLO: &[u8; 4] = b"CLW4";
const OK: &[u8; 3] = b"OK\n";
// Corrupt bytes cannot make a frame allocate past these.
const MAX_JOBS: u32 = 1 << 20;
const MAX_TEXT: u32 = 1 << 16;
// Smaller batches stay local.
const SPLIT: usize = 32;
const HELLO_WAIT: Duration = Duration::from_secs(5);
const BATCH_WAIT: Duration = Duration::from_mins(1);
// A trainer that vanished without closing (a host crash, a cut link) would
// otherwise hold an idle worker forever.
const IDLE_WAIT: Duration = Duration::from_mins(10);
const POLL: Duration = Duration::from_millis(100);
const RETRY: Duration = Duration::from_secs(1);

/// A connected leaf worker and its Stockfish processes.
pub(crate) struct Remote {
    stream: TcpStream,
    pool: usize,
}

fn invalid(text: &'static str) -> io::Error {
    return io::Error::new(ErrorKind::InvalidData, text);
}

fn read_word<const N: usize>(input: &mut impl Read) -> io::Result<[u8; N]> {
    let mut word = [0; N];
    input.read_exact(&mut word)?;
    return Ok(word);
}

fn read_u32(input: &mut impl Read) -> io::Result<u32> {
    return Ok(u32::from_le_bytes(read_word(input)?));
}

fn read_i32(input: &mut impl Read) -> io::Result<i32> {
    return Ok(i32::from_le_bytes(read_word(input)?));
}

fn read_u64(input: &mut impl Read) -> io::Result<u64> {
    return Ok(u64::from_le_bytes(read_word(input)?));
}

fn read_len(input: &mut impl Read, max: u32) -> io::Result<usize> {
    let len = read_u32(input)?;
    if len > max {
        return Err(invalid("frame length is too large"));
    }
    return Ok(usize::try_from(len).expect("u32 fits usize"));
}

fn read_text(input: &mut impl Read) -> io::Result<String> {
    let mut text = vec![0; read_len(input, MAX_TEXT)?];
    input.read_exact(&mut text)?;
    return String::from_utf8(text).map_err(|_| invalid("frame text is not UTF-8"));
}

fn write_len(out: &mut Vec<u8>, len: usize) {
    out.extend(u32::try_from(len).expect("frames are small").to_le_bytes());
}

fn write_text(out: &mut Vec<u8>, text: &str) {
    write_len(out, text.len());
    out.extend(text.as_bytes());
}

fn write_jobs(out: &mut Vec<u8>, jobs: &[Job], temperature: f64) {
    out.extend(temperature.to_le_bytes());
    write_len(out, jobs.len());
    for job in jobs {
        match job {
            Job::Leaf { fen, limit } => {
                let (tag, value) = match limit {
                    Limit::Nodes(n) => (0, *n),
                    Limit::Depth(d) => (1, u64::from(*d)),
                };
                out.push(0);
                write_text(out, fen);
                out.push(tag);
                out.extend(value.to_le_bytes());
            }
            // UCI moves hold no spaces.
            Job::Reply {
                moves,
                nodes,
                fresh,
            } => {
                out.push(1);
                write_text(out, &moves.join(" "));
                out.extend(nodes.to_le_bytes());
                out.push(u8::from(*fresh));
            }
            Job::Oracle { moves, nodes } => {
                out.push(2);
                write_text(out, &moves.join(" "));
                out.extend(nodes.to_le_bytes());
            }
            Job::MultiPv {
                moves,
                nodes,
                multipv,
            } => {
                out.push(3);
                write_text(out, &moves.join(" "));
                out.extend(nodes.to_le_bytes());
                out.extend(multipv.to_le_bytes());
            }
            Job::Search { moves, nodes, mv } => {
                out.push(4);
                write_text(out, &moves.join(" "));
                out.extend(nodes.to_le_bytes());
                write_text(out, mv);
            }
        }
    }
}

fn read_job(input: &mut impl Read) -> io::Result<Job> {
    let [tag] = read_word(input)?;
    let text = read_text(input)?;
    let moves = || text.split_whitespace().map(String::from).collect();
    if tag == 1 {
        let nodes = read_u64(input)?;
        let fresh = match read_word(input)? {
            [0] => false,
            [1] => true,
            _ => return Err(invalid("unknown job")),
        };
        return Ok(Job::Reply {
            moves: moves(),
            nodes,
            fresh,
        });
    }
    if tag == 2 {
        let nodes = read_u64(input)?;
        return Ok(Job::Oracle {
            moves: moves(),
            nodes,
        });
    }
    if tag == 3 {
        let nodes = read_u64(input)?;
        let multipv = read_u32(input)?;
        if !(1..=MAX_MULTIPV).contains(&multipv) {
            return Err(invalid("unknown job"));
        }
        return Ok(Job::MultiPv {
            moves: moves(),
            nodes,
            multipv,
        });
    }
    if tag == 4 {
        let nodes = read_u64(input)?;
        return Ok(Job::Search {
            moves: moves(),
            nodes,
            mv: read_text(input)?,
        });
    }
    let [limit] = read_word(input)?;
    let value = read_u64(input)?;
    let limit = match (tag, limit) {
        (0, 0) => Limit::Nodes(value),
        (0, 1) if let Ok(depth) = u32::try_from(value) => Limit::Depth(depth),
        _ => return Err(invalid("unknown job")),
    };
    return Ok(Job::Leaf { fen: text, limit });
}

fn read_job_frame(input: &mut impl Read) -> io::Result<(f64, Vec<Job>)> {
    let temperature = f64::from_le_bytes(read_word(input)?);
    let count = read_len(input, MAX_JOBS)?;
    let jobs = (0..count).map(|_| read_job(input));
    return Ok((temperature, jobs.collect::<io::Result<_>>()?));
}

fn write_answers(out: &mut Vec<u8>, answers: &[Answer]) {
    write_len(out, answers.len());
    for answer in answers {
        match answer {
            Answer::Leaf {
                expected,
                depth,
                nodes,
            } => {
                out.push(0);
                out.extend(expected.to_le_bytes());
                out.extend(depth.to_le_bytes());
                out.extend(nodes.to_le_bytes());
            }
            Answer::Reply(text) => {
                out.push(1);
                write_text(out, text);
            }
            Answer::Oracle { mv, cp, mate } => {
                out.push(2);
                write_text(out, mv);
                write_score(out, *cp, *mate);
            }
            Answer::MultiPv { lines } => {
                out.push(3);
                write_len(out, lines.len());
                for (mv, cp, mate) in lines {
                    write_text(out, mv);
                    write_score(out, *cp, *mate);
                }
            }
            Answer::Search { cp, mate } => {
                out.push(4);
                write_score(out, *cp, *mate);
            }
        }
    }
}

fn write_score(out: &mut Vec<u8>, cp: i32, mate: Option<i32>) {
    out.extend(cp.to_le_bytes());
    out.push(u8::from(mate.is_some()));
    out.extend(mate.unwrap_or(0).to_le_bytes());
}

fn read_score(input: &mut impl Read) -> io::Result<(i32, Option<i32>)> {
    let cp = read_i32(input)?;
    let mate = match (read_word(input)?, read_i32(input)?) {
        ([0], _) => None,
        ([1], moves) => Some(moves),
        _ => return Err(invalid("unknown mate flag")),
    };
    return Ok((cp, mate));
}

fn read_answer(input: &mut impl Read, job: &Job) -> io::Result<Answer> {
    return match (job, read_word(input)?) {
        (Job::Leaf { .. }, [0]) => {
            let expected = read_expected(input)?;
            let depth = read_u32(input)?;
            Ok(Answer::Leaf {
                expected,
                depth,
                nodes: read_u64(input)?,
            })
        }
        (Job::Reply { moves, .. }, [1]) => {
            let reply = read_text(input)?;
            if !legal_reply(moves, &reply) {
                return Err(invalid("reply is not a legal move"));
            }
            Ok(Answer::Reply(reply))
        }
        (Job::Oracle { moves, .. }, [2]) => {
            let mv = read_text(input)?;
            if !legal_reply(moves, &mv) {
                return Err(invalid("oracle move is not legal"));
            }
            let (cp, mate) = read_score(input)?;
            Ok(Answer::Oracle { mv, cp, mate })
        }
        (Job::MultiPv { moves, multipv, .. }, [3]) => {
            let count = read_len(input, *multipv)?;
            if count == 0 {
                return Err(invalid("multipv answer has no lines"));
            }
            let lines = (0..count).map(|_| {
                let mv = read_text(input)?;
                if !legal_reply(moves, &mv) {
                    return Err(invalid("multipv move is not legal"));
                }
                let (cp, mate) = read_score(input)?;
                return Ok((mv, cp, mate));
            });
            Ok(Answer::MultiPv {
                lines: lines.collect::<io::Result<_>>()?,
            })
        }
        (Job::Search { moves, mv, .. }, [4]) => {
            if !legal_reply(moves, mv) {
                return Err(invalid("searched move is not legal"));
            }
            let (cp, mate) = read_score(input)?;
            Ok(Answer::Search { cp, mate })
        }
        _ => Err(invalid("answer variant differs from its job")),
    };
}

// Also refuses NaN.
fn read_expected(input: &mut impl Read) -> io::Result<f64> {
    let expected = f64::from_le_bytes(read_word(input)?);
    if !(0.0..=1.0).contains(&expected) {
        return Err(invalid("value is outside [0, 1]"));
    }
    return Ok(expected);
}

// Whether `reply` is a legal move after the UCI `moves` from the start.
fn legal_reply(moves: &[String], reply: &str) -> bool {
    let mut game = game::initial();
    let played = moves.iter().all(|text| {
        game::parse_uci(&game, text)
            .and_then(|mv| game::play(&mut game, mv))
            .is_some()
    });
    return played && game::parse_uci(&game, reply).is_some();
}

// One answer per job and of its variant, so a bad worker cannot hand the
// trainer an answer it does not expect.
fn read_answers(input: &mut impl Read, jobs: &[Job]) -> io::Result<Vec<Answer>> {
    if read_len(input, MAX_JOBS)? != jobs.len() {
        return Err(invalid("answer count differs from job count"));
    }
    return jobs.iter().map(|job| read_answer(input, job)).collect();
}

fn read_hello(stream: TcpStream, token: &str) -> io::Result<Remote> {
    stream.set_nonblocking(false)?;
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(HELLO_WAIT))?;
    stream.set_write_timeout(Some(HELLO_WAIT))?;
    let mut socket = &stream;
    if read_word(&mut socket)? != *HELLO || read_text(&mut socket)? != token {
        return Err(invalid("bad hello or token"));
    }
    let pool = usize::try_from(read_u32(&mut socket)?).expect("u32 fits usize");
    if pool == 0 {
        return Err(invalid("the worker has no processes"));
    }
    socket.write_all(OK)?;
    stream.set_read_timeout(Some(BATCH_WAIT))?;
    stream.set_write_timeout(Some(BATCH_WAIT))?;
    return Ok(Remote { stream, pool });
}

/// Accepts leaf workers on the non-blocking `listener` until `stopped`
/// closes, and sends each one, or why it was refused, to `connected`.
pub(crate) fn accept_workers(
    listener: &TcpListener,
    token: &str,
    stopped: &Receiver<()>,
    connected: &Sender<(SocketAddr, io::Result<Remote>)>,
) {
    // Nothing is sent on `stopped`; it closes when its sender drops.
    while let Err(TryRecvError::Empty) = stopped.try_recv() {
        // A failed accept (none waiting, or out of descriptors) retries.
        let Ok((stream, peer)) = listener.accept() else {
            std::thread::sleep(POLL);
            continue;
        };
        // The trainer reads `connected` until it stops us.
        connected.send((peer, read_hello(stream, token))).ok();
    }
}

fn write_read(stream: &TcpStream, jobs: &[Job], temperature: f64) -> io::Result<Vec<Answer>> {
    let mut out = Vec::new();
    write_jobs(&mut out, jobs, temperature);
    let mut socket = stream;
    socket.write_all(&out)?;
    return read_answers(&mut BufReader::new(stream), jobs);
}

/// Answers to `jobs` in job order at leaf temperature `temperature`, as
/// `local` gives them for its `local_pool` processes. The newest worker on
/// `connected` replaces `remote`. With a worker and at least SPLIT jobs, the
/// worker takes the leading share of jobs in proportion to its processes,
/// in parallel with `local`. Any worker failure drops the worker and runs
/// its share on `local`. Connects, refusals and drops go to `report`.
pub(crate) fn read_spread(
    remote: &mut Option<Remote>,
    connected: &Receiver<(SocketAddr, io::Result<Remote>)>,
    jobs: &[Job],
    temperature: f64,
    local_pool: usize,
    mut local: impl FnMut(&[Job], f64) -> io::Result<Vec<Answer>>,
    report: &impl Fn(String),
) -> io::Result<Vec<Answer>> {
    for (peer, hello) in connected.try_iter() {
        match hello {
            Ok(newest) => {
                report(format!(
                    "leaf worker {peer} connected with {} processes",
                    newest.pool
                ));
                *remote = Some(newest);
            }
            Err(error) => report(format!("leaf worker {peer} refused: {error}")),
        }
    }
    let Some(worker) = remote.as_ref().filter(|_| jobs.len() >= SPLIT) else {
        return local(jobs, temperature);
    };
    let share = jobs.len().strict_mul(worker.pool) / worker.pool.strict_add(local_pool);
    let (theirs, ours) = jobs.split_at(share);
    let (answers, mine) = std::thread::scope(|scope| {
        let thread = scope.spawn(|| write_read(&worker.stream, theirs, temperature));
        let mine = local(ours, temperature);
        (
            thread.join().expect("the worker exchange does not panic"),
            mine,
        )
    });
    let mine = mine?;
    let answers = match answers {
        Ok(answers) => answers,
        Err(error) => {
            report(format!(
                "leaf worker dropped, its {share} jobs run locally: {error}"
            ));
            *remote = None;
            local(theirs, temperature)?
        }
    };
    return Ok(answers.into_iter().chain(mine).collect());
}

// Serves batches on `stream` with `run` until the trainer closes it or a
// step fails.
fn serve(
    stream: &TcpStream,
    token: &str,
    pool: usize,
    mut run: impl FnMut(&[Job], f64) -> io::Result<Vec<Answer>>,
) -> io::Result<Infallible> {
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(IDLE_WAIT))?;
    stream.set_write_timeout(Some(BATCH_WAIT))?;
    let mut hello = Vec::from(*HELLO);
    write_text(&mut hello, token);
    write_len(&mut hello, pool);
    let mut socket = stream;
    socket.write_all(&hello)?;
    if read_word(&mut socket)? != *OK {
        return Err(invalid("the trainer refused the hello"));
    }
    loop {
        let (temperature, jobs) = read_job_frame(&mut BufReader::new(stream))?;
        let mut out = Vec::new();
        write_answers(&mut out, &run(&jobs, temperature)?);
        socket.write_all(&out)?;
    }
}

/// Runs `pool` Stockfish processes at `stockfish` with `hash` MB of hash
/// each as a leaf worker for the trainer at `address`, which must know
/// `token`. Redials one second after
/// a failed dial or a disconnect, with fresh processes after a disconnect,
/// and tells `report` of each. Returns only when Stockfish fails to start.
pub fn serve_leaves(
    address: &str,
    token: &str,
    stockfish: &Path,
    pool: usize,
    hash: u32,
    report: impl Fn(String),
) -> io::Result<Infallible> {
    let open = || {
        (0..pool)
            .map(|_| open_stockfish(stockfish, hash))
            .collect::<io::Result<Vec<_>>>()
    };
    let mut processes = open()?;
    loop {
        match TcpStream::connect(address) {
            Ok(stream) => {
                report(format!("leaf worker connected to {address}"));
                let Err(error) = serve(&stream, token, pool, |jobs, temperature| {
                    read_jobs(&mut processes, jobs, temperature)
                });
                report(format!("leaf worker disconnected from {address}: {error}"));
                // A failed batch can leave a process mid-search.
                drop(processes);
                processes = open()?;
            }
            Err(error) => report(format!("leaf worker cannot reach {address}: {error}")),
        }
        std::thread::sleep(RETRY);
    }
}

#[cfg(test)]
mod tests {
    use super::super::stockfish::TEMPERATURE;
    use super::*;
    use std::cell::RefCell;
    use std::sync::mpsc;

    const TOKEN: &str = "secret";
    const LINE: [&str; 3] = ["e2e4", "e7e5", "g1f3"];

    fn line(i: u32) -> Vec<String> {
        let plies = LINE.iter().take(usize::try_from(i % 3).unwrap());
        return plies.map(|m| String::from(*m)).collect();
    }

    fn mixed(count: u32) -> Vec<Job> {
        let job = |i: u32| match i % 6 {
            0 => Job::Leaf {
                fen: format!("fen {i}"),
                limit: Limit::Nodes(u64::MAX - u64::from(i)),
            },
            1 => Job::Leaf {
                fen: String::new(),
                limit: Limit::Depth(u32::MAX - i),
            },
            2 => Job::Reply {
                moves: line(i),
                nodes: u64::from(i),
                fresh: i % 8 == 2,
            },
            3 => Job::Oracle {
                moves: line(i),
                nodes: u64::MAX - u64::from(i),
            },
            4 => Job::MultiPv {
                moves: line(i),
                nodes: u64::from(i),
                multipv: 1 + i % 3,
            },
            _ => Job::Search {
                moves: line(i),
                nodes: u64::from(i),
                mv: String::from(["a2a3", "a7a6"][line(i).len() % 2]),
            },
        };
        return (0..count).map(job).collect();
    }

    // Answers that depend on each job and the temperature; replies are legal.
    fn fake(jobs: &[Job], temperature: f64) -> Vec<Answer> {
        let answer = |job: &Job| match job {
            Job::Leaf { fen, limit } => Answer::Leaf {
                expected: 1.0 / (1.0 + temperature + f64::from(u32::try_from(fen.len()).unwrap())),
                depth: u32::from(matches!(limit, Limit::Depth(_))),
                nodes: u64::MAX,
            },
            Job::Reply { moves, .. } if moves.len().is_multiple_of(2) => {
                Answer::Reply(String::from("a2a3"))
            }
            Job::Reply { .. } => Answer::Reply(String::from("a7a6")),
            Job::Oracle { moves, nodes } => Answer::Oracle {
                mv: String::from(["a2a3", "a7a6"][moves.len() % 2]),
                cp: -i32::try_from(nodes % 999).unwrap(),
                mate: nodes.is_multiple_of(3).then_some(-2),
            },
            Job::MultiPv { moves, multipv, .. } => {
                let replies = [["a2a3", "b2b3"], ["a7a6", "b7b6"]][moves.len() % 2];
                let lines = replies.iter().zip(0..*multipv);
                Answer::MultiPv {
                    lines: lines
                        .map(|(mv, n)| (String::from(*mv), -i32::try_from(n).unwrap(), None))
                        .collect(),
                }
            }
            Job::Search { nodes, .. } => Answer::Search {
                cp: i32::try_from(*nodes).unwrap(),
                mate: nodes.is_multiple_of(2).then_some(3),
            },
        };
        return jobs.iter().map(answer).collect();
    }

    #[test]
    fn frames_round_trip() {
        let jobs = mixed(9);
        let temperature = 0.1 + 0.2;
        let mut sent = Vec::new();
        write_jobs(&mut sent, &jobs, temperature);
        let (back, read) = read_job_frame(&mut sent.as_slice()).unwrap();
        let mut again = Vec::new();
        write_jobs(&mut again, &read, back);
        assert_eq!(again, sent);

        let mut answers = Vec::new();
        write_answers(&mut answers, &fake(&jobs, temperature));
        let read = read_answers(&mut answers.as_slice(), &jobs).unwrap();
        let mut again = Vec::new();
        write_answers(&mut again, &read);
        assert_eq!(again, answers);

        // A short frame, a count mismatch, answers of the wrong variants,
        // White's reply where Black moves, White's oracle move where Black
        // moves and an unknown mate flag.
        let mut reversed = mixed(9);
        reversed.reverse();
        let short = &answers[..answers.len() - 1];
        let mut white = Vec::new();
        let start = [Job::Reply {
            moves: Vec::new(),
            nodes: 1,
            fresh: false,
        }];
        write_answers(&mut white, &fake(&start, temperature));
        let black = [Job::Reply {
            moves: vec![String::from(LINE[0])],
            nodes: 1,
            fresh: false,
        }];
        let mut a3 = Vec::new();
        write_answers(&mut a3, &fake(&jobs[3..4], temperature));
        let after_e4 = [Job::Oracle {
            moves: vec![String::from(LINE[0])],
            nodes: 3,
        }];
        // Count, tag, "a2a3" and cp before the flag.
        let mut flag = a3.clone();
        flag[17] = 2;
        // Black's two lines after e2e4 where White moves or one line is
        // asked, and a search of Black's move where White moves.
        let mut two = Vec::new();
        write_answers(&mut two, &fake(&jobs[4..5], temperature));
        let multipv = |moves: Vec<String>, multipv| {
            return [Job::MultiPv {
                moves,
                nodes: 4,
                multipv,
            }];
        };
        let wrong_side = Job::Search {
            moves: Vec::new(),
            nodes: 5,
            mv: String::from("a7a6"),
        };
        let mut searched = Vec::new();
        write_answers(
            &mut searched,
            &fake(std::slice::from_ref(&wrong_side), temperature),
        );
        for (bytes, jobs) in [
            (short, &jobs[..]),
            (&answers, &jobs[1..]),
            (&answers, &reversed),
            (&white, &black),
            (&a3, &after_e4),
            (&flag, &jobs[3..4]),
            (&two, &multipv(Vec::new(), 2)),
            (&two, &multipv(line(1), 1)),
            (&searched, &[wrong_side]),
        ] {
            assert!(read_answers(&mut &bytes[..], jobs).is_err());
        }
    }

    // A worker with the wrong token or an older hello is refused. The right
    // one is picked up by `read_spread`, takes 3/4 of the jobs, fails its
    // first batch, which then runs locally, and serves a later batch after
    // it redials. Every batch matches the local answers.
    #[test]
    fn workers_serve_and_fall_back() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap();
        let jobs = mixed(40);
        let expected = format!("{:?}", fake(&jobs, TEMPERATURE));
        let (connected, remotes) = mpsc::channel();
        let (stop, stopped) = mpsc::channel::<()>();
        let (served, batches) = mpsc::channel();
        let lines = RefCell::new(Vec::new());
        let report = |line: String| lines.borrow_mut().push(line);
        std::thread::scope(|scope| {
            scope.spawn(move || accept_workers(&listener, TOKEN, &stopped, &connected));
            let refused = TcpStream::connect(address).unwrap();
            assert!(serve(&refused, "wrong", 3, |jobs, t| Ok(fake(jobs, t))).is_err());
            let mut old = TcpStream::connect(address).unwrap();
            let mut hello = Vec::from(*b"CLW2");
            write_text(&mut hello, TOKEN);
            write_len(&mut hello, 3);
            old.write_all(&hello).unwrap();
            assert!(read_word::<3>(&mut old).is_err());
            scope.spawn(|| {
                for round in 0..2 {
                    let stream = TcpStream::connect(address).unwrap();
                    let Err(_) = serve(&stream, TOKEN, 3, |jobs, temperature| {
                        served.send(jobs.len()).unwrap();
                        if round == 0 {
                            return Err(ErrorKind::BrokenPipe.into());
                        }
                        Ok(fake(jobs, temperature))
                    });
                }
            });
            let mut remote = None;
            for fell_back in [true, false] {
                // Local batches until the worker has taken one.
                let taken = loop {
                    let local = |jobs: &[Job], t| Ok(fake(jobs, t));
                    let answers =
                        read_spread(&mut remote, &remotes, &jobs, TEMPERATURE, 1, local, &report);
                    assert_eq!(format!("{:?}", answers.unwrap()), expected);
                    if let Ok(taken) = batches.try_recv() {
                        break taken;
                    }
                    std::thread::sleep(POLL);
                };
                assert_eq!(taken, 30);
                assert_eq!(remote.is_none(), fell_back);
            }
            drop(stop);
        });
        // Refused twice, connected, dropped and connected again.
        assert_eq!(lines.into_inner().len(), 5);
    }
}
