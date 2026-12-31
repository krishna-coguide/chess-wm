//! Stream classical Lc0 games into a bounded host shuffle pool. The caller owns
//! the reader thread, backpressure and the directory of immutable, published files.

use game::v2::{self, Board, PolicyMode, RawBoard, RepeatMark, V2Batch};
use game::{Game, Move};
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, ErrorKind, Read};
use std::path::Path;
use std::process::{ChildStdout, Command, Stdio};

const POLICY: usize = 1858;
const CHUNK: usize = 4096;

/// One in-memory position, with integer targets in owlchess legal move order.
/// The board and marks outlive the replay; no dense planes or game history do.
pub struct PackedRecord {
    board: RawBoard,
    seen: bool,
    marks: Box<[(Move, RepeatMark)]>,
    counts: Box<[u16]>,
    wdl: [f32; 3],
}

/// FIFO replacement, uniform sampling with replacement. Capacity is in positions.
pub struct ShardPool {
    records: Vec<PackedRecord>,
    capacity: usize,
    next: usize,
    seed: u64,
}

// SplitMix64: the Weyl sequence and both mixing products are modulo 2^64.
fn draw(seed: &mut u64, choices: usize) -> io::Result<usize> {
    *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut x = *seed;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    let random = u128::from(x ^ (x >> 31));
    let range = u128::try_from(choices).map_err(io::Error::other)?;
    return usize::try_from(random.strict_mul(range) >> 64).map_err(io::Error::other);
}

impl ShardPool {
    /// Reserve space for `capacity` positions; `seed` controls sampling only.
    pub fn new(capacity: usize, seed: u64) -> io::Result<Self> {
        if capacity == 0 {
            return Err(ErrorKind::InvalidInput.into());
        }
        let mut records = Vec::new();
        records
            .try_reserve_exact(capacity)
            .map_err(io::Error::other)?;
        return Ok(Self {
            records,
            capacity,
            next: 0,
            seed,
        });
    }

    /// Positions available to sample.
    pub fn len(&self) -> usize {
        return self.records.len();
    }

    /// Sampling requires at least one record.
    pub fn is_empty(&self) -> bool {
        return self.records.is_empty();
    }

    /// Accept one reader chunk, evicting the oldest records first.
    pub fn extend(&mut self, records: Vec<PackedRecord>) {
        for record in records {
            if self.len() < self.capacity {
                self.records.push(record);
            } else {
                self.records[self.next] = record;
                self.next = self.next.strict_add(1) % self.capacity;
            }
        }
    }

    /// Draw `boards` positions and expand to BF16 rows and sparse FP32 targets.
    pub fn sample(&mut self, boards: usize) -> io::Result<V2Batch> {
        if self.is_empty() || boards == 0 {
            return Err(ErrorKind::InvalidInput.into());
        }
        let mut batch = V2Batch {
            boards,
            row_offsets: vec![0],
            ..V2Batch::default()
        };
        let elements = boards
            .checked_mul(v2::BOARD_BF16_LEN)
            .ok_or(ErrorKind::InvalidInput)?;
        batch
            .planes_bf16
            .try_reserve_exact(elements)
            .map_err(io::Error::other)?;
        for _ in 0..boards {
            let index = draw(&mut self.seed, self.records.len())?;
            let record = &self.records[index];
            let game = Game {
                board: Board::try_from(record.board).map_err(io::Error::other)?,
                events: Vec::new(),
                past: Vec::new(),
            };
            batch.planes_bf16.extend_from_slice(&v2::encode_position(
                &game.board,
                record.seen,
                &record.marks,
            ));
            batch.wdl_targets.extend(record.wdl);
            let total: f32 = record.counts.iter().copied().map(f32::from).sum();
            for ((_, cell), &count) in game::legal_cells(&game).into_iter().zip(&record.counts) {
                batch
                    .legal_cells
                    .push(u32::try_from(cell).map_err(io::Error::other)?);
                batch.legal_targets.push(f32::from(count) / total);
            }
            batch
                .row_offsets
                .push(u32::try_from(batch.legal_cells.len()).map_err(io::Error::other)?);
        }
        return Ok(batch);
    }
}

/// Sampling and ownership of a single directory pass.
#[derive(Clone, Copy)]
pub struct ReadConfig {
    /// Keep one in every `stride` plies with an independent phase per game (normally 2).
    pub stride: usize,
    /// Policy supervision for every retained row.
    pub mode: PolicyMode,
    /// Seed for the per-game phase.
    pub seed: u64,
    /// Remove a file only after successful decode and delivery of all its chunks.
    pub delete_consumed: bool,
}

/// Counts before and after filtering one directory pass.
#[derive(Debug, Default)]
pub struct ReadStats {
    /// Standard games replayed.
    pub games: usize,
    /// Nonstandard starts excluded before replay.
    pub variants: usize,
    /// Standard positions whose legal masks matched, before subsampling.
    pub checked: usize,
    /// Standard positions with unusable targets, excluded before subsampling.
    pub invalid: usize,
    /// Positions retained by the stride and policy selector.
    pub retained: usize,
}

struct Targets {
    probabilities: [f32; POLICY],
    played: usize,
    visits: u32,
    q: f32,
    d: f32,
}

fn wdl(q: f32, d: f32) -> Option<[f32; 3]> {
    if !q.is_finite() || !d.is_finite() {
        return None;
    }
    let weights = [(1.0 + q - d) / 2.0, d, (1.0 - q - d) / 2.0].map(|x| x.max(0.0));
    let total: f32 = weights.iter().sum();
    return (total.is_finite() && total > 0.0).then(|| weights.map(|x| x / total));
}

// Lc0 records one visit to the root itself. Each stored float is the
// fraction of the remaining visits going to this edge, including forced ones.
fn policy(target: &Targets, indices: &[usize], mode: PolicyMode) -> Option<Box<[u16]>> {
    let total = u16::try_from(target.visits.checked_sub(1)?).ok()?;
    if total == 0 {
        return None;
    }
    let mut sum = 0u32;
    let counts = indices
        .iter()
        .map(|&index| {
            let weight = target.probabilities[index] * f32::from(total);
            // Both the stored ratio and the multiplication round once in FP32.
            let rounded = weight.round();
            if (weight - rounded).abs() > 2.0 * f32::EPSILON * f32::from(total)
                || weight > f32::from(total)
            {
                return None;
            }
            let visits = rounded as u16;
            sum = sum.strict_add(u32::from(visits));
            return Some(match mode {
                PolicyMode::Visits => visits,
                PolicyMode::VisitsMinusOne => visits.saturating_sub(1),
                PolicyMode::PlayedOneHot => u16::from(index == target.played),
            });
        })
        .collect::<Option<Box<[_]>>>()?;
    return (sum == u32::from(total) && counts.iter().any(|&x| x > 0)).then_some(counts);
}

struct Replay {
    config: ReadConfig,
    stats: ReadStats,
    game: Option<Game>,
    phase: usize,
    chunk: Vec<PackedRecord>,
}

impl Replay {
    fn new(config: ReadConfig) -> Self {
        return Self {
            config,
            stats: ReadStats::default(),
            game: None,
            phase: 0,
            chunk: Vec::new(),
        };
    }

    fn start(&mut self, standard: bool) -> io::Result<()> {
        self.game = standard.then(game::initial);
        if standard {
            self.phase = draw(&mut self.config.seed, self.config.stride)?;
            self.stats.games = self.stats.games.strict_add(1);
        } else {
            self.stats.variants = self.stats.variants.strict_add(1);
        }
        return Ok(());
    }

    fn advance(
        &mut self,
        target: &Targets,
        emit: &mut impl FnMut(Vec<PackedRecord>) -> io::Result<()>,
    ) -> io::Result<()> {
        let Some(game) = &mut self.game else {
            return Ok(());
        };
        let legal = game::legal_moves(game);
        let indices: Vec<_> = legal
            .iter()
            .map(|&mv| v2::lc0_policy_index(&game.board, mv))
            .collect();
        let played = indices
            .iter()
            .position(|&i| i == target.played)
            .ok_or_else(|| io::Error::other("illegal Lc0 played move"))?;
        let finite = target.probabilities.iter().all(|p| p.is_finite());
        if finite {
            if target.probabilities.iter().filter(|&&p| p >= 0.0).count() != legal.len()
                || indices.iter().any(|&i| target.probabilities[i] < 0.0)
            {
                return Err(io::Error::other(format!(
                    "Lc0 mask mismatch at {}",
                    game.board
                )));
            }
            self.stats.checked = self.stats.checked.strict_add(1);
        }
        if finite
            && let Some(wdl) = wdl(target.q, target.d)
            && let Some(counts) = policy(target, &indices, self.config.mode)
        {
            if game.events.len() % self.config.stride == self.phase {
                let (seen, marks) = v2::repetition_marks(game);
                self.chunk.push(PackedRecord {
                    board: *game.board.raw(),
                    seen,
                    marks: marks.into_boxed_slice(),
                    counts,
                    wdl,
                });
                self.stats.retained = self.stats.retained.strict_add(1);
                if self.chunk.len() == CHUNK {
                    emit(std::mem::take(&mut self.chunk))?;
                }
            }
        } else {
            self.stats.invalid = self.stats.invalid.strict_add(1);
        }
        // Even a bad target or off-phase ply changes the next repetition key.
        game::play(game, legal[played]).ok_or(ErrorKind::InvalidData)?;
        return Ok(());
    }
}

fn bytes<const N: usize>(input: &mut impl Read) -> io::Result<[u8; N]> {
    let mut value = [0; N];
    input.read_exact(&mut value)?;
    return Ok(value);
}

// Stream only gz members (the tar also carries a licence). Gzip chains
// members, so games are delimited by the initial pawn ranks, full castling,
// White to move and zero clock. No legal sequence can restore these together.
fn read_raw(
    input: &mut impl BufRead,
    replay: &mut Replay,
    emit: &mut impl FnMut(Vec<PackedRecord>) -> io::Result<()>,
) -> io::Result<()> {
    let initial = v2::lc0_planes(&Board::initial());
    let mut first = true;
    while !input.fill_buf()?.is_empty() {
        let row = bytes::<8356>(input)?;
        match u32::from_le_bytes(bytes(&mut &row[..])?) {
            6 => (),
            7 => {
                bytes::<40>(input)?;
            }
            _ => return Err(ErrorKind::InvalidData.into()),
        }
        if row[4..8] != 1u32.to_le_bytes() {
            return Err(io::Error::other("Lc0 input format is not classical"));
        }
        let (words, _) = row[7440..7536].as_chunks::<8>();
        let planes: [u64; 12] = std::array::from_fn(|i| u64::from_le_bytes(words[i]));
        if planes[0] == initial[0]
            && planes[6] == initial[6]
            && row[8272..8278] == [1, 1, 1, 1, 0, 0]
        {
            replay.start(planes == initial)?;
            first = false;
        }
        if first {
            return Err(io::Error::other("missing Lc0 game start"));
        }
        let Some(game) = &replay.game else {
            continue;
        };
        if planes != v2::lc0_planes(&game.board)
            || row[8272..8276] != v2::castling_flags(&game.board)
            || usize::from(row[8276]) != game.events.len() % 2
            || u16::from(row[8277]) != game.board.raw().move_counter
        {
            return Err(io::Error::other(format!(
                "Lc0 replay mismatch at {}",
                game.board
            )));
        }
        let (policy, _) = row[8..7440].as_chunks::<4>();
        replay.advance(
            &Targets {
                probabilities: std::array::from_fn(|i| f32::from_le_bytes(policy[i])),
                q: f32::from_le_bytes(bytes(&mut &row[8280..])?),
                d: f32::from_le_bytes(bytes(&mut &row[8288..])?),
                visits: u32::from_le_bytes(bytes(&mut &row[8340..])?),
                played: usize::from(u16::from_le_bytes(bytes(&mut &row[8344..])?)),
            },
            emit,
        )?;
    }
    if first {
        return Err(ErrorKind::UnexpectedEof.into());
    }
    return Ok(());
}

// Close the downstream pipe before waiting, even on a decode or delivery error.
// This lets both children exit on a broken pipe rather than blocking on writes.
fn read_pipe(
    mut source: Command,
    filter: &str,
    read: impl FnOnce(&mut BufReader<ChildStdout>) -> io::Result<()>,
) -> io::Result<()> {
    let mut producer = source.stdout(Stdio::piped()).spawn()?;
    let result = (|| {
        let stdout = producer.stdout.take().ok_or(ErrorKind::BrokenPipe)?;
        let mut decoder = Command::new(filter)
            .arg("-dc")
            .stdin(stdout)
            .stdout(Stdio::piped())
            .spawn()?;
        let decoded = decoder
            .stdout
            .take()
            .ok_or_else(|| io::Error::from(ErrorKind::BrokenPipe))
            .and_then(|out| read(&mut BufReader::new(out)));
        let status = decoder.wait();
        decoded?;
        if !status?.success() {
            return Err(io::Error::other(format!("{filter} decompression failed")));
        }
        return Ok(());
    })();
    let status = producer.wait();
    result?;
    if !status?.success() {
        return Err(io::Error::other("Lc0 archive read failed"));
    }
    return Ok(());
}

/// Read one sorted snapshot of published `.tar` shards. Emit chunks of up to
/// 4,096 retained positions. Return a delivery error to stop; discard the pass
/// on failure (chunks can precede a trailing checksum or producer failure).
/// Requires GNU tar and gzip on PATH. Publish by rename; one consumer only.
pub fn read_shards(
    dir: &Path,
    config: ReadConfig,
    mut emit: impl FnMut(Vec<PackedRecord>) -> io::Result<()>,
) -> io::Result<ReadStats> {
    if config.stride == 0 {
        return Err(ErrorKind::InvalidInput.into());
    }
    let mut paths = fs::read_dir(dir)?
        .map(|entry| {
            let entry = entry?;
            let path = entry.path();
            return Ok((entry.file_type()?.is_file()
                && path.extension().is_some_and(|ext| ext == "tar"))
            .then_some(path));
        })
        .filter_map(Result::transpose)
        .collect::<io::Result<Vec<_>>>()?;
    paths.sort_unstable();
    let mut replay = Replay::new(config);
    for path in paths {
        let mut tar = Command::new("tar");
        tar.args(["-xOf", "-", "--wildcards", "*.gz"])
            .stdin(File::open(&path)?);
        read_pipe(tar, "gzip", |input| read_raw(input, &mut replay, &mut emit))?;
        if !replay.chunk.is_empty() {
            emit(std::mem::take(&mut replay.chunk))?;
        }
        if config.delete_consumed {
            fs::remove_file(path)?;
        }
    }
    return Ok(replay.stats);
}

#[cfg(test)]
mod tests {
    use super::*;

    // A four-visit policy (3+1 on edges) with legal zeroes and a minority played move.
    fn initial_row() -> [u8; 8356] {
        let game = game::initial();
        let mut row = [0; 8356];
        row[0] = 6;
        row[4] = 1;
        let (probabilities, _) = row[8..7440].as_chunks_mut::<4>();
        probabilities.fill((-1.0f32).to_le_bytes());
        for &mv in &game::legal_moves(&game) {
            probabilities[v2::lc0_policy_index(&game.board, mv)] = [0; 4];
        }
        let index = |text| v2::lc0_policy_index(&game.board, game::parse_uci(&game, text).unwrap());
        probabilities[index("d2d4")] = 0.75f32.to_le_bytes();
        probabilities[index("e2e4")] = 0.25f32.to_le_bytes();
        let (words, _) = row[7440..7536].as_chunks_mut::<8>();
        words.copy_from_slice(&v2::lc0_planes(&game.board).map(u64::to_le_bytes));
        row[8272..8276].fill(1);
        row[8280..8284].copy_from_slice(&0.5f32.to_le_bytes());
        row[8288..8292].copy_from_slice(&0.25f32.to_le_bytes());
        row[8340] = 5;
        row[8344..8346].copy_from_slice(&u16::try_from(index("e2e4")).unwrap().to_le_bytes());
        return row;
    }

    fn replay(mode: PolicyMode) -> Replay {
        return Replay::new(ReadConfig {
            stride: 1,
            seed: 0,
            mode,
            delete_consumed: false,
        });
    }

    #[test]
    fn sparse_batch() {
        for (mode, played) in [
            (PolicyMode::Visits, 0.25f32),
            (PolicyMode::VisitsMinusOne, 0.0),
            (PolicyMode::PlayedOneHot, 1.0),
        ] {
            let mut replay = replay(mode);
            let mut rows = initial_row().to_vec();
            rows[0] = 7;
            rows.extend([0; 40]);
            rows.extend(initial_row());
            read_raw(&mut &rows[..], &mut replay, &mut |_| Ok(())).unwrap();
            assert_eq!(replay.stats.checked, 2, "{mode:?}");
            let mut pool = ShardPool::new(1, 1).unwrap();
            assert!(pool.sample(1).is_err());
            replay.chunk[0].wdl = [0.0, 1.0, 0.0];
            pool.extend(replay.chunk);
            assert_eq!(pool.len(), 1);
            let batch = pool.sample(2).unwrap();
            let mut game = game::initial();
            assert_eq!(batch.planes_bf16, v2::encode_game(&game).repeat(2));
            assert_eq!(batch.row_offsets, [0, 20, 40]);
            let mv = game::parse_uci(&game, "e2e4").unwrap();
            let cell = u32::try_from(game::play(&mut game, mv).unwrap()).unwrap();
            let index = batch.legal_cells.iter().position(|&c| c == cell).unwrap();
            assert_eq!(
                batch.legal_targets[index].to_bits(),
                played.to_bits(),
                "{mode:?}"
            );
            assert_eq!(batch.wdl_targets, [0.625, 0.25, 0.125].repeat(2));
        }
    }

    #[test]
    fn invalid_targets_and_masks() {
        let mut replay = replay(PolicyMode::Visits);
        let mut row = initial_row();
        row[8288..8292].copy_from_slice(&f32::NAN.to_le_bytes());
        read_raw(&mut &row[..], &mut replay, &mut |_| Ok(())).unwrap();
        assert_eq!(replay.stats.invalid, 1);
        assert!(replay.chunk.is_empty());
        row[8..12].fill(0); // a1b1 is illegal, even with zero visits.
        assert!(read_raw(&mut &row[..], &mut replay, &mut |_| Ok(())).is_err());
        assert_eq!(wdl(f32::INFINITY, 0.0), None);
        assert_eq!(wdl(1.0, 1.0), Some([1.0 / 3.0, 2.0 / 3.0, 0.0]));
    }

    #[test]
    fn delete_only_after_delivery() {
        let dir = std::env::temp_dir().join(format!("lc0_delivery-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let raw = dir.join("game");
        let tar = dir.join("one.tar");
        std::fs::write(&raw, initial_row()).unwrap();
        assert!(Command::new("gzip").arg(raw).status().unwrap().success());
        assert!(
            Command::new("tar")
                .arg("-cf")
                .arg(&tar)
                .arg("-C")
                .arg(&dir)
                .arg("game.gz")
                .status()
                .unwrap()
                .success()
        );

        let config = ReadConfig {
            stride: 1,
            mode: PolicyMode::Visits,
            seed: 3,
            delete_consumed: true,
        };
        let failed = read_shards(&dir, config, |_| Err(ErrorKind::BrokenPipe.into()));
        assert_eq!(failed.unwrap_err().kind(), ErrorKind::BrokenPipe);
        assert!(tar.try_exists().unwrap());
        let mut delivered = 0usize;
        let stats = read_shards(&dir, config, |records| {
            assert!(tar.try_exists()?);
            delivered = delivered.strict_add(records.len());
            Ok(())
        })
        .unwrap();
        assert_eq!((delivered, stats.checked), (1, 1));
        assert!(!tar.try_exists().unwrap());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
