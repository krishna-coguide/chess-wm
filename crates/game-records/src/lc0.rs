//! Stream classical Lc0 games into a bounded host shuffle pool. The caller owns
//! the reader thread, backpressure and the directory of immutable, published files.

use game::v2::{self, Board, PolicyMode, RawBoard, RepeatMark, V2Batch};
use game::{Game, Move};
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, ErrorKind, Read, Seek};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};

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

/// A shuffle pool: rows leave it in uniform random order.
pub struct ShardPool {
    records: Vec<PackedRecord>,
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

// BF16 rows and sparse FP32 targets of `records`.
fn expand(records: &[&PackedRecord]) -> io::Result<V2Batch> {
    let boards = records.len();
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
    for record in records {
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

impl ShardPool {
    /// `seed` controls the drawing only.
    pub fn new(seed: u64) -> Self {
        return Self {
            records: Vec::new(),
            seed,
        };
    }

    /// Positions available to draw.
    pub fn len(&self) -> usize {
        return self.records.len();
    }

    /// Drawing requires at least one record.
    pub fn is_empty(&self) -> bool {
        return self.records.is_empty();
    }

    /// Add one reader chunk.
    pub fn extend(&mut self, records: Vec<PackedRecord>) {
        self.records.extend(records);
    }

    /// Remove `boards` random positions: every row is drawn once.
    pub fn take(&mut self, boards: usize) -> io::Result<V2Batch> {
        if boards == 0 || boards > self.len() {
            return Err(ErrorKind::InvalidInput.into());
        }
        let records = (0..boards)
            .map(|_| {
                Ok(self
                    .records
                    .swap_remove(draw(&mut self.seed, self.records.len())?))
            })
            .collect::<io::Result<Vec<_>>>()?;
        return expand(&records.iter().collect::<Vec<_>>());
    }

    /// Draw `boards` positions with replacement and leave them in the pool.
    pub fn sample(&mut self, boards: usize) -> io::Result<V2Batch> {
        if self.is_empty() || boards == 0 {
            return Err(ErrorKind::InvalidInput.into());
        }
        let records = (0..boards)
            .map(|_| Ok(&self.records[draw(&mut self.seed, self.records.len())?]))
            .collect::<io::Result<Vec<_>>>()?;
        return expand(&records);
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
// members. A clock reset means a pawn moved or a piece was captured:
// the pawn ranks alone do not exclude 1.Nf3 Nc6 2.Nd4 Nxd4.
fn game_start(planes: &[u64; 12], initial: &[u64; 12], flags: &[u8]) -> bool {
    return planes[0] == initial[0]
        && planes[6] == initial[6]
        && flags == [1, 1, 1, 1, 0, 0]
        && planes.iter().copied().map(u64::count_ones).sum::<u32>() == 32;
}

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
        if game_start(&planes, &initial, &row[8272..8278]) {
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

fn spawn(command: &mut Command) -> io::Result<Child> {
    return command.spawn().map_err(|error| {
        let program = command.get_program().display();
        io::Error::new(error.kind(), format!("cannot start {program}: {error}"))
    });
}

// Close the downstream pipe before waiting, even on a decode or delivery error.
// This lets both children exit on a broken pipe rather than blocking on writes.
fn read_pipe(
    mut source: Command,
    filter: &str,
    read: impl FnOnce(&mut BufReader<ChildStdout>) -> io::Result<()>,
) -> io::Result<()> {
    let mut producer = spawn(source.stdout(Stdio::piped()))?;
    let result = (|| {
        let stdout = producer.stdout.take().ok_or(ErrorKind::BrokenPipe)?;
        let mut decoder = Command::new(filter);
        decoder.arg("-dc").stdin(stdout).stdout(Stdio::piped());
        let mut decoder = spawn(&mut decoder)?;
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

// LGS1 stores played moves rather than boards. Each column is a zstd
// frame. Within a block policy exceptions are indexed by position, not game.
fn read_block(
    games: u32,
    positions: u32,
    mut columns: HashMap<String, Vec<u8>>,
    replay: &mut Replay,
    emit: &mut impl FnMut(Vec<PackedRecord>) -> io::Result<()>,
) -> io::Result<()> {
    let mut column = |name: &str| {
        columns
            .remove(name)
            .map(io::Cursor::new)
            .ok_or(ErrorKind::InvalidData)
    };
    let mut lengths = column("n_pos")?;
    let mut white = column("start_w")?;
    let mut black = column("start_b")?;
    let mut played = column("played_idx")?;
    let mut visits = column("visits")?;
    let mut q = column("root_q")?;
    let mut d = column("root_d")?;
    let mut legal = column("n_legal")?;
    let mut indices = column("pol_idx")?;
    let mut exceptions = column("pol_exc")?;
    let mut at = 0u32;
    for _ in 0..games {
        let plies = u16::from_le_bytes(bytes(&mut lengths)?);
        let w = u16::from_le_bytes(bytes(&mut white)?);
        let b = u16::from_le_bytes(bytes(&mut black)?);
        if plies == 0 || w >= 960 || b >= 960 {
            return Err(ErrorKind::InvalidData.into());
        }
        replay.start(w == 518 && b == 518)?;
        for _ in 0..plies {
            let [n] = bytes(&mut legal)?;
            if u32::from_le_bytes(bytes(&mut exceptions)?) != at
                || u16::from_le_bytes(bytes(&mut exceptions)?) != u16::from(n)
            {
                return Err(io::Error::other("misaligned LGS policy"));
            }
            let mut probabilities = [-1.0f32; POLICY];
            for _ in 0..n {
                let index = usize::from(u16::from_le_bytes(bytes(&mut indices)?));
                let slot = probabilities.get_mut(index).ok_or(ErrorKind::InvalidData)?;
                let value = f32::from_le_bytes(bytes(&mut exceptions)?);
                if slot.to_bits() != (-1.0f32).to_bits() || (value.is_finite() && value < 0.0) {
                    return Err(ErrorKind::InvalidData.into());
                }
                *slot = value;
            }
            replay.advance(
                &Targets {
                    probabilities,
                    played: usize::from(u16::from_le_bytes(bytes(&mut played)?)),
                    visits: u32::from_le_bytes(bytes(&mut visits)?),
                    q: f32::from_le_bytes(bytes(&mut q)?),
                    d: f32::from_le_bytes(bytes(&mut d)?),
                },
                emit,
            )?;
            at = at.strict_add(1);
        }
    }
    for mut column in [
        lengths, white, black, played, visits, q, d, legal, indices, exceptions,
    ] {
        if !column.fill_buf()?.is_empty() {
            return Err(ErrorKind::InvalidData.into());
        }
    }
    if at != positions {
        return Err(ErrorKind::InvalidData.into());
    }
    return Ok(());
}

// Bound untrusted block allocations before starting the decompressor.
const BLOCK_BYTES: usize = 67_108_864;
const COLUMNS: u32 = 256;

fn read_lgs(
    mut input: File,
    replay: &mut Replay,
    emit: &mut impl FnMut(Vec<PackedRecord>) -> io::Result<()>,
) -> io::Result<()> {
    let size = input.metadata()?.len();
    if bytes::<4>(&mut input)? != *b"LGS1" {
        return Err(ErrorKind::InvalidData.into());
    }
    let json = u32::from_le_bytes(bytes(&mut input)?);
    input.seek_relative(i64::from(json))?;
    loop {
        if bytes::<4>(&mut input)? != *b"LGSB" {
            return Err(ErrorKind::InvalidData.into());
        }
        let games = u32::from_le_bytes(bytes(&mut input)?);
        let positions = u32::from_le_bytes(bytes(&mut input)?);
        let count = u32::from_le_bytes(bytes(&mut input)?);
        if games == 0 || count > COLUMNS {
            return Err(ErrorKind::InvalidData.into());
        }
        let mut budget = BLOCK_BYTES;
        let mut stored = 0u64;
        let headers = (0..count)
            .map(|_| {
                let header = bytes::<40>(&mut input)?;
                let name = str::from_utf8(&header[..16])
                    .map_err(io::Error::other)?
                    .trim_end_matches('\0')
                    .to_owned();
                let raw = usize::try_from(u64::from_le_bytes(bytes(&mut &header[20..])?))
                    .map_err(io::Error::other)?;
                let compressed = u64::from_le_bytes(bytes(&mut &header[28..])?);
                budget = budget.checked_sub(raw).ok_or(ErrorKind::InvalidData)?;
                stored = stored
                    .checked_add(compressed)
                    .ok_or(ErrorKind::InvalidData)?;
                return Ok((name, raw));
            })
            .collect::<io::Result<Vec<_>>>()?;
        let end = input
            .stream_position()?
            .checked_add(stored)
            .ok_or(ErrorKind::InvalidData)?;
        if end > size {
            return Err(ErrorKind::UnexpectedEof.into());
        }
        // head reads exactly this block on a shared file offset. zstd decodes
        // the concatenated column frames without a process per column.
        let mut head = Command::new("head");
        head.arg("-c")
            .arg(stored.to_string())
            .stdin(input.try_clone()?);
        let mut columns = HashMap::new();
        read_pipe(head, "zstd", |out| {
            for (name, len) in headers {
                let mut data = vec![0; len];
                out.read_exact(&mut data)?;
                if columns.insert(name, data).is_some() {
                    return Err(ErrorKind::InvalidData.into());
                }
            }
            if !out.fill_buf()?.is_empty() {
                return Err(ErrorKind::InvalidData.into());
            }
            return Ok(());
        })?;
        if input.stream_position()? != end {
            return Err(ErrorKind::InvalidData.into());
        }
        read_block(games, positions, columns, replay, emit)?;
        if end == size {
            return Ok(());
        }
    }
}

// Whether a shard's error is its own fault. A missing file or program, or a
// failed read of the disk, would condemn every other shard as well.
fn undecodable(kind: ErrorKind) -> bool {
    return matches!(
        kind,
        ErrorKind::InvalidData | ErrorKind::UnexpectedEof | ErrorKind::Other
    );
}

/// Read one sorted snapshot of published `.tar` and `.lgs` shards. Emit chunks
/// of up to 4,096 retained positions; a delivery error stops the pass. A shard
/// that doesn't decode goes to `reject` with its cause and into `bad`, whose
/// files are never opened; its rows before the fault were checked and stay. A
/// file or program that can't be opened is an error. Requires GNU tar + gzip
/// (raw) or head + zstd (LGS) on PATH. Publish by rename. With
/// `delete_consumed` a directory has one consumer only.
pub fn read_shards(
    dir: &Path,
    config: ReadConfig,
    bad: &mut HashSet<PathBuf>,
    mut emit: impl FnMut(Vec<PackedRecord>) -> io::Result<()>,
    mut reject: impl FnMut(&Path, &io::Error),
) -> io::Result<ReadStats> {
    if config.stride == 0 {
        return Err(ErrorKind::InvalidInput.into());
    }
    let mut paths = fs::read_dir(dir)?
        .map(|entry| {
            let entry = entry?;
            return Ok(entry.file_type()?.is_file().then(|| entry.path()));
        })
        .filter_map(Result::transpose)
        .collect::<io::Result<Vec<_>>>()?;
    paths.sort_unstable();
    paths.retain(|path| !bad.contains(path));
    let mut replay = Replay::new(config);
    let refused = Cell::new(false);
    let mut emit = |records| emit(records).inspect_err(|_| refused.set(true));
    let mut read_shard = |path: &Path| -> io::Result<()> {
        let decoded = match path.extension().and_then(|ext| ext.to_str()) {
            Some("lgs") => File::open(path).and_then(|file| read_lgs(file, &mut replay, &mut emit)),
            Some("tar") => File::open(path).and_then(|file| {
                let mut tar = Command::new("tar");
                tar.args(["-xOf", "-", "--wildcards", "*.gz"]).stdin(file);
                read_pipe(tar, "gzip", |input| read_raw(input, &mut replay, &mut emit))
            }),
            _ => return Ok(()),
        };
        if !refused.get() && !replay.chunk.is_empty() {
            emit(std::mem::take(&mut replay.chunk))?;
        }
        decoded?;
        if config.delete_consumed {
            fs::remove_file(path)?;
        }
        return Ok(());
    };
    for path in paths {
        let Err(error) = read_shard(&path) else {
            continue;
        };
        let kind = error.kind();
        if refused.get() || !undecodable(kind) {
            return Err(io::Error::new(kind, format!("{}: {error}", path.display())));
        }
        reject(&path, &error);
        bad.insert(path);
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
    fn knight_capture_does_not_start_a_game() {
        let mut game = game::initial();
        let initial = v2::lc0_planes(&game.board);
        for text in ["g1f3", "b8c6", "f3d4", "c6d4"] {
            let mv = game::parse_uci(&game, text).unwrap();
            game::play(&mut game, mv).unwrap();
        }
        assert!(!game_start(
            &v2::lc0_planes(&game.board),
            &initial,
            &[1, 1, 1, 1, 0, 0]
        ));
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
            let mut pool = ShardPool::new(1);
            assert!(pool.sample(1).is_err());
            pool.extend(replay.chunk.split_off(1));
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
    fn lgs_policy_alignment() {
        // A skipped Chess960 start still consumes its policy before the standard game.
        let row = initial_row();
        let mut indices = Vec::new();
        let mut exceptions = vec![0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 20, 0];
        let (words, _) = row[8..7440].as_chunks::<4>();
        for (i, &word) in words.iter().enumerate() {
            if f32::from_le_bytes(word) >= 0.0 {
                indices.extend(u16::try_from(i).unwrap().to_le_bytes());
                exceptions.extend(word);
            }
        }
        let columns = HashMap::from([
            ("n_pos".to_owned(), vec![1, 0, 1, 0]),
            ("start_w".to_owned(), vec![6, 2, 6, 2]),
            ("start_b".to_owned(), vec![0, 0, 6, 2]),
            ("played_idx".to_owned(), row[8344..8346].repeat(2)),
            ("visits".to_owned(), row[8340..8344].repeat(2)),
            ("root_q".to_owned(), row[8280..8284].repeat(2)),
            ("root_d".to_owned(), row[8288..8292].repeat(2)),
            ("n_legal".to_owned(), vec![0, 20]),
            ("pol_idx".to_owned(), indices),
            ("pol_exc".to_owned(), exceptions),
        ]);
        let mut run = replay(PolicyMode::Visits);
        let mut bad = columns.clone();
        bad.get_mut("pol_exc").unwrap()[6] = 0;
        assert!(read_block(2, 2, bad, &mut run, &mut |_| Ok(())).is_err());
        let mut run = replay(PolicyMode::Visits);
        read_block(2, 2, columns, &mut run, &mut |_| Ok(())).unwrap();
        assert_eq!((run.stats.variants, run.stats.checked), (1, 1));
        assert_eq!(run.chunk[0].wdl, [0.625, 0.25, 0.125]);
    }

    // A tar of one game of one row.
    fn shard(dir: &Path, name: &str) -> PathBuf {
        let raw = dir.join(name);
        let tar = dir.join(name).with_added_extension("tar");
        std::fs::write(&raw, initial_row()).unwrap();
        assert!(Command::new("gzip").arg(raw).status().unwrap().success());
        assert!(
            Command::new("tar")
                .arg("-cf")
                .arg(&tar)
                .arg("-C")
                .arg(dir)
                .arg(format!("{name}.gz"))
                .status()
                .unwrap()
                .success()
        );
        return tar;
    }

    #[test]
    fn delete_only_after_delivery() {
        let dir = std::env::temp_dir().join(format!("lc0_delivery-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let tar = shard(&dir, "one");
        let config = ReadConfig {
            stride: 1,
            mode: PolicyMode::Visits,
            seed: 3,
            delete_consumed: true,
        };
        let mut bad = HashSet::new();
        let unread = |path: &Path, error: &io::Error| panic!("{}: {error}", path.display());
        // Even an error that a bad shard could also give.
        for kind in [ErrorKind::BrokenPipe, ErrorKind::InvalidData] {
            let failed = read_shards(&dir, config, &mut bad, |_| Err(kind.into()), unread);
            let error = failed.unwrap_err();
            assert_eq!(error.kind(), kind);
            assert!(error.to_string().contains(&tar.display().to_string()));
            assert!(tar.try_exists().unwrap());
        }
        let mut delivered = 0usize;
        let emit = |records: Vec<PackedRecord>| {
            assert!(tar.try_exists()?);
            delivered = delivered.strict_add(records.len());
            Ok(())
        };
        let stats = read_shards(&dir, config, &mut bad, emit, unread).unwrap();
        assert_eq!((delivered, stats.checked), (1, 1));
        assert!(!tar.try_exists().unwrap());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_bad_shard_is_set_aside() {
        let dir = std::env::temp_dir().join(format!("lc0_bad-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let [_, two, _] = ["one", "two", "zero"].map(|name| shard(&dir, name));
        let whole = std::fs::read(&two).unwrap();
        std::fs::write(&two, &whole[..600]).unwrap();
        let config = ReadConfig {
            stride: 1,
            mode: PolicyMode::Visits,
            seed: 3,
            delete_consumed: true,
        };
        let mut bad = HashSet::new();
        let mut rejected = Vec::new();
        // The good shards on both sides arrive, once; the bad one stays on disk.
        for expected in [2, 0] {
            let mut delivered = 0usize;
            let emit = |records: Vec<PackedRecord>| {
                delivered = delivered.strict_add(records.len());
                Ok(())
            };
            let reject = |path: &Path, _: &io::Error| rejected.push(path.to_path_buf());
            read_shards(&dir, config, &mut bad, emit, reject).unwrap();
            assert_eq!(delivered, expected);
        }
        assert_eq!(rejected, std::slice::from_ref(&two));
        assert_eq!(bad, HashSet::from([two.clone()]));
        assert!(two.try_exists().unwrap());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn only_a_shards_own_fault_condemns_it() {
        for (kind, own) in [
            (ErrorKind::InvalidData, true),
            (ErrorKind::UnexpectedEof, true),
            (ErrorKind::Other, true),
            (ErrorKind::NotFound, false),
            (ErrorKind::PermissionDenied, false),
            (ErrorKind::OutOfMemory, false),
            (ErrorKind::BrokenPipe, false),
        ] {
            assert_eq!(undecodable(kind), own, "{kind}");
        }
    }

    #[test]
    fn takes_every_row_once() {
        let mut pool = ShardPool::new(1);
        for row in 0..5u8 {
            let mut replay = replay(PolicyMode::Visits);
            read_raw(&mut &initial_row()[..], &mut replay, &mut |_| Ok(())).unwrap();
            replay.chunk[0].wdl = [f32::from(row), 0.0, 0.0];
            pool.extend(replay.chunk);
        }
        assert!(pool.take(6).is_err());
        let mut rows = [2, 3].map(|n| pool.take(n).unwrap().wdl_targets).concat();
        rows.retain(|&x| x > 0.0);
        assert!(
            !rows.is_sorted() && !rows.is_sorted_by(|a, b| a >= b),
            "{rows:?}"
        );
        rows.sort_unstable_by(f32::total_cmp);
        assert_eq!(rows, [1.0, 2.0, 3.0, 4.0]);
        assert!(pool.is_empty());
    }
}
