//! The v2 trainer: one process, one thread per GPU. Every collective needs all
//! ranks, so none starts before each has said that its GPU is ready.

use super::V2Config;
use super::model::{V2Checkpoint, V2Layout, V2Model};
use super::probe::{Probe, V2Grader};
use super::update::{Schedule, State, rates};
use crate::pilot::dispatch::{Dispatch, Projection};
use crate::pilot::model::Size;
use crate::pilot::write_file;
use cubecl::client::{ClientGroup, Exchange, MemberBuffers, MemberPart};
use cubecl::future::block_on;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use game::v2::{PolicyMode, V2Batch};
use game_records::lc0::{ReadConfig, ShardPool, read_shards};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, BufReader, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Duration;

// Updates vetoed in a row that end a run.
const VETOES: u32 = 3;

// Between two looks for shards while the pool is too small to train on.
const RESCAN: Duration = Duration::from_mins(1);

const COLUMNS: &str = "step,boards,loss,policy_ce,value_ce,lr_mult,grad_norm,boards_per_s,step_ms,update_ms,wait_ms,drift";

// What each rank tells the others: summed policy and value cross-entropy in
// nats, whether a result was nonfinite, its wait for batches, the squared norm
// of every piece of the gradient with 0 for those it doesn't own, and its
// largest drift.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Report {
    pub(crate) policy: f64,
    pub(crate) value: f64,
    pub(crate) veto: bool,
    pub(crate) waited: u64,
    pub(crate) squares: Vec<f64>,
    pub(crate) drift: f32,
}

impl Report {
    // Any veto holds, and the longest wait delays everyone. Each square has one
    // owner, so its sum is exact.
    fn join(self, other: Self) -> Self {
        let squares = self.squares.iter().zip(&other.squares);
        return Self {
            squares: squares.map(|(x, y)| x + y).collect(),
            drift: self.drift.max(other.drift),
            policy: self.policy + other.policy,
            value: self.value + other.value,
            veto: self.veto || other.veto,
            waited: self.waited.max(other.waited),
        };
    }
}

// One rank's ends of its own channels to rank 0. A rank that fails or panics
// drops them, which fails every other rank at its next exchange.
enum Peers<G> {
    Hub(Vec<(mpsc::Sender<G>, mpsc::Receiver<Report>)>),
    Member(mpsc::Sender<Report>, mpsc::Receiver<G>),
}

impl<G> Peers<G> {
    // Rank 0 grants one G per rank, in rank order, once all have reported.
    fn agree(&self, report: Report, grants: impl FnOnce(Report) -> Vec<G>) -> io::Result<G> {
        let lost = ErrorKind::BrokenPipe;
        let members = match self {
            Self::Member(sender, receiver) => {
                sender.send(report).ok().ok_or(lost)?;
                return Ok(receiver.recv().ok().ok_or(lost)?);
            }
            Self::Hub(members) => members,
        };
        let mut total = report;
        for (_, receiver) in members {
            let report = receiver.recv().ok().ok_or(lost)?;
            total = total.join(report);
        }
        let mut grants = grants(total).into_iter();
        let own = grants.next().ok_or(lost)?;
        for ((sender, _), grant) in members.iter().zip(grants) {
            sender.send(grant).ok().ok_or(lost)?;
        }
        return Ok(own);
    }
}

// Runs `body` on one thread per item with that rank's ends, and joins all.
fn spawn<I: Send, G: Send, T: Send>(
    items: Vec<I>,
    body: impl Fn(usize, I, Peers<G>) -> io::Result<T> + Sync,
) -> io::Result<Vec<T>> {
    let mut hub = Vec::new();
    let mut members = Vec::new();
    for _ in 1..items.len() {
        let (report, reports) = mpsc::channel();
        let (grant, grants) = mpsc::channel();
        hub.push((grant, reports));
        members.push(Peers::Member(report, grants));
    }
    let peers = std::iter::once(Peers::Hub(hub)).chain(members);
    let body = &body;
    return std::thread::scope(|scope| {
        let mut threads = Vec::new();
        for ((rank, item), peers) in (0..).zip(items).zip(peers) {
            threads.push(scope.spawn(move || body(rank, item, peers)));
        }
        let mut results = Vec::new();
        let mut failed = None::<io::Error>;
        for thread in threads {
            match thread
                .join()
                .unwrap_or_else(|_| Err(ErrorKind::Other.into()))
            {
                Ok(result) => results.push(result),
                // The first cause, not a rank that only lost its peer.
                Err(error) => {
                    if failed
                        .as_ref()
                        .is_none_or(|e| e.kind() == ErrorKind::BrokenPipe)
                    {
                        failed = Some(error);
                    }
                }
            }
        }
        failed.map_or(Ok(results), Err)
    });
}

// One GPU of the run, on its own thread.
pub(crate) struct Rank {
    pub(crate) index: usize,
    pub(crate) ranks: usize,
    group: Option<ClientGroup>,
    peers: Peers<(Report, Option<MemberPart>)>,
}

impl Rank {
    // Every rank's report joined. The caller has read its GPU's status.
    fn agree(&self, report: Report) -> io::Result<Report> {
        let grants = |total: Report| (0..self.ranks).map(|_| (total.clone(), None)).collect();
        return Ok(self.peers.agree(report, grants)?.0);
    }

    // Runs one collective from `src` to `dst` and joins the ranks' reports. A
    // rank whose buffer an earlier failure left stale would never enter it and
    // the others would wait in it forever, so each syncs before it says it is
    // ready.
    pub(crate) fn exchange(
        &self,
        d: &mut Dispatch,
        exchange: Exchange,
        src: &TensorHandle,
        dst: &TensorHandle,
        report: Report,
    ) -> io::Result<Report> {
        let group = self.group.as_ref().ok_or(ErrorKind::InvalidInput)?;
        d.sync_writes()?;
        let buffers = MemberBuffers {
            src: src.handle.clone(),
            dst: dst.handle.clone(),
        };
        let bytes = src.handle.size_in_used();
        let parts = |total: Report| {
            let parts = group.parts(exchange, bytes).into_iter();
            parts.map(|part| (total.clone(), Some(part))).collect()
        };
        let (total, part) = self.peers.agree(report, parts)?;
        // The peers wait for this part from here on.
        part.ok_or(ErrorKind::InvalidData)?.queue(buffers);
        d.write(dst);
        d.sync_writes()?;
        return Ok(total);
    }
}

// One GPU needs no group. Without NCCL CubeCL only logs a warning, and more
// than one GPU is an error here.
fn group(clients: &[Client]) -> io::Result<Option<ClientGroup>> {
    if clients.len() == 1 {
        return Ok(None);
    }
    let group = ClientGroup::new(clients.to_vec()).map_err(io::Error::other)?;
    if !group.reduces(f32::cube_type()) {
        return Err(ErrorKind::Unsupported.into());
    }
    return Ok(Some(group));
}

// Runs `body` on every GPU, one item each, and drains each stream whatever
// the outcome.
fn on_gpus<I: Send, T: Send>(
    clients: &[Client],
    items: Vec<I>,
    body: impl Fn(&Rank, &mut Dispatch, I) -> io::Result<T> + Sync,
) -> io::Result<Vec<T>> {
    let ranks = clients.len();
    if items.len() != ranks {
        return Err(ErrorKind::InvalidInput.into());
    }
    let group = group(clients)?;
    return spawn(items, |index, item, peers| {
        let rank = Rank {
            index,
            ranks,
            group: group.clone(),
            peers,
        };
        let client = &clients[index];
        let result = Dispatch::new(client, Size::Xl).and_then(|mut d| body(&rank, &mut d, item));
        let drained = block_on(client.sync()).map_err(io::Error::other);
        let result = result?;
        drained?;
        return Ok(result);
    });
}

#[derive(Clone, Copy)]
struct Plan {
    // Passes per GPU and update, and boards per pass.
    passes: usize,
    boards: usize,
    schedule: Schedule,
    // Multiplies the Muon rate.
    muon: f64,
    save_every: u32,
}

// The loader's end of every rank's queue. Batches go out in blocks of one
// update's passes, so the ranks together see the same boards per update
// whatever their number.
struct Feed<B> {
    queues: Vec<mpsc::SyncSender<B>>,
    passes: usize,
    sent: usize,
}

impl<B> Feed<B> {
    // Each queue holds one update's passes ahead.
    fn new(ranks: usize, passes: usize) -> (Self, Vec<mpsc::Receiver<B>>) {
        let (queues, receivers) = (0..ranks).map(|_| mpsc::sync_channel(passes)).unzip();
        let feed = Self {
            queues,
            passes,
            sent: 0,
        };
        return (feed, receivers);
    }

    // Waits while the rank's queue is full. A closed queue is a rank that
    // finished or failed.
    fn send(&mut self, batch: B) -> io::Result<()> {
        let queue = &self.queues[self.sent / self.passes];
        queue.send(batch).ok().ok_or(ErrorKind::BrokenPipe)?;
        self.sent = self.sent.strict_add(1) % self.queues.len().strict_mul(self.passes);
        return Ok(());
    }
}

// Trains from `saved` to the schedule's end. Rank 0 hands each save to `keep`,
// with its GPU and working weights for a probe, and each CSV row to `log`.
// `clock` counts microseconds.
fn train(
    clients: &[Client],
    layout: &V2Layout,
    saved: &V2Checkpoint,
    plan: Plan,
    queues: Vec<mpsc::Receiver<V2Batch>>,
    keep: impl Fn(&mut Dispatch, &V2Model<Projection>, V2Checkpoint) -> io::Result<()> + Sync,
    log: impl Fn(&str) -> io::Result<()> + Sync,
    clock: impl Fn() -> u64 + Sync,
) -> io::Result<()> {
    on_gpus(clients, queues, |rank, d, queue| {
        let mut state = State::new(d, layout, rank, saved.clone())?;
        run(
            rank, d, layout, &mut state, plan, &queue, &keep, &log, &clock,
        )
    })?;
    return Ok(());
}

fn run(
    rank: &Rank,
    d: &mut Dispatch,
    layout: &V2Layout,
    state: &mut State,
    plan: Plan,
    queue: &mpsc::Receiver<V2Batch>,
    keep: &impl Fn(&mut Dispatch, &V2Model<Projection>, V2Checkpoint) -> io::Result<()>,
    log: &impl Fn(&str) -> io::Result<()>,
    clock: &impl Fn() -> u64,
) -> io::Result<()> {
    let own = plan.passes.strict_mul(plan.boards);
    let boards = u32::try_from(own.strict_mul(rank.ranks)).map_err(io::Error::other)?;
    let mut model = d.read_v2(layout, &state.master)?;
    let mut kept = state.step;
    let mut vetoes = 0u32;
    while state.boards < plan.schedule.total {
        let begin = clock();
        let mut waited = 0u64;
        let mut gradient = None;
        let mut losses = Vec::new();
        let mut values = Vec::new();
        for _ in 0..plan.passes {
            let asked = clock();
            let batch = queue.recv().ok().ok_or(ErrorKind::BrokenPipe)?;
            waited = waited.strict_add(clock().saturating_sub(asked));
            // The divisor and the split of the losses rest on it.
            if batch.boards != plan.boards {
                return Err(ErrorKind::InvalidData.into());
            }
            let done = d.v2_pass(layout, &model, batch, boards as f32)?;
            gradient = Some(match gradient {
                Some(sum) => d.sum(&sum, &done.gradient)?,
                None => done.gradient,
            });
            losses.push(done.policy);
            values.extend(done.value);
            d.sync_writes()?;
        }
        let gradient = gradient.ok_or(ErrorKind::InvalidInput)?;
        losses.extend(values);
        let mut report = Report {
            waited,
            ..Report::default()
        };
        if let Some(losses) = d.read_phase(&losses)? {
            let (policy, value) = losses.split_at(own);
            let sum = |x: &[f32]| x.iter().map(|&x| f64::from(x)).sum::<f64>();
            (report.policy, report.value) = (sum(policy), sum(value));
        } else {
            report.veto = true;
        }
        let report = rank.agree(report)?;
        let mut applied = None;
        if !report.veto {
            let gradient = state.scatter(d, rank, gradient)?;
            let squares = state.squares(d, rank, &gradient)?;
            let whole = rank.agree(Report {
                veto: squares.is_none(),
                squares: squares.unwrap_or_default(),
                ..Report::default()
            })?;
            // The same sum in the same order on every rank.
            let total = whole.squares.iter().sum::<f64>() as f32;
            applied = (!whole.veto && total.is_finite()).then_some((gradient, total));
        }
        state.boards = state.boards.strict_add(u64::from(boards));
        let Some((gradient, total)) = applied else {
            vetoes = vetoes.strict_add(1);
            if rank.index == 0 {
                let (step, boards) = (state.step, state.boards);
                log(&format!("{step},{boards},nan,nan,nan,0,nan,0,0,0,0,nan"))?;
            }
            if vetoes == VETOES {
                return Err(ErrorKind::InvalidData.into());
            }
            continue;
        };
        vetoes = 0;
        let split = clock();
        let step = state.step.strict_add(1);
        let scale = plan.schedule.multiplier(state.boards);
        drop(model);
        let rates = rates(layout.config.width, plan.muon, scale);
        let drift = state.update(d, layout, rank, &gradient, total, step, rates)?;
        drop(gradient);
        model = d.read_v2(layout, &state.master)?;
        d.read_totals()?;
        state.step = step;
        if rank.index == 0 {
            let end = clock();
            let millis = |from: u64| end.saturating_sub(from) as f64 / 1000.0;
            let mean = |sum: f64| sum / f64::from(boards);
            let (policy, value) = (mean(report.policy), mean(report.value));
            log(&format!(
                "{step},{},{:.6},{policy:.6},{value:.6},{scale:.6},{:.6e},{:.1},{:.3},{:.3},{:.3},{:.3e}",
                state.boards,
                policy + f64::from(layout.config.value_weight) * value,
                total.sqrt(),
                1000.0 * f64::from(boards) / millis(begin),
                millis(begin),
                millis(split),
                report.waited as f64 / 1000.0,
                drift,
            ))?;
        }
        if step.is_multiple_of(plan.save_every) {
            save(rank, d, layout, state, &model, keep)?;
            kept = step;
        }
    }
    if state.step != kept {
        save(rank, d, layout, state, &model, keep)?;
    }
    return Ok(());
}

fn save(
    rank: &Rank,
    d: &mut Dispatch,
    layout: &V2Layout,
    state: &State,
    model: &V2Model<Projection>,
    keep: &impl Fn(&mut Dispatch, &V2Model<Projection>, V2Checkpoint) -> io::Result<()>,
) -> io::Result<()> {
    state.gather(d, layout, rank)?;
    if rank.index == 0 {
        let saved = state.read(d, layout)?;
        keep(d, model, saved)?;
    }
    return Ok(());
}

/// The three v2 sizes, by width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum V2Size {
    Main,
    Fallback,
    Pilot,
}

impl V2Size {
    pub const ALL: [Self; 3] = [Self::Main, Self::Fallback, Self::Pilot];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Main => "1024",
            Self::Fallback => "768",
            Self::Pilot => "512",
        }
    }

    pub fn from_str_value(value: &str) -> Option<Self> {
        return Self::ALL.into_iter().find(|size| size.as_str() == value);
    }
}

/// Where a v2 run begins.
#[derive(Debug, Clone)]
pub enum V2Start {
    /// A new net and its loss.
    Fresh {
        size: V2Size,
        /// The dynamic attention bias.
        gab: bool,
        value_weight: f32,
        policy: PolicyMode,
    },
    /// A save of any run, made on any number of GPUs.
    Resume(PathBuf),
}

/// Knobs of `read_write_v2`. The schedule counts boards, not updates, so it
/// holds when the number of GPUs changes.
#[derive(Debug, Clone)]
pub struct V2Knobs {
    pub start: V2Start,
    /// Passes per GPU and update.
    pub passes: usize,
    /// Boards per pass.
    pub boards: usize,
    pub warmup_boards: u64,
    /// The cosine starts here and ends at `total_boards`.
    pub cooldown_at_boards: u64,
    pub total_boards: u64,
    /// The learning-rate multiplier at the end.
    pub min_lr_mult: f64,
    /// Relative Muon step: 1 moves a hidden matrix by 3.2% of its norm.
    pub muon: f64,
    /// Updates between saves.
    pub save_every: u32,
    /// Positions the shuffle pool holds before training and from then on.
    pub pool: usize,
    /// Keep one in so many positions of a game.
    pub stride: usize,
    /// Remove each shard once all of it is in the pool. Only for one run per
    /// directory.
    pub delete_consumed: bool,
    pub seed: u32,
    /// Scores every save.
    pub probe: Option<V2Grader>,
}

// Reads the shards over and over. Beyond `pool` rows one leaves the pool for
// each that enters, in random order. Rows repeat only while no new shard is
// there. The wait in `send` holds the reader back, so no shard is deleted
// faster than the GPUs train. Only returns an error.
fn read_batches(
    data: &Path,
    knobs: &V2Knobs,
    policy: PolicyMode,
    first: u64,
    mut feed: Feed<V2Batch>,
    stopped: &mpsc::Receiver<()>,
    report: &impl Fn(&str),
) -> io::Result<()> {
    // A resumed run draws other positions than the run it continues.
    let mut seed = u64::from(knobs.seed).wrapping_add(first);
    let mut pool = ShardPool::new(seed);
    let mut bad = HashSet::new();
    let mut repeated = 0u64;
    let full = knobs.pool.strict_add(knobs.boards);
    loop {
        let config = ReadConfig {
            stride: knobs.stride,
            mode: policy,
            seed,
            delete_consumed: knobs.delete_consumed,
        };
        let emit = |records| {
            pool.extend(records);
            while pool.len() >= full {
                feed.send(pool.take(knobs.boards)?)?;
            }
            Ok(())
        };
        let reject = |path: &Path, error: &io::Error| {
            report(&format!(
                "skipping the bad shard {}: {error}",
                path.display()
            ));
        };
        let stats = read_shards(data, config, &mut bad, emit, reject)?;
        let n = pool.len();
        if stats.retained > 0 {
            report(&format!(
                "read the shards once: {stats:?}, {n} rows in the pool, {repeated} batches of repeated rows"
            ));
        } else if n < knobs.pool {
            // Read shards may be gone from the disk, so keep their rows and wait
            // for more, but not for ranks that have failed.
            report(&format!("{n} of {} rows, waiting for shards", knobs.pool));
            if stopped.recv_timeout(RESCAN) == Err(mpsc::RecvTimeoutError::Disconnected) {
                return Err(ErrorKind::BrokenPipe.into());
            }
        } else {
            // The download is behind: train on the pool rather than stand still.
            if repeated.is_multiple_of(1000) {
                report(&format!(
                    "no new shard after {repeated} batches of repeated rows"
                ));
            }
            repeated = repeated.strict_add(1);
            feed.send(pool.sample(knobs.boards)?)?;
        }
        seed = seed.wrapping_add(1);
    }
}

// A CSV file of `rundir`, headed when it is new. A fresh run makes it.
fn open_table(path: &Path, fresh: bool, columns: &str) -> io::Result<File> {
    let mut table = if fresh {
        File::create_new(path)?
    } else {
        File::options().append(true).create(true).open(path)?
    };
    if table.metadata()?.len() == 0 {
        writeln!(table, "{columns}")?;
    }
    return Ok(table);
}

/// Trains the v2 net on the Lc0 shards in `data`, one GPU per client, until
/// `total_boards`. `rundir` gets `train.csv` and a save named by its update,
/// ten digits, every `save_every` updates and at the end, and with a probe
/// `probe.csv`. A fresh run needs an empty `rundir`; a resumed one appends.
/// `clock` counts microseconds, `report` takes lines on the shards and the
/// probe. The caller owns the clients and must drop and stop them on every exit.
pub fn read_write_v2(
    clients: &[Client],
    data: &Path,
    rundir: &Path,
    knobs: &V2Knobs,
    clock: impl Fn() -> u64 + Sync,
    report: impl Fn(&str) + Sync,
) -> io::Result<String> {
    let schedule = Schedule {
        warmup: knobs.warmup_boards,
        cooldown: knobs.cooldown_at_boards,
        total: knobs.total_boards,
        floor: knobs.min_lr_mult,
    };
    if clients.is_empty()
        || knobs.passes == 0
        || knobs.boards == 0
        || knobs.save_every == 0
        || knobs.pool == 0
        || !knobs.muon.is_finite()
        || knobs.muon <= 0.0
        || !schedule.valid()
    {
        return Err(ErrorKind::InvalidInput.into());
    }
    // Before a file is made or a shard read.
    group(clients)?;
    if let Some(grader) = &knobs.probe {
        grader.check()?;
    }
    let (saved, fresh) = match &knobs.start {
        V2Start::Fresh {
            size,
            gab,
            value_weight,
            policy,
        } => {
            let config = V2Config {
                use_gab: *gab,
                value_weight: *value_weight,
                policy_mode: *policy,
                ..match size {
                    V2Size::Main => V2Config::main_1024(),
                    V2Size::Fallback => V2Config::fallback_768(),
                    V2Size::Pilot => V2Config::pilot_512(),
                }
            };
            (V2Checkpoint::initial(&config, knobs.seed)?, true)
        }
        V2Start::Resume(path) => {
            let saved = V2Checkpoint::read(&mut BufReader::new(File::open(path)?))?;
            (saved, false)
        }
    };
    let table = open_table(&rundir.join("train.csv"), fresh, COLUMNS)?;
    let columns = format!("step,boards,{}", Probe::COLUMNS);
    let probes = knobs.probe.as_ref().map(|grader| {
        let table = open_table(&rundir.join("probe.csv"), fresh, &columns)?;
        Ok::<_, io::Error>((grader, table))
    });
    let probes = probes.transpose()?;
    let layout = V2Layout::new(&saved.config)?;
    let plan = Plan {
        passes: knobs.passes,
        boards: knobs.boards,
        schedule,
        muon: knobs.muon,
        save_every: knobs.save_every,
    };
    let (feed, queues) = Feed::new(clients.len(), plan.passes);
    std::thread::scope(|scope| {
        let (policy, first) = (saved.config.policy_mode, saved.boards);
        let (running, stopped) = mpsc::channel::<()>();
        let report = &report;
        let loader =
            scope.spawn(move || read_batches(data, knobs, policy, first, feed, &stopped, report));
        let keep = |d: &mut Dispatch, model: &V2Model<Projection>, saved: V2Checkpoint| {
            let staging = rundir.join("save.new");
            if staging.try_exists()? {
                fs::remove_file(&staging)?;
            }
            write_file(&staging, |out| saved.write(out))?;
            fs::rename(staging, rundir.join(format!("{:010}", saved.step)))?;
            File::open(rundir)?.sync_all()?;
            let Some((grader, table)) = &probes else {
                return Ok(());
            };
            let (step, boards) = (saved.step, saved.boards);
            match grader.read(d, model) {
                Ok(probe) => {
                    report(&format!("probe of update {step}: {}", probe.pairs()));
                    let mut table = table;
                    writeln!(table, "{step},{boards},{}", probe.values())
                }
                // Without Stockfish the run goes on; a failed GPU ends it here.
                Err(error) => {
                    report(&format!("no probe of update {step}: {error}"));
                    d.bad(1)?;
                    d.read_totals()
                }
            }
        };
        let log = |row: &str| writeln!(&table, "{row}");
        let trained = train(clients, &layout, &saved, plan, queues, keep, log, clock);
        drop(running);
        let read = loader
            .join()
            .unwrap_or_else(|_| Err(ErrorKind::Other.into()));
        // The ranks close their queues when they stop, and a loader that fails
        // closes them first: only then is its error the cause.
        match (trained, read) {
            (Err(lost), Err(cause)) if lost.kind() == ErrorKind::BrokenPipe => Err(cause),
            (trained, _) => trained,
        }
    })?;
    return Ok(format!(
        "gpus={} boards={}",
        clients.len(),
        knobs.total_boards
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lost_rank_stops_every_rank() {
        let one = Report {
            policy: 1.0,
            value: 0.5,
            ..Report::default()
        };
        for ranks in [1usize, 2, 4, 6, 8] {
            for lost in 0..ranks {
                for panics in [false, true] {
                    let (survive, survivors) = mpsc::channel();
                    let result = spawn(vec![(); ranks], |rank, (), peers: Peers<Report>| {
                        let share = |total| vec![total; ranks];
                        // The first round agrees; the lost rank never reports the second.
                        let total = peers.agree(one.clone(), share)?;
                        assert_eq!(total.policy, 2.0 * total.value);
                        if rank == lost {
                            assert!(!panics, "rank {rank} is lost on purpose");
                            return Err(ErrorKind::OutOfMemory.into());
                        }
                        peers.agree(Report::default(), share)?;
                        survive.send(rank).map_err(io::Error::other)
                    });
                    drop(survive);
                    // The lost rank's own error must not hide one that went on.
                    let survivors = survivors.into_iter().collect::<Vec<_>>();
                    assert!(survivors.is_empty(), "{lost} of {ranks}: {survivors:?}");
                    let cause = if panics {
                        ErrorKind::Other
                    } else {
                        ErrorKind::OutOfMemory
                    };
                    assert_eq!(result.unwrap_err().kind(), cause, "{lost} of {ranks}");
                }
            }
        }
    }

    #[test]
    fn grants_follow_every_report() {
        let grants = spawn(vec![1u8, 4, 2], |rank, x, peers| {
            let report = Report {
                policy: f64::from(x),
                value: 0.5,
                veto: x == 2,
                waited: u64::from(x),
                squares: (0..3).map(|r| if r == rank { 0.1 } else { 0.0 }).collect(),
                drift: f32::from(x),
            };
            let part = |total: Report| (0..3usize).map(|r| (r, total.clone())).collect();
            let (part, total) = peers.agree(report, part)?;
            assert_eq!(part, rank);
            Ok(total)
        });
        let total = Report {
            policy: 7.0,
            value: 1.5,
            veto: true,
            waited: 4,
            squares: vec![0.1; 3],
            drift: 4.0,
        };
        assert_eq!(grants.unwrap(), vec![total; 3]);
    }

    // Rank r's k-th pass of an update is batch r * passes + k of that update.
    #[test]
    fn ranks_share_an_updates_batches() {
        for (ranks, passes) in [(1usize, 8usize), (2, 4), (8, 1)] {
            let (mut feed, queues) = Feed::new(ranks, passes);
            (0..8usize).for_each(|k| feed.send(k).unwrap());
            drop(feed);
            let seen = queues.into_iter().flatten().collect::<Vec<_>>();
            assert_eq!(seen, (0..8).collect::<Vec<_>>(), "{ranks} ranks");
        }
        let (mut feed, queues) = Feed::new(2, 1);
        drop(queues);
        assert_eq!(feed.send(0).unwrap_err().kind(), ErrorKind::BrokenPipe);
    }
}

#[cfg(test)]
mod live_tests {
    use super::*;
    use crate::v2::live_tests::boards;
    use cubecl::Device;
    use cubecl::device_handle::DeviceHandle;
    use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
    use std::time::SystemTime;

    const PASSES: usize = 24;

    // Fewer matrices of two shapes than GPUs.
    const SMALL: V2Config = V2Config {
        width: 256,
        blocks: 3,
        mlp: 384,
        heads: 4,
        ..V2Config::main_1024()
    };

    fn on_cuda(ranks: usize, test: impl FnOnce(&[Client])) {
        let devices = (0..ranks).map(|i| Device::cuda(i).unwrap());
        let devices = devices.collect::<Vec<_>>();
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            test(&devices.iter().map(Device::client).collect::<Vec<_>>());
        }));
        for device in devices {
            DeviceHandle::<Device>::shutdown(cubecl::RuntimeId::strip(device.to_id()));
        }
        if let Err(payload) = outcome {
            resume_unwind(payload);
        }
    }

    fn bits(saved: &V2Checkpoint) -> Vec<u32> {
        let slabs = [&saved.master, &saved.first, &saved.second];
        return slabs.into_iter().flatten().map(|x| x.to_bits()).collect();
    }

    // Odd multiples of 2^-12 below 2^-7: any 24 of them sum exactly.
    fn values(seed: usize, n: usize) -> Vec<f32> {
        let mut x = u32::try_from(seed).unwrap().wrapping_mul(2_654_435_769);
        let next = |_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (f32::from(u8::try_from(x >> 27).unwrap()) - 15.5) / 2048.0
        };
        return (0..n).map(next).collect();
    }

    // Updates to step `end`, each on the sum of the same 24 gradients however
    // they are spread. Every rank must end with the same bits.
    fn updated(clients: &[Client], saved: &V2Checkpoint, end: u32) -> V2Checkpoint {
        let ranks = clients.len();
        let layout = V2Layout::new(&saved.config).unwrap();
        let states = on_gpus(clients, vec![(); ranks], |rank, d, ()| {
            let mut state = State::new(d, &layout, rank, saved.clone())?;
            // What a rank doesn't own it must never read.
            state.poison(d, &layout, rank)?;
            for step in state.step + 1..=end {
                let passes = PASSES / ranks;
                let first = usize::try_from(step).unwrap() * PASSES + rank.index * passes;
                let mut gradient = d.zeros(layout.values)?;
                for k in first..first + passes {
                    let pass = d.upload(values(k, layout.values))?;
                    gradient = d.sum(&gradient, &pass)?;
                }
                let gradient = state.scatter(d, rank, gradient)?;
                let squares = state.squares(d, rank, &gradient)?.unwrap();
                let report = Report {
                    squares,
                    ..Report::default()
                };
                let total = rank.agree(report)?.squares.iter().sum::<f64>() as f32;
                let rates = rates(layout.config.width, 0.25, 1.0);
                state.update(d, &layout, rank, &gradient, total, step, rates)?;
                state.step = step;
            }
            state.gather(d, &layout, rank)?;
            state.read(d, &layout)
        })
        .unwrap();
        for state in &states {
            assert!(bits(state) == bits(&states[0]), "{ranks} GPUs differ");
        }
        return states[0].clone();
    }

    #[test]
    #[ignore = "requires 8 SM80 GPUs and NCCL"]
    fn any_number_of_gpus_updates_the_same() {
        on_cuda(8, |clients| {
            // With the dynamic bias the tail is spread over several GPUs.
            for use_gab in [false, true] {
                let config = V2Config { use_gab, ..SMALL };
                let start = V2Checkpoint::initial(&config, 0).unwrap();
                let end = updated(&clients[..1], &start, 10);
                assert_ne!(end.master[0].to_bits(), start.master[0].to_bits());
                for (ranks, resumed) in [(2, 1), (4, 2), (6, 8), (8, 6)] {
                    let middle = updated(&clients[..ranks], &start, 5);
                    for ranks in [ranks, resumed] {
                        let other = updated(&clients[..ranks], &middle, 10);
                        assert!(bits(&other) == bits(&end), "{use_gab} {ranks}");
                    }
                }
            }
        });
    }

    // Trains on `batches`, one update's worth again and again, and returns
    // the CSV rows and the last save.
    fn trained(
        clients: &[Client],
        saved: &V2Checkpoint,
        passes: usize,
        updates: usize,
        batches: &[V2Batch],
    ) -> (Vec<Vec<f64>>, V2Checkpoint) {
        let layout = V2Layout::new(&saved.config).unwrap();
        let sent = passes.strict_mul(clients.len());
        let boards = u64::try_from(sent * batches[0].boards * updates).unwrap();
        let plan = Plan {
            passes,
            boards: batches[0].boards,
            schedule: Schedule {
                warmup: 0,
                cooldown: 0,
                total: boards,
                floor: 1.0,
            },
            muon: 0.25,
            save_every: u32::try_from(updates).unwrap(),
        };
        let (mut feed, queues) = Feed::new(clients.len(), passes);
        let (rows, logged) = mpsc::channel();
        let (keep, kept) = mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                let batches = batches.iter().cycle().cloned();
                batches.map(|batch| feed.send(batch)).find(Result::is_err)
            });
            let log = |row: &str| {
                println!("{} GPUs: {row}", clients.len());
                let row = row.split(',').map(|x| x.parse::<f64>().unwrap());
                rows.send(row.collect()).map_err(io::Error::other)
            };
            let keep = |_: &mut Dispatch, _: &V2Model<Projection>, saved: V2Checkpoint| {
                keep.send(saved).map_err(io::Error::other)
            };
            let clock = || {
                let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH);
                u64::try_from(now.unwrap().as_micros()).unwrap()
            };
            train(clients, &layout, saved, plan, queues, keep, log, clock).unwrap();
        });
        drop(rows);
        // The ended threads' streams keep their memory, and the next run gets new
        // streams.
        for client in clients {
            client.memory_cleanup().unwrap();
        }
        return (logged.into_iter().collect(), kept.recv().unwrap());
    }

    // One GPU with eight passes against eight GPUs with one, on the real net.
    #[test]
    #[ignore = "requires 8 SM80 GPUs and NCCL"]
    fn eight_gpus_train_like_one() {
        on_cuda(8, |clients| {
            let start = V2Checkpoint::initial(&SMALL, 0).unwrap();
            let batches = (1..=8).map(|seed| boards(16, seed)).collect::<Vec<_>>();
            let (one, a) = trained(&clients[..1], &start, 8, 10, &batches);
            let (eight, b) = trained(clients, &start, 1, 10, &batches);
            // The first losses come from the same weights and boards. The
            // gradients differ by the order of eight FP32 additions, at most
            // 7 * 2^-24 of the sum of magnitudes, some tens of times the sum.
            assert_eq!(one[0][2..5], eight[0][2..5]);
            assert!((one[0][6] / eight[0][6] - 1.0).abs() < 1e-5);
            // Later the BF16 rounding of a weight may flip on such a bit.
            for (x, y) in one.iter().zip(&eight) {
                assert!((x[2] / y[2] - 1.0).abs() < 1e-2, "{x:?} {y:?}");
            }
            let gap = a.master.iter().zip(&b.master).map(|(x, y)| (x - y).abs());
            println!("largest weight difference {:e}", gap.fold(0.0, f32::max));
        });
    }

    #[test]
    #[ignore = "requires 8 SM80 GPUs and NCCL"]
    fn a_bad_batch_skips_every_gpu() {
        on_cuda(8, |clients| {
            let start = V2Checkpoint::initial(&SMALL, 0).unwrap();
            let layout = V2Layout::new(&SMALL).unwrap();
            let mut batches = (1..=16).map(|seed| boards(16, seed)).collect::<Vec<_>>();
            batches[3].legal_targets[0] = f32::NAN;
            let plan = Plan {
                passes: 1,
                boards: 16,
                schedule: Schedule {
                    warmup: 0,
                    cooldown: 0,
                    total: 256,
                    floor: 1.0,
                },
                muon: 0.25,
                save_every: 100,
            };
            let (mut feed, queues) = Feed::new(8, 1);
            let ends = std::thread::scope(|scope| {
                scope.spawn(move || batches.into_iter().try_for_each(|b| feed.send(b)));
                on_gpus(clients, queues, |rank, d, queue| {
                    let mut state = State::new(d, &layout, rank, start.clone())?;
                    let keep = |_: &mut Dispatch, _: &V2Model<Projection>, _| Ok(());
                    let log = |_: &str| Ok(());
                    run(
                        rank,
                        d,
                        &layout,
                        &mut state,
                        plan,
                        &queue,
                        &keep,
                        &log,
                        &|| 0,
                    )?;
                    assert_eq!((state.step, state.boards), (1, 256));
                    state.read(d, &layout)
                })
            })
            .unwrap();
            // Inexact gradients, and still the same bits on every GPU.
            for end in &ends {
                assert!(bits(end) == bits(&ends[0]), "GPUs differ");
            }
            assert_ne!(ends[0].master[0].to_bits(), start.master[0].to_bits());
        });
    }

    // The same boards per GPU on 1, 4 and 8 GPUs.
    #[test]
    #[ignore = "requires 8 SM80 GPUs and NCCL"]
    fn scaling() {
        on_cuda(8, |clients| {
            let start = V2Checkpoint::initial(&V2Config::main_1024(), 0).unwrap();
            let batches = [boards(1024, 1)];
            let rates = [1usize, 4, 8].map(|ranks| {
                let (rows, _) = trained(&clients[..ranks], &start, 1, 12, &batches);
                // The first two updates compile the kernels.
                let ms = rows[2..].iter().map(|row| row[8]).sum::<f64>() / 10.0;
                let update = rows[2..].iter().map(|row| row[9]).sum::<f64>() / 10.0;
                let rate = (1024 * ranks) as f64 * 1000.0 / ms;
                println!("{ranks} GPUs: {rate:.0} boards/s, {ms:.1} ms, update {update:.1} ms");
                rate / ranks as f64
            });
            for rate in rates {
                assert!(rate >= 0.85 * rates[0], "{rates:?}");
            }
        });
    }
}
