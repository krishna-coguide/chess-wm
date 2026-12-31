use calypso_compute::{RunLimit, V2Grader, V2Knobs, V2Size, V2Start};
use cubecl::client::Client;
use cubecl::device_handle::DeviceHandle;
use cubecl::future::block_on;
use cubecl::{Device, MemoryScope};
use game::v2::PolicyMode;
use std::env;
use std::ffi::OsString;
use std::io::{self, ErrorKind, Write};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const PASS: std::ops::RangeInclusive<u32> = 599..=4096;
const WAIT: Duration = Duration::from_mins(1);
// Ladder defaults: book pairs per rung and Stockfish processes.
const PAIRS: usize = 200;
const POOL: usize = 14;
// RL default opening book, as in the ladder runs.
const BOOK: &str = "8moves_v3.pgn";

fn micros() -> u64 {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    return u64::try_from(now.as_micros()).expect("Unix microseconds fit");
}

fn parse<T: std::str::FromStr>(value: &str) -> Result<T, ErrorKind> {
    return value.parse().map_err(|_| ErrorKind::InvalidInput);
}

// `v2 <data> <rundir> total_boards=N muon=X [gpus=N] [resume=SAVE]
// [size=1024|768|512] [gab=B] [value_weight=X] [policy=visits|minus_one|played]
// [passes=N] [boards=N] [warmup_boards=N] [cooldown_at_boards=N]
// [min_lr_mult=X] [save_every=N] [pool=N] [stride=N] [delete_consumed=B]
// [seed=N] [probe=FILE] [stockfish=PATH]` trains on the first `gpus` CUDA
// devices. The cosine defaults to the last 30% of the boards. A save fixes the
// net, so `resume` takes no size, gab, value weight or policy.
fn run_v2(data: &Path, rundir: &Path, args: &[OsString]) -> io::Result<()> {
    let bad = ErrorKind::InvalidInput;
    let mut gpus = 1;
    let (mut total, mut muon, mut cooldown) = (None, None, None);
    let (mut resume, mut size, mut gab, mut weight, mut policy) = (None, None, None, None, None);
    let (mut probe, mut stockfish) = (None, PathBuf::from("stockfish"));
    let mut knobs = V2Knobs {
        start: V2Start::Resume(PathBuf::new()),
        passes: 1,
        boards: 1024,
        warmup_boards: 1 << 23,
        cooldown_at_boards: 0,
        total_boards: 0,
        min_lr_mult: 0.01,
        muon: 0.0,
        save_every: 2000,
        pool: 5_000_000,
        stride: 2,
        delete_consumed: false,
        seed: 0,
        probe: None,
    };
    for arg in args {
        let (key, value) = arg.to_str().and_then(|a| a.split_once('=')).ok_or(bad)?;
        match key {
            "gpus" => gpus = parse::<usize>(value)?,
            "total_boards" => total = Some(parse::<u64>(value)?),
            "muon" => muon = Some(parse(value)?),
            "resume" => resume = Some(PathBuf::from(value)),
            "size" => size = Some(V2Size::from_str_value(value).ok_or(bad)?),
            "gab" => gab = Some(parse(value)?),
            "value_weight" => weight = Some(parse(value)?),
            "policy" => {
                policy = Some(match value {
                    "visits" => PolicyMode::Visits,
                    "minus_one" => PolicyMode::VisitsMinusOne,
                    "played" => PolicyMode::PlayedOneHot,
                    _ => return Err(bad.into()),
                });
            }
            "passes" => knobs.passes = parse(value)?,
            "boards" => knobs.boards = parse(value)?,
            "warmup_boards" => knobs.warmup_boards = parse(value)?,
            "cooldown_at_boards" => cooldown = Some(parse(value)?),
            "min_lr_mult" => knobs.min_lr_mult = parse(value)?,
            "save_every" => knobs.save_every = parse(value)?,
            "pool" => knobs.pool = parse(value)?,
            "stride" => knobs.stride = parse(value)?,
            "delete_consumed" => knobs.delete_consumed = parse(value)?,
            "probe" => probe = Some(PathBuf::from(value)),
            "stockfish" => stockfish = PathBuf::from(value),
            "seed" => knobs.seed = parse(value)?,
            _ => return Err(bad.into()),
        }
    }
    knobs.total_boards = total.ok_or(bad)?;
    knobs.muon = muon.ok_or(bad)?;
    knobs.cooldown_at_boards =
        cooldown.unwrap_or_else(|| knobs.total_boards.strict_sub(knobs.total_boards / 10 * 3));
    knobs.probe = probe.map(|probe| V2Grader {
        probe,
        stockfish,
        pool: POOL,
    });
    let net = size.is_some() || gab.is_some() || weight.is_some() || policy.is_some();
    knobs.start = match resume {
        Some(_) if net => return Err(bad.into()),
        Some(save) => V2Start::Resume(save),
        None => V2Start::Fresh {
            size: size.unwrap_or(V2Size::Main),
            gab: gab.unwrap_or(false),
            value_weight: weight.unwrap_or(0.5),
            policy: policy.unwrap_or(PolicyMode::Visits),
        },
    };
    let report = on_gpus(gpus, |clients| {
        calypso_compute::read_write_v2(clients, data, rundir, &knobs, micros, |line| {
            eprintln!("{line}");
        })
    })?;
    return writeln!(io::stdout().lock(), "{report}");
}

// Runs `work` on the first `gpus` CUDA devices, then drains and stops them.
fn on_gpus<T>(gpus: usize, work: impl FnOnce(&[Client]) -> io::Result<T>) -> io::Result<T> {
    let devices = (0..gpus)
        .map(|i| Device::cuda(i).map_err(io::Error::other))
        .collect::<io::Result<Vec<_>>>()?;
    // Drop the clients before the shutdown, also on a panic.
    let result = catch_unwind(AssertUnwindSafe(|| {
        let clients = devices.iter().map(Device::client).collect::<Vec<_>>();
        let result = work(&clients);
        let drained = clients
            .iter()
            .try_for_each(|client| block_on(client.sync()).map_err(io::Error::other));
        let result = result?;
        drained?;
        Ok(result)
    }));
    for device in devices {
        DeviceHandle::<Device>::shutdown(cubecl::RuntimeId::strip(device.to_id()));
    }
    return result.unwrap_or_else(|payload| resume_unwind(payload));
}

// `v2-probe <save> <probe> [stockfish]` grades a save on the frozen probe.
fn run_v2_probe(state: &Path, probe: &OsString, stockfish: Option<&OsString>) -> io::Result<()> {
    let grader = V2Grader {
        probe: PathBuf::from(probe),
        stockfish: stockfish.map_or_else(|| PathBuf::from("stockfish"), PathBuf::from),
        pool: POOL,
    };
    let report = on_gpus(1, |clients| {
        calypso_compute::read_v2_probe(&clients[0], state, &grader)
    })?;
    return writeln!(io::stdout().lock(), "{report}");
}

// `v2-uci <save>` plays a save. Only UCI reaches stdout.
fn run_v2_uci(state: &Path) -> io::Result<()> {
    return on_gpus(1, |clients| {
        let mut input = io::stdin().lock();
        let mut output = io::stdout().lock();
        calypso_compute::read_write_v2_uci(&clients[0], state, &mut input, &mut output)
    });
}

fn run(args: &[OsString]) -> io::Result<()> {
    let v2 = match args {
        [cmd, data, rundir, rest @ ..] if cmd == "v2" => {
            Some(run_v2(Path::new(data), Path::new(rundir), rest))
        }
        [cmd, state, probe, stockfish @ ..] if cmd == "v2-probe" && stockfish.len() <= 1 => {
            Some(run_v2_probe(Path::new(state), probe, stockfish.first()))
        }
        [cmd, state] if cmd == "v2-uci" => Some(run_v2_uci(Path::new(state))),
        _ => None,
    };
    if let Some(result) = v2 {
        return result.inspect_err(|error| eprintln!("{error}"));
    }
    // `xl norms <state>...` reads one save at a time on the CPU.
    if let [cmd, action, states @ ..] = args
        && cmd == "xl"
        && action == "norms"
        && !states.is_empty()
    {
        let mut out = io::stdout().lock();
        for state in states {
            writeln!(out, "{}", calypso_compute::read_norms(Path::new(state))?)?;
        }
        return Ok(());
    }
    let bad = ErrorKind::InvalidInput;
    // `leaf-worker <address> token=T [sf=PATH] [pool=N] [hash=MB]` dials an
    // `xl rl` run with `worker_listen` on the CPU; `sf` must be the trainer's
    // Stockfish 19 build and `hash` (default 1) its `sf_hash`, which the wire
    // does not carry. The token is plaintext: reach the trainer through an SSH or SSM
    // tunnel or an allowlisted port, never an open 0.0.0.0.
    if let [cmd, address, rest @ ..] = args
        && cmd == "leaf-worker"
    {
        let (mut token, mut sf, mut pool, mut hash) = (None, Path::new("stockfish"), POOL, 1);
        for arg in rest {
            match arg.to_str().ok_or(bad)?.split_once('=') {
                Some(("token", t)) if token.is_none() && !t.is_empty() => token = Some(t),
                Some(("sf", path)) => sf = Path::new(path),
                Some(("pool", n)) => pool = n.parse().ok().filter(|&n| n > 0).ok_or(bad)?,
                Some(("hash", n)) => hash = n.parse().ok().filter(|&n| n > 0).ok_or(bad)?,
                _ => return Err(bad.into()),
            }
        }
        let address = address.to_str().ok_or(bad)?;
        let Err(error) =
            calypso_compute::serve_leaves(address, token.ok_or(bad)?, sf, pool, hash, |line| {
                eprintln!("{line}");
            });
        return Err(error);
    }
    let uci = args.first().is_some_and(|cmd| cmd == "uci");
    // A trailing number sets the UCI visit depth.
    let depth = args
        .last()
        .filter(|_| uci)
        .and_then(|arg| arg.to_str()?.parse::<usize>().ok());
    let args = &args[..args.len().strict_sub(usize::from(depth.is_some()))];
    let count = |n: &OsString| n.to_str()?.parse::<usize>().ok().filter(|&n| n > 0);
    // `xl legal <state> <games.uci> <depth> <games>`
    let legal = match args {
        [cmd, action, _, _, depth, games] if cmd == "xl" && action == "legal" => {
            Some((count(depth).ok_or(bad)?, count(games).ok_or(bad)?))
        }
        _ => None,
    };
    // `xl heldout <state> <run.list> <data> <visits> [games]`
    let heldout = match args {
        [cmd, action, _, _, data, visits, games @ ..]
            if cmd == "xl" && action == "heldout" && games.len() <= 1 =>
        {
            let games = games.first().map(|n| count(n).ok_or(bad)).transpose()?;
            Some((Path::new(data), count(visits).ok_or(bad)?, games))
        }
        _ => None,
    };
    let weight = |w: &str| w.parse::<u32>().map_err(|_| bad);
    let depths_of = move |list: &str| list.split(',').map(weight).collect::<Result<_, _>>();
    // `xl selfplay <state> <games> <plies> [depths=a,b,c,d] [omega=W] [tau=T] [seed=S]`
    let selfplay = match args {
        [cmd, action, _, games, plies, rest @ ..]
            if cmd == "xl" && action == "selfplay" && rest.len() <= 4 =>
        {
            let (mut depths, mut omega, mut tau, mut seed) = (None, None, None, None);
            for arg in rest {
                let text = arg.to_str().ok_or(bad)?;
                match text.split_once('=') {
                    Some(("depths", list)) if depths.is_none() => depths = Some(depths_of(list)?),
                    Some(("omega", w)) if omega.is_none() => {
                        omega = Some(w.parse::<f32>().map_err(|_| bad)?);
                    }
                    Some(("tau", t)) if tau.is_none() => {
                        tau = Some(t.parse::<f64>().map_err(|_| bad)?);
                    }
                    Some(("seed", s)) if seed.is_none() => {
                        seed = Some(s.parse::<u64>().map_err(|_| bad)?);
                    }
                    _ => return Err(bad.into()),
                }
            }
            let plies = plies.to_str().and_then(|p| p.parse::<u32>().ok());
            Some((
                count(games).ok_or(bad)?,
                plies.filter(|&p| p > 0).ok_or(bad)?,
                depths,
                omega.unwrap_or(0.0),
                tau.unwrap_or(1.0),
                seed.unwrap_or(0),
            ))
        }
        _ => None,
    };
    // `xl ladder <state> <book> [pairs] variant=V nodes=a,b,.. [depth=D] [omega=W] [sf=PATH] [pool=N] [seed=S]`
    let ladder = match args {
        [cmd, action, _, _, rest @ ..] if cmd == "xl" && action == "ladder" => {
            let (mut pairs, mut variant, mut nodes, mut depth) = (None, None, None, None);
            let (mut omega, mut sf, mut pool, mut seed) = (None, None, None, None);
            let positive = |n: &str| n.parse::<u64>().ok().filter(|&n| n > 0).ok_or(bad);
            for arg in rest {
                let text = arg.to_str().ok_or(bad)?;
                match text.split_once('=') {
                    None if pairs.is_none() => pairs = Some(count(arg).ok_or(bad)?),
                    Some(("variant", v)) if variant.is_none() => {
                        variant = Some(calypso_compute::Variant::from_str_value(v).ok_or(bad)?);
                    }
                    Some(("nodes", list)) if nodes.is_none() => {
                        nodes = Some(
                            list.split(',')
                                .map(positive)
                                .collect::<Result<Vec<_>, _>>()?,
                        );
                    }
                    Some(("depth", d)) if depth.is_none() => {
                        depth = Some(d.parse::<usize>().map_err(|_| bad)?);
                    }
                    Some(("omega", w)) if omega.is_none() => {
                        omega = Some(w.parse::<f32>().map_err(|_| bad)?);
                    }
                    Some(("sf", path)) if sf.is_none() => sf = Some(Path::new(path)),
                    Some(("pool", n)) if pool.is_none() => {
                        pool = Some(n.parse::<usize>().map_err(|_| bad)?);
                    }
                    Some(("seed", s)) if seed.is_none() => {
                        seed = Some(s.parse::<u64>().map_err(|_| bad)?);
                    }
                    _ => return Err(bad.into()),
                }
            }
            Some((
                pairs.unwrap_or(PAIRS),
                variant.ok_or(bad)?,
                nodes.ok_or(bad)?,
                depth,
                omega.unwrap_or(0.0),
                sf.unwrap_or(Path::new("stockfish")),
                pool.unwrap_or(POOL),
                seed,
            ))
        }
        _ => None,
    };
    // `xl probe <state> <probe_file> [sf=PATH] [hash=MB] [pool=N]`
    let probe = match args {
        [cmd, action, _, _, rest @ ..] if cmd == "xl" && action == "probe" => {
            let (mut sf, mut hash, mut pool) = (None, None, None);
            for arg in rest {
                match arg.to_str().ok_or(bad)?.split_once('=') {
                    Some(("sf", path)) if sf.is_none() => sf = Some(Path::new(path)),
                    Some(("hash", n)) if hash.is_none() => hash = Some(parse(n)?),
                    Some(("pool", n)) if pool.is_none() => pool = Some(parse(n)?),
                    _ => return Err(bad.into()),
                }
            }
            Some((
                sf.unwrap_or(Path::new("stockfish")),
                hash.unwrap_or(1),
                pool.unwrap_or(POOL),
            ))
        }
        _ => None,
    };
    // `xl rl <state> <rundir> [anchor=PATH] [reset_momentum=B] [max_updates=N] [book=PATH] [book_skip=N] [probe=PATH] [games=B] [rows=N] [pass=N] [leaf=L] [tree_ply=2|4] [hard_ply4_frac=F] [k=N] [eta=X] [prior_weight=X] [play_tau=X] [play_target=B] [hard_target=B] [q_listwise=B] [off_eps=X] [margin=X] [oracle_nodes=N] [multipv=N] [multipv_alpha=X] [multipv_eps=X] [multipv_tau=X] [multipv_hard=B] [async_label=B] [min_kl=X] [keep_decided=F] [reversal_reweight=B] [pg_weight=X] [kl_beta=X] [mult=X] [lg_after=N] [sf_share=F] [sf_nodes=a,b,..] [sf=PATH] [sf_hash=MB] [pool=N] [worker_listen=ADDR worker_token=T] [save_every=N] [replay=N] [seed=S]`
    let rl = match args {
        [cmd, action, _, _, rest @ ..] if cmd == "xl" && action == "rl" => {
            let mut knobs = calypso_compute::RlKnobs {
                reset_momentum: true,
                max_updates: 0,
                games: 2048,
                rows: 8192,
                pass: 768,
                leaf: calypso_compute::Leaf::NnueDepth1,
                tree_ply: 2,
                hard_ply4_frac: 0.0,
                k: 4,
                eta: 10.0,
                prior_weight: 1.0,
                play_tau: 1.0,
                play_target: false,
                hard_target: false,
                q_listwise: false,
                off_eps: 0.05,
                margin: 0.0,
                oracle_nodes: 0,
                multipv: 0,
                multipv_alpha: 0.5,
                multipv_eps: 0.05,
                multipv_tau: 25.0,
                multipv_hard: false,
                async_label: false,
                min_kl: 0.01,
                keep_decided: 0.2,
                reversal_reweight: true,
                pg_weight: 0.15,
                kl_beta: 0.01,
                mult: 0.10,
                lg_after: 200,
                sf_share: 0.15,
                sf_nodes: vec![60, 120, 250],
                sf_hash: 1,
                pool: POOL,
                worker: None,
                save_every: 25,
                replay: 1,
                book_skip: 0,
                seed: 0,
            };
            let (mut anchor, mut book, mut sf) = (None, Path::new(BOOK), Path::new("stockfish"));
            let mut probe = None;
            let (mut listen, mut token) = (None, None);
            for arg in rest {
                let text = arg.to_str().ok_or(bad)?;
                let (key, value) = text.split_once('=').ok_or(bad)?;
                match key {
                    "anchor" => anchor = Some(Path::new(value)),
                    "reset_momentum" => knobs.reset_momentum = parse(value)?,
                    "max_updates" => knobs.max_updates = parse(value)?,
                    "book" => book = Path::new(value),
                    "book_skip" => knobs.book_skip = parse(value)?,
                    "probe" => probe = Some(Path::new(value)),
                    "games" => knobs.games = parse(value)?,
                    "rows" => knobs.rows = parse(value)?,
                    "pass" => knobs.pass = parse(value)?,
                    "leaf" => {
                        knobs.leaf = calypso_compute::Leaf::from_str_value(value).ok_or(bad)?;
                    }
                    "tree_ply" => knobs.tree_ply = parse(value)?,
                    "hard_ply4_frac" => knobs.hard_ply4_frac = parse(value)?,
                    "k" => knobs.k = parse(value)?,
                    "eta" => knobs.eta = parse(value)?,
                    "prior_weight" => knobs.prior_weight = parse(value)?,
                    "play_tau" => knobs.play_tau = parse(value)?,
                    "play_target" => knobs.play_target = parse(value)?,
                    "hard_target" => knobs.hard_target = parse(value)?,
                    "q_listwise" => knobs.q_listwise = parse(value)?,
                    "off_eps" => knobs.off_eps = parse(value)?,
                    "margin" => knobs.margin = parse(value)?,
                    "oracle_nodes" => knobs.oracle_nodes = parse(value)?,
                    "multipv" => knobs.multipv = parse(value)?,
                    "multipv_alpha" => knobs.multipv_alpha = parse(value)?,
                    "multipv_eps" => knobs.multipv_eps = parse(value)?,
                    "multipv_tau" => knobs.multipv_tau = parse(value)?,
                    "multipv_hard" => knobs.multipv_hard = parse(value)?,
                    "async_label" => knobs.async_label = parse(value)?,
                    "min_kl" => knobs.min_kl = parse(value)?,
                    "keep_decided" => knobs.keep_decided = parse(value)?,
                    "reversal_reweight" => knobs.reversal_reweight = parse(value)?,
                    "pg_weight" => knobs.pg_weight = parse(value)?,
                    "kl_beta" => knobs.kl_beta = parse(value)?,
                    "mult" => knobs.mult = parse(value)?,
                    "lg_after" => knobs.lg_after = parse(value)?,
                    "sf_share" => knobs.sf_share = parse(value)?,
                    "sf_nodes" => {
                        knobs.sf_nodes = value.split(',').map(parse).collect::<Result<_, _>>()?;
                    }
                    "sf" => sf = Path::new(value),
                    "sf_hash" => knobs.sf_hash = parse(value)?,
                    "pool" => knobs.pool = parse(value)?,
                    "worker_listen" => listen = Some(String::from(value)),
                    "worker_token" => token = Some(String::from(value)),
                    "save_every" => knobs.save_every = parse(value)?,
                    "replay" => knobs.replay = parse(value)?,
                    "seed" => knobs.seed = parse(value)?,
                    _ => return Err(bad.into()),
                }
            }
            knobs.worker = match (listen, token) {
                (None, None) => None,
                (Some(listen), Some(token)) => Some((listen, token)),
                _ => return Err(bad.into()),
            };
            Some((knobs, anchor, book, probe, sf))
        }
        _ => None,
    };
    let seeded = OsString::new();
    let (sample, reserved, prior, xl) = match args {
        [_, _, state, games, ..] if legal.is_some() => (state, Some(games), None, None),
        [_, _, state, list, ..] if heldout.is_some() => (state, Some(list), None, None),
        [_, _, state, ..] if selfplay.is_some() => (state, None, None, None),
        [_, _, state, book, ..] if ladder.is_some() => (state, Some(book), None, None),
        [_, _, state, rundir, ..] if rl.is_some() => (state, Some(rundir), None, None),
        [_, _, state, file, ..] if probe.is_some() => (state, Some(file), None, None),
        [_, state @ ..] if uci && state.len() <= 1 => {
            (state.first().unwrap_or(&seeded), None, None, None)
        }
        [cmd, path] if cmd == "score" => (path, None, None, None),
        [cmd, path, reserved] if cmd == "start" => (path, Some(reserved), None, None),
        [cmd, path, reserved, prior] if cmd == "resume" => {
            (path, Some(reserved), Some(prior), None)
        }
        [cmd, action, path, data, rate, pass, update, rest @ ..]
            if cmd == "xl" && action == "run" && rest.len() <= 8 =>
        {
            let number = |s: &str| s.parse::<u32>().ok().filter(|&n| n > 0).ok_or(bad);
            let rate = rate.to_str().ok_or(bad)?.parse::<f64>().map_err(|_| bad)?;
            let roots = number(pass.to_str().ok_or(bad)?)?;
            let moves = number(update.to_str().ok_or(bad)?)?;
            let mut stop = RunLimit::Open;
            let mut depths = None;
            let mut pools = None;
            let mut qkclip = None;
            let mut skipnorm = None;
            let mut sphere = false;
            let mut alldepths = None;
            let mut env_file = None;
            // `S<k>:<weight>`
            let pool = move |p: &str| {
                let (stage, w) = p.split_once(':').ok_or(bad)?;
                let k = stage.strip_prefix('S').and_then(|k| k.parse::<u64>().ok());
                let k = k.filter(|k| format!("S{k}") == stage).ok_or(bad)?;
                Ok::<_, ErrorKind>((k, weight(w)?))
            };
            let pools_of = move |list: &str| list.split(',').map(pool).collect::<Result<_, _>>();
            let cap = move |tau: &str| {
                let tau = tau.parse::<f32>().ok();
                tau.filter(|t| t.is_finite() && *t > 0.0).ok_or(bad)
            };
            for arg in rest {
                let text = arg.to_str().ok_or(bad)?;
                let open = matches!(stop, RunLimit::Open);
                match text.split_once('=') {
                    Some(("depths", weights)) if depths.is_none() => {
                        depths = Some(depths_of(weights)?);
                    }
                    Some(("pools", list)) if pools.is_none() => pools = Some(pools_of(list)?),
                    Some(("qkclip", tau)) if qkclip.is_none() => qkclip = Some(cap(tau)?),
                    Some(("skipnorm", n)) if skipnorm.is_none() => skipnorm = Some(cap(n)?),
                    Some(("sphere", "on")) if !sphere => sphere = true,
                    Some(("alldepths", weights)) if alldepths.is_none() => {
                        alldepths = Some(depths_of(weights)?);
                    }
                    Some(("env", file)) if env_file.is_none() => env_file = Some(file),
                    Some(("decay", d)) if open => stop = RunLimit::Decay(number(d)?),
                    None if open => stop = RunLimit::Stop(number(text)?),
                    _ => return Err(bad.into()),
                }
            }
            if !PASS.contains(&roots)
                || roots > moves
                || !rate.is_finite()
                || rate <= 0.0
                || path.is_empty()
                || data.is_empty()
            {
                return Err(bad.into());
            }
            // The service env file's DEPTHS=, POOLS=, QKCLIP=, SKIPNORM=, SPHERE=
            // and ALLDEPTHS= lines, read at each save.
            let reread = move || {
                let text = std::fs::read_to_string(env_file?).unwrap_or_default();
                // The last line wins, as in systemd's EnvironmentFile.
                let value = |name| text.lines().rev().find_map(|line| line.strip_prefix(name));
                Some((
                    value("DEPTHS=").and_then(|w| depths_of(w).ok()),
                    value("POOLS=").and_then(|p| pools_of(p).ok()),
                    value("QKCLIP=").map(cap).transpose(),
                    value("SKIPNORM=").map(cap).transpose(),
                    match value("SPHERE=") {
                        None => Ok(false),
                        Some("on") => Ok(true),
                        Some(_) => Err(bad),
                    },
                    value("ALLDEPTHS=").map(depths_of).transpose(),
                ))
            };
            (
                path,
                Some(data),
                None,
                Some((
                    rate, roots, moves, stop, depths, pools, qkclip, skipnorm, sphere, alldepths,
                    reread,
                )),
            )
        }
        _ => return Err(bad.into()),
    };
    let sample = Path::new(sample);
    let reserved = reserved.map(Path::new);
    let prior = prior.map(Path::new);
    let device = Device::cuda(0).map_err(io::Error::other)?;
    let raw = cubecl::RuntimeId::strip(device.to_id());
    // Initialization can start the runner. Drop all clients before shutdown,
    // including on a panic during initialization or the final drain.
    let result = catch_unwind(|| {
        let client = device.client();
        let work = catch_unwind(AssertUnwindSafe(|| {
            if client.service_id().device != raw {
                return Err(ErrorKind::InvalidData.into());
            }
            let identity = &client.properties().identity;
            let pci = identity
                .physical
                .as_ref()
                .and_then(|card| card.pci_address)
                .ok_or(ErrorKind::Unsupported)?;
            eprintln!("CUDA device 0: {pci}");
            let memory = |phase| {
                // Only at phases, not after each update or move: freeing the slack
                // made the next one regrow the pool. CubeCL reclaims and retries by
                // itself when an allocation fails.
                if phase {
                    let usage = client.memory_report(MemoryScope::CurrentStream).usage();
                    let (used, reserved) = (usage.in_use_bytes, usage.reserved_bytes);
                    eprintln!("CUDA bytes: in_use={used} reserved={reserved}");
                    client.memory_cleanup().map_err(io::Error::other)?;
                }
                Ok(())
            };
            if uci {
                // Only UCI reaches stdout; an empty path plays seed-zero weights.
                let state = (!sample.as_os_str().is_empty()).then_some(sample);
                let mut input = io::stdin().lock();
                let mut output = io::stdout().lock();
                calypso_compute::read_write_uci(
                    &client,
                    state,
                    depth,
                    &mut input,
                    &mut output,
                    memory,
                )?;
                return Ok(String::new());
            }
            if let Some((depth, games)) = legal {
                return calypso_compute::read_legal(
                    &client,
                    sample,
                    reserved.expect("game file"),
                    depth,
                    games,
                    memory,
                );
            }
            if let Some((games, plies, depths, omega, tau, seed)) = selfplay {
                return calypso_compute::read_write_selfplay(
                    &client,
                    sample,
                    games,
                    plies,
                    depths,
                    omega,
                    tau,
                    seed,
                    micros,
                    memory,
                    |line| eprintln!("{line}"),
                );
            }
            if let Some((pairs, variant, nodes, depth, omega, sf, pool, seed)) = ladder {
                return calypso_compute::read_write_ladder(
                    &client,
                    sample,
                    reserved.expect("book"),
                    pairs,
                    variant,
                    &nodes,
                    depth,
                    omega,
                    sf,
                    pool,
                    seed,
                    micros,
                    memory,
                    |line| eprintln!("{line}"),
                );
            }
            if let Some((knobs, anchor, book, probe, sf)) = rl {
                return calypso_compute::read_write_rl(
                    &client,
                    sample,
                    anchor.unwrap_or(sample),
                    reserved.expect("run directory"),
                    book,
                    probe,
                    sf,
                    &knobs,
                    micros,
                    memory,
                    |line| eprintln!("{line}"),
                );
            }
            if let Some((sf, hash, pool)) = probe {
                return calypso_compute::read_probe(
                    &client,
                    sample,
                    reserved.expect("probe file"),
                    sf,
                    hash,
                    pool,
                    memory,
                    |line| eprintln!("{line}"),
                );
            }
            if let Some((data, visits, games)) = heldout {
                return calypso_compute::read_heldout(
                    &client,
                    sample,
                    reserved.expect("run list"),
                    data,
                    visits,
                    games,
                    memory,
                );
            }
            if let Some((
                rate,
                roots,
                moves,
                stop,
                depths,
                pools,
                qkclip,
                skipnorm,
                sphere,
                alldepths,
                reread,
            )) = xl
            {
                return calypso_compute::read_write_run(
                    &client,
                    sample,
                    reserved.expect("XL data"),
                    rate,
                    roots,
                    moves,
                    stop,
                    depths,
                    pools,
                    qkclip,
                    skipnorm,
                    sphere,
                    alldepths,
                    || {
                        let now = SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .unwrap_or_default();
                        u64::try_from(now.as_millis()).expect("Unix milliseconds fit")
                    },
                    || std::thread::sleep(WAIT),
                    reread,
                    memory,
                    |line| eprintln!("{line}"),
                );
            }
            if let Some(validation) = reserved {
                return calypso_compute::read_write_training(
                    &client, sample, validation, prior, memory,
                );
            }
            let (decisions, total, mean) = calypso_compute::read_score(&client, sample, memory)?;
            Ok(format!(
                "decisions={decisions} total_nats={total} mean_nats={mean}"
            ))
        }));
        // Never reuse failed state. A buffer error can precede the fence.
        let drain = block_on(client.sync()).map_err(io::Error::other);
        let report = work.unwrap_or_else(|payload| resume_unwind(payload));
        drain?;
        report
    });
    DeviceHandle::<Device>::shutdown(raw);
    let report = result.unwrap_or_else(|payload| resume_unwind(payload))?;
    eprintln!("CUDA stream drained; shutdown returned");
    if uci {
        return Ok(());
    }
    return writeln!(io::stdout().lock(), "{report}");
}

fn main() -> ExitCode {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    if let Err(error) = run(&args) {
        eprintln!("train failed: {}", error.kind());
        if args.first().is_some_and(|cmd| cmd == "xl")
            && matches!(
                error.kind(),
                ErrorKind::InvalidData | ErrorKind::InvalidInput | ErrorKind::StorageFull
            )
        {
            return ExitCode::from(65);
        }
        return ExitCode::FAILURE;
    }
    return ExitCode::SUCCESS;
}
