use calypso_compute::RunLimit;
use cubecl::device_handle::DeviceHandle;
use cubecl::future::block_on;
use cubecl::{Device, MemoryScope};
use std::env;
use std::ffi::OsString;
use std::io::{self, ErrorKind, Write};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const PASS: std::ops::RangeInclusive<u32> = 599..=4096;
const WAIT: Duration = Duration::from_mins(1);

fn run(args: &[OsString]) -> io::Result<()> {
    let bad = ErrorKind::InvalidInput;
    let uci = args.first().is_some_and(|cmd| cmd == "uci");
    let seeded = OsString::new();
    let (sample, reserved, prior, xl) = match args {
        [_, state @ ..] if uci && state.len() <= 1 => {
            (state.first().unwrap_or(&seeded), None, None, None)
        }
        [cmd, path] if cmd == "score" => (path, None, None, None),
        [cmd, path, reserved] if cmd == "start" => (path, Some(reserved), None, None),
        [cmd, path, reserved, prior] if cmd == "resume" => {
            (path, Some(reserved), Some(prior), None)
        }
        [cmd, action, path, data, rate, pass, update, rest @ ..]
            if cmd == "xl" && action == "run" && rest.len() <= 1 =>
        {
            let number = |s: &str| s.parse::<u32>().ok().filter(|&n| n > 0).ok_or(bad);
            let rate = rate.to_str().ok_or(bad)?.parse::<f64>().map_err(|_| bad)?;
            let roots = number(pass.to_str().ok_or(bad)?)?;
            let moves = number(update.to_str().ok_or(bad)?)?;
            let stop = if let Some(arg) = rest.first() {
                let text = arg.to_str().ok_or(bad)?;
                match text.strip_prefix("decay=") {
                    Some(d) => RunLimit::Decay(number(d)?),
                    None => RunLimit::Stop(number(text)?),
                }
            } else {
                RunLimit::Open
            };
            if !PASS.contains(&roots)
                || roots > moves
                || !rate.is_finite()
                || rate <= 0.0
                || path.is_empty()
                || data.is_empty()
            {
                return Err(bad.into());
            }
            (path, Some(data), None, Some((rate, roots, moves, stop)))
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
                let usage = client.memory_report(MemoryScope::CurrentStream).usage();
                let used = usage.in_use_bytes;
                let reserved = usage.reserved_bytes;
                if phase {
                    eprintln!("CUDA bytes: in_use={used} reserved={reserved}");
                }
                if phase || reserved > used.strict_add(used / 10) {
                    client.memory_cleanup().map_err(io::Error::other)?;
                }
                Ok(())
            };
            if uci {
                // Only UCI reaches stdout; an empty path plays seed-zero weights.
                let state = (!sample.as_os_str().is_empty()).then_some(sample);
                let mut input = io::stdin().lock();
                let mut output = io::stdout().lock();
                calypso_compute::read_write_uci(&client, state, &mut input, &mut output, memory)?;
                return Ok(String::new());
            }
            if let Some((rate, roots, moves, stop)) = xl {
                return calypso_compute::read_write_run(
                    &client,
                    sample,
                    reserved.expect("XL data"),
                    rate,
                    roots,
                    moves,
                    stop,
                    || {
                        let now = SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .unwrap_or_default();
                        u64::try_from(now.as_millis()).expect("Unix milliseconds fit")
                    },
                    || std::thread::sleep(WAIT),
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
