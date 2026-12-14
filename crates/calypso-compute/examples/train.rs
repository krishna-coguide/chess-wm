use cubecl::Device;
use cubecl::device_handle::DeviceHandle;
use cubecl::future::block_on;
use std::env;
use std::io::{self, ErrorKind, Write};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::path::Path;
use std::process::ExitCode;

fn run(sample: &Path, reserved: Option<&Path>, prior: Option<&Path>) -> io::Result<()> {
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
            if let Some(validation) = reserved {
                return calypso_compute::read_write_training(&client, sample, validation, prior);
            }
            let (decisions, total, mean) = calypso_compute::read_score(&client, sample)?;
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
    return writeln!(io::stdout().lock(), "{report}");
}

fn main() -> ExitCode {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let mut args = env::args_os().skip(1);
    let result = match (
        args.next(),
        args.next(),
        args.next(),
        args.next(),
        args.next(),
    ) {
        (Some(command), Some(path), None, None, None) if command == "score" => {
            run(Path::new(&path), None, None)
        }
        (Some(command), Some(path), Some(reserved), None, None) if command == "start" => {
            run(Path::new(&path), Some(Path::new(&reserved)), None)
        }
        (Some(command), Some(path), Some(reserved), Some(prior), None) if command == "resume" => {
            run(
                Path::new(&path),
                Some(Path::new(&reserved)),
                Some(Path::new(&prior)),
            )
        }
        _ => Err(ErrorKind::InvalidInput.into()),
    };
    if let Err(error) = result {
        eprintln!("train failed: {}", error.kind());
        return ExitCode::FAILURE;
    }
    return ExitCode::SUCCESS;
}
