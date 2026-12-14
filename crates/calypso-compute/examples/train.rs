use cubecl::Device;
use cubecl::device_handle::DeviceHandle;
use cubecl::future::block_on;
use std::env;
use std::io::{self, ErrorKind, Write};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::path::Path;
use std::process::ExitCode;

fn run(sample: &Path) -> io::Result<()> {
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
            calypso_compute::read_score(&client, sample)
        }));
        // Never reuse failed state. A buffer error can precede the fence.
        let drain = block_on(client.sync()).map_err(io::Error::other);
        let score = work.unwrap_or_else(|payload| resume_unwind(payload));
        drain?;
        score
    });
    DeviceHandle::<Device>::shutdown(raw);
    let (decisions, total, mean) = result.unwrap_or_else(|payload| resume_unwind(payload))?;
    eprintln!("CUDA stream drained; shutdown returned");
    return writeln!(
        io::stdout().lock(),
        "decisions={decisions} total_nats={total} mean_nats={mean}"
    );
}

fn main() -> ExitCode {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let mut args = env::args_os().skip(1);
    let result = match (args.next(), args.next(), args.next()) {
        (Some(command), Some(path), None) if command == "score" => run(Path::new(&path)),
        _ => Err(ErrorKind::InvalidInput.into()),
    };
    if let Err(error) = result {
        eprintln!("score failed: {}", error.kind());
        return ExitCode::FAILURE;
    }
    return ExitCode::SUCCESS;
}
