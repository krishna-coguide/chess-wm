//! Replay every standard position, rejecting any mismatch with the legal mask.

use game::v2::PolicyMode;
use game_records::lc0::{ReadConfig, read_shards};
use std::collections::HashSet;
use std::path::Path;
use std::process::ExitCode;
use std::{env, io};

fn main() -> ExitCode {
    let mut args = env::args_os().skip(1);
    let (Some(dir), None) = (args.next(), args.next()) else {
        eprintln!("usage: check_lc0 DIRECTORY");
        return ExitCode::FAILURE;
    };
    let config = ReadConfig {
        stride: 1,
        mode: PolicyMode::Visits,
        seed: 0,
        delete_consumed: false,
    };
    let mut bad = HashSet::new();
    let reject = |path: &Path, error: &io::Error| eprintln!("{}: {error}", path.display());
    match read_shards(Path::new(&dir), config, &mut bad, |_| Ok(()), reject) {
        Ok(stats) => {
            println!("{stats:?}");
            if stats.checked > 0 && stats.invalid == 0 && bad.is_empty() {
                return ExitCode::SUCCESS;
            }
        }
        Err(error) => eprintln!("Lc0 verification failed: {error}"),
    }
    return ExitCode::FAILURE;
}
