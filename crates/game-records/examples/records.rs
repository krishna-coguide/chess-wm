use std::env;
use std::io::{self, ErrorKind};
use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut args = env::args_os().skip(1);
    let result = match (args.next(), args.next()) {
        (Some(command), None) if command == "check" => {
            game_records::read_sets(Path::new("."), &mut io::stdout().lock())
        }
        _ => Err(ErrorKind::InvalidInput.into()),
    };
    if let Err(error) = result {
        eprintln!("record check failed: {}", error.kind());
        return ExitCode::FAILURE;
    }
    return ExitCode::SUCCESS;
}
