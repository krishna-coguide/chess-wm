use std::env;
use std::io::{self, ErrorKind};
use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut args = env::args_os().skip(1);
    let result = match (args.next(), args.next(), args.next(), args.next()) {
        (Some(command), None, None, None) if command == "check" => {
            game_records::read_sets(Path::new("."), &mut io::stdout().lock())
        }
        (Some(command), Some(form), Some(seen), cut)
            if command == "prepare"
                && cut.as_ref().is_none_or(|value| value == "10")
                && args.next().is_none()
                && let Some(form) = game_records::Form::ALL
                    .into_iter()
                    .find(|f| form == f.as_str()) =>
        {
            game_records::read_write_games(
                &mut io::stdin().lock(),
                form,
                Path::new(&seen),
                cut.is_some(),
                Path::new("."),
                &mut io::stdout().lock(),
            )
        }
        _ => Err(ErrorKind::InvalidInput.into()),
    };
    if let Err(error) = result {
        eprintln!("record operation failed: {}", error.kind());
        return ExitCode::FAILURE;
    }
    return ExitCode::SUCCESS;
}
