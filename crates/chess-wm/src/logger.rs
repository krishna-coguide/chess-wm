use std::fmt::Write;

use log::kv::{Error, Key, Value, VisitSource};
use log::{LevelFilter, Log, Metadata, Record};

/// One line per record on stderr: level, target, message, then each key-value
/// as ` key=value`.
struct StderrLogger;

impl Log for StderrLogger {
    fn enabled(&self, _metadata: &Metadata) -> bool {
        return true;
    }

    fn log(&self, record: &Record) {
        let mut line = Line(format!(
            "{} {} {}",
            record.level(),
            record.target(),
            record.args()
        ));
        record
            .key_values()
            .visit(&mut line)
            .expect("writing to a String does not fail");
        eprintln!("{}", line.0);
    }

    fn flush(&self) {}
}

struct Line(String);

impl VisitSource<'_> for Line {
    fn visit_pair(&mut self, key: Key<'_>, value: Value<'_>) -> Result<(), Error> {
        write!(self.0, " {key}={value}").expect("writing to a String does not fail");
        return Ok(());
    }
}

/// Installs the process's one logger. `log` owns the global (docs/conventions.md C-48).
pub(crate) fn install() {
    log::set_boxed_logger(Box::new(StderrLogger))
        .expect("the logger is installed once, first thing in run");
    log::set_max_level(LevelFilter::Info);
}
