//! The composition root. `run` installs the logger and runs until a stop
//! signal. Each subsystem adds its `InstanceState` slot and its owned tasks
//! here as it lands (docs/conventions.md §2, §15.2).

mod lifecycle;
mod logger;

pub async fn run() {
    logger::install();
    log::info!(event = "started", version = env!("CARGO_PKG_VERSION"); "chess-wm started");
    lifecycle::wait_for_stop().await;
    log::info!(event = "stopped"; "chess-wm stopped");
}
