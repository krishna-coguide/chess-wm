use tokio::signal::unix::{SignalKind, signal};

/// Returns at the first SIGTERM or SIGINT. Stopping and joining the owned
/// tasks (docs/conventions.md §15.2) follows it here once the first task lands.
pub(crate) async fn wait_for_stop() {
    let mut terminate =
        signal(SignalKind::terminate()).expect("the runtime installs a SIGTERM handler");
    let mut interrupt =
        signal(SignalKind::interrupt()).expect("the runtime installs a SIGINT handler");
    let signal_name = tokio::select! {
        _ = terminate.recv() => "SIGTERM",
        _ = interrupt.recv() => "SIGINT",
    };
    log::info!(event = "stop_signal", signal = signal_name; "stop signal received");
}
