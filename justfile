# The gate: every commit and handoff passes it. Run it inside the worktree's
# own dev shell (`nix develop -c just`).
check:
    cargo fmt --check
    cargo clippy --locked --workspace --all-targets -- -D warnings
    cargo test --locked --workspace
    nixfmt --check flake.nix nix/*.nix
    git diff --check
