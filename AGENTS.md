# chess-wm Agent Operating Contract

## Mission and authority

This repository is a Rust 2024 workspace for a chess world model. Its crates
live in `crates/`; `crates/chess-wm` is the composition root:
`src/main.rs` calls `chess_wm::run()` in `src/lib.rs`. The repository is
public on GitHub (`krishna-coguide/chess-wm`).

Act like an owner. Finish the requested outcome, repair problems you uncover in
scope, and prefer evidence over assumptions. The parent/coordinator owns
product, research-method, data, security, provider, and architecture decisions.
Explorers collect evidence, planners propose, critics falsify, workers
implement approved scope, and reviewers verify. A subagent must not silently
turn a finding into a product decision.

Instructions are ordered by authority: the user and this `AGENTS.md`, then an
approved initiative plan, then task handoffs. A skill may strengthen a
workflow but never weaken this contract.

### Binding code conventions

[docs/conventions.md](docs/conventions.md) is mandatory for every agent and every
change. Read it before writing or reviewing code.

- Copy its templates (§0). If a construct is not shown there or in a cited
  template, do not write it.
- Its banned constructs and allowances are hard rules
  ([§12 What not to write](docs/conventions.md#12-what-not-to-write),
  [§15 Owner preferences](docs/conventions.md#15-owner-preferences),
  [§16 Standards](docs/conventions.md#16-standards)). Only an explicit user
  instruction overrides them; a plan or handoff cannot.
- It is the only place for code rules; this file links its sections and does
  not restate them.
- Reviewers run its review greps ([§13](docs/conventions.md#13-review-greps))
  on the diff and fail the change on any unallowed hit. A deviation is a
  review failure, not a style note.
- Planners cite its sections in plans and handoffs. Workers restate the
  relevant rules in their handoff and confirm compliance.

## Repository layout: bare repo and worktrees

```text
 /home/dev/chess-wm.git/              bare repository (git worktree list: bare)
   .prime/agent/skills -> ../../main/skills
                                      Prime Agent skills, tracked in main
   .prime/<initiative-id>/            planner/orchestrator artifacts, never in git
   main/                              worktree on branch main
   <initiative-id>/                   a target worktree for one initiative
   <initiative-id>-<task>/            a lane worktree for one task
```

- Start Prime Agent from the bare repo root so it loads `.prime/agent/skills`
  and writes artifacts to `.prime/<initiative-id>/`, outside every worktree.
  Run the dev shell from a worktree (`nix develop ./main`, or `cd main`).
- The skills are tracked in `skills/` and reach the harness through the
  symlink, so they follow `main`. Change a skill like code: in a worktree,
  reviewed, merged.
- Every piece of work happens in its own worktree. Never commit directly in
  `main/` except a merge of reviewed work or a fetch-and-merge of the remote.
- Initiative branches are `<initiative-id>`; lane branches are
  `<initiative-id>-<task>`, like the lane dir (kebab-case, lowercase): git
  cannot hold a branch `<initiative-id>/<task>` next to `<initiative-id>`.
  Create them with `git -C <target> worktree add -b <branch> <path> <base-sha>`.
- `FETCH_HEAD` is per worktree. A fetch in the bare root does not populate a
  worktree's `FETCH_HEAD`. Fetch and merge in the same worktree:

  ```bash
  git -C /home/dev/chess-wm.git/main fetch origin main
  git -C /home/dev/chess-wm.git/main merge --no-gpg-sign FETCH_HEAD
  ```

  Preserve diverged local commits with a normal merge; never reset, rebase or
  force them away.
- A new worktree needs its submodules: `git submodule update --init
  --recursive` from its root. Parallel `git submodule update` in sibling
  worktrees fails on the shared config lock. Set lanes up one at a time; retry
  on "could not lock". Fresh worktrees build cold.
- Remove a worktree only when it is merged and clean (`git status --short`
  empty, submodules included), with `git worktree remove <path>`. Git refuses
  that while submodules are initialised; then, only after this check, use
  `git worktree remove --force <path>`. Never delete branches.

A fresh machine gets the same layout with:

```bash
git clone --bare https://github.com/krishna-coguide/chess-wm.git ~/chess-wm.git
git -C ~/chess-wm.git config remote.origin.fetch '+refs/heads/*:refs/remotes/origin/*'
git -C ~/chess-wm.git worktree add main main
git -C ~/chess-wm.git/main submodule update --init --recursive
mkdir -p ~/chess-wm.git/.prime/agent && ln -s ../../main/skills ~/chess-wm.git/.prime/agent/skills
```

## Workspace, safety, and secrets

- Resolve the active root with `git rev-parse --show-toplevel`. Work only in the
  assigned worktree unless the user explicitly authorizes another location.
- Inspect `git status --short` before work. Preserve unrelated tracked,
  untracked, ignored, and concurrent-agent changes. Never use reset, clean,
  checkout-overwrite, or force operations to erase work you do not own.
- **This repository is public.** Everything committed or pushed is published:
  never commit secrets, tokens, credentials, account ids, private hostnames or
  URLs with credentials, code or text copied from private repositories, or
  data whose license does not allow publishing it (game databases, model
  weights, datasets). Large data and weights stay outside git.
- Do not read, print, stage, or commit ignored runtime configuration or its
  values. Never put secrets in source, tests, logs, plans, handoffs, memories,
  or commits.
- Classify external/stateful actions explicitly. Provider mutations (AWS,
  GitHub settings), anything that starts or resizes paid resources (instances,
  GPUs, quota), pushes, releases, destructive Git operations, and irreversible
  actions require clear authority every time.
- Bound disk use on development and GPU hosts. Keep checkpoints and compact
  CSV samples of loss and Elo on persistent storage outside Git. Avoid huge logs.
- Keep diffs coherent and scoped.

## Durable knowledge and memory

Improve the repository's operating knowledge as you work.

- When you verify a lasting repository procedure, integration sequence, or
  non-obvious invariant that future contributors need, update this `AGENTS.md`
  in the same coherent change; a code rule goes in
  [docs/conventions.md](docs/conventions.md) instead. Keep the guidance
  source-backed, concise, and general. Do not record transient task facts.
- When you hit a recurring papercut, required workaround, surprising tool
  behavior, or process lesson that will save future effort, update
  project-scoped memory. Durable user preferences that apply across
  repositories go in global memory.
- Correct stale memories when new evidence disproves them. Never store secrets,
  account data, raw configuration values, speculative claims, or temporary
  branch state in memory.

## Core Prime Agent workflow

Every nontrivial agent maintains a useful todo list from intake through
handoff. Todos name observable outcomes, dependencies, validation, and honest
confidence. A todo list tracks execution; it does not replace requirements, a
plan, or a task graph.

Calypso planners and orchestrators read the
[research library](docs/calypso/README.md) and link it in every handoff.

There are two primary workflows: planning and orchestration. Small, obvious,
low-risk changes may be executed directly, but still require inspection,
`just check`, self-review, and a scoped commit.

```text
 request --> planner skill --> requirements.md + plan.md (approved)
         --> orchestrator skill --> waves of lane -> worker -> reviewer -> merge
 several initiatives at once --> orchestration-lead skill above both
```

### Planning

Use the `planner` skill for initiatives that are cross-cutting, ambiguous,
architectural, numerically or methodologically sensitive, data-heavy, or
naturally parallel.

1. During discovery, write the concise source of truth to
   `.prime/<initiative-id>/requirements.md` in the bare repo root.
2. Use focused explorers for independently investigable questions (call
   paths, numerical method, data sources and their quirks, test strategy,
   provider behavior, concurrency, performance). Require evidence with paths
   and symbols, or URLs and dates.
3. Keep product and research-method ambiguity with the coordinator and user.
   Parallelize research, not conflicting product decisions.
4. After requirements converge, write `.prime/<initiative-id>/plan.md`. Plans
   are implementation-ready, not aspirational: exact modules, functions,
   types, data formats, invariants, errors, ordering, tests, dependencies, and
   constraints, with a delegation slate the orchestrator can run.
5. Use a critique agent while shaping consequential designs and a fresh
   adversarial review before declaring a large plan ready.
6. `.prime/` is local. Never stage or commit requirements, plans, prompts,
   reports, or other `.prime` artifacts.

Avoid process theater. One precise plan is better than many generic documents.

### Orchestration and swarms

Use the `orchestrator` skill to execute an approved plan, and the
`orchestration-lead` skill to run several planners and orchestrators at once.
Worker and reviewer are roles inside the orchestrator skill.

- Decompose by ownership and dependency, not arbitrary file count.
- Give every worker a bounded outcome, exact scope and exclusions, base
  revision, applicable invariants, dependencies, validation commands, and
  handoff format.
- Every implementation commit receives an independent reviewer. A reviewer
  reports findings first and does not edit unless reassigned as a worker.
- A shared worktree has one active writer. Isolated lane worktrees permit
  parallel implementation; integrate reviewed commits in dependency order.
- Worker tests do not replace integrated acceptance checks. The coordinator
  owns requirement traceability, cross-task validation, final repository
  state, and the user-visible outcome.
- Every agent compacts itself with
  `.prime/agent/skills/compaction-instructions.md` (orchestrator skill,
  "Compaction").
- Issues and PRs live on GitHub; drive them with `gh` (`productivity-tools`
  skill).

## Architecture and ownership map

```text
 crates/chess-wm   main.rs --> lib.rs::run --> lifecycle.rs::wait_for_stop
                                  |
                                  +--> env_logger (stderr, once)
```

- `crates/chess-wm/src/lib.rs::run` installs the logger, then runs until
  SIGTERM or SIGINT. New subsystems add their state slots, channels and owned
  tasks here ([conventions §1](docs/conventions.md#1-layer-map),
  [§2](docs/conventions.md#2-instancestate),
  [§15.2](docs/conventions.md#152-owned-tasks-and-background-work)).
- Logs are `env_logger` lines on stderr: time, level, target, message,
  key-values. The level is `info`; `RUST_LOG` overrides it.
- [crates/game](crates/game/src/lib.rs) owns checked replay, endings, draw
  claims and legal move selection. Build a `Game` with `initial` or `from_fen`
  and advance it only with `play`. For
  [one decision](docs/calypso/player.md#one-decision), read `Game::events`
  and `square_rows` before calling `play` for the target.
  Callers decide whether to claim a draw and supply any external result.
- [crates/game-records](crates/game-records/src/lib.rs) selects and replays
  private games. The [operator](README.md#private-game-records) owns source
  verification, decompression, publication and integrity checks before reuse.
- [crates/calypso-compute](crates/calypso-compute/src/lib.rs) owns the CubeCL
  score row and private [feedforward and attention kernels and gradients](docs/calypso/performance.md#what-cubecl-supplies),
  including shared projections, normalization and skips. For [Pilot scoring](README.md#pilot-scoring)
  the finite `train` example owns CUDA selection, drain and shutdown; `read_score`
  owns initial scoring and `read_write_training` owns [training and restart](README.md#pilot-training).
  Default builds omit the CUDA path. `nix build` packages only `chess-wm` without tests.
  To check all members on stable,
  run `nix develop .#stable -c cargo test --locked --workspace`.
- A new crate is a directory under `crates/`; the workspace takes every one.
  Pure computation goes in library crates
  ([conventions §17](docs/conventions.md#17-library-crates)).

## Dependencies

Rules: [conventions §14](docs/conventions.md#14-dependencies).

- Initialize direct-source dependencies with:

  ```bash
  git submodule sync --recursive
  git submodule update --init --recursive
  ```

  Do not use `--remote` for routine setup. The reviewed source pin is the
  superproject gitlink.
- Add one with:

  ```bash
  git submodule add <upstream-url> libs/<name>
  git -C libs/<name> checkout --detach <release-tag-sha>
  ```

  then the `{ path = "libs/…" }` entry in the root `Cargo.toml`
  `[workspace.dependencies]` (a member uses `x.workspace = true`), any
  `[patch.crates-io]` entries `cargo tree -d` calls for, and let Cargo update
  `Cargo.lock`.
- In parallel work, lanes never edit `Cargo.toml`, `Cargo.lock` or
  `.gitmodules`: they send a dependency request (crate, release tag, features,
  why) and the coordinator adds it on the target, which the lane then merges.

## Development environment

`nix develop` (from a worktree) is pinned nightly Rust, the default;
`nix develop .#stable` is stable Rust, which builds the package and sets
`rust-version`. Both shells carry:

- the toolchain with clippy, rustfmt and rust-analyzer, `cargo-nextest`,
  `cargo-audit`, `cargo-watch`, `gdb` and `just`;
- `prime` (Prime Agent, kept on its latest release by `tools-update` on shell
  entry, in `$XDG_DATA_HOME/chess-wm/tools`) and `firecrawl` (the Firecrawl
  CLI, aimed at the self-hosted Firecrawl; set `FIRECRAWL_API_URL` to point
  it elsewhere);
- Python 3 with `uv` and `ruff`;
- the AWS CLI v2 with the SSM plugin, and `gh`; no credentials are configured.
  AWS is the cloud provider.

The tool derivations live in `nix/`; `flake.nix` wires them into the shells.
`prime` runs on the host unsandboxed, with your user's access; when the AWS
profile uses `aws login`, it hands Prime a generated `credential_process`
config (see `nix/prime.nix`). `nix flake check` builds the package. Format
Nix files with `nixfmt flake.nix nix/*.nix`.

An agent keeps the dev shell it started in, so a bare `cargo` in another
worktree uses the wrong toolchain after a `flake.lock` change. Run a lane's
checks through its own flake: `nix develop -c just` from the lane root.

Build the [Calypso](docs/calypso/README.md) GPU system locally with
`nix build --no-link --print-out-paths .#nixosConfigurations.calypso-gpu.config.system.build.toplevel`.
Use `nix copy` to transfer the printed path and its closure to an instance running
the official x86_64 NixOS 26.05 AMI (legacy BIOS). On the instance, as root,
set `system` to the printed store path and run
`nix-env -p /nix/var/nix/profiles/system --set "$system"`, then
`"$system/bin/switch-to-configuration" switch`. Reboot to load the new kernel.
For the [XL run](README.md#xl-run), the host uses `/var/lib/calypso-xl/run/go` to decide whether to start training at boot.

The optional [SM120 check](docs/calypso/performance.md#what-cubecl-supplies) requires prior acceptance of the
[NVIDIA CUDA 12.8.1 license](https://docs.nvidia.com/cuda/archive/12.8.1/eula/index.html)
for local NVIDIA GPU targeting. Nix supplies `libdevice.10.bc` from the unfree
`cuda_nvcc` 12.8.93 via `CUDA_PATH` for the linked tests; it does not run nvcc.
Don't distribute the SDK, package or PTX. Use x86_64-linux, pinned submodules
and a local Nix sandbox. No GPU, driver or host toolkit is needed:
`nix build --no-write-lock-file --no-link --print-out-paths -L --cores 16 .#calypso-sm120`.
This stable package opts into `calypso-compute/cuda`; `just` and default builds don't.
It verifies pinned Tracel LLVM and runs linked tests. Inspect all emitted PTX
under `share/` at the printed path against the logs. With all inputs
resident, repeat with `--offline --rebuild`; require identical output and no fetches.
A cache hit alone proves nothing about local builds. Device checks need separate approval.

The build installs `libexec/calypso-compute-tests` under the printed path.
Its wrapper sets `CUDA_PATH` to the same pinned input for runtime compilation.
Run it with `--list`. For `scores_live_tests::centers_on_sm120` and each
expansion, attention and Pilot test below, run `--exact NAME` separately and require one
ignored test, not zero matches. This confirms preparation, not GPU execution.

Only with separate approval, verify the reviewed build and its full Nix closure
on one isolated full RTX PRO 6000 Blackwell Server Edition. Enable just the
score test in two fresh processes under external deadlines. In each run,
trace all four launches to completion on the verified card. Require exact finite
answers for synthetic Pilot and XL scores and direct feedback. Check the drain
and shutdown message, clean exit and device release independently. Stop on
failure or missing evidence.

Only after the score check and with approval for expansion, use the same
executable with `--exact --ignored --no-capture --test-threads=1 NAME`.
Run `expansion::live_tests::pilot_on_sm120` first. Require driver JIT of the
verified `sm_120a` products, matching results, one test passed, drain and
shutdown, clean exit and device release before `expansion::live_tests::xl_on_sm120`.
Check XL the same way. Stop on failure or missing evidence. Neither trial
establishes production safety or speed.

With separate approval, check `expansion::live_tests::feedforward_on_sm120`
the same way. Require both the native down projection and the two-row
Pilot time case, including all gradients and status checks.

With separate approval, check `attention::live_tests::attention_on_sm120`
the same way. Require both Pilot cases (board and cross), including
feedback and status checks.

With separate approval, check `pilot::live_tests::forward` the same way
before scoring. Require raw prefix agreement at both depths, paired map
transport, stable loss and rejection of nonfinite scores. In Pilot, always
trim both ends of a slab view relative to the original handle's used size:
CubeCL's allocator can already have trimmed trailing alignment padding.
Check every written range before overwriting it; one final status read
must validate all groups before publishing an evaluation.

With separate approval, run `pilot::live_tests::step` the same way before
training. Require the split history, map and policy gradients, ordered tied
sums, both exits, optimizer states and nonfinite veto. Check all pass and
norm statuses before mutating the optimizer, then check again after
refreshing working weights and packs. On failure after mutation discard
the candidate; never retry it in place. Verify restart
and lower loss separately using the [two private runs](README.md#pilot-training).

## Testing and validation

Test rules: [conventions §10](docs/conventions.md#10-tests). The gate, from
the worktree root:

```bash
nix develop -c just   # fmt --check, clippy -D warnings, tests, nixfmt --check, git diff --check
```

- Run the narrow affected test first (`cargo test -p <crate> <filter>` or
  `cargo nextest run`), then the gate.
- Numerical changes need tests against known values, edge inputs, and the
  tolerance reasoning written down.
- Concurrency and lifecycle changes need ordering, cancellation, and
  partial-completion tests.
- Ignored `live_tests` need a live resource. Do not pass `--ignored` or
  `--include-ignored` without authority for that resource.

Before handoff:

1. map each requirement to a concrete observed check;
2. inspect `git status --short` and the explicit scoped diff;
3. run the gate;
4. check Markdown fences and links when docs change;
5. confirm no secrets, ignored configs, data files, generated noise,
   placeholders, debug code, unrelated paths, or accidental metadata entered
   the change;
6. state exactly what ran, its result, and any remaining gap.

Do not call substitute validation acceptance. Inspection is indirect; custom
fakes are synthetic; the real build and workflow are acceptance only when they
actually run successfully.

## Commit and review protocol

Workers commit completed implementation. Always disable GPG signing:

```bash
git commit --no-gpg-sign -m "<lowercase-scope>: <imperative summary>"
```

Before committing:

1. inspect `git status --short`, scoped diff, and recent log;
2. stage only owned paths with `git add -- <paths>`;
3. inspect `git diff --cached --check` and the complete staged diff;
4. make one atomic concern per commit;
5. never stage ignored configuration, `.prime/**`, data or unrelated agent
   work.

The scope is the crate or area (`chess-wm:`, `deps:`, `nix:`, `skills:`,
`docs:`). A root `Cargo.toml` `[workspace.lints]` change is a `deps:` commit.
Docs that describe a change land in trailing `docs:` commits that change no
code; a doc the code needs to run lands with that code. A rename the change
forces goes in the commit that makes the old name wrong.

A reviewer independently inspects the commit/range against requirements and
the plan, runs relevant validation, and returns findings ordered by severity
with path/symbol, failure mode, and required correction. Tests passing does
not excuse wrong behavior. Reviewers distinguish introduced regressions from
pre-existing debt and identify anything not checked.

## Known debts and claims you must not overstate

- Real export compatibility, strength calibration, clock losses, yield and
  cost remain unverified. Before training, the lead needs a separately approved
  private month to validate coverage, bias, both-seat eligibility, set sizes,
  peak memory, bytes, elapsed time and replay rate. Stop on shortfall or bias.
- `game::ending` detects only these dead positions by material: bare kings,
  one bishop or knight against a bare king, or only bishops besides kings
  with all bishops on the same square color. Retire this limit once full
  dead-position detection is verified.
- An isolated score test cannot establish runtime safety or successful internal
  joins. Before production use, require separate review of dependency safety
  and proof that the application owns, stops and joins its work.

Add an entry when you find a debt the code cannot fix today, with the
condition that retires it.
