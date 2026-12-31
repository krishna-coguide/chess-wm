# Code conventions

<!-- markdownlint-disable MD013 -->

These are the binding code conventions for this repository. They apply to every
change, whether a human or an agent writes it. `AGENTS.md` makes them mandatory.

Rule for implementers and reviewers: **if a construct is not shown here or in
the template it cites, do not write it.** A deviation fails review; it is not a
style note. References use `path::symbol` rather than line numbers so they stay
valid as the code moves.

Rule IDs (`C-n`, `L-n`, `US-n`) and section numbers are stable names. They
are shared with the owner's other Rust projects, which follow the same rule
book, so gaps in the numbering are deliberate: a section or rule that does not
apply here is left out, not renumbered. A new rule takes the next unused
number; a retired rule's number is never reused.

**C-43 One rule source.** A rule lives in one place: this file. `AGENTS.md`
links its sections and does not restate them.

**Examples.** The code blocks headed `// example: <symbol>` are written in
the owner's style to show the shape to copy; their names are illustrative,
not code in this repository. Where an example and a rule disagree, the rule
wins (US-12). Once this repository has its own example of a concern, §0
points at it instead.

## The paradigm

```text
 data (plain structs, closed enums)  +  free fns  +  one owned state root
        |                                  |                 |
   no traits of our own              no lifetimes      every task it spawns
   enum + match for variation        owned values      is a joinable slot
   injected closures for behaviour   cheap clones      joined by lifecycle.rs
```

These ten ideas carry the rest of this file. Every rule below is one of them
made concrete.

1. **Data and free functions, no traits of our own.** The owner's production
   codebases define no traits. Behaviour that varies is an enum and a
   `match`, or an injected `impl AsyncFnOnce`. Traits appear only as library
   impls (`Display`, `Drop`, `Deserialize`, an iterator). (C-1, §15.3)
2. **No named lifetimes.** Structs own their fields; fns return owned data, a
   clone of a cheap handle, an index or a `bool`. Borrowing is for parameters
   only. (§15.1, L-6)
3. **One state root.** All shared runtime state lives in one
   `Arc<RwLock<InstanceState>>`: one `Option` slot per subsystem, installed
   once at startup, read through one `clone_<slot>` accessor that clones a
   cheap handle out under a short guard. No globals of ours (C-48). (§2)
4. **Every task is owned and joinable.** Whatever the process spawns returns a
   `JoinHandle<()>` that lives in an `InstanceState` slot. One
   `CancellationToken` in the state stops the tasks that read from outside the
   process; every other task stops when its input channels close (§15.6).
   `lifecycle.rs` takes every handle and joins it inside one shutdown budget.
   Nothing runs detached. (§15.2)
5. **Concurrency lives in one place.** A bound is enforced by one dispatcher
   task whose locals (`VecDeque`, `JoinSet`) decide what runs. No semaphores or
   atomics of our own scattered through the code. (§15.2)
6. **Errors are coarse; causes are logged once.** An error enum has the
   variants callers act on. The cause goes in the log line where it happens;
   the error carries fixed text. (§15.4, C-14)
7. **Closed sets are enums with one string table.** (§5, C-13, L-1)
8. **Validate once, at the boundary; trust what is already guaranteed.**
   (C-12, C-11)
9. **The laziest solution that works.** No machinery without a second user, no
   defensive padding, explicit and boring code. (§16)
10. **Tests prove our behaviour with the real code.** `#[test]` and
    `#[tokio::test]`, table tests, no test hooks in production code. (§10)

## Elegant shapes

These small abstractions keep the code simple. Each one removes a whole class
of code instead of adding a layer. Reach for them first.

- **Install by closure.** `install_shared_state(&instance_state, |state| ..)`
  (§2) is the only write path into the state at startup: one guard, one
  closure, any number of slots set together. No setters, no builder.
- **Count by ownership.** A tracker hands out a guard; `Drop` on the guard
  decrements and wakes the waiter. Every early return, `?` and panic releases
  it, so there is no manual decrement path to forget. (Its atomics live in
  `lifecycle.rs`, §15.2.)

```rust
// example: InFlight
impl InFlight {
    pub(crate) fn enter(&self) -> InFlightGuard {
        self.active.fetch_add(1, Ordering::AcqRel);
        return InFlightGuard {
            in_flight: self.clone(),
        };
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if self.in_flight.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.in_flight.idle.notify_one();
        }
    }
}
```

- **Pull the decision out of the loop.** The async loop only moves data; the
  rule it follows is a pure fn with a doc comment and one table test (§10).

```rust
// example: batch_ready
/// Batch rule: a full batch goes at once; a partial one waits one idle tick
/// for more positions, then goes as it is.
fn batch_ready(queued: usize, idle_ticks: u32) -> bool {
    return queued >= BATCH_POSITIONS || (queued > 0 && idle_ticks >= 1);
}
```

- **Classify, then act.** I/O is turned into a small enum by one fn
  (`read_reply` returns `Reply`); the caller's loop is one `match` with
  guards (C-1). Policy reads like a table, and the classifier is tested once.
- **One mapping fn, data per call site.** Instead of a mapper per caller, one
  fn takes the lists that differ:

```rust
// example: map_store_error
pub(crate) fn map_store_error(
    error: StoreError,
    missing: &[&str],
    refused: &[&str],
) -> ServiceError {
    match error {
        StoreError::Failed(message) if missing.contains(&message.as_str()) => {
            ServiceError::NotFound
        }
        StoreError::Failed(message) if refused.contains(&message.as_str()) => {
            ServiceError::Refused
        }
        StoreError::Failed(_) => ServiceError::Store,
    }
}
```

- **Flat failure chains.** A multi-step fn that gives up on any failure logs
  each step once through one helper and exits with `.ok()?`. No nested
  `match`, no error enum for steps nobody matches.

```rust
// example: fetch_snapshot (log line in the C-17 form)
    let response = client
        .get(SNAPSHOT_URL)
        .send()
        .await
        .inspect_err(|error| snapshot_failure("request", error))
        .ok()?;
// …
fn snapshot_failure(step: &str, error: impl Display) {
    log::warn!(event = "snapshot_failed", step, error:% = error; "snapshot step failed");
}
```

- **Generic only when one body serves many types.** One line, every response
  type:

```rust
// example: get_json
async fn get_json<T: DeserializeOwned>(
    request: reqwest::RequestBuilder,
) -> Result<T, reqwest::Error> {
    request.send().await?.error_for_status()?.json().await
}
```

- **One table for a large closed set.** When a set is long and only its
  strings vary, one `macro_rules!` table generates the enum, `ALL` and
  `as_str`. A short set is written by hand (§5).

## 0. Templates (copy, don't invent)

**C-10 Templates obey their rules.** Every template obeys the rules it
illustrates. A commit that changes a rule fixes, or re-points, every template
row the change breaks.

When the first example of a concern lands here, the same commit adds or
re-points its row.

| Concern | Template |
|---|---|
| Entry point | `crates/chess-wm/src/main.rs::main` calls `crates/chess-wm/src/lib.rs::run` |
| Stop signal | `crates/chess-wm/src/lifecycle.rs::wait_for_stop` |
| The one global we set | `crates/chess-wm/src/lib.rs::run` (`env_logger`, C-48) |
| Dependency entry | root `Cargo.toml` (`[workspace.dependencies]`, `[patch.crates-io]`), `crates/chess-wm/Cargo.toml` (§14) |
| State root, accessor, startup install | §2 examples |
| Context struct | §1 example (C-45) |
| Generic data struct | `crates/calypso-compute/src/pilot/model.rs::Model<P>` (§15.3, one layout for working projections and gradient views). `libs/cubecl/crates/cubecl-environment/src/records/base.rs::Stamped<V>` (concrete field and generic payload only). |
| Closed enum | §5 example (`GameResult`) |
| Variation by enum, injected behaviour | §12 examples (C-1) |
| Bounded job dispatcher, periodic task, shutdown and join | §15.2 examples |
| Data flow between tasks | §15.6 |
| Library crate | `crates/game/src/lib.rs::Game` and `play` (§17) |
| Canonical FEN start | `crates/game/src/lib.rs::from_fen` and `crates/game-records/src/lib.rs::read_game`. `libs/owlchess/chess/src/board.rs::{Board::from_fen,Display for Board}` (parse and display); `crates/game-records/src/archive.rs::{start,resolve}` (split once and compare rendered text). |
| Bounded byte lines and checked set report | `crates/game-records/src/lib.rs::{read_line,read_game,read_sets,write_totals}` (§17). `std::io::{Read::take,BufRead::read_until,BufReader,Write::flush}`, `std::fs::File::open`, `std::path::Path::join`. |
| Checked staged files | `crates/game-records/src/lib.rs::read_write_games` (§17). `std::fs::File::{create_new,sync_all}`, `std::io::{BufWriter,Write::flush}` before sync. Test only: `lib.rs::tests::fen_totals` uses `std::env::temp_dir`, `std::process::id`, `std::fs::{create_dir,remove_dir_all}`. |
| Pilot checkpoint stream | `crates/calypso-compute/src/pilot/checkpoint.rs::{read_checkpoint,write_checkpoint}`. Rust 1.100 `std::io::{Read::read_exact,Write::write_all}` and `u32`/`f32` `from_le_bytes` and `to_le_bytes` for fixed-width words. |
| XL files and publication | `crates/calypso-compute/src/pilot/run.rs::{read_missing,read_write_run,write_file,write_status}`. Rust 1.100 `std::fs::{read_dir,read_to_string,create_dir,remove_dir_all,remove_file,rename}`, `DirEntry::file_name`, `Path::try_exists`, `File::metadata`, `Metadata::len`, `BufRead::{skip_until,fill_buf}` and `File::open` + `sync_all` on directories. |
| XL state and counts | `crates/calypso-compute/src/pilot/{checkpoint.rs::{Progress::write_header,read_header},run.rs::{factor,read_write_run}}`. Rust 1.100 `u64::{to_le_bytes,from_le_bytes}`, `f64::{to_bits,from_bits}`, `u64 as f64` for schedule progress and elapsed update time and `std::collections::VecDeque::{push_back,pop_front}` for recent moves; `run.rs::read_fill` with Rust 1.100 `Vec::swap_remove` for a pool file read to its end; `run.rs::split` with Rust 1.100 `Vec::as_ptr` (a game's decisions buffer address names it across the pass sort only). |
| Trainer entry and time | `crates/calypso-compute/examples/train.rs::{main,run}`. Rust 1.100 `std::ffi::OsStr::to_str`, `std::process::ExitCode::from`, `std::time::{SystemTime,UNIX_EPOCH,Duration}` (`now`, `duration_since`, `as_millis`) and `std::thread::sleep`. Clock, wait and reporting closures as in §12 (synchronous `Fn`). |
| CubeCL trainer memory | `crates/calypso-compute/examples/train.rs::run`. Under `libs/cubecl/crates/`: `cubecl-core/src/lib.rs` (re-export), `cubecl-runtime/src/client.rs::Client::{memory_report,memory_cleanup}` and `cubecl-runtime/src/memory_management/base.rs::{MemoryScope::CurrentStream,MemoryReport::usage,MemoryUsage}` (in-use and reserved bytes). |
| Pilot checkpoint mean | `crates/calypso-compute/src/pilot.rs::read_write_training`. `libs/cubecl/crates/cubecl-core/src/frontend/element/typemap.rs::DynamicScalar::to_f32` (`f64 as f32` only for the reporting mean). |
| Bounded in-memory join | `crates/game-records/src/archive.rs::{read_frame,read_games}`. `Vec::{try_reserve,dedup}`, `slice::sort_unstable`. |
| Little-endian u64 game keys | `crates/game-records/src/archive.rs::read_keys` (`std::fs::{File::metadata,Metadata::len}`, `std::io::{Read::read_exact,BufRead::fill_buf}`, `u64::from_le_bytes`), `archive.rs::read_games` (`slice::{binary_search,sort_unstable_by_key}`, `Vec::dedup_by_key`), `lib.rs::read_write_games` (`u64::to_le_bytes`, `std::io::Write::write_all`). |
| Opening variety and sampled overlap | `crates/game-records/src/archive.rs::variety`. Rust std `slice::chunk_by` (runs of equal sorted keys), `f64::{ln,exp}` (entropy and effective count); `libs/owlchess/chess/src/board.rs::Board::zobrist_hash` (within-run estimates only). |
| Stable set hash | `crates/game-records/src/archive.rs::{fnv,set_of}`. FNV-1a 64 (IETF draft-eastlake-fnv §2; XOR then `u64::wrapping_mul`), high half of `u128::from(hash) * 100`. `libs/cubecl/crates/cubecl-common/src/obfuscation.rs` test `Fnv` (offset and prime only). |
| Finite Cargo example | `crates/game-records/examples/records.rs::main` (thin dispatch, `std::env::args_os`, locked stdin and stdout, `ErrorKind` only on failure, `std::process::ExitCode`). Cargo example and stream locking only from `libs/owlchess/chess/examples/game.rs::main`. |
| Tests | `crates/game/src/lib.rs::tests::replay_endings`, `crates/game/src/test_support.rs::replay` (§10) |
| CubeCL function without launch | `crates/calypso-compute/src/lib.rs::center`. Under `libs/cubecl/crates/`: `cubecl-macros/src/lib.rs::cube` (`my_addition`), prelude and slice sum/update only from `cubecl-core/src/runtime_tests/iter.rs::{iter_subslice,iter_mut_subslice}`. |
| Direct host call | `crates/calypso-compute/src/lib.rs::center_score_row` calls `center` like `libs/cubecl/crates/cubecl-tile/src/space/partition/cube_order.rs::tests::an_index_past_the_grid_lands_off_it` calls `swizzle_ragged`. |
| Forward the CUDA feature | `crates/calypso-compute/Cargo.toml::features.cuda` from `libs/cubecl/examples/gelu/Cargo.toml::features.cuda` (forwarding only). |
| Optional workspace dependencies under CUDA | `crates/calypso-compute/Cargo.toml::features.cuda` from `libs/cubecl/crates/cubecl-environment/Cargo.toml::{features.shared-bytes,dependencies.bytes}` (`dep:` and optional workspace dependency only). |
| Checked CubeCL kernel and nested call | `crates/calypso-compute/src/lib.rs::center_scores`. Under `libs/cubecl/crates/cubecl-core/src/runtime_tests/`: `offline.rs::nested_calls` (launch, guard and call), `index.rs::shuffle_kernel` (offset), `slice.rs::slice_mut_assign` and `tensormap.rs::tensormap_load_swizzled` (mutable range argument), `contraction.rs::kernel_mul_add_rounded` (`no_contraction` only). |
| CubeCL scale, code and index arithmetic | `crates/calypso-compute/src/expansion.rs::{outer,bracket,encode,pack,widen,narrow}` and `crates/calypso-compute/src/attention.rs::query_slot` (u32 to usize). Under `libs/cubecl/crates/cubecl-core/src/frontend/`: `element/{cast.rs::Cast::__expand_cast_from,float.rs::FloatOps}` (conversion, min/max and clamp), `operation/{unary.rs::{FloatBits,FloatBitsExpand},binary.rs::impl_core_binop,branch.rs::select}` (bits, shifts and selection), `branch.rs::EarlyReturnable` (scalar returns). Packed words: `libs/cubecl/crates/cubecl-tile/src/stage/transport/scaled.rs::e2m1_word_looked_up` (masks only). |
| Shared CubeCL kernels | `crates/calypso-compute/src/rows.rs::ff_gelu`. Under `libs/cubecl/crates/`: `cubecl-core/src/runtime_tests/traits.rs::associated_type_input` and `cubecl-macros/src/generate/launch.rs::Launch::to_tokens` (crate visibility only). |
| CubeCL row normalization | `crates/calypso-compute/src/rows.rs::{ff_norm,inverse_rms}`. `libs/cubecl/crates/cubecl-core/src/frontend/operation/unary.rs::define_unary_func!` (Sqrt on f32 only). |
| CubeCL Gaussian activation | `crates/calypso-compute/src/rows.rs::{curve,slope}`, called by `rows.rs::{ff_gelu_scanned,ff_gelu_backward_scanned}`, `expansion.rs::tiled`, `v2/gab.rs::normalize` and `v2/loss.rs` (test references `rows.rs::{ff_gelu,ff_gelu_backward}`). `libs/cubecl/examples/gelu/src/lib.rs::gelu_scalar` (erf formula only). Under `libs/cubecl/crates/`: `cubecl-core/src/frontend/operation/unary.rs::define_unary_func!` (Erf and Exp on f32), `cubecl-tile/src/tile/slices.rs::DimensionSlices::mul_exp_cell` (scalar exp), `cubecl-llvm/src/shared/polyfill/transcendental/exponential.rs::LOG2_E` (math constant only). |
| CubeCL FP32 map and loss | `crates/calypso-compute/src/{maps.rs::{fresh,prepare,write},policy.rs::{loss,peak},attention.rs::softmax}`. Under `libs/cubecl/crates/`: `cubecl-core/src/frontend/operation/unary.rs::define_unary_func!` (Tanh and Log on f32), `cubecl-core/src/runtime_tests/harness.rs::split` and `cubecl-tile/src/stage/transport/scaled.rs::ScaledDecode::looked_up` (tail triple in `softmax` only, since explicit `return` cannot expand a tuple, and tuple destructuring). |
| CubeCL shared row tile | `crates/calypso-compute/src/maps.rs::{load_rows,store_rows,route}` (one cube of `KEYS` units stages `KEYS` score rows: coalesced loads into a padded `Shared` tile, barrier, one row per unit, barrier, coalesced stores). Under `libs/cubecl/crates/`: `cubecl-std/src/throughput/runners/shared_read.rs::shared_read` (units write a shared array, sync, then read other units' entries), `cubecl-core/src/runtime_tests/synchronization.rs::kernel_test_sync_cube` (barrier), `cubecl-core/src/frontend/container/slice/operator.rs::Shared::as_mut_slice` (a tile row as a mutable slice). |
| CubeCL FP32 time rotation | `crates/calypso-compute/src/position.rs::{rotate,attn_rotate}`. Under `libs/cubecl/crates/cubecl-core/src/`: `frontend/operation/{unary.rs::{define_unary_func,impl_core_unop},binary.rs::{define_binary_func,impl_binary_func}}` (sin, cos, negation and power on f32), `frontend/trigonometry.rs::sin_cos_degrees` (separate sin and cos of radians only), `runtime_tests/{binary.rs::test_powf,cmma2.rs::kernel_simple_f16_workgroup_gmem}` (associated two-operand power call and bounded `u32 as f32` only). |
| CubeCL gradient draws | `crates/calypso-compute/src/expansion.rs::{philox,philox32,sample,prefix}`. Under `libs/cubecl/crates/cubecl-core/src/`: `frontend/polyfills.rs::himul_u64` (wide product and high half), `frontend/operation/binary.rs::impl_core_binop` (u64 masks and XOR), `runtime_tests/branch.rs::kernel_for_loop_with_break` (loop and break only). |
| CubeCL directional packing and split sums | `crates/calypso-compute/src/expansion.rs::{rotate,pack_board,ff_product,ff_merge}`. `libs/cubecl/crates/cubecl-tile/src/layout/paging/page_table.rs::sequences_over` (comptime branch), `libs/cubecl/crates/cubecl-llvm/src/shared/offline_kernels.rs::mma_rounds` (fixed register indexing and loop carry). `libs/cubecl/crates/cubecl-core/src/runtime_tests/assign.rs::{assign_mut_expression,kernel_compound_assign_runtime_word}` (mutable quotient `.runtime()` and expanded comptime initializer before a conditional runtime update only). |
| CubeCL group reductions and packing | `crates/calypso-compute/src/expansion.rs::{count,peak,publish,ff_scan,screen,settle,share,ff_scan_parts,ff_settle_parts,ff_weights,pack,pack_group}`, `crates/calypso-compute/src/rows.rs::{*_scanned,ff_norm_packed}`. Under `libs/cubecl/crates/cubecl-core/src/`: `runtime_tests/synchronization.rs::{kernel_test_sync_cube,kernel_test_sync_storage_across_cubes,kernel_test_sync_cube_shared}` (shared slots and barrier, serial unit-zero fold and single-writer broadcast only), `runtime_tests/{cluster.rs::cluster_meta_kernel,minifloat.rs::kernel_fp8}` (cube index and E4M3 cast only), `frontend/plane.rs::plane_sum` lowered by `libs/cubecl/crates/cubecl-llvm/src/shared/plane_reduce.rs::plane::ISumOp` (u32 count of one aligned, fully active 32-lane plane only); `frontend/container/{array/base.rs::Array::new,slice/operator.rs::{Array::{as_slice,as_mut_slice},Shared::as_slice}}` for arrays and slices. Comptime width forwarding only from `libs/cubecl/crates/cubecl-tile/src/tile/kind/plane/mma/block_scaled.rs::{assert_block_scaled,refuse_unless_block_scaled}`. |
| Scaled register product | `crates/calypso-compute/src/expansion.rs::ff_product`. Under `libs/cubecl/crates/`: `cubecl-core/src/runtime_tests/cmma.rs::{kernel_scaled,kernel_fp4_tile_through_ldmatrix}` (register indexing, scaled definition and issue, packed pairs), `cubecl-tile/src/tile/kind/plane/mma/block_scaled.rs::load_block_scaled` (reinterpret scales), `cubecl-llvm/src/shared/offline_kernels.rs::{fp8_mma,mma_rounds}` (fixed vector widths, unrolling and loop carry). |
| Wide register product | `crates/calypso-compute/src/{wide.rs::{tile,pair,test_support::ff_wide,tests::expands_wide},grouped.rs::ff_time}`. Under `libs/cubecl/crates/`: `cubecl-core/src/frontend/{base.rs::tests::named_after_reentry,operation/base.rs::DivCeilExpand}` (local type and runtime ceiling), `cubecl-tile/tests/tile/row_chunks.rs::the_ldmatrix_transport_reads_bf16` (element type), `cubecl-tile/src/tile/kind/plane/base.rs::PlanePartition::store` (comptime dimension pair), `cubecl-core/src/runtime_tests/cmma.rs::kernel_manual` and `cubecl-llvm/src/shared/offline_kernels.rs::mma_rounds` (manual definition, issue and register carry), `cubecl-ir/src/nvidia.rs::SmArch::element_positions` (lane map), `cubecl-llvm/src/{shared/lowered_features.rs::keep_nvptx_matrix_forms,nvptx/matrix.rs::mma_manual}` (BF16 pairs, FP32 sums and typed shape), `cubecl-core/src/frontend/container/slice/base.rs::{SliceExt::as_vectorized,SliceVectorExt::with_vector_size}` (one aligned BF16 pair only). |
| Flash board attention | `crates/calypso-compute/src/attention/square.rs::{sum,fill,operand_a,operand_b,lean,pair,word,tile,tile_held,softmax_rows,store_bf16,publish_rows,attn_square,attn_square_backward}` and `crates/calypso-compute/src/policy.rs::{scores,load,policy_backward}` (padded panels, one cube walks strided boards of one head; status as an FP32 probe `x * 0`). Under `libs/cubecl/crates/`: `cubecl-core/src/frontend/barrier.rs::{Barrier::shared,copy_async,Barrier::commit_copy_async,Barrier::arrive_and_wait}` and `cubecl-llvm/src/shared/offline_kernels.rs::unit_async_copy` (16-byte copies into aligned shared slots, one phase per fill), `cubecl-core/src/frontend/cmma.rs::MmaDefinition::load_matrix` and `cubecl-tile/src/tile/kind/plane/load_matrix.rs::load_ldmatrix` (four aligned 8×8 matrices, transpose for turned panels), `cubecl-core/src/frontend/{plane.rs::plane_shuffle_xor,polyfills.rs::plane::plane_reduce}` (FP32 exchange within four lanes, XOR masks 1 and 2 only), `cubecl-core/src/runtime_tests/tensormap.rs` (`Shared::new_aligned_slice`) and `cubecl-std/src/throughput/runners/memory_direct.rs::memory_direct_throughput` (grid-strided walk over `CUBE_COUNT`), `cubecl-core/src/runtime_tests/bf16.rs::kernel_encode` (FP32 pair to BF16 pair, nearest even), `cubecl-core/src/frontend/container/slice/base.rs::{SliceExt::{as_vectorized,as_vectorized_mut},SliceVectorExt::{with_vector_size,with_vector_size_mut}}` (one aligned BF16 pair only); manual issue as in `wide.rs::tile`. |
| Staged wide product | `crates/calypso-compute/src/wide.rs::{ff_wide_staged,ff_wide_cast,ff_wide_skip,ff_wide_gelu,ff_wide_reverse,staged,ff_wide_sum,panel,swizzle,blocking,subplane,accumulate,lanes,halves,fitted,final_check}` and `crates/calypso-compute/src/pilot/dispatch.rs::{Dispatch::wide,Wide}` (epilogues as optional comptime bindings, as the native tiled epilogues). Under `libs/cubecl/crates/`: `cubecl-tile/src/space/partition/cube_order.rs::cube_positions` (flat raster coordinates), `cubecl-core/src/frontend/barrier.rs::copy_async_checked` and `cubecl-tile/src/{stage/engine/async_per_unit.rs::copy_line_async,tile/kind/memory/view/masked.rs::Masked::item_run}` (empty source for zero fill only), `cubecl-core/src/runtime_tests/cmma.rs::{kernel_manual_ldmatrix,plane_load_quantized_registers}` and `cubecl-tile/src/tile/kind/plane/load_matrix.rs::load_ldmatrix` (aligned 8×8 blocks, transpose and register array parameters), `cubecl-core/src/frontend/cmma.rs::MmaDefinition::load_matrix` (four aligned 8×8 matrices for two adjacent B fragments), `cubecl-llvm/src/shared/offline_kernels.rs::fp4_round_trip` (vector bits to u32 only), `cubecl-tile/src/layout/row_arrangement/swizzle.rs::{ChunkSwizzle::new,swizzled_line}` (XOR on 16-byte chunks of 32/64/128-element BF16 rows), `cubecl-core/src/{frontend/container/sequence/base.rs::Sequence::{new,push,index},runtime_tests/barrier.rs::two_independent_loads}` (constant slot indices and independent shared barriers), `cubecl-tile/src/stage/{pipeline/base.rs::Stages::new,pipeline/schedule.rs::shared::run,rendezvous/base.rs::Meeting::release_write}` (unrolled allocation, prefetch distance and commit before arrival only), `cubecl-core/src/frontend/barrier.rs::Barrier::{shared,commit_copy_async,arrive_and_wait}` and `cubecl-llvm/src/nvptx/barrier.rs::{commit_copy_async,arrive_and_wait}` (one phase per fill), `cubecl-core/src/runtime_tests/{plane.rs::kernel_ballot,unary.rs::test_count_ones}` (failed lanes of one fully active plane only), `cubecl-core/src/runtime_tests/bf16.rs::kernel_encode` (FP32 pair to BF16 pair, nearest even), `cubecl-core/src/frontend/container/slice/base.rs::{SliceExt::{as_vectorized,as_vectorized_mut},SliceVectorExt::{with_vector_size,with_vector_size_mut}}` (one aligned FP32 or BF16 pair only), `cubecl-core/src/frontend/trigonometry.rs::hypot` (explicit `fma` only). |
| Map transport products | `crates/calypso-compute/src/attention/transport.rs::{attn_transport,attn_transport_backward}` (one cube per [board, bank head] of the compact bank; the Flash board attention panels, tiles and probes, with FP32 rows loaded and stored in tile cell order and totals gaining one whole subtotal as `attn_keys`). Under `libs/cubecl/crates/`: `cubecl-core/src/frontend/barrier.rs::{Barrier::shared,Barrier::commit_copy_async,Barrier::arrive_and_wait}` (one phase per cube) and `cubecl-core/src/runtime_tests/tensormap.rs` (`Shared::new_aligned_slice`). |
| Offline kernel definition | `crates/calypso-compute/src/{test_support.rs::setup,lib.rs::tests::score_kernel}`. Under `libs/cubecl/crates/`: properties from `cubecl-core/src/runtime_tests/offline.rs::offline_device_properties` and `cubecl-ir/src/properties.rs::tests::device` (identity), checked constructor from `cubecl-llvm/src/shared/offline_kernels.rs::scale_kernel`, `define_kernel` from `cubecl-server/src/kernel.rs::CompiledKernel::lower`. |
| CubeCL expansion test | `crates/calypso-compute/src/lib.rs::tests::expands_score_row`. Under `libs/cubecl/crates/`: definition body from `cubecl-core/src/codegen/integrator.rs::KernelIntegrator::integrate`, module root from `cubecl-opt/tests/visibility.rs::finish`, typed presence visitor from `cubecl-llvm/src/cpu/synchronization.rs::uses_cube_barrier`. |
| Offline CUDA test | `crates/calypso-compute/src/{test_support.rs::compile,lib.rs::tests::lowers_scores_to_sm120}`. Under `libs/cubecl/crates/`: test gate from `cubecl-ir/src/properties.rs::tests::device_properties_round_trip_through_a_binary_format`, invocation and variant extraction from `cubecl-llvm/src/nvptx/offline_tests.rs::{compile,module_of}`, let-else `panic!` only from `cubecl-llvm/src/nvptx/offline_tests.rs::a_fragment_copied_into_registers_is_a_compile_error`, options and result from `cubecl-cuda/src/{runtime.rs::init,compiler.rs::CudaCompiler::compile}`. `cubecl-core/src/frontend/element/numeric.rs::impl_scalar_launch` and `cubecl-llvm/src/shared/offline_kernels.rs::strided_walk_kernel` (unit compilation argument for runtime `u32` and `i32` scalars only). |
| Expansion tests | `crates/calypso-compute/src/expansion.rs::tests::{scales_and_codes,expands_products,lowers_products_to_sm120}` and `test_support.rs::compile`. Under `libs/cubecl/crates/`: host codec from `cubecl-common/src/float/fp8/fp8_e4m3.rs::tests::max_is_the_largest_finite_value`, shape and scale factor from `cubecl-llvm/src/nvptx/matrix.rs::mma_manual_scaled`, shared bytes from `cubecl-cuda/src/compute/artifact.rs::finalize`, test output only from `cubecl-core/src/runtime_tests/minifloat.rs::test_fp8`. |
| Live CUDA test device | `crates/calypso-compute/src/test_support.rs::on_cuda` (§10; §2 `install_shared_state` closure with the `UnwindSafe` bound of `std::panic::catch_unwind`). Under `libs/cubecl/crates/`: `cubecl/src/device.rs::Device::{cuda,named,client}` (selection, stripped id and client), `cubecl-server/tests/integration_test.rs::a_handle_from_another_runtime_on_the_same_device_id_is_refused` (service device only), `cubecl-runtime/src/device/hardware_identity.rs::HardwareIdentity::name_in_slot` (PCI address only). |
| Checked live launch | `crates/calypso-compute/src/lib.rs::scores_live_tests::centers_on_sm120`. Under `libs/cubecl/crates/`: `cubecl-environment/src/bytes/shared.rs::tests::test_try_into_vec_succeeds_for_f32` (owned bytes), `cubecl-runtime/src/client.rs::Client::all_reduce` (used size only), `cubecl-tile/tests/tile/lane_runs.rs::{Nvfp4::check,assert_product}` (upload, contiguous binding and absolute value only), `cubecl-std/src/tensor/contiguous/base.rs::copy_gpu_ref` (buffer argument), `cubecl-core/src/{pod.rs::CubeElement,runtime_tests/iter.rs::test_iter_mut_subslice}` (element type and bytes, checked call and static grid only). |
| Live test completion and stop | `crates/calypso-compute/src/{lib.rs::scores_live_tests::centers_on_sm120,test_support.rs::on_cuda}`. Under `libs/cubecl/crates/`: `cubecl-std/src/throughput/runners/verify.rs::verify` (buffer wait only), `cubecl-server/src/command/collective_server.rs::settle` (chained results), `cubecl-core/src/runtime_tests/{graph_sharing.rs::read,host_memory.rs::release,minifloat.rs::test_fp8}` (checked read, sync and test output only). `cubecl-common/src/device/handle/{mod.rs::DeviceHandle::shutdown,tests.rs::test_concurrent_increment,channel.rs::tests::{test_into_panic_can_be_resumed,test_unwrap_or_resume_reraises_submit_blocking_panic}}` (typed device stop, panic capture and rethrow in these tests only). |
| Live test wall time | `crates/calypso-compute/src/pilot/live_tests.rs::time_xl_updates`. Rust 1.100 `std::time::{SystemTime::{now,duration_since},Duration::as_secs_f64}` (elapsed time between checked reads in a live test only). |
| Checked projection and row launches | `crates/calypso-compute/src/expansion/live_tests.rs::{qualify,pilot_time}` and `crates/calypso-compute/src/test_support.rs::{Trial,arg,grid}`. Under `libs/cubecl/crates/`: `cubecl-cuda/src/runtime.rs::CudaServer::init` (fingerprint), `cubecl-core/src/runtime_tests/{cmma.rs::check_fp4_tile_through_ldmatrix,iter.rs::zeroed,launch.rs::test_cube_dim_error}` (scaled feature lookup, typed initialization and trailing comptime argument only), `cubecl-runtime/src/{client/group.rs::ClientGroup::expect_on_member,server/handle.rs::Handle::size_in_used}` (service and offset), `cubecl-server/tests/integration_test.rs::handles_overlap_only_where_their_bytes_meet` (disjoint check). |
| Checked Pilot dispatch | `crates/calypso-compute/src/pilot/dispatch.rs::Dispatch` (§1 C-45; `Trial` above for contiguous bindings only). Under `libs/cubecl/crates/`: `cubecl-runtime/src/client.rs::Client::{empty,create,sync_buffers,read}` (allocation, upload, wait and checked batch read), `cubecl-cpp/src/formatter.rs::format_cpp` (`std::io::Error::other` only), `cubecl-cuda/src/runtime.rs::CudaServer::init` and `cubecl-ir/src/properties.rs::{HardwareProperties,MemoryDeviceProperties}` (device limits), `cubecl-core/src/runtime_tests/cmma.rs::test_cmma_manual` (manual MMA feature lookup only). |
| Checked contiguous Pilot views | `crates/calypso-compute/src/pilot/dispatch.rs::Dispatch::view`. Under `libs/cubecl/crates/`: `cubecl-server/src/allocator.rs::{PitchedMemoryLayoutPolicy::apply,offset_handles}` and `cubecl-runtime/src/server/handle.rs::Handle::{offset_start,offset_end,size_in_used}` (additive byte trims), `cubecl-cuda/src/runtime.rs::CudaServer::init` (alignment), `cubecl-core/src/frontend/container/slice/launch.rs::BufferBinding::kernel_len` (bound extent), `cubecl-server/src/memory_management/taint.rs::Taint::written` (byte-range claims). |
| CubeCL Pilot initialization | `crates/calypso-compute/src/pilot/model.rs::{initialize,Dispatch::read_initial}`. `libs/cubecl/crates/cubecl-core/src/runtime_tests/control_flow.rs::{kernel_pure_or,test_pure_or}` (trailing u32 scalar and checked launch argument only). |
| CubeCL scheduled rates | `crates/calypso-compute/src/pilot/update.rs::{rate,muon_finish,adamw,Dispatch::update,tests::lowers_updates_to_sm120}`. Under `libs/cubecl/crates/cubecl-core/src/`: `frontend/element/typemap.rs::DynamicScalar::to_f32` (`f64 as f32` once per scheduled rate), `runtime_tests/cmma2.rs::{kernel_simple_f16_workgroup_gmem,test_elemwise_cube}` (runtime `f32` scalar and checked launch argument only), `frontend/element/{float.rs::impl_float,numeric.rs::impl_scalar_launch}` (unit compilation argument for `f32`). |
| CubeCL Pilot update | `crates/calypso-compute/src/pilot/update.rs::{adam,adamw,muon_product,muon_finish,Dispatch::update}` (batched BF16 products call `wide.rs::tile` with a per-cube slot as `grouped.rs::project` does, on per-matrix ranges as in the nested-call row's `slice.rs::slice_mut_assign`). Under `libs/cubecl/crates/cubecl-core/src/`: `runtime_tests/control_flow.rs::{kernel_early_return,test_early_return}` (trailing i32 scalar and checked launch argument only), `frontend/element/base.rs::IntoRuntime::runtime` (literal to runtime), `frontend/operation/binary.rs::impl_binary_func_mixed_types!` and `runtime_tests/binary.rs::test_powi_square_kernel` (f32 power with a runtime i32 exponent only). |
| Feature-gated example | `crates/calypso-compute/Cargo.toml` from `libs/toml/crates/toml_edit/Cargo.toml` (`visit` example name, required features and dev-dependency table shape only), `crates/chess-wm/Cargo.toml` (inherited logger). `nix/calypso.nix::{common.cargoBuildFlags,installPhase}` (test flags plus example in build only, install and wrap as for test binary); pinned nixpkgs `pkgs/build-support/rust/build-rust-package/default.nix::extendDrvArgs` (list concatenation). |
| Finite CUDA example | `crates/calypso-compute/examples/train.rs::{main,run}` (logger first as in `crates/chess-wm/src/lib.rs::run`; own one device through shutdown). Under `libs/cubecl/crates/`: `cubecl/src/device.rs::Device::{cuda,to_id,client}`, `cubecl-ir/src/properties.rs::PciAddress` (physical slot), `cubecl-runtime/src/client.rs::Client::{sync,read_one}` (drain and checked read), `cubecl-common/src/device/handle/{mod.rs::DeviceHandle::shutdown,channel.rs::{ChannelDeviceHandle::spawn,tests::test_into_panic_can_be_resumed}}` (typed stop and panic capture with `AssertUnwindSafe` only to discard work and rethrow after cleanup). |
| Decoded host reference | `crates/calypso-compute/src/expansion/live_tests.rs::{Trial::decode,dot}`. Under `libs/cubecl/crates/`: `cubecl-core/src/runtime_tests/{cmma.rs::check_fp4_tile_through_ldmatrix,iter.rs::{iter_zip_slice,iter_fold}}` (E2M1 decode, slice dot and tuple accumulator only), `cubecl-common/src/float/fp8/fp8_e4m3.rs::e4m3::{from_bits,to_f32}` (scale decode). |
| Platform-specific Rust package | `flake.nix::packages.calypso-sm120` uses `mkDevShell`'s `callPackage`, `nix/tools-update.nix::arch`'s system predicate and `parseGit`'s conditional merge in pinned nixpkgs `pkgs/build-support/rust/import-cargo-lock.nix`. `nix/calypso.nix` follows `packages.default` and `nix/firecrawl.nix` (phases); `fetchurl`, links and install from `pkgs/by-name/bu/bun/package.nix::{passthru.sources,installPhase}`. |
| Offline CUDA math | `flake.nix::{pkgsBySystem,packages.calypso-sm120}` and `nix/calypso.nix::preCheck` (package argument and test export only). Pinned nixpkgs `pkgs/top-level/config.nix::allowUnfreePackages`, `pkgs/stdenv/generic/check-meta.nix::allowUnfreePredicate` and `lib/strings.nix::getName` (pname allowlist); `pkgs/top-level/cuda-packages.nix::cudaPackages_12_8` and `pkgs/development/cuda-modules/packages/cuda_nvcc.nix::postInstall` (nvvm path). `libs/cubecl/crates/cubecl-llvm/src/nvptx/libdevice.rs::link_libdevice` (CUDA_PATH only). |
| Opt-in NixOS host | `flake.nix::nixosConfigurations.calypso-gpu` and `nix/gpu.nix::{imports,virtualisation.amazon-init.enable,environment.systemPackages}`. Pinned nixpkgs `flake.nix::{nixosModules,lib.nixosSystem,nixosSystemAcceptsLib}` (one module, host platform and fixed state version), `nixos/maintainers/scripts/ec2/amazon-image.nix::configFile` (Amazon guest), `nixos/modules/virtualisation/digital-ocean-config.nix::imports` (module path), `nixos/tests/ec2-image.nix::imageCfg` (package list only) and `nixos/modules/virtualisation/amazon-init.nix::options.virtualisation.amazon-init.enable` (disable user-data on boot only). |
| Host driver | `nix/gpu.nix::{nixpkgs.config.allowUnfreePackages,services.xserver.videoDrivers,hardware.graphics,hardware.nvidia}`. Pinned nixpkgs `nixos/modules/`: `misc/nixpkgs/test-nixpkgs-config-allow-unfree.nix::singleModuleTest` (package names only), `hardware/video/nvidia.nix::{nvidiaEnabled,options.hardware.nvidia}` (selection, open module and display options) and `hardware/graphics.nix::options.hardware.graphics.enable` (driver library path only). |
| Verified tool bootstrap | `nix/calypso.nix::deps.preBuild`: `tracel-llvm-bundler` (`Cargo.lock`) `build.rs::bundle_cache` and `src/config.rs::Environment` (cache paths and verification), pinned nixpkgs `pkgs/build-support/rust/{import-cargo-lock.nix::{mkCrate,vendorDir},hooks/cargo-setup-hook.sh::cargoSetupPostUnpackHook}` (vendor copy), Cargo 1.100 `reference/config.html#command-line-overrides` (`--config`) for the workspace log patch, `pkgs/build-support/setup-hooks/auto-patchelf.sh::autoPatchelf` after verification. |
| Cache CUDA dependencies | `nix/calypso.nix::deps` uses `flake.nix::packages.src` and pinned nixpkgs `lib/fileset/default.nix::difference`. Empty library and minimal example only: `pkgs/build-support/rust/build-rust-crate/test/default.nix::{rustBinTestsCargoBinExeAutoDetect,linkAgainstRlibCrate}`. Remove just their artifacts with Cargo 1.100 `cargo clean --help` (package, target and profile); restore the writable target from `pkgs/stdenv/generic/setup.sh::{_defaultUnpack,patchPhase,configurePhase}` (preserve timestamps, `prePatch`, `touch -r`) and `pkgs/build-support/rust/hooks/cargo-setup-hook.sh::cargoSetupPostUnpackHook` (writable copy). Cleanup: `pkgs/build-support/rust/hooks/cargo-install-hook.sh::cargoInstallHook` (remove unused output). |
| Feature build and ELF checks | `nix/calypso.nix::{common.buildFeatures,deps.postBuild,preCheck,postCheck}`. Pinned nixpkgs `pkgs/build-support/rust/`: `build-rust-package/default.nix::extendDrvArgs`, `hooks/{cargo-build-hook.sh::cargoBuildHook,cargo-check-hook.sh::cargoCheckHook}` (flags), `hooks/cargo-install-hook.sh::cargoInstallPostBuildHook` (find executable). Path logging and `patchelf` queries: `pkgs/build-support/setup-hooks/audit-tmpdir.sh::auditTmpdir`, `patchelf(1)` 0.15.2 print options. |
| Kernel artifacts | `nix/calypso.nix::{checkFlags,installPhase}`. Pinned nixpkgs `pkgs/build-support/rust/hooks/{cargo-check-hook.sh::cargoCheckHook,cargo-install-hook.sh::cargoInstallHook}` (test flags and file loop), Rust 1.100 libtest `--show-output`, `nix/tools-update.nix::update` (basename expansion and `mv` only). |
| Retain the linked test executable | `nix/calypso.nix::{postCheck,installPhase}` (export as in `preCheck`, install and check as for `center_scores.ptx`). |
| CUDA math at test runtime | `nix/calypso.nix::{common.nativeBuildInputs,installPhase}`. Pinned nixpkgs `pkgs/by-name/je/jedit/package.nix::{nativeBuildInputs,installPhase}` (`makeWrapper` and `wrapProgram --set` with a package path only). |
| UCI player and match | `crates/calypso-compute/src/pilot/uci.rs::read_write_uci` (lines as in `game-records/src/lib.rs::read_line`; UCI commands from the [Stockfish UCI wiki](https://official-stockfish.github.io/docs/stockfish-wiki/UCI-Protocol-and-Stockfish-Commands.html)). `nix/calypso.nix::match` (`writeShellApplication` as `nix/tools-update.nix::update`; pinned nixpkgs `fastchess` options from its `man.md` and `stockfish` through `lib.getExe`). |
| Host services and timers | `nix/xl.nix::{script,systemd.services,systemd.timers,systemd.paths}`. `nix/tools-update.nix::update` (`writeShellApplication`); pinned nixpkgs `nixos/modules/services/backup/restic.nix::config.systemd.{services,timers}` (unit, oneshot, environment file and timer) and `nixos/modules/services/web-servers/minio.nix::systemd.paths.minio-root-credentials` (path unit: `wantedBy`, `pathConfig.PathChanged`). |
| Host state directories | `nix/xl.nix::systemd.tmpfiles.rules`. Pinned nixpkgs `nixos/modules/services/backup/btrbk.nix::config.systemd.tmpfiles.rules` (directory rules). |
| Host data mount | `nix/gpu.nix::fileSystems` and `nix/xl.nix::{systemd.services,window}`. Pinned nixpkgs `nixos/modules/`: `tasks/filesystems.nix::coreFileSystemOpts` (device, fsType, options), `services/network-filesystems/samba.nix::systemd.services.samba-smbd` (`unitConfig.RequiresMountsFor`), `services/security/tor.nix::systemd.services.tor.serviceConfig.ExecStartPre` (`install -d -m 0700`). |

## 1. Layer map

```text
 entry       main.rs --> lib.rs::run --> lifecycle.rs (stop, join)
                           | makes state and channels, spawns
                           v
 tasks       spawn_x_task ... spawn_y_task   (tasks reach each other only
                |                 |           through run's channels)
                v                 v
 adapters    one module per outside service or file format

 shared      pure fns and data types, no I/O; used by every layer
 state       state.rs: written by run, emptied by lifecycle at stop
 library     library crates (§17): plain data and free fns, below the stack
```

- Entry: `main.rs` calls `lib.rs::run`, which installs the logger, loads
  config, fills the state slots, makes the channels, spawns the tasks and
  waits for stop. `lifecycle.rs` stops and joins every task.
- Tasks: the owned tasks (`spawn_x_task`, §15.2). Adapters: one module per
  outside service or file format; nothing else speaks its protocol.
- Shared rules and data sit beside the stack: any layer uses them.
- Each layer owns its concern. A layer never reaches past the one below it, and
  never does another layer's job (US-6).
- Add a layer only when a real sequence or reuse needs it. One caller is not a
  layer (US-2).
- A unit of work is a free `async fn` that takes
  `instance_state: Arc<RwLock<InstanceState>>` by value and the plain data it
  works on.
- **C-45 Shared context.** When more than three fns or call sites pass the
  same context arguments, they become fields of one owned struct with methods.
  The struct holds the state `Arc` and the handles it cloned out once; it is
  built by an `async fn from_instance_state` that fails if a slot is missing.
  A lower call takes the built value, not 6-9 loose fields. A predicate or
  builder used by two modules of one subsystem lives once in its shared module.

```rust
// example: EvalRun
pub(crate) struct EvalRun {
    instance_state: Arc<RwLock<InstanceState>>,
    dataset: DatasetState,
}

impl EvalRun {
    pub(crate) async fn from_instance_state(
        instance_state: Arc<RwLock<InstanceState>>,
    ) -> Result<Self, EvalError> {
        let dataset = clone_dataset_state(&instance_state)
            .await
            .ok_or(EvalError::Failed)?;
        return Ok(Self {
            instance_state,
            dataset,
        });
    }
    // …
}
```

## 2. InstanceState

`state.rs::InstanceState` is the one root of shared runtime state. It holds:

- one `Option<XState>` slot per subsystem, where `XState` is a
  `#[derive(Clone)]` struct of cheap handles (clients, config, a job sender);
- one `shutdown: CancellationToken`;
- one `Option<JoinHandle<()>>` slot per owned task (§15.2).

Every slot starts empty, so `InstanceState` derives `Default` (L-2) unless a
field truly needs setup. It lands with its first slot.

```rust
// example: InstanceState
#[derive(Default)]
pub(crate) struct InstanceState {
    pub(crate) dataset_state: Option<DatasetState>,
    pub(crate) jobs_state: Option<JobsState>,
    pub(crate) shutdown: CancellationToken,
    pub(crate) ingest_task: Option<JoinHandle<()>>,
    pub(crate) jobs_task: Option<JoinHandle<()>>,
}
```

- Add one field per shared thing, next to its peers.
- Startup installs each slot once, in `lib.rs::run`: load
  (`load_config_file`), build, and install the slots the tasks read; then spawn
  the tasks and install their handles; `run` logs one `tasks_started` line.

```rust
// example: run
let dataset_config = load_config_file(
    DatasetConfig::pull_from_file(&config_path).await,
    "failed to read the dataset config",
)?;
let dataset_state = DatasetState::new_from_config(dataset_config);
install_shared_state(&instance_state, |state| {
    state.dataset_state = Some(dataset_state);
})
.await;
let ingest_task = spawn_ingest_task(Arc::clone(&instance_state));
install_shared_state(&instance_state, |state| {
    state.ingest_task = Some(ingest_task);
})
.await;
log::info!(event = "tasks_started"; "every task started");
```

```rust
// example: load_config_file, install_shared_state
fn load_config_file<T, E>(
    loaded: Result<T, E>,
    error_message: &str,
) -> Result<T, ApplicationError> {
    // The loader logged the cause (C-44).
    return loaded.map_err(|_| ApplicationError {
        error_message: String::from(error_message),
    });
}

async fn install_shared_state(
    instance_state: &Arc<RwLock<InstanceState>>,
    insert: impl FnOnce(&mut InstanceState),
) {
    let mut state = instance_state.write().await;
    insert(&mut state);
}
```

- **C-23 Config holds what code reads.** A field that validation forces to
  equal a constant is the constant; a field no code reads is deleted. Config
  structs derive only `Deserialize` (+`Clone`); no `Serialize` or `Debug` over
  secrets. A config loader (`XConfig::pull_from_file`, §15.4) logs its own
  failure once; `run` maps it to `ApplicationError` without logging again.
- **C-24 Accessors for every slot.** Every slot has one `clone_<field>`
  accessor next to its type. Every read of a slot goes through it; no inline
  guard blocks. Clone the whole `*State` once (§15.1). The one exception is the
  shutdown token: a task, and `lifecycle.rs`, clone it inline under a short
  guard (§15.2).

```rust
// example: clone_dataset_state
pub(crate) async fn clone_dataset_state(
    instance_state: &Arc<RwLock<InstanceState>>,
) -> Option<DatasetState> {
    let state = instance_state.read().await;
    state.dataset_state.clone()
}
```

- The guard is dropped at the end of the accessor. Never hold a read guard
  across an `.await`.
- Don't wrap state reads in timeouts. Don't fetch semaphores or other admission
  handles from state, except the job sender in a `*State` slot (§15.2).
- The parameter is always named `instance_state`, typed
  `Arc<RwLock<InstanceState>>` (`tokio::sync::RwLock`).

## 4. Inputs and boundaries

- **C-21 Validated twins.** `fn validate(mut self) -> Result<Self, String>`
  trims and checks. Declare a `ValidatedX` only when a field changes type or
  shape.
- **C-12 Validate once.** An input is validated once, at the boundary that owns
  it (a CLI argument, a config file, a data file, a provider response).
  Lower layers do not re-check or re-normalise it; startup-validated config is
  not re-checked per call; a property a parsed type guarantees is not
  re-checked.
- **C-31 Limits are constants.** Limits and other budgets are single named
  constants, defined once and read where used; a value production passes with
  one value is not a parameter, field or `*_with_budget` twin. Tests use data
  sized to the real limit. Don't add a new limit without a real reason.

## 5. Data types

- **C-20 One type per shape.** A fn whose output maps 1:1 to an existing type
  returns that type; no mirror struct or enum plus converter, no field-subset
  copy plus `impl From`. Otherwise the raw record is a private `struct XRaw`
  (derives: §12) with `into_x(self)`. Two sources that return the same fields
  share one raw struct.
- **C-11 Trust the source of truth.** Do not re-check in Rust what a parsed
  type, a constraint, or an earlier step already guarantees. Check only what
  nothing else constrained.
- Closed value sets:
  - **C-13 Closed value sets.** A closed value set is one Rust enum from the
    parser or provider normaliser to the stored or wire string; one field has
    one enum, decoded at the boundary so the rest of the code never compares
    strings; no `String` field, `[&str; N]` array or `TryFrom<&str>` re-parse
    for it. Mechanics: the next bullet.
  - **L-1 Enum strings: one table.** A closed enum has
    `pub const fn as_str(self) -> &'static str`; `as_str` is the only string
    table. It has `pub const ALL: [Self; N]` only when production iterates the
    set or a decoder is built on it. Derived views are built on them:
    `fn from_str_value(v: &str) -> Option<Self> { Self::ALL.into_iter().find(|x| x.as_str() == v) }`
    only when a read path decodes it; `impl Display`
    (`f.write_str(self.as_str())`), `AsRef<str>` or `FromStr` (on `ALL.find`)
    only when a caller formats, borrows or `.parse()`s it.
    `#[serde(rename_all = …)]` must produce the same strings, proven by one test
    that loops over `ALL` (or a test-local list of every variant when the enum
    has no `ALL`), guarded by an exhaustive `match` with no `_`, asserting
    `serde_json::to_value(v)? == json!(v.as_str())` (§10). Never write a
    second `"x" => Self::X` match, never compare `x.as_str()` with a literal
    (match the variant, SDK enums included), and write a boolean view as
    `const fn is_x(self) -> bool` on the enum. An enum whose variants carry
    payloads has no `ALL`; it decodes with one plain `match` on the strings.

```rust
// example: GameResult
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GameResult {
    WhiteWins,
    BlackWins,
    Draw,
}

impl GameResult {
    pub const ALL: [Self; 3] = [Self::WhiteWins, Self::BlackWins, Self::Draw];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WhiteWins => "white_wins",
            Self::BlackWins => "black_wins",
            Self::Draw => "draw",
        }
    }

    pub fn from_str_value(value: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|result| result.as_str() == value)
    }
}
```

- A `None` from the decoder maps to the subsystem's error at the boundary.
- **C-33 No write-only data.** Do not write a field, column or file that no
  code reads; add the reader with the writer.
- **C-38 Aggregate where the data lives.** When a store can group and sum, the
  aggregate runs there in one statement; Rust only derives what the store
  cannot.

### 5.1 Logging ids

- **C-17 Log ids once.** A log line is `log::<level>!(event = "<name>",
  field = value, ..; "<plain words>")`: the event name and the fields are `log`
  key-values (`name:% = value` for Display), and the message does not repeat
  them. The part of the program is the log target, the module path. A flow
  that logs a fixed id set builds it once and passes it as key-values. No
  field arrays copied per branch; no filters on ids that cannot be empty.
- §15.4 fixes what goes where: the cause in the log, fixed text in the error.

### 5.2 Telemetry

- Logs are the `log` macros. The sink is installed once, first thing in
  `run` (`env_logger`, C-48); no wrapper or facade over `log`. Its level
  is `info`; `RUST_LOG` overrides it.
- A log line is an event (start, stop, reconnect, failure, a checkpoint),
  never one line per data item (a position, a move, a batch); counts and rates
  are metrics.
- Metrics, once the project exports them, are OpenTelemetry instruments: a
  task takes its meter once, builds its instruments once, and calls
  `add`/`record` where the value is produced. Names are
  `chess_wm.<part>.<name>`; attribute values come from a closed enum's
  `as_str` or are a small index. No counts in our own structs, no metric
  facade.

## 9. Outbound calls

- One HTTP client per remote service lives in an `InstanceState` slot.
- Endpoint, user agent, timeout, redirect limit, and body cap are named
  constants. No config file, env var, or kill switch for them.
- A small request body may be a `serde_json::json!` literal; responses decode
  as §9.1 says.

### 9.1 Provider payloads

- **C-18 Provider payloads.** Provider JSON is decoded into
  `#[derive(Deserialize)]` structs (`#[serde(untagged)]` for expandable ids),
  not walked as `serde_json::Value`. A trusted provider is trusted for shape: a
  missing field maps to `Malformed`; no caps, deny-lists or cross-field
  agreement checks on provider output. Bounds live once, on client input.

### 9.2 AWS SDK calls

- **C-19 AWS SDK calls.** Call AWS SDK operations inline
  (`state.client.op().field(..).send()`); no one-caller
  `fn x_input() -> XInputBuilder` and no tests of builder getters.
  Single-operation sites use the generated error predicate; a classifier shared
  by several operations is one shared fn. A fn whose `bool` picks one of two
  provider calls is two fns.

## 10. Tests

- Tests are `#[test]` and `#[tokio::test]`, run by `cargo test` (the gate) or
  `cargo nextest`. No other test framework or test-helper crate.
- Write only tests that would catch a real regression.
  - No tests of constants.
  - No wire-shape "locking" beyond public enums whose shape is the contract.
- **C-26 Test our code.** Tests exercise this workspace's code, not a
  dependency's (SDK parsing/retry, serde attributes, tokio `select!`, toml
  parsing). A shared helper is tested once, in its own module. A provider
  mapping is tested once, next to the fn that calls the provider.
- A pure decision is a plain fn with one table test: one row per case, and the
  row printed on failure.

```rust
// example: a_partial_batch_waits_one_idle_tick
#[test]
fn a_partial_batch_waits_one_idle_tick() {
    for (queued, idle_ticks, expected) in [
        (0, 0, false),
        (0, 5, false),
        (1, 0, false),
        (1, 1, true),
        (BATCH_POSITIONS, 0, true),
    ] {
        assert_eq!(
            batch_ready(queued, idle_ticks),
            expected,
            "queued {queued}, idle ticks {idle_ticks}"
        );
    }
}
```

- Async ordering is proven with tokio alone: spawn, `tokio::task::yield_now`,
  `JoinHandle::is_finished`, and `oneshot` channels to hold and release a step.

```rust
// example: idle_waits_for_the_last_guard
#[tokio::test]
async fn idle_waits_for_the_last_guard() {
    let in_flight = InFlight::default();
    let guard = in_flight.enter();
    let waiter = tokio::spawn({
        let in_flight = in_flight.clone();
        async move { in_flight.wait_until_idle().await }
    });

    tokio::task::yield_now().await;
    assert!(!waiter.is_finished());
    drop(guard);
    waiter.await.unwrap();
}
```

- Use `#[tokio::test(start_paused = true)]` for tests that only wait on Tokio
  timers (deadlines, intervals, budgets), not for tests that do real I/O.
- **C-28 No source-text tests.** No test reads `.rs` or other source text
  (`include_str`, `std::fs`) or asserts on source substrings.
- **C-29 Closed-list test shape.** A closed-list test has one row per variant
  (variant, wire value) and one exhaustive `match`. No product copy, subset
  tables, word counts, lengths or set sizes.

```rust
// example: game_result_strings_match_serde
#[test]
fn game_result_strings_match_serde() {
    for result in GameResult::ALL {
        // A new variant breaks this match: the reminder to add it to ALL.
        match result {
            GameResult::WhiteWins | GameResult::BlackWins | GameResult::Draw => {}
        }
        assert_eq!(serde_json::to_value(result).unwrap(), json!(result.as_str()));
    }
}
```

- **C-3 Test hooks.** Production items carry no `#[cfg(test)]` fields,
  branches, constructors or re-export blocks; no observer closures, generics or
  `_with_*` twins used only by tests; no catalog, count const, row type or field
  that only tests read. Never widen visibility or split a fn so another
  module's tests can reach it. Shared test code lives in `#[cfg(test)]` modules
  (`test_support.rs`, or a `#[cfg(test)] pub(crate) mod test_support` inside
  the module whose private fields it must set). A library crate's shared test
  helpers live in a crate-level `#[cfg(test)] mod test_support;`. Such a
  module is test support, not a production item; it widens no field
  visibility.
- Tests live in the same file under `#[cfg(test)] mod tests`, except ignored
  tests that need a live resource.
- A test that needs a live resource (a provider, real data, a GPU, a
  database) is `#[ignore = "requires <resource>"]`, lives in a `#[cfg(test)]`
  module named `live_tests`, and calls the production fn.
  `cargo test -p <package> --lib <module>::live_tests -- --ignored` runs them,
  only with authority for that resource. A crate-level live-test module whose
  topic is not a module of the crate is named `<topic>_live_tests`: cargo's
  test filter is a substring match, so a second top-level `live_tests` would
  also run with `--lib live_tests`.
- A live test exists only when it proves our code in a way a unit test cannot
  (the protocol against the real service, exactness on real stored data);
  grants, config and a dependency's own behaviour are checked once by hand,
  never kept as tests.
- A test that checks a variant uses `assert_matches!`, not
  `assert!(matches!(..))`; a test that checks equality uses `assert_eq!`.
- Numeric code is tested against known values: a small hand-checked input and
  its exact expected output, compared with the tolerance the computation
  actually needs, never a tolerance widened until the test passes. A
  reference value with more than 15 significant digits is written in its
  shortest round-trip form (what Rust's `{}` prints for the `f64`): clippy's
  `excessive_precision` rejects a longer one.

## 11. Size

- Split modules by responsibility, lifecycle and ownership, not by line count.
- Keep diffs small: no machinery a requirement doesn't need. Estimate the change
  against the nearest existing feature before starting. Past the estimate, cut
  machinery and noise; renames and restructuring that keep names and structure
  true to the code stay.

## 12. What not to write

| Construct | Allowed |
|---|---|
| `trait X` (a trait of our own) | no; see C-1 |
| `map_err(\|_\| …)` | **C-44** only on `validate()` or parse results that map to one fixed outcome, and on an error whose cause the callee already logged (`load_config_file`). Everywhere else, log the cause or pass it on. |
| `tokio::time::timeout(`, `timeout_at(` | the shutdown budget in `lifecycle.rs`, and a bound a requirement names; use a client's own timeout for HTTP |
| `Semaphore`, `AtomicU*` | no, except inside `lifecycle.rs` (§15.2) |
| `Instant::now` | only `tokio::time::Instant`: the stop deadline in `lifecycle.rs`, and a duration that is only logged or recorded |
| New `MAX_` constants | only real bounds that protect the process or a contract |
| `impl From<…>` for error enums | no |
| `Box<dyn …>`, `Pin<Box<…>>` | only where a library trait requires it |
| Hand-rolled futures: `fn …(&'a self) -> …Future<'a, …>`, `-> impl Future` with an `async move` body, `Box::pin(async …)`, `impl Future for`, `poll_fn` | no; write `async fn`. Argument-position `impl Future` (`future: impl Future<Output = T>`) is fine. `Box::pin` only under the row above's allowance |
| `static`, `LazyLock`, `OnceCell`, `OnceLock` | no; state lives in `InstanceState` (§2); library-owned globals: C-48 |
| `tokio::spawn(` | only in a `spawn_x_task` whose handle goes in an `InstanceState` slot (§15.2), or in a `JoinSet` owned by such a task |
| New `Arc<Mutex<_>>` | no |
| `#[allow(…)]`, `#[expect(…)]` | no; delete the dead code instead. Only the `#[expect]` list in "Write these forms" |
| `unsafe` | only with a local, reviewable safety argument (`// SAFETY:`) and a focused test |
| `tokio::task::spawn_blocking(` | no; CPU-bound work: §15.2 and §17 |

Also banned:

- **C-1 Seams.** A trait needs two production impls; a test fake does not
  count. Code calls its data sources and provider adapters directly. Do not
  add `*Store`/`*Gateway`/`*Provider` traits, `Live*` forwarding structs, or
  `impl<T> Trait for Arc<T>` to swap in fakes. Prove behaviour against the
  real thing in `live_tests` (§10); unit-test pure decisions as plain fns.
  Variation is an enum the caller matches, and behaviour a caller supplies is
  an `impl AsyncFnOnce` / `AsyncFnMut` argument:

```rust
// example: Reply (enum + match, not a trait)
enum Reply {
    Ready(Snapshot),
    Retry,
    Busy,
    Fail,
}
// …
        match reply {
            Reply::Ready(snapshot) => return Ok(snapshot),
            // The peer is busy with other work: wait instead of counting a retry.
            Reply::Busy => tokio::time::sleep(BUSY_RETRY_DELAY).await,
            Reply::Retry if retries < MAX_RETRIES => retries += 1,
            Reply::Retry | Reply::Fail => {
                // … log, return the fixed error
            }
        }
```

```rust
// example: run_step (behaviour injected, not a trait)
pub(crate) async fn run_step(
    run: &EvalRun,
    step: impl AsyncFnOnce() -> Result<StepOutput, StepError>,
) -> Result<StepOutput, EvalError> {
```

- **C-14 Error types.** An error enum has only variants a caller matches or that
  map to different outcomes; the rest are one variant, and the cause is
  logged once where it is created (§15.4). No `Display`/`Error`/`From` impls
  that erase the cause. An infallible call gets `.expect("<why>")`, not a
  variant; an infallible fn does not return `Result`.
- Leases, CAS revisions, snapshot or generation counters, continuation tokens,
  and admission control outside a §15.2 dispatcher task.
- Operator gates, env-driven feature flags, and config structs for constants.
- Helper modules with one caller, builder types and newtype ids.
- **C-32 No machinery that cannot vary.** No single-variant enums, fields that
  always hold one constant, skip-reason enums the caller ignores, or step-flag
  gate structs set in straight-line code. A wire field always sent with one
  value is a `&'static str` set from a named const, not a one-variant enum.
  Use `Option`, early `return` and plain calls.
- **C-37 Crate surface.** A binary crate's `lib.rs` keeps every module private
  (`mod x;`) and exports `run` (and `ApplicationError` once `run` can fail).
  A library crate's `pub` items are its contract (§17). Every other item is
  `pub(crate)` or narrower, and a facade re-exports only names used outside its
  module. Then rustc reports dead code.
- Comments that restate the code or narrate the coding process, and doc
  comments on private one-liners. Comments explain trust boundaries,
  persistence order, cancellation, lifecycle, safety, numerical reasoning
  (units, precision, why a tolerance) and non-obvious invariants.

Write these forms:

- **L-2 Derives.** Derive only traits something uses; value types derive
  `Clone` (§15.3), and `Debug`/`Clone` only when used. Write
  `#[derive(Default)]` + `#[default]` instead of a hand `impl Default` that
  zeroes, a `new()` with no arguments, or a `*_default()` twin. An ordered
  state enum (a linear phase machine) derives `PartialOrd, Ord` in phase order;
  gates are ranges `(A..=B).contains(&phase)`, and no `bool` field restates the
  phase.
- **L-3 Iterators.** Build collections with iterator adapters:
  `.map(..).collect::<Result<Vec<_>, _>>()?` instead of a push loop with `?`;
  `try_for_each`; `filter_map`/`find_map`; `slice.contains(&x)` instead of
  `.iter().any(|y| y == x)`; `min_by`/`max_by_key` instead of sort + `.next()`;
  `(start..).zip(items)` for ordinals; `extend` instead of push-one-at-a-time;
  slice patterns (`let [.., prev, cur] = rows else { .. }`) instead of
  `[len-1]`; `array_windows` with a `[a, b]` pattern instead of `windows(n)`
  plus indexing; `as_chunks::<N>()` instead of `chunks_exact(N)` plus
  `try_into`; `extract_if` to split a collection in one pass instead of
  `filter` + `retain`; `Peekable::next_if` instead of index `while` loops. No
  `collect` that is only iterated or counted.
- **L-4 Combinators.** A `map_err` whose closure only logs and returns its
  argument is `.inspect_err(|e| log::error!(..))`. Use
  `is_some_and`/`is_none_or`, `then_some(x).ok_or(..)` (a value),
  `cond.ok_or(XError::Y)?` (a precondition, no value), `Option::transpose`,
  `Result::flatten`, `map_or_else`, `map_or_default`, `as_deref`,
  `get_or_insert_with` instead of the hand `match` or `if`; a `match` whose
  `Ok(x) => Ok(x)` arm only re-wraps is a combinator. Take `Option<&T>`, not
  `&Option<T>`. A fn returns `Result` only if it can fail and `Ok` only if it
  can succeed.
- **L-5 Control flow.** `let Some(x) = .. else { return ..; };` instead of a
  `match` with a returning arm; let chains (`if let Some(a) = x && cond { .. }`,
  edition 2024) instead of nested `if let { if }`; a `match` arm that needs a
  second pattern uses an `if let` guard, not a nested `if let` or `match` in
  the arm body; `std::ops::ControlFlow` instead of a local
  `enum { Continue, Break }`; no trailing `=> continue` arm; `!=` on
  `PartialEq` types instead of `!matches!(..)`. Integer casts: no `as` between
  integer types; use `From`/`TryFrom` or type the field as the type it holds;
  a deliberate same-width bit reinterpretation is
  `cast_signed()`/`cast_unsigned()`.
- **L-7 Async.** Inject behaviour with `impl AsyncFnOnce(..) -> T` /
  `AsyncFnMut`, never an `F: Fn(..) -> Fut, Fut: Future<Output = T>` pair;
  write closures as `async move |x| ..`, not `|x| async move { .. }`. A
  constructor that does not await is not `async`. A spawned task returns `()`
  and logs each failure where it happens; spawn the future directly. Never
  `let _ =` a `Result` or future; never hold a `std::sync` guard across
  `.await`. Call `CancellationToken::run_until_cancelled` directly.
- **L-8 Misc idioms.** Inline format arguments (`{name}`); `write!`/`writeln!`
  into a `String` instead of `push_str(&format!(..))`; fixed text is a
  `const`, not `fn x() -> &'static str`. `Duration::from_mins`/`from_hours`
  instead of `from_secs(n * 60)`. `strip_prefix`/`strip_suffix` when an affix
  is required; `Path::file_prefix`/`with_added_extension` for data file names,
  not string splitting on `.`. Use an existing dependency instead of
  hand-rolling it. `#[expect(lint, reason = "..")]` only where a macro forces
  the suppression, listed here by file (none yet); everything else deletes the
  code. The root `Cargo.toml` `[workspace.package]` `rust-version` (every
  member inherits it) equals the `nix develop .#stable` toolchain and moves
  with it in the same commit; clippy's `incompatible_msrv` then rejects newer
  std APIs. It does not check language features, trait impls, std macros or
  test code; do not use anything newer there either.
- **L-9 Numerics.** Use the std helper, not the hand form: `a.midpoint(b)`,
  `x.is_multiple_of(n)`, `a.abs_diff(b)`, `n.div_ceil(d)`, `n.isqrt()`,
  `x.next_up()`/`next_down()`, `f64::total_cmp` to sort floats,
  `std::f64::consts` instead of literals. Integer arithmetic that must not
  overflow uses `strict_*`, not `checked_*(..).expect(..)` or plain operators
  that wrap in release; `checked_*` only where overflow maps to an outcome. No
  `algebraic_*` float methods. No `f16`/`f128` (unstable).

## 13. Review greps

Run these on the branch diff against its base revision (`<base>`), added lines
only. A non-zero result outside the allowances in section 12 fails review.

```sh
D='git diff <base>...HEAD -- *.rs'
L=':!crates/*/src/lifecycle.rs'
$D | grep '^+' | grep -cE '^\+\s*(pub(\([a-z]+\))? )?trait '   # 0 (C-1)
$D | grep '^+' | grep -c 'map_err(|_|'          # each hit is under the C-44 allowance (§12)
git diff <base>...HEAD -- '*.rs' "$L" | grep '^+' | grep -cE 'timeout_at\(|Semaphore|Atomic|Box<dyn|Pin<Box'   # 0 (§15.2)
$D | grep '^+' | grep -cE 'std::time::Instant|Instant::now'   # each hit is tokio::time::Instant under the §12 allowance
$D | grep '^+' | grep -cE 'Box::pin|impl (std::future::)?Future|poll_fn|Poll::'   # 0 outside the §12 allowance
$D | grep '^+' | grep -c 'tokio::time::timeout(' # 0 outside lifecycle.rs unless a requirement names the bound
$D | grep '^+' | grep -cE '\bstatic |LazyLock|OnceCell|OnceLock'   # 0 except &'static str and const items (§12)
$D | grep '^+' | grep -c 'tokio::spawn('         # each hit is a spawn_x_task whose handle lands in InstanceState (§15.2)
$D | grep '^+' | grep -cE 'broadcast::|watch::'   # each hit follows §15.6
$D | grep '^+' | grep -c 'impl From<'            # 0
$D | grep '^+' | grep -cE '#\[(allow|expect)\('  # 0 outside the L-8 list
$D | grep '^+' | grep -c 'spawn_blocking('       # 0 (§12)
$D | grep '^+' | grep -c 'include_str!'          # 0 (C-28)
$D | grep '^+' | grep -vE "Formatter<'_>|Deserialize<'de>|Deserializer<'de>|Visitor<'de>|'static" | grep -cE "<'[a-z]+[,>]|&'[a-z]+ "   # 0 (§15.1)
$D | grep '^+' | grep -c 'Option<Option<'        # 0 (one tri-state type, not nested Options)
$D | grep '^+' | grep -cE 'Fut(ure)?: (std::future::)?Future<Output'   # 0 (§12 async)
$D | grep '^+' | grep -cE '#\[cfg\(not\(test\)\)\]'  # 0 (§10 test hooks)
$D | grep '^+' | grep -cE "as_str\(\)\s*(==|!=)\s*(Some\()?\""   # 0 (§5 closed value sets)
git diff --stat <base>...HEAD -- '*.rs'           # within the estimate, or renames and restructuring only
```

Lints: `cargo clippy --locked --workspace --all-targets -- -D warnings`
(`just check`). Clippy's default set plus the lints in the root `Cargo.toml`
`[workspace.lints]` is a hard rule. Tune lints only there, one lint per
commit; enable a lint there only when clippy is clean for it. Every member's
`Cargo.toml` has `[lints] workspace = true`; without it cargo only warns
`missing_lints_inheritance`, so review checks it. A lint must be known to the
`.#stable` clippy: an unknown lint only warns `unknown lint`, which
`-D warnings` does not fail, so check the clippy output for it when adding
one. The table allows `too_many_arguments`; that does not license new
loose-argument fns (C-45 still applies). The table sets
`needless_return = "allow"` (§15.5 `return Ok(x);`) and never enables
`implicit_return`, `needless_pass_by_value` (§15.1 passes the `Arc` by value),
`explicit_iter_loop`, `must_use_candidate`, `option_if_let_else`,
`module_name_repetitions`, `redundant_pub_crate` or `question_mark_used`.
Baseline:
`cargo clippy --locked --all-targets -- -W clippy::pedantic -W clippy::nursery`.

## 14. Dependencies

- A direct dependency is a git submodule under `libs/<lowercase-upstream-repo>`,
  prefixed when the repo name is generic (`libs/serde-json`,
  `libs/rustcrypto-hashes`). It is pinned to an upstream release tag
  (`git -C libs/<x> checkout --detach <sha>`, never `--remote`) and declared
  once as `{ path = "libs/…" }` in the root `Cargo.toml`
  `[workspace.dependencies]`. A member uses it only as `x.workspace = true`
  (adding `features` when it needs more), never with a path or version. A
  workspace member another member depends on is listed in
  `[workspace.dependencies]` as `{ path = "crates/<name>" }`.
- `[workspace.dependencies]` also holds the starter crates pinned before any
  member uses them (serde, serde_json, futures, tokio-util, toml, cubecl);
  Cargo's `unused_workspace_dependencies` lint is allowed for them. A crate
  outside that list is added only when a member uses it.
- Transitive dependencies come from crates.io through `Cargo.lock`. The root
  `Cargo.toml::[patch.crates-io]` is only for crates that other dependencies
  also pull in and that a submodule already holds (`tokio-macros`, from the
  tokio submodule), so only one copy builds; `cargo tree -d` shows no
  submoduled crate twice. Cargo warns about an unused patch; delete it.
- A release tag that does not build clean as a path dependency (Cargo does not
  cap a path dependency's lints) may be pinned at the upstream commit that
  fixes it, with the reason in the `deps:` commit body; move to the next
  release tag when one exists.
- Local changes to a dependency are commits on a fork branch inside its
  submodule, never edits in this repository.
- `.gitmodules` entries are appended, with no `branch =` line.
- The gitlink, `.gitmodules`, the root `Cargo.toml` (and the member `Cargo.toml`
  that uses it) and the Cargo-generated `Cargo.lock` land in one `deps: …`
  commit. Bumping one is one commit that moves the submodule and fixes whatever
  breaks.
- Add a dependency only when the ladder fails: std, then an existing
  dependency, then a few lines of our own (US-3).
- Commit-message format: see
  [AGENTS.md "Commit and review protocol"](../AGENTS.md#commit-and-review-protocol).

## 15. Owner preferences

These come from the repository owner and outrank the rest of this file and
nearby code.

### 15.1 Ownership

- Never write a named lifetime. No `<'a>` on fns, structs, enums, or impls, and
  no `&'a T` fields. Elided borrows in parameters (`&str`, `&Config`, `&[f64]`)
  are fine. If a fn would need `'a` to return a borrow, return owned data
  (`String`, a clone, an `Arc`), an index, or a `bool`. The only exceptions are
  library trait signatures (`fmt::Formatter<'_>`, `Deserialize<'de>`; write
  `'_` where the trait allows it). Prefer
  `serde::de::DeserializeOwned` over a `'de` bound.
- Structs own their fields. A context or input struct holds clones (`String`,
  an id, `Arc<RwLock<InstanceState>>`), not references.
- Generic parameters that cross a task boundary are bound `Send + 'static`.
- Shared runtime state lives only in `Arc<RwLock<InstanceState>>`, one
  `Option<T>` slot per subsystem. No `static`, `OnceCell`, or global of ours;
  library-owned globals: C-48.
- Read state by cloning a cheap handle out under a short guard, then drop the
  guard and do I/O. Clone the whole `*State` once, rather than re-reading the
  lock for each field.
- Async fns and spawned tasks take `Arc<RwLock<InstanceState>>` by value
  (`Arc::clone(&instance_state)`). A `move` closure clones what it needs on
  each call.
- Cleanup is tied to ownership: `Drop` for flush and RAII guards, and owned
  permits held in scope. A guard that other code holds is a named struct with
  `impl Drop` (Count by ownership).
- **L-6 Ownership without lifetimes.** A fn that reads a list of borrowed items
  takes `&[T]`/`&[&T]`, never `impl IntoIterator<Item = &'a T>`; a selector
  returns indices, not `Vec<&'a T>`; a lookup returns owned data or a `bool`,
  not `Option<&'a str>`. Parameters: `&str`/`&[T]`/`&T` when the value is not
  stored; the `Arc` moves into its last consumer; no `.clone()` on `Copy`
  values.

### 15.2 Owned tasks and background work

Every task the process runs is owned by `InstanceState` and joined at shutdown:

```text
 run    spawn_x_task(..) -------------------------------> JoinHandle<()>
          |                                                   |
          +--> install_shared_state: state.x_task = Some(handle)
                                                              |
 task:  source: run_until_cancelled; reader: until its inputs close (§15.6)
                                                              |
 lifecycle: take every handle --> shutdown.cancel() --> join in order
            under one deadline --> log what did not finish
```

- `spawn_x_task(..) -> JoinHandle<()>` is the only place that calls
  `tokio::spawn`; it takes `instance_state` only when the task reads the state.
  The handle goes in an `Option<JoinHandle<()>>` slot on `InstanceState`,
  installed by `lib.rs::run`. A spawned task returns `()` and logs its own
  failures.
- A task that takes input from outside the process (a socket, a provider, a
  file watcher, a timer with no input channel) clones `state.shutdown` once,
  under a short guard, and runs its work under
  `shutdown.run_until_cancelled(..)`. A task that reads a §15.6 channel does
  not read the token: it runs until its inputs close, finishes what it holds,
  and returns, which closes its readers' inputs in turn.
- A CPU-bound task calls `tokio::task::yield_now` after each unit of work (one
  position evaluated, one batch scored), and sends results only right before a
  yield or its next wait: a task a send wakes runs next on the same worker, so
  a send followed by more computing would hold it back. Work too heavy for
  that runs in a library crate (§17).
- `lifecycle.rs` owns shutdown: it takes every task handle out of the state,
  cancels the token, and joins them one by one in data-flow order, each under
  `timeout_at` of one deadline set by one named budget. Past the budget it
  logs that in-flight effects are not proven complete; never claim graceful
  shutdown from `Drop` alone.

```rust
// example: shutdown_tasks, join_task
pub(crate) async fn shutdown_tasks(instance_state: &Arc<RwLock<InstanceState>>) {
    let (shutdown, ingest_task, jobs_task) = {
        let mut state = instance_state.write().await;
        (
            state.shutdown.clone(),
            state.ingest_task.take(),
            state.jobs_task.take(),
        )
    };
    shutdown.cancel();
    let deadline = Instant::now() + TASK_STOP_BUDGET;
    for (task, name) in [(ingest_task, "ingest"), (jobs_task, "jobs")] {
        if tokio::time::timeout_at(deadline, join_task(task, name)).await.is_err() {
            log::error!(event = "stop_budget_spent", task = name; "task did not stop in time; its in-flight work is not proven complete");
        }
    }
}

async fn join_task(task: Option<JoinHandle<()>>, name: &str) {
    if let Some(task) = task
        && let Err(error) = task.await
    {
        log::error!(event = "task_join_failed", task = name, error:% = error; "task join failed during shutdown");
    }
}
```

Use a dispatcher task only when the work needs a bound. Otherwise a periodic
pass is one owned task.

- **Bounded jobs: one dispatcher task.** Work that needs a concurrency limit is
  queued to one owned task: a `#[derive(Clone)] struct XJob { … }` of owned
  fields, an `XError` enum and an `XState { config, jobs }` slot in
  `InstanceState`; `jobs` is the `mpsc::UnboundedSender` of the job and a
  `oneshot` reply. Callers clone the `XState` out of state and await one method
  on it. The dispatcher's loop owns the queue (`VecDeque`) and the running jobs
  (`JoinSet`) as locals and alone decides how many run. Cancellation drops
  both; waiting callers get an error.

```rust
// example: spawn_jobs_task, dispatch_jobs
pub(crate) fn spawn_jobs_task(
    instance_state: Arc<RwLock<InstanceState>>,
    receiver: mpsc::UnboundedReceiver<QueuedJob>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let shutdown = {
            let state = instance_state.read().await;
            state.shutdown.clone()
        };
        // Cancellation drops the queue and aborts the running jobs, so every
        // waiting caller gets an error.
        shutdown
            .run_until_cancelled(dispatch_jobs(instance_state, receiver))
            .await;
    })
}

async fn dispatch_jobs(
    instance_state: Arc<RwLock<InstanceState>>,
    mut receiver: mpsc::UnboundedReceiver<QueuedJob>,
) {
    let mut queued = VecDeque::new();
    let mut running = JoinSet::new();
    loop {
        tokio::select! {
            Some(job) = receiver.recv() => queued.push_back(job),
            Some(finished) = running.join_next() => {
                if let Err(error) = finished {
                    log::error!(event = "job_join_failed", error:% = error; "job join failed");
                }
            }
            else => return,
        }
        while running.len() < MAX_RUNNING_JOBS
            && let Some((job, reply)) = queued.pop_front()
        {
            running.spawn(run_job(Arc::clone(&instance_state), job, reply));
        }
    }
}
```

- **Periodic pass: owned ticker.** A serial pass on a timer, with nothing to
  bound or queue, is one task that loops on `tokio::time::interval` with
  `MissedTickBehavior::Skip`; both `interval.tick()` and the pass run under
  `shutdown.run_until_cancelled`. Every step is idempotent and logs its own
  failure; the next tick picks up what a step left.

```rust
// example: spawn_checkpoint_task
pub(crate) fn spawn_checkpoint_task(instance_state: Arc<RwLock<InstanceState>>) -> JoinHandle<()> {
    tokio::spawn(async move {
        let shutdown = {
            let state = instance_state.read().await;
            state.shutdown.clone()
        };
        let mut interval = tokio::time::interval(CHECKPOINT_INTERVAL);
        interval.set_missed_tick_behavior(MissedTickBehavior::Skip);
        while shutdown
            .run_until_cancelled(interval.tick())
            .await
            .is_some()
        {
            // Every step is idempotent, so a pass cut short by shutdown is
            // finished by a later one.
            shutdown
                .run_until_cancelled(write_checkpoint(Arc::clone(&instance_state)))
                .await;
        }
    })
}
```

- No dispatcher for work with nothing to bound. No other queue, semaphore,
  counter, or ad-hoc `tokio::spawn` loop for job execution. The data channels of
  §15.6 carry values, not jobs, and are not queues in this sense.
- Concurrency primitives (`Semaphore`, `Atomic*`, `std::sync::Mutex`) appear
  only in `lifecycle.rs`; `oneshot` also in a dispatcher and in tests. Data
  moves between tasks only through the channels of §15.6.
- **C-46 `select!` branches are cancel-safe.** A `select!` loop puts only
  cancel-safe futures in its branches (`recv`, `recv_many`, `changed`, `tick`,
  `join_next`, a stream's `next`, `cancelled`); work that must finish (a socket
  send, a write, a channel `send().await`) runs in the arm body. `biased;`
  only when the branch order is a correctness rule, which a comment states.
- **C-48 Library-owned threads and globals.** Threads, pools and globals a
  dependency creates for itself are the library's (the tokio runtime's
  workers, a client's connection tasks, rustls' process-default crypto
  provider). We own them through the handle that stops them, kept in an
  `InstanceState` slot and shut down by `lifecycle.rs` after every task is
  joined. The one global we set is the logger (`env_logger`'s `init`), once,
  first thing in `run`; an exporter's global, when one lands, is set the
  same way, next to it.

### 15.3 Types

- Plain structs with `pub` fields, built with literals. Closed sets are enums
  (including internal state machines: no magic integers for states in new code).
- No traits for substitution or tests (see §12). A generic type is written only
  when one implementation serves several item types.
- No trait objects except library traits that require one.
- Value types derive `Clone`. Do not derive `Serialize`/`Deserialize`/`Debug`
  without a real use, and never derive `Debug` over a secret.

### 15.4 Errors and logs

- One error enum per subsystem with unit or `String` payloads, mapped at the
  edge to `ApplicationError`
  (`pub struct ApplicationError { pub error_message: String }`).
- `map_err(|e| { log::error!(event = "…", error:% = e; "…"); XError::Variant })?`
  The log line gets the cause; the error gets fixed text.

```rust
// example: DatasetConfig::pull_from_file
impl DatasetConfig {
    pub(crate) async fn pull_from_file(path: &Path) -> Result<Self, DatasetError> {
        let content = tokio::fs::read_to_string(path).await.map_err(|error| {
            log::error!(event = "config_read_failed", path:? = path, error:% = error; "could not read the dataset config");
            DatasetError::Config
        })?;
        let config: DatasetConfig = toml::from_str(&content).map_err(|error| {
            log::error!(event = "config_parse_failed", path:? = path, error:% = error; "could not parse the dataset config");
            DatasetError::Config
        })?;
        return Ok(config);
    }
}
```

### 15.5 Style in owner-written code

- Explicit `return` (fns end with `return Ok(x);`), explicit type ascriptions
  on SDK values, and `*_guard` / `*_clone` local names are the owner's style.
  Don't rewrite them in passing.

### 15.6 Data flow

- A value is computed once, by one owned task, and shared as an `Arc`
  (`Arc<[T]>` for a decoded batch, `Arc<X>` for a derived value). Readers take
  that `Arc`; they never recompute it or read it back from storage. Shared
  values are never serialized.
- `lib.rs::run` creates every channel and moves each end into its
  `spawn_x_task`. A producer holds its senders in one `XOutputs` struct, one
  field per reader, and sends an `Arc` clone to each. A §15.6 `Sender` never
  sits in `InstanceState`.
- A reader that must see every value gets its own `mpsc` channel: unbounded,
  or bounded with `try_send` where a requirement names the memory limit; `Full`
  is counted and logged, never awaited. The data path never awaits a send.
- A latest value is a `watch` channel written with `send_replace`; readers
  copy the `Arc` out of `borrow()` at once and never hold the guard. Build it
  with its first reader (C-33).
- `broadcast` only for a reader that may lose values; it logs `Lagged(n)` once
  per gap.
- Shutdown: §15.2.

## 16. Standards

These are the owner's standards. They outrank nearby code; code that breaks them
is debt, not a pattern.

- **US-1 Minimal diff.** Write the laziest solution that works, without leaving
  names or structure that no longer fit the code. Delete dead code, unused
  flexibility and speculative features.
- **US-2 No indirection without a second user.** No single-implementation
  traits, factories with one product, wrappers that only delegate, or layers
  with one caller.
- **US-3 Standard first.** Use std, tokio, serde or an established crate rather
  than hand-rolling what it does; dependency weight is not a reason to
  hand-roll. No config nobody sets.
- **US-4 One copy.** Copy-pasted blocks become one fn. One source of truth; no
  sync machinery between copies.
- **US-5 No defensive padding.** No checks for fictitious edge cases, no
  timeouts on everything, no fallbacks, legacy shims or compat layers nobody
  needs.
- **US-6 Right layer.** Solve a problem in the layer that owns it. No
  overlapping subsystem responsibilities. No premature generalisation of one-off
  flows.
- **US-7 Tests that catch regressions.** No production code that exists only for
  tests. No excessive or duplicated tests. No tests of magic strings. A test
  that proves a closed list covers every value.
- **US-8 Comments.** §12 (comments).
- **US-10 Closed value sets.** §5 closed value sets.
- **US-11 Docs.** Doc types match the real types. Doc claims match the code.
- **US-12 Written rules win.** `docs/conventions.md` and `AGENTS.md` beat the
  code around them.

## 17. Library crates

**C-49 Library crates.** A library crate is plain data and free functions,
written as §15.3 says; its `pub` items are its contract. I/O only in fns
whose names say what they read or write; still no state, logging, tasks,
threads or globals. So every call is safe from many threads, and a pure
computation is deterministic for its inputs (a random source is a parameter,
seeded by the caller). A program may run pure work on `std::thread::scope`
threads it joins before it returns. An outcome a caller must act on is an
`Option` or a small error enum, never a NaN, sentinel or silent clamp.
Internal modules are `mod` with `pub(crate)` items. A numerical resolution
(a grid size, an iteration count) may be a parameter of a `pub(crate)` fn so
tests can check the method at a finer resolution than production passes. Each
pub item's doc line names its units, and the `docs/` note when it implements
one. Benchmarks use `criterion` in `benches/`, a dev-dependency only (§10
still holds for tests).
