# Vendored `candle-core` — CUDA-graph parameter cache (sc-24441)

SW-7689 adds `MmapedSafetensors::tensors_in_file_order` to `src/safetensors.rs`. `tensors()`
lists a hash map, so a loader that follows it allocates in another order on every load. It also
adds `src/cuda_backend/trim_retry.rs`: a `CudaDevice` allocation that the driver has no memory for
trims the current pool and tries once more. It does not wait for the device, binds no workspace
and does nothing during a graph capture. The proof pool keeps its own recovery.

SW-7668 adds opt-in `CudaDevice::install_matmul_workspace`. The Glimmer
W8A16 load installs 32 MiB after admission and before creating model tensors.
A private same-stream handle serializes GEMM dispatch across device clones.
The exported cuBLAS handle stays separate. Storage is retained if either
draining the stream or resetting the private handle fails. Glimmer uses
eager execution. The separate H3 proof-pool path retains its own workspace.

SW-7629 adds an opt-in Q8_1 requirement to CUDA Q8_0 tensors. The provider
queries the linked MMVQ and MMQ kernel attributes in the selected context before
import. The per-storage flag survives row slicing and refuses alternate
activation math if dispatch fails or the shared DMMV preference changes.
On these tensors MMQ computes Q8_1 codes by division and rounds the scale
to binary16 before placing it in the existing D4 slot, matching MMVQ.
Ordinary QTensor dispatch retains its previous policy.

SW-7442 (`OPT-15`, 2026-12-06): `src/cuda_backend/device.rs` and `src/cuda_backend/mod.rs` add
the scoped thread-local `CudaDevice::with_async_h2d_staging` / `CudaH2dStagingSink` seam used by
`candle-layers::pinned_prefetch::PinnedBlockPrefetcher` and `CandleBlockStack` for E11 droppable
double-buffered pinned H2D block prefetch when `window_size >= 2`. With no active staging scope
(including 1-block optimized composition, resident passes, and off-CUDA), `alloc_zeros`, `clone_htod`,
and `memcpy_htod` take the unchanged single-stream path with zero overhead. In addition,
`slice_ptr` in `src/cuda_backend/mod.rs` now takes the launching `&cudarc::driver::CudaStream`
(`dev.cuda_stream()`) via `CudaView::view_ptr(stream)` — and write destinations in `const_set` and
`copy2d` use `slice_ptr_mut` via `CudaViewMut::view_ptr_mut(stream)` — instead of querying
`v.stream()`. This ensures cross-stream ops (e.g. `.to_dtype()` casts inside `load_block` reading
a tensor allocated on the transfer stream) wait on the slice's write event on the launching stream
and record the read/write `SyncOnDrop` event after the kernel launch, preventing cross-stream RAW
and UAF data races when cudarc event tracking is active.

SW-6925 adds `src/cuda_backend/proof_pool.rs` and two constructor calls. The explicit
`SCENEWORKS_CUDA_PROOF_POOL_BYTES` byte count installs a private CUDA stream-ordered
pool with driver-enforced `CUmemPoolProps.maxSize` before streams/library handles
are created. With the variable absent the ordinary pool stays.
This is an allocator bound, not a whole-device bound: reserve and observe
context, module, library-internal, and foreign allocations separately. See
`docs/testing/h3-cuda-memory-envelope.md` at the repository root for the proof
protocol and limitations. The pool remains installed for the proof process's
lifetime, refusing cap changes and current-pool replacement. A restart is required
to change or remove it. `candle-gen/tests/cuda_proof_pool.rs` is an ignored
raw-allocation proof executed only by the separate explicit workflow.

SW-7197 (2026-11-19): `src/quantized/fast_mmvq.rs` and `src/quantized/fast_mmq.rs` never hand
their shared per-device scratch workspaces to a CUDA graph capture. The workspaces are grows-only
and free the slice they outgrow; a captured graph keeps the address of every buffer it touched, so
a graph that read a workspace wrote its Q8_1 activations into freed memory on every replay after a
later eager call grew it (a Qwen3.8-27B DSpine block draft's context on its cold, graph-captured
request). While the device's stream is capturing (`cuStreamIsCapturing`, one driver query per
call), `workspace_ensure` instead allocates the call's own scratch, a stream-ordered allocation the
graph records and frees inside itself; the shared workspace is never grown during a capture and
nothing is retained. `candle-gen/tests/quantized_workspace_graph.rs` is the explicit CUDA proof.

Dependency maintenance (2026-10-17): the standalone `Cargo.toml` now requires
`zip = "9"` instead of `7.2.0` to address RUSTSEC-2026-0367, RUSTSEC-2026-0368,
and RUSTSEC-2026-0369. Features remain disabled by default. `src/npy.rs` and
`src/pickle.rs` propagate zip 9's fallible filename decoding and own the decoded
names before reading entries. No tensor or kernel source changes accompany this
migration. Validate the NPY/NPZ and pickle archive tests when refreshing it.

This directory is `candle-core` `0.10.2` from

    https://github.com/huggingface/candle @ 1e6aa85e867eb007cba1b8bae517a10d1aaf0c0d

(the revision the workspace pins `candle-core` / `candle-nn` / `candle-transformers` /
`candle-flash-attn` to) with **two upstream commits cherry-picked, unmodified**:

| Upstream commit | Title | Files |
| --- | --- | --- |
| `cabbc30191b352814d8bb94e821e82faa883c7b5` | Add htod cache for cuda graphs (#3564) | `src/cuda_backend/device.rs` |
| `f53ed3bfbd2e3291c70e4db81eaf0faeccbb8e83` | Parameter cache for CUDA kernel launch (#3598) | `src/cuda_backend/{device,mod}.rs` |

It is wired into the build by the workspace `[patch]` (root `Cargo.toml`), next to the vendored
`candle-kernels`, and is **excluded** from the workspace members so no workspace-wide `fmt` /
`clippy` / `test` rewrites or lints upstream code.

## Why

The decode CUDA-graph runner (`candle-llm` `decode/graph.rs`, epic sc-24432 story sc-24441)
records a decode step with stream capture. At `1e6aa85e`, every candle CUDA op whose kernel takes
a layout — `index_select`, `where_cond`, comparisons, reductions, gathers / scatters, and any
unary / binary / copy on a non-contiguous operand — uploads its `[dims, strides]` from a
temporary host `Vec` (`SlicePtrOrNull::params_from_layout` / `CudaDevice::clone_htod`). A capture
records that as a memcpy node reading a host address freed as soon as the op returns, so a replay
reads garbage (sc-24134 finding 6: 851 such uploads in one Qwen3.8-27B step; the runner's census
refuses them as `host_upload_in_capture`).

`f53ed3bf` routes those parameter vectors through a per-`(device, params)` cache of device buffers
**while a `CudaDevice::enable_cuda_graph_htod_cache` guard is alive**: the eager warm-up fills it,
the capture reuses it, and any host<->device copy the cache does not cover is an error during
capture instead of a silently broken graph. `cabbc301` introduces that guard (and a content-keyed
cache for small `clone_htod` / `memcpy_htod` uploads made under it); `f53ed3bf` does not compile
without it, and it is not an ancestor of `1e6aa85e` (the pin sits on a different upstream branch
line), so it is taken as the prerequisite.

**Not taken:** `3ba428d0` (Improve CUDA stream consistency, #3565), which sits between the two
upstream and moves `Device::new_cuda` onto the per-thread stream — an eager behaviour change this
vendor must not carry. A full candle bump was rejected for the same reason: it brings ~110 commits
including "Optimize CUDA kernels #3600", which moves media numerics and stales their parity
evidence.

## Changes vs upstream `1e6aa85e`

1. `src/cuda_backend/device.rs`, `src/cuda_backend/mod.rs` — exactly the two cherry-picks above
   (`git cherry-pick cabbc301 f53ed3bf` on an upstream `1e6aa85e` checkout reproduces these files
   byte for byte).
2. `Cargo.toml` — upstream inherits every field and dependency from its workspace
   (`*.workspace = true`), which does not exist here. Each inherited entry is spelled out with the
   value upstream's root manifest at `1e6aa85e` declares; the three sibling crates upstream
   reaches by path (`candle-kernels`, `candle-metal-kernels`, `candle-ug`) are the same crates at
   the same git revision the pin resolved before, so `Cargo.lock` changes by one line (the
   `source` of `candle-core`). The root `[patch]` then redirects `candle-kernels` and
   `candle-metal-kernels` to their own vendored copies (each with its own `VENDORED.md`). Features, targets, dev-dependencies, benches and examples are
   upstream's.
3. `src/quantized/cuda.rs` — one local fix, not upstream (sc-24446; upstream `main` still has
   the defect as of 2026-10): the four `QCudaStorage` quantizers (`quantize`, `quantize_imatrix`,
   `quantize_imatrix_onto`, `quantize_onto`) allocate their `MATRIX_ROW_PADDING` tail with
   `alloc_zeros` instead of `unsafe alloc`, as `load_quantized` and `QCudaStorage::zeros` already
   do. See *Quantized padding is zeroed* below.
4. `src/backprop.rs` — one local patch, not upstream (sc-25686; upstream `main` still has the
   behaviour as of 2026-10): `Tensor::backward` computes and stores a gradient only for an operand
   that is itself in `sorted_nodes` (i.e. leads to a `Var`). Every `if needs_grad(..)` guard in the
   backward `match`, the `tracked` set and the `needs_grad` closure above it (delimited by
   `// sc-25686` comments) are the whole change. See *Untracked operands get no gradient* below.
5. `VENDORED.md` — this file.
6. `src/backprop.rs` `Op::MaxPool2D` arm + `tests/grad_tests.rs` `max_pool2d_grad` — one local fix,
   not upstream (sc-25688; upstream `main` still has the defect as of 2026-10): the max-pool
   backward routes each window's gradient to its maximum (split evenly over ties) and gives the
   rows / columns a floor-division pool drops zero gradient. See *Max-pool backward routes the
   window gradient* below.
7. `Cargo.toml`, `src/npy.rs`, `src/pickle.rs` — security dependency bump, not upstream
   (sc-16780): `zip` 7.2.0 is affected by RUSTSEC-2026-0367/0368/0369, fixed in 9.0.0. The
   9.x entry-name accessors return `Result`; the three sites propagate that existing `ZipError`
   through `?` instead of using an unchecked name. No archive extraction API is used.

7. `Cargo.toml` — security-only dependency update (sc-26235): `zip` 7.2.0 → 9.0.0 to fix
   RUSTSEC-2026-0367 (privileged extraction permissions), RUSTSEC-2026-0368 (escaping symlink
   targets), and RUSTSEC-2026-0369 (permissions applied through symlinks). Default features remain
   disabled; `deflate-flate2` plus an explicit `flate2/rust_backend` selects miniz for compressed
   NPZ and torch archive reads (no zopfli writer or other codecs). ZIP 9's plain `deflate` feature
   enables both zopfli and zlib-rs, so it is deliberately not used. No specific zlib backend is
   required: pickle only reads ZIPs; `Tensor::write_npz` writes STORED entries. DEFLATE writing
   remains available through flate2. The explicit backend dependency makes this copy buildable
   without relying on another workspace member to enable flate2's backend. Selecting zlib-rs here
   previously changed every downstream flate2 encoder through feature unification, including
   SceneWorks PNG output. Kokoro uses the same feature selection. This changes no Candle git
   revision, tensor math or kernel.
8. `src/npy.rs`, `src/pickle.rs` — minimal zip 9 API adaptation: archive entry names are now
   fallible `Result<Cow<str>, ZipError>` values. Propagate decoding failures through the existing
   typed `Error::Zip` conversion and retain owned names for later lookups, rather than ignoring
   invalid names or using lossy decoding. No extraction-to-disk API is introduced.
   CPU regressions in `candle-audio-kokoro/src/weights.rs` exercise this vendored reader/writer
   through STORED NPZ round trips, DEFLATE NPZ reads, and torch archive loading.

9. `src/pickle.rs` `PthTensors::get` — one local hardening check, not upstream (sc-27456): before
   `Tensor::from_reader` allocates the pickle-declared shape, the tensor's byte count
   (`elem_count × dtype size + start_offset`, all checked) must fit the size of the storage entry
   it is read from; otherwise `get` returns an error. A crafted `.pth` header therefore fails
   cleanly instead of requesting a huge allocation that aborts the process. Every well-formed
   checkpoint reads exactly as before (its storage holds the bytes it declares). The CI-run pin is
   `candle-audio-kokoro`'s `weights::tests::vendored_pickle_refuses_a_tensor_larger_than_its_storage`.
   Re-apply on a re-vendor unless upstream bounds the read itself.

10. `src/cuda_backend/{mod,im2col_launch}.rs` (SW-F336) dispatches native CUDA
    im2col outputs above `u32::MAX` elements to a grid-stride kernel with 64-bit
    indexing. The smaller launch stays unchanged. Keep this paired with the
    `candle-kernels` entries in `src/conv.cu` when updating either vendor.

11. `src/quantized/{mod,cuda,dummy_cuda}.rs` — one local addition, not upstream (SW-7378):
    `QTensor::narrow_rows` returns a row range of a quantized matrix. On CUDA it shares the matrix's
    allocation, so `PaddedCudaSlice` holds an `Arc<CudaSlice>` and a start offset, and the kernels are
    passed `padded()`, the view from that offset to the end of the allocation, instead of the whole
    slice. A tensor made any other way starts at offset 0 and passes the same pointer as before.
    candle-llm loads the experts of an MoE layer with it: as allocations of their own, the 30,720
    expert matrices of a Qwen4 q4 tier (576 KiB each) can waste part of every 2 MiB page. See
    *Row ranges share an allocation* below.

Everything else (`src/**`, `tests/**`, `benches/**`, `examples/**`, `README.md`, `LICENSE`) is
byte-for-byte upstream. Diff against an upstream checkout to confirm these are the sole deltas.

## Quantized padding is zeroed

A CUDA `QTensor` is stored with `MATRIX_ROW_PADDING` (512) elements' worth of blocks after its
data. The fast MMQ kernels (`fast_mmq`, any quantized matmul over more than 8 rows) load a tile of
`MMQ_ITER_K` (256) elements per row whatever the row length, so for a row length that is not a
multiple of 256 (YuE stage-2's 5504-wide `down_proj`, every synthetic fixture under 256 wide) the
last row's tile reads blocks out of that padding. Their quants meet zero activations, but each
block's scale is still multiplied in: an inf/NaN f16 scale in the padding turns `0 · scale` into
NaN in the output. Upstream's `quantize*` left the padding uninitialized, so the result depended on
what the stream-ordered pool last stored there — a nondeterministic NaN (sc-24446: the CUDA lane's
`stage2::tests::production_load_upsamples_through_candle_llm` failed with NaN logits on an
unchanged code path). llama.cpp zeroes the same padding for the same reason. With finite padding
the term is an exact `0`, so zeroing it changes no finite result. candle-llm's
`primitives::quant::cuda_tests::quantize_on_load_zeroes_the_padding_mmq_reads` pins it on the CUDA
lane.

## Row ranges share an allocation

The fast MMQ kernels read past the last row of a matrix (above). For a row range that is not the last
one of its matrix, what follows is the next range's blocks instead of zeros. They are finite blocks,
and the activations they meet are zero, so each term is the same exact `0`.

## Untracked operands get no gradient

Upstream's backward walks only the nodes that lead to a `Var`, but inside a multi-input op's arm it
computes and accumulates a gradient for **every** floating operand. A frozen (non-`Var`) weight
used as a matmul rhs — every base projection of an adapter run — therefore costs a full
weight-gradient GEMM (`lhsᵀ · grad`, `[in, out]`) plus a `zeros_like` accumulator, and since that
operand is never a node of the walk its entry is never consumed: it stays in the `GradStore` until
the store drops (sc-25686: the Iris LoRA step peaked at 45 GB on CUDA against MLX's ~15 GB; the
Qwen-Image 2.1 trainer's `DEAD_WEIGHT_GRAD_COPIES` priced the same retention at 3 copies; re-measured
on CUDA after this patch it is 0, and 24 of its 36 `BACKWARD_RETAINED_HIDDEN` chain tensors went with
it). The patch guards each
operand of the multi-input arms (`Binary` add/sub/mul/div/min/max, `WhereCond`, the convolutions,
`SliceScatter0`, `Scatter`/`ScatterAdd`/`IndexAdd`, `Matmul`, `Cat`, and the `CustomOp2`/`CustomOp3`
results) with membership in the walked set; single-input arms are reached only through a walked node
whose one operand is walked, so they need none. A tracked tensor's gradient is unchanged — the same
ops accumulated in the same order — so this changes no trained result; it only stops computing and
storing gradients nobody reads. A `GradStore` from `backward()` now holds `Var` gradients only (the
root's is consumed as before). `candle-gen-iris`'s
`train_parity::backward_stores_gradients_only_for_trainable_tensors` pins it (full, LoRA, LoKr), and
upstream's `grad_tests` / `custom_op_tests` / `conv_tests` / `matmul_tests` / `tensor_tests` pass on
this copy.

## Max-pool backward routes the window gradient

Upstream's `MaxPool2D` backward builds the "is the window maximum" mask, then multiplies the
upsampled gradient by `avg_pool(mask)` — the **fraction** of the window that is maximal. A unique
maximum therefore received `grad / (kh · kw)` (a quarter of the true gradient for the 2×2 pools VGG
uses), a tie received `grad · ties / (kh · kw)` instead of `grad / ties`, and on an odd input
(`h` or `w` not a multiple of the kernel) the nearest-upsampled `[oh, ow]` gradient was stretched over
the whole `[h, w]` input, misaligning every window. The patch divides by the per-window maximum count
(`avg_pool(mask) · kh · kw`), computes the mask and the routed gradient over the covered
`[oh·kh, ow·kw]` region only, and zero-pads the dropped trailing rows / columns — the
`torch.nn.functional.max_pool2d` gradient (which, on ties, picks one index; an even split is the
same total). Only the pool's own gradient changes; its forward is upstream's.

**Who it changes.** Every backward through a candle `max_pool2d`:

* the latent-LPIPS auxiliary loss (`candle-gen/src/train/latent_lpips.rs` `Op::MaxPool`, built by
  `candle-gen-perceptual`), whose gradient now reaches the trainer at the true scale — the trainers
  that declare a latent-LPIPS family are `candle-gen-sdxl` and `candle-gen-kolors` (SDXL),
  `candle-gen-sd3` (SD3) and `candle-gen-z-image` (Flux); `mage`, `anima`, `krea`, `ltx`,
  `qwen-image-2-1`, `lens` and `wan` declare none (`latent_lpips: None`, the loss is refused) and
  run no max-pool backward;
* the Iris restoration trainer's LPIPS-VGG (`candle-gen-iris/src/train/lpips.rs`), whose gradient is
  pinned against torch in `restoration_train_parity`.

In E-LatentLPIPS the first three VGG pools are identities and only the fourth is a real 2×2
max-pool, so before the fix the gradient reaching the latent through the taps behind it was a
quarter of its true value (and misaligned when that layer's spatial size was odd); the shallower
taps were unaffected. A run that weights `latent_lpips_loss` now trains that part of the term at the
strength the weight states. The Iris LPIPS-VGG has five real pools (the last unused), so the fix
matters there for every tap past the first. `tests/grad_tests.rs::max_pool2d_grad` pins
a unique maximum, a tie and an odd trailing row / column on CPU, CUDA and Metal; upstream's
`grad_tests` / `pool_tests` / `conv_tests` / `tensor_tests` pass on this copy. This crate is outside
the workspace, so CI never runs those tests; the CI-run pin is `candle-gen`'s
`train::latent_lpips::tests::max_pool_backward_is_the_finite_difference_gradient` (an f64 central
difference on a tie-free odd input, torch's gradient on the tie case, and the refused stride < kernel
backward).

## Eager behaviour is unchanged outside the guard

Every behavioural line the cherry-picks add is behind `cuda_graph_htod_cache_enabled()` — a
thread-local guard depth that only `enable_cuda_graph_htod_cache` raises:

* `SlicePtrOrNull::params_from_vec` with no guard returns `SlicePtrOrNull::Ptr(dev.clone_htod(..))`,
  the exact call every replaced site made before; `params_from_layout` still returns `Null` for a
  contiguous layout.
* `clone_htod` / `memcpy_htod` with no guard take the unchanged `self.stream.*` call.
* `clone_dtoh` / `memcpy_dtoh` / `to_cpu_storage` call `check_capture_copy`, which returns `Ok(())`
  immediately with no guard.
* The only unconditional differences are type-level: `T: 'static` on `clone_htod` /
  `memcpy_htod` (every candle dtype and every workspace caller satisfies it — the CUDA compile
  lane builds them all) and the `SlicePtrOrNull::Cached` variant, which is constructed only under
  the guard.

In this workspace the guard is held only by the graph runner, and only around its warm-up and
capture steps (`candle-llm` `decode/graph.rs`). The runtime evidence is the CUDA lane: the
existing candle-llm / candle-gen / candle-audio CUDA suites run unchanged against this copy, and
`candle-llm`'s `cuda_graphs` suite checks the layout-bearing ops bit for bit with and without the
guard.

## The parameter cache lives for the process

`f53ed3bf`'s cache (`CUDA_PARAM_CACHE`, `src/cuda_backend/mod.rs`) is a process-global
`HashMap<(DeviceId, Vec<usize>), Arc<CudaSlice<usize>>>` with **no eviction and no public way to
clear it** — neither cherry-pick exposes one, and this vendor adds none (it stays byte-for-byte
upstream). Consequences a consumer must know:

* Every entry keeps its small device buffer — and, through the `CudaSlice`, the CUDA stream it
  was allocated on — alive until the process exits, including after the model whose captures
  created it is unloaded.
* `DeviceId` is per `CudaDevice` instance, and `candle-llm` opens a new device at every load, so a
  reload of the same model adds its own entries rather than reusing the earlier load's.
* Entries are added only under the graph runner's guard (warm-up and capture), keyed by the value
  of a layout's `[dims, strides]`: a decoder step has a few hundred distinct layouts at most.

`candle-llm` therefore prices it **per load**, not per request: a CUDA load the graph runner wraps
admits `graph_param_cache_load_bytes()` (`PARAM_CACHE_ADMISSION_BYTES` = 1 MiB for each of the
16 capturable step token counts in both logits scopes = 32 MiB) on top of its device bound
(`LoadMemoryEstimate::graph_param_cache_bytes`), and what earlier loads left behind is already in
use when a later load or request reads the device's free memory. A process that loads and unloads
graph-captured models many times accumulates up to that allowance per load; restarting the
worker process is what reclaims it. Upstream eviction (or a clear API) would let the provider free
a load's entries at unload — revisit when the candle pin is next bumped.

## Shared model-file progress (sc-27980)

`sceneworks-load-progress` is a tensor-neutral path dependency shared with gen-core. The
safetensors buffered reader reports actual read bytes; mmap creation reports no payload bytes.
Header parsing and shared tensor materialization report the unique logical source ranges they
consume, including views returned through `MmapedFile`. Raw byte decoders and descriptor parsers
use the shared `read_tensor_bytes` / `read_source_byte_sets` adapters; `QStorage::from_data`
observes borrowed mapped packed operands before device upload or host copying. These are source-byte observations,
not measurements of OS disk traffic or page faults. Shared checksums use `with_source_bytes` so
only the synchronous hashing interval reports verification. Repeated views cannot inflate a
file's consumed extent. Explicit selected shard lists supply component totals; readers do not
scan unselected sibling checkpoints.

Retained mmap sources preserve slot attribution and file inventories, while evaluation uses
the current request's observer and a process-unique request ID. A worker thread without an
installed observer retains the source's original captured context. No process-global latest-job
callback is used. Shared GGUF/GGML, pickle/PTH and NumPy readers use the same neutral read/seek
instrumentation; retain these patches and the dependency when re-vendoring.

## Consumers

**A `[patch]` only takes effect in the top-level workspace.** Any consumer that builds these
crates by git with `--features cuda` (SceneWorks, ChatWorks) resolves upstream `candle-core` unless
its own root manifest patches it to this directory — and upstream `1e6aa85e` has no
`enable_cuda_graph_htod_cache`, so such a build does not compile. Add, next to the existing
`candle-kernels` entry:

```toml
[patch."https://github.com/huggingface/candle"]
candle-core = { git = "https://github.com/SceneWorks/inference", rev = "<the pinned inference rev>" }
```

## SW-F329: capped-pool allocation OOM recovery

Only an explicitly installed private proof pool enables the extra allocator path.
Without that pool, `CudaDevice::{alloc,alloc_zeros,clone_htod}` keep the original raw
stream calls and arguments. Constructors, RNG, operators, kernels and numerical
modes are unchanged. On a driver allocation OOM, the capped path records requested
bytes and current/cumulative pool counters before unwind, excludes graph capture,
trims only unused backing in that same pool and retries once only when
checked live bytes plus the request fit the original cap. It never raises/replaces
the pool or resets its watermarks. Non-OOM and observation/trim/retry errors propagate. It performs no context or
stream synchronization: pending frees can remain outstanding and cause refusal,
without invalidating capture on another stream.

The ignored 512 MiB allocator proof validates actual cap enforcement, over-cap
refusal, both device constructors and explicit cuBLAS workspace rebinding. It reports
the actual successful recovery count and whether that count is positive, including
zero/false when the driver directly satisfies allocations. It does not promise to
force fragmentation: allocator reuse attributes do not guarantee a recoverable OOM.
The exact retry policy has CPU-only fake-callback controls; a zero runtime count
provides no successful-retry evidence. Actual bounded full-model anchors establish
model fit and any naturally exercised recovery through pre-cleanup diagnostics.
Neither proof establishes physical smaller-GPU performance.
See NVIDIA CUDA 12.9 `cuMemPoolTrimTo`: asynchronously freed storage can remain
outstanding until synchronization, and live backing cannot be released.

## MAINTENANCE — re-vendor on every candle pin bump

`scripts/bump_pins.py` refuses a candle bump while this copy exists. To bump:

1. Re-copy `candle-core/` from the new revision over this directory (keep this file).
2. Re-apply `cabbc301` and `f53ed3bf` unless the new revision contains them (upstream main after
   2026-06-24 does), and the zeroed quantized padding (`src/quantized/cuda.rs`) unless the new
   revision zeroes it itself, and the untracked-operand backward guards (`src/backprop.rs`) unless
   the new revision skips untracked operands itself, and the pickle storage-size check
   (`src/pickle.rs`, sc-27456) unless the new revision bounds the read itself, and
   `QTensor::narrow_rows` (`src/quantized/`, SW-7378) unless the new revision can share a quantized
   allocation itself — only then can this vendor and its `[patch]` be dropped.
3. Re-apply the shared model-file progress patch above (including request capture and exact
   source-byte tests). Do not replace mmap range consumption with mapped address-space size.
4. Re-derive `Cargo.toml` from the new upstream workspace manifest as described above.
5. Move every pin (`Cargo.toml`, `scripts/check-workspace.py` `PINNED_WORKSPACE_DEPENDENCIES` and
   `VENDORED_PACKAGES`), re-vendor `candle-kernels` and `candle-metal-kernels` (their own
   `VENDORED.md`), regenerate the lock, and run the CUDA lane (`gh workflow run ci.yml -f lanes=windows-cuda`).

## Quantized bytes stay alive while they are copied

Upstream `as_t_slice` in `src/quantized/mod.rs` takes its `Cow` by value and returns a view of it,
so `QStorage::from_data` and `GgmlDType::from_data` read freed memory when the bytes are owned.
`QTensor::data` returns owned bytes for a CUDA or Metal tensor, so moving one to another device
did that. Here the function borrows the bytes. Keep this on a re-vendor unless upstream has it.

## Shared host checkpoint buffers

`src/safetensors.rs` supports `MmapedSafetensors::from_shared_buffers` over immutable
`Arc<Vec<u8>>` buffers. The existing owned-buffer constructor delegates to this path;
no tensor conversion, stored precision, or checkpoint-source identity changes. This
allows generator-owned RAM caching without copying whole shards on cache hits.
