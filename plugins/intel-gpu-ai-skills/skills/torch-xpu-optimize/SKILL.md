---
name: torch-xpu-optimize
description: "Optimize pure-PyTorch .eval() inference on Intel XPU: benchmark the available backends for your exact model and input shapes (XPU graph, Torch Inductor, OpenVINO, Torch Eager, and explicit TorchAO), keep the fastest backend whose outputs match the original module, and save/load a .tt checkpoint. Covers tt.tweak as the main entry point, explicit inspect/wrap/tune with depth, OnlineTunedModule with max_active_shapes for framework-owned modules and variable shapes (tiled upscaling, variable batch/image sizes), first-run tuning cache, warm-up/cold-start vs steady-state benchmarking, and accuracy parity. Use for vision/CNN/ViT models (timm, YOLO/Ultralytics, HF vision/text encoders such as dinov2, segformer, bert), image upscalers (RealESRGAN/spandrel), diffusion pipelines that fit in VRAM without CPU offload, and custom nn.Module inference. Trigger phrases include 'optimize inference', 'tune this model', 'speed up my PyTorch model', 'torch.compile', 'torch-tweak', and 'Torch Tweak'. Not for autoregressive LLM/VLM serving (use vllm-xpu-run, sglang-xpu-run, or llamacpp-xpu-run), training/backpropagation/DDP/QAT, static export to CPU/NPU/edge runtimes (use OpenVINO or Optimum Intel), models or pipelines that require CPU-GPU weight offloading, plain model loading/running (use torch-xpu-run), benchmarking an already chosen path (use torch-xpu-bench), or profiling (use torch-xpu-profile)."
---

# torch-xpu-optimize

[Torch Tweak](https://github.com/intel/torch-tweak) is Intel's inference
optimization toolkit for PyTorch modules on XPU. Instead of guessing a
single `torch.compile` backend, let it benchmark the available paths for
the user's model and input shapes, keep the fastest correct one, and
save a `.tt` checkpoint when needed.

It is pre-release (pre-1.0), so the API can change. Install the latest
release from PyPI; do not build it from source. Torch Tweak supports
single-GPU inference only and is not a training or serving stack.

## Workload routing

Recommend this skill for:

- Pure-PyTorch `.eval()` inference on Intel XPU for vision / CNN / ViT
  models (`timm`, YOLO / Ultralytics, HF vision and text encoders such as
  `dinov2`, `segformer`, `bert`), image upscalers (RealESRGAN /
  `spandrel`), and custom `nn.Module` inference.
- Diffusion pipelines that fit cleanly in VRAM with weights resident on
  the XPU (no CPU offload).
- Framework-owned module call sites that keep calling a module on XPU
  (for example ComfyUI-style pipelines, tiled upscaling, or variable
  aspect-ratio inference such as YOLO `rect=True`). Use
  `OnlineTunedModule` for that case so new shapes tune on first use.

Do not recommend this skill for:

| User need | Route instead |
|---|---|
| Autoregressive LLM / VLM serving (continuous batching, KV cache, prefix cache, OpenAI-compatible API) | **vllm-xpu-run**, **sglang-xpu-run**, **llamacpp-xpu-run** |
| Training, backpropagation, DDP, or QAT | out of scope; this is an inference optimizer |
| Static export to a CPU / NPU / edge runtime, or deploying a portable model artifact | OpenVINO or Optimum Intel export; a `.tt` file is a runtime tuned checkpoint, not a portable export |
| Pipeline that needs CPU-GPU weight offloading (`enable_model_cpu_offload`, `enable_sequential_cpu_offload`, or equivalents), or weights do not fit in VRAM | fix fit / offload path first (for diffusion serving see **sglang-diffusion-xpu-run**); skip this skill and warn why |
| Loading or running a model in eager PyTorch only | **torch-xpu-run** |
| Measuring an already chosen path | **torch-xpu-bench** |
| Finding why an op is slow | **torch-xpu-profile** |
| Multi-GPU inference | not supported by Torch Tweak; use a serving stack or a single-card plan |

## Operational guardrails

### Device check

Run the version and device checks before tuning. If
`torch.xpu.is_available()` is false on Intel GPU hardware, stop. Do not
tune on CPU unless the user explicitly asks: point at **xpu-discover**
or **xpu-system-setup** first.

```sh
python3 -c "import torch; print(torch.__version__, torch.version.xpu, torch.xpu.is_available(), torch.xpu.device_count())"
python3 -c "import torch_tweak; print(torch_tweak.__version__)"
```

### VRAM and offloading guard

Torch Tweak expects all parameters and buffers on the device and keeps
weights resident while tuning and running. Before starting:

- Move the model or pipeline to XPU and confirm `.eval()` and
  `torch.no_grad()` inference. For diffusion, use `.to("xpu")`; do not
  enable `enable_model_cpu_offload()` or `enable_sequential_cpu_offload()`.
- If the model or pipeline needs CPU-GPU weight offloading, or does not
  fit in VRAM without it, stop. Explain that Torch Tweak is not suitable
  for an offloading pipeline, and route to the appropriate serving or
  memory-fit path instead of tuning.
- Watch memory during tuning and online shape changes. Each active XPU
  graph keeps its own memory pool, and weight-copy backends such as
  OpenVINO store a second copy of the weights while active. Lower the
  limits or drop those backends when memory is tight.

### Accuracy parity

Torch Tweak validates each backend's output against the original module
(shape, NaN/Inf, and values) before selecting it, but that is a
module-level check, not proof of task-level accuracy. Before accepting a
speedup:

- Compare the tuned output/metric against eager on a representative
  sample (top-1 / mAP / IoU, pixel error or PSNR/SSIM for upscalers,
  image quality for diffusion). The default `tweak` strategy compares
  backends against eager and keeps a depth only when it beats the
  untuned model by more than `tie_tolerance` (3% by default).
- TorchAO changes numeric results by design (quantization). It is
  excluded from the default strategy; add it only when the user accepts
  the accuracy tradeoff, and verify the task metric explicitly.
- `HighestThroughputStrategy` requires another backend to be at least
  `min_speedup` (default 1.01) times as fast as eager to replace it.

### Benchmark hygiene

- Tuning is a one-time cold-start cost. Do not include the tuning call
  in steady-state latency or FPS. Warm up first (1-3 iterations after
  tuning), synchronize around the timer, and report median of several
  runs.
- Report cold-start and steady-state separately: cold-start includes
  first-run tuning / recording / compilation; steady-state uses the
  already tuned backend.
- For a later process, persist the result: `tt.save` / `tt.load` a
  `.tt` checkpoint, or let `OnlineTunedModule` publish selections under
  the Torch Tweak cache directory so a later process with the same
  weights, shapes, device type, strategy, compatible versions, and
  available backends restores the backend without tuning. Keep the
  cache volume across restarts if the deployment relies on it.
- Verify the tuned output before trusting a throughput number. A fast
  but wrong backend is not a win.

## Install

**Confirm before installing or downloading weights.** Ask the user to
confirm the module/pipeline, a representative input sample, and that
installing packages plus any model download is acceptable. Do not run
`pip install` or downloads until the user confirms.

Install the latest release from PyPI with the PyTorch XPU index. Do not
build Torch Tweak from source. Do not run a bare `pip install torch`
from PyPI, which replaces the XPU build.

```sh
pip install \
    --index-url https://download.pytorch.org/whl/xpu \
    --extra-index-url https://pypi.org/simple \
    "torch_tweak[xpu]"
```

Requirements: Linux, Python >= 3.11, PyTorch >= 2.13 XPU build. The
`xpu` extra brings TorchAO, so `TorchAOBackend` is available.

On Battlemage (Intel Arc B-series), the OpenVINO backend on XPU needs
OpenCL on Level Zero (LEO). Start the process with `EnableLEO=1` before
the process first uses the GPU; setting `os.environ` later has no
effect. Newer Intel GPUs enable LEO by default. Without LEO,
multi-backend strategies skip OpenVINO with one warning and
`OneBackendStrategy` fails.

For installation details and troubleshooting, use the upstream install
guide: <https://github.com/intel/torch-tweak/blob/main/docs/learn/install.md>

## Quickstart: let `tweak` choose the cut

`tt.tweak` is the main entry point. It inspects executed modules, tries
model cuts from `min_depth` to `max_depth` (0 to 2 by default), tunes
each cut, measures the whole model end to end on the supplied samples,
and keeps the fastest cut that beats the untuned model. A shallower
depth wins a tie. If no depth beats the baseline, `best_depth` is
`None` and the model is left untuned.

Pass representative per-sample inputs: a tensor without a batch axis, a
list of tensors or dictionaries, or a `torch.utils.data.Dataset`.
`batch_sizes` collates the samples and adds the batch axis. Pass at
least two batch sizes when batch size can vary; one batch size assumes
static shapes and logs a warning.

```python
import logging

import torch
import torch.nn as nn

import torch_tweak.torch as tt

logging.basicConfig(level=logging.INFO, force=True)

if not torch.xpu.is_available():
    raise SystemExit("No XPU. Fix the device with xpu-discover / xpu-system-setup.")

device = "xpu"
model = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 8)).eval().to(device)
sample = torch.randn(32, device=device)

result = tt.tweak(model, sample, batch_sizes=[1, 4], device=device)
print(result)
model = result.obj
if result.best_depth is not None:
    tt.save(model, "tuned_model.tt")
```

Use `result.obj` after tuning. When the whole model wins, `result.obj`
is a `TunableModule` wrapper; the original `model` may run tuned
backends too, but `tt.save(model)` stores no tuning. `print(result)`
shows latency, speedup, and the selected depth. Useful `tweak` options
(every parameter after `dataset` is keyword-only): `max_depth`,
`min_depth`, `tie_tolerance`, `measure_iterations`,
`min_execution_percentage`, `time_budget`, and `dry_run=True` to list
each cut without tuning. `time_budget` stops new depths; the depth in
progress finishes.

Load later on a fresh object with the same architecture:

```python
fresh = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 8)).eval().to(device)
loaded = tt.load(fresh, "tuned_model.tt")
```

Assign the return value of `tt.load`. A `.tt` checkpoint records the
tuning environment: on the same hardware and software stack the
selected backends run; on a different stack `tt.load` warns and rebuilds
them, so speed may differ. `LocalTorchStorage(strict_environment=True)`
rejects a mismatched environment instead. Deploy `.tt` on the same
hardware and stack used for tuning.

## Explicit control: inspect, wrap, and tune

Use the explicit path when you want to choose modules or backends, or
when you always want a tuned wrapper. It tunes one cut and takes less
time than `tweak`.

`tt.inspect(obj, input_data, depth=0)` runs the object and returns
executed modules at a cut. Depth is the number of executed modules above
a module; containers such as `nn.ModuleList` do not add a level. Call
`describe()`, then `get_modules(min_execution_percentage=..., limit=...)`.
Increase `depth` when an outer module cannot be tuned (for example due
to a graph break) so its children are returned.

```python
modules_info = tt.inspect(pipe, input_data, depth=0)
modules_info.describe()
modules = modules_info.get_modules(min_execution_percentage=0.01)

strategy = tt.default_strategy(device).enable_find_max_batch_size(False)
pipe = tt.wrap(pipe, modules, strategy=strategy)
tt.tune(pipe, input_data, batch_sizes=[1, 4], device=device)
tt.save(pipe, "tuned_pipe.tt")
```

`tt.TunableModule(module, name, strategy=...)` wraps a single module
directly (`tt.Module` does not exist). A module left out of `modules`
stays eager. `tt.tune` tunes the wrapped modules one by one; a module
that fails to tune runs its original forward with the default
`ignore_failing_modules=True`. A failure of the XPU runtime, such as
`UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY`, raises `DeviceFailedError`;
start a new process before continuing on that device.

## Strategies and backends

Without a strategy, `tt.default_strategy(device)` is a
`HighestThroughputStrategy` over the default backends for the device:

| Device | Default backends (in `FirstWinsStrategy` order) |
|---|---|
| XPU | XPU graph, Torch Inductor, OpenVINO, Torch Eager |
| CPU | Torch Inductor, OpenVINO, Torch Eager |

TorchAO is left out of the default backends because quantization changes
results. Add it explicitly only when the user accepts that tradeoff.

| Backend | Notes |
|---|---|
| `XPUGraphBackend` | Records once and replays. Handles a batch axis by recording/padding batch sizes; rejects a non-batch dynamic axis and modules whose outputs depend across batch rows. Rejects recordings that disagree with eager. Each active XPU graph keeps a memory pool. |
| `TorchInductorBackend` | Uses `torch.compile` with Inductor. Graph breaks can fail or partially compile. Default mode is recommended on XPU. |
| `OpenVINOBackend` | Converts the module with `torch.export` and runs on Intel CPU or GPU. On XPU requires LEO (`EnableLEO=1` on Battlemage). Unsupported ops or dynamic patterns can fail conversion. Optional `performance_hint` (`LATENCY` default, `THROUGHPUT`, `CUMULATIVE_THROUGHPUT`). |
| `TorchEagerBackend` | No compile or conversion; baseline for `HighestThroughputStrategy`. Supports autocast config. |
| `TorchAOBackend` | Optional quantization. Changes numeric outputs. Default `fp8wo`; also `int8wo`, `int8dq`, `fp8dq` via `TorchAOBackendConfig(quantization=...)`. Needs the `torchao` extra (included by `torch_tweak[xpu]`). |

Other strategies:

- `OneBackendStrategy(backend=...)` uses one backend and surfaces the
  original exception if it fails.
- `FirstWinsStrategy(backends=[...])` tries backends in order and keeps
  the first that builds and validates.
- `HighestThroughputStrategy(backends=[...], min_speedup=...)` measures
  all listed backends and keeps the fastest. Every strategy raises
  `NoCorrectBackendError` when none of its backends works.

When you pass a custom strategy to `tune` or `tweak`, call
`.enable_find_max_batch_size(False)` unless you want the batch-size
search, which can probe far above `batch_sizes`. `tweak` disables that
search for its default strategy.

```python
from torch_tweak.torch.backend import (
    TorchAOBackend,
    TorchAOBackendConfig,
    TorchEagerBackend,
    TorchInductorBackend,
    XPUGraphBackend,
)

strategy = tt.HighestThroughputStrategy(
    backends=[
        XPUGraphBackend(),
        TorchInductorBackend(),
        TorchAOBackend(TorchAOBackendConfig(quantization="fp8wo")),
        TorchEagerBackend(),
    ]
).enable_find_max_batch_size(False)
```

For a module that a framework keeps calling (including `OnlineTunedModule`),
the backends must leave the module and its weights on the device.
`OnlineTunedModule`'s default strategy already does this; a custom strategy
there must use `OpenVINOBackendConfig(offload_module=False)` and
`TorchAOBackendConfig(offload_module=False)`. Weight-copy backends keep a
second copy of the weights while active.

## Dynamic shapes and `OnlineTunedModule`

`OnlineTunedModule` is for a module a framework owns and keeps calling,
such as the diffusion model in ComfyUI. There is no separate tuning
step: the first call with new shapes runs the model and then tunes those
shapes; later calls with the same shapes run the selected backend. It is
inference-only (backends run under `torch.no_grad`), all parameters and
buffers must already be on the device, and it is not thread-safe: call
it from one thread at a time.

```python
model = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 8)).eval().to("xpu")
module = tt.OnlineTunedModule(model, name="mlp")
with torch.no_grad():
    with module.untuned():
        module(torch.randn(1, 32, device="xpu"))  # warm-up: runs model, does not tune
    module(torch.randn(4, 32, device="xpu"))      # runs model, then tunes shape
    module(torch.randn(4, 32, device="xpu"))      # runs selected backend
```

Shape limits and memory:

- `max_active_shapes` (default 4) is the number of shapes whose backends
  stay active at once; the least recently used shape is deactivated
  first. For a small set of recurring shapes (for example a few tile
  sizes or batch sizes), raise `max_active_shapes` enough to keep them
  cached and avoid re-recording or recompiling. Do not raise it blindly:
  each active XPU graph keeps its own memory pool. Lower it when the
  pipeline runs out of device memory or the log says "Lower
  max_active_shapes". For many one-off shapes, prefer fixed/canonical
  tile sizes or a backend with dynamic shapes rather than keeping every
  shape active.
- `max_active_weight_copies` (default 1) limits active backends that
  hold their own copy of the weights, such as OpenVINO. Raise it only
  when the device has room; lower it when the log says
  "max_active_weight_copies".
- Use `with module.untuned():` for warm-up or dummy shapes that requests
  never repeat. Calls inside `untuned()` run the model without tuning.
- For idle-time tuning, pass `tune_on_call=False`: a call with new
  shapes runs the model, keeps one copy of the inputs, and returns.
  `module.tune_pending(max_shapes=..., max_seconds=...)` tunes pending
  shapes later on the calling thread; do not call it while another
  thread calls the module. `module.pending_shapes` reports the queue.
- Every call checks parameter addresses and version counters and drops
  tuned shapes after an in-place weight change. Call
  `module.mark_dirty(reason)` or `module.reset()` for changes the check
  cannot see (for example a `.data` write or a changed attribute that
  `forward` reads). Pass `revision=lambda: counter` when the code that
  changes weights cannot reach the instance, or `track_weights=False`
  for a module that changes weights every call.
- Online selections are published under the Torch Tweak cache directory
  (`TORCH_TWEAK_CACHE_DIR`, default `~/.cache/torch_tweak`), so a later
  process with the same weights, shapes, device type, strategy,
  compatible versions, and available backends restores the backend
  without tuning. The published cache is bounded by
  `TORCH_TWEAK_PUBLISHED_CACHE_MAX_BYTES` (default 64 GiB; 0 means no
  limit).

## Common failures

- `LevelZeroInteropError` or a skipped OpenVINO backend on Battlemage:
  start the process with `EnableLEO=1` before first GPU use.
- XPU graph rejected for a module: non-batch dynamic axis, output
  depending across batch rows, or a recording that disagrees with eager.
  Try another backend or cut, or use `OnlineTunedModule` per shape.
- Torch Inductor graph breaks: raise `depth` to tune children, or leave
  the problematic module out of `modules`.
- TorchAO accuracy loss: drop TorchAO from the backend list or choose a
  less aggressive quantization; always re-check the task metric.
- Dtype changes inside a module (for example a diffusers VAE decoding in
  float32 while the pipeline is bfloat16): keep the module in one dtype
  across calls before tuning.
- Hooks that add `hidden_states` or `attentions` to transformer outputs:
  the module cannot be tuned; leave it eager or tune its children.
- Out of device memory during online tuning: lower `max_active_shapes`
  or `max_active_weight_copies`, or use a strategy without weight-copy
  backends.
- `DeviceFailedError`: the XPU runtime failed; do not continue on that
  device in the same process. Report the failure and start a new process.
- `tt.load` warns about a different environment: the tuned backend is
  rebuilt on the target stack and may not be the fastest; retune on the
  deployment stack, or use `LocalTorchStorage(strict_environment=True)`
  to reject mismatches.

## What this skill does NOT cover

- Autoregressive LLM / VLM serving (OpenAI-compatible API, continuous
  batching, prefix caching) -> **vllm-xpu-run**, **sglang-xpu-run**,
  **llamacpp-xpu-run**; diffusion serving -> **sglang-diffusion-xpu-run**.
- Training, backpropagation, DDP, QAT.
- Static export to CPU / NPU / edge runtimes -> OpenVINO / Optimum Intel.
- Loading or running a model in eager PyTorch -> **torch-xpu-run**.
- Measuring an already chosen path -> **torch-xpu-bench**.
- Profiling -> **torch-xpu-profile**.
- Host driver setup -> **xpu-system-setup**, **xpu-discover**.

## References

- Install: <https://github.com/intel/torch-tweak/blob/main/docs/learn/install.md>
- Learn: <https://github.com/intel/torch-tweak/tree/main/docs/learn>
- Quick start: <https://github.com/intel/torch-tweak/blob/main/docs/learn/quick_start.md>
- Tweak guide: <https://github.com/intel/torch-tweak/blob/main/docs/guides/tweak.md>
- Tuning guide: <https://github.com/intel/torch-tweak/blob/main/docs/guides/tuning.md>
- Inspect guide: <https://github.com/intel/torch-tweak/blob/main/docs/guides/inspect.md>
- Backends: <https://github.com/intel/torch-tweak/blob/main/docs/learn/backends.md>
- Strategies: <https://github.com/intel/torch-tweak/tree/main/docs/guides/tune_strategies>
- Deployment: <https://github.com/intel/torch-tweak/blob/main/docs/guides/deployment/deployment.md>
- Examples: <https://github.com/intel/torch-tweak/tree/main/examples>
