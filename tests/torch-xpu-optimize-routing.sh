#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Routing and load-bearing prose checks for torch-xpu-optimize.
#
# Run from the repo root:
#     bash tests/torch-xpu-optimize-routing.sh

set -euo pipefail
cd "$(dirname "$0")/.."

ROOT="plugins/intel-gpu-ai-skills/skills"
OPT="$ROOT/torch-xpu-optimize/SKILL.md"
RUN="$ROOT/torch-xpu-run/SKILL.md"
BENCH="$ROOT/torch-xpu-bench/SKILL.md"
SNIPPETS="$ROOT/torch-xpu-bench/references/non-llm-snippets.md"
PROFILE="$ROOT/torch-xpu-profile/SKILL.md"
DETECT="$ROOT/xpu-model-type-detect/SKILL.md"
MIGRATE="$ROOT/cuda-to-xpu-migration/SKILL.md"
REPORT="$ROOT/cuda-to-xpu-migration/templates/migration_report.md"
DEPLOY="$ROOT/xpu-deploy-plan/SKILL.md"

pass=0
fail=0
ok()  { printf '  [OK]   %s\n' "$1"; pass=$((pass+1)); }
err() { printf '  [FAIL] %s\n' "$1"; fail=$((fail+1)); }

desc_line() {
    awk '/^description:/{print; exit}' "$1"
}

check_has() {
    local file="$1" pattern="$2" label="$3"
    if grep -qF "$pattern" "$file"; then
        ok "$label"
    else
        err "$label (missing '$pattern' in $file)"
    fi
}

check_desc_has() {
    local file="$1" pattern="$2" label="$3"
    if desc_line "$file" | grep -qF "$pattern"; then
        ok "$label"
    else
        err "$label (missing '$pattern' in description of $file)"
    fi
}

# 1. New skill description claims the optimization job and disambiguates
#    the workloads that belong to other skills.
D=$(desc_line "$OPT")
for term in "Torch Tweak" "pure-PyTorch" "Intel XPU" "XPU graph" "Torch Inductor" "OpenVINO" "TorchAO"; do
    if printf '%s\n' "$D" | grep -qF "$term"; then
        ok "optimize description names '$term'"
    else
        err "optimize description missing '$term'"
    fi
done
for term in "Not for autoregressive LLM/VLM serving" "vllm-xpu-run" "sglang-xpu-run" "llamacpp-xpu-run" "training" "static export" "offloading"; do
    if printf '%s\n' "$D" | grep -qF "$term"; then
        ok "optimize description disambiguates '$term'"
    else
        err "optimize description missing disclaimer '$term'"
    fi
done

# 2. Load-bearing facts in the new skill.
for term in \
    "pre-release" \
    "latest release from PyPI" \
    "do not build it from source" \
    "download.pytorch.org/whl/xpu" \
    "torch_tweak[xpu]" \
    "single-GPU" \
    "VRAM and offloading guard" \
    "enable_model_cpu_offload" \
    "Accuracy parity" \
    "cold-start" \
    "steady-state" \
    "main entry point" \
    "tt.tweak" \
    "result.obj" \
    "tt.save" \
    "tt.load" \
    "tt.inspect" \
    "depth=0" \
    "tt.Module" \
    "tt.TunableModule" \
    "OnlineTunedModule" \
    "max_active_shapes" \
    "max_active_weight_copies" \
    "untuned()" \
    "EnableLEO=1" \
    "tt.tune" \
    "DeviceFailedError"; do
    check_has "$OPT" "$term" "optimize skill covers '$term'"
done
if grep -Eq 'max_active([^_]|$)' "$OPT"; then
    err "optimize skill uses stale/ambiguous 'max_active' parameter"
else
    ok "optimize skill uses max_active_shapes / max_active_weight_copies"
fi
if [ "$(wc -l < "$OPT")" -le 500 ]; then
    ok "optimize skill stays under 500 lines"
else
    err "optimize skill exceeds 500 lines"
fi

# 3. Existing skills point to torch-xpu-optimize and keep the boundary.
check_has "$RUN" "torch-xpu-optimize" "torch-xpu-run body mentions optimize"
check_has "$RUN" "Module tuning and \`.tt\` checkpoints" "torch-xpu-run scope excludes tuning"

check_has "$BENCH" "torch-xpu-optimize" "torch-xpu-bench body mentions optimize"
check_has "$BENCH" "Module tuning, backend search" "torch-xpu-bench scope excludes tuning"
check_has "$SNIPPETS" "torch-xpu-optimize" "non-llm snippets point at optimize"

check_has "$PROFILE" "torch-xpu-optimize" "torch-xpu-profile body mentions optimize"

check_desc_has "$DETECT" "torch-xpu-optimize" "model-type-detect description routes to optimize"
check_desc_has "$DETECT" "vllm-xpu-run" "model-type-detect keeps LLM serving boundary"
check_has "$DETECT" "Loader and optimization routing" "model-type-detect has routing section"
check_has "$DETECT" "torch-xpu-optimize" "model-type-detect body mentions optimize"

check_has "$MIGRATE" "torch-xpu-optimize" "migration skill mentions optimize"
check_has "$MIGRATE" "torchvision" "migration skill flags disabled XPU vision fast paths"
check_has "$REPORT" "Torch Tweak" "migration report template mentions Torch Tweak"
check_has "$DEPLOY" "torch-xpu-optimize" "deploy-plan runtime table mentions optimize"

# 4. Catalog, README, generated agents index, and marketplace stay aligned.
if grep -A2 '^optimize:' catalog/bundles.yaml | grep -q 'torch-xpu-optimize'; then
    ok "catalog bundles include optimize -> torch-xpu-optimize"
else
    err "catalog bundles missing optimize bundle entry"
fi
check_has README.md "### Optimize" "README has Optimize section"
check_has README.md '`torch-xpu-optimize`' "README lists torch-xpu-optimize"
check_has agents/AGENTS.md "torch-xpu-optimize" "agents/AGENTS.md includes optimize"
if python3 - <<'PY'
import json, re
from pathlib import Path
mp = json.loads(Path('.claude-plugin/marketplace.json').read_text(encoding='utf-8'))
plugins = {p['name']: p for p in mp['plugins']}
assert 'torch-xpu-optimize' in plugins
text = Path('plugins/intel-gpu-ai-skills/skills/torch-xpu-optimize/SKILL.md')
m = re.search(r'^description:\s*(.+)$', text.read_text(encoding='utf-8'), re.MULTILINE)
assert m
val = m.group(1).strip()
if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
    val = val[1:-1]
assert plugins['torch-xpu-optimize']['description'] == val
assert plugins['torch-xpu-optimize']['source'] == './plugins/intel-gpu-ai-skills/skills/torch-xpu-optimize'
detect = plugins['xpu-model-type-detect']['description']
for term in ['torch-xpu-optimize', 'vllm-xpu-run', 'sglang-xpu-run', 'llamacpp-xpu-run']:
    assert term in detect, term
PY
then
    ok "marketplace carries optimize routing"
else
    err "marketplace missing optimize routing"
fi

printf '\n%d passed, %d failed\n' "$pass" "$fail"
exit $((fail > 0))
