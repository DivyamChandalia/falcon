---
name: falcon
description: Launch, observe, log, and kill Kubernetes Jobs with Falcon. Use for GPU or CPU Jobs requested by the user.
---

# Falcon

Call `falcon` directly. Use the same commands a human uses; never wrap Falcon in an interactive shell or `conda activate`.

## Commands

- `falcon h100x2 --name experiment -- python train.py`
- `falcon -c 8 -m 32Gi -- python preprocess.py`
- `falcon logs JOB --no-follow --tail 100`
- `falcon metrics JOB --interval 60`
- `falcon kill JOB`

## Behavior

- Launch the Job, report its name, and return. Do not add `-f`, wait, poll, fetch logs, or observe utilization unless the user explicitly asks to follow or verify it.
- If the user asks to observe the Job or ensure utilization is sufficient, use `metrics`; its GPU, VRAM, CPU, and memory percentages are based on current allocation.
- For GPU Jobs, tune batch/concurrency/model settings to maximize GPU compute and VRAM utilization whenever the workload allows; do not request idle GPUs or inflate host resources solely to chase utilization.
- Eviction policy uses 60-second averages per GPU: H100 and PRO6000 need at least 75% GPU utilization and 60 GiB VRAM in use (`vram_gib_per_gpu` in `metrics`); A6000 and 2080Ti need at least 10% GPU utilization, and VRAM is not checked.
- Falcon automatically leaves a 1 GiB memory safety buffer. Use `-m` only when the user explicitly requests a memory value or the workload demonstrably needs it.
- For status, events, manifests, scheduling details, or anything outside launch/log/metrics/kill, use one targeted `kubectl` command.
- Coder-owned names (`coder-<user>-<workspace>`) are lifecycle-managed by Coder: `falcon kill`, `falcon clean`, and dashboard Delete remove the workspace through Coder, while dashboard Restart uses Coder's stop/start lifecycle. Never delete their Jobs directly with `kubectl`.
