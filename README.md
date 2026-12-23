# Two-Node DGX Spark Deployment Guide: `sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4`

Deployment runbook for serving `sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4` (Mistral 5 Nano 95B-A7B Preview, NVFP4-repacked routed experts) across a two-node NVIDIA DGX Spark cluster using Docker Compose, Ray, custom vLLM (`TP=2`), and FlashInfer's `sm_121a` CUTLASS NVFP4 MoE backend over ConnectX-7 RoCEv2.

Mirrors the `qwen38-flash-cluster` start/stop/status workflow via [`nemochonk.sh`](nemochonk.sh).

## Cluster Topology & Repository Files

- **Locally Built Image:** `vllm-nemochonk-nvfp4:sm121-local` (built from [`vllm-build/`](vllm-build/), vendored from `sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark@50c9389` with `ray[default]` baked in, synced to `dgx-2` via `docker save`/`load`)
- **Model Checkpoint:** `sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4` (~66.2 GB on disk, Mistral consolidated layout with `params.json` and `tekken.json`)
- **Served Model Name:** `nemochonk-nano-nvfp4`
- **Parallelism:** Tensor Parallelism `TP=2` (`1` GPU per node — untested upstream on `sojufx`'s SM121 patch; see [Troubleshooting](#5-troubleshooting--known-gotchas) for the `2 × TP=1` fallback)
- **License:** `mistral-5-ecosystem-open-weight-license` (separate commercial agreement required for Model-as-a-Service operators or organizations with annual revenue above $1B); vendored patches under [`vllm-build/`](vllm-build/) are Apache-2.0 (see [`vllm-build/LICENSE`](vllm-build/LICENSE) and [`vllm-build/NOTICE`](vllm-build/NOTICE)).

| Node | Role | Management Host | ConnectX-7 Subnet 1 (`enp1s0f1np1`) | ConnectX-7 Subnet 2 (`enP2p1s0f1np1`) | Active RDMA HCAs |
| --- | --- | --- | --- | --- | --- |
| `dgx-1` | Ray Head + vLLM API (`:8000`) | `dgx-1` | `HEAD_IP` (in `.env`) | `dgx-1` RDMA link 2 | `rocep1s0f1`, `roceP2p1s0f1` |
| `dgx-2` | Ray Worker (`TP` Rank 1) | `dgx-2` | `WORKER_IP` (in `.env`) | `dgx-2` RDMA link 2 | `rocep1s0f1`, `roceP2p1s0f1` |

| Path | Purpose |
| --- | --- |
| [`.env.example`](.env.example) | Template for cluster IPs, ports, and optional `HF_TOKEN` (copy to `.env`) |
| [`nemochonk.sh`](nemochonk.sh) | Start, stop, restart, and check both nodes (matches `qwen38.sh` workflow) |
| [`build-image.sh`](build-image.sh) | Clone pinned Mistral fork, apply `vllm-build/patches/`, build `vllm-nemochonk-nvfp4:sm121-local`, and sync to `dgx-2` |
| [`head/docker-compose.yml`](head/docker-compose.yml) | Head service (`vllm-nemochonk-head`) for `dgx-1` |
| [`worker/docker-compose.yml`](worker/docker-compose.yml) | Worker service (`vllm-nemochonk-worker`), synced automatically to `dgx-2:~/nemochonk-nano-cluster/docker-compose.yml` on `start` |
| [`vllm-build/`](vllm-build/) | Self-contained custom vLLM build context (`Dockerfile`, SM121 & Florian patches, FlashInfer scripts, `q2head`, tuning configs) |

---

## 1. One-Time Cluster Setup

### 1.1 Stage Project to `dgx-1` & Configure `.env`

Upload this directory to `dgx-1:~/nemochonk-nano-cluster` via SFTP or `rsync` (only `dgx-1` needs the repo; `nemochonk.sh` syncs `worker/docker-compose.yml` and `.env` to `dgx-2` automatically):

```bash
# From your workstation
rsync -av --exclude 'vllm-build/engine' ./ dgx-1:~/nemochonk-nano-cluster/
```

Run all remaining commands below from **`dgx-1`**.

Create your local `.env` from [`.env.example`](.env.example) and set `HEAD_IP` and `WORKER_IP` to the ConnectX-7 Subnet 1 IPs of `dgx-1` and `dgx-2` (plus `HF_TOKEN` if needed):

```bash
cd ~/nemochonk-nano-cluster
cp .env.example .env
```

### 1.2 Set Up Passwordless SSH to `dgx-2`

[`nemochonk.sh`](nemochonk.sh) and [`build-image.sh`](build-image.sh) run SSH with `BatchMode=yes`, so key-based SSH from `dgx-1` to `dgx-2` (and `dgx-2`'s ConnectX-7 IP, `WORKER_IP` in `.env`) is required:

```bash
ssh-copy-id dgx-2
ssh -o BatchMode=yes dgx-2 true
ssh -o BatchMode=yes <WORKER_IP> true
```

### 1.3 Verify RDMA Links, Jumbo Frames (`MTU 9000`), Docker Compose, Disk, and Memory

Confirm at least ~120 GB free disk space on `dgx-1` (for the ~66.2 GB checkpoint plus image build layers) and ~100 GB on `dgx-2`, `mtu 9000` on both ConnectX-7 interfaces, and `state ACTIVE` on both RDMA ports:

```bash
rdma link && ip -o link show | grep -E "enp1s0f1np1|enP2p1s0f1np1"
ping -c 2 <WORKER_IP> && ping -c 2 <DGX2_RDMA_IP_2>
docker compose version && nvidia-smi && df -h ~ && free -h
ssh dgx-2 "rdma link && ip -o link show | grep -E 'enp1s0f1np1|enP2p1s0f1np1' && docker compose version && nvidia-smi && df -h ~ && free -h"
```

### 1.4 Build the Custom vLLM Image & Sync to `dgx-2`

Mistral's unpatched vLLM fork cannot load `sojufx`'s `PackNvfp4RoutedExperts` checkpoint format. [`build-image.sh`](build-image.sh) clones Mistral's pinned fork into `vllm-build/engine/`, applies [`vllm-build/patches/`](vllm-build/patches/), builds `vllm-nemochonk-nvfp4:sm121-local` (~20–30 min on `dgx-1`, with `ray[default]` baked in), and streams the image to `dgx-2` over ConnectX-7 (`WORKER_IP` from `.env`):

```bash
cd ~/nemochonk-nano-cluster
bash build-image.sh
```

*(Pass `SYNC=0 bash build-image.sh` to build only on `dgx-1` first, or `SYNC_HOST=dgx-2 bash build-image.sh` to copy over the `dgx-2` SSH alias.)*

### 1.5 Download & Sync Model Weights

Download `sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4` (~66.2 GB) on `dgx-1` and sync it to `dgx-2` over ConnectX-7 (`<WORKER_IP>`, or `dgx-2`):

```bash
hf download sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4

ssh dgx-2 "mkdir -p ~/.cache/huggingface/hub"
rsync -a --info=progress2 \
  ~/.cache/huggingface/hub/models--sojufx--NemoChonk-Nano-95B-A7B-Preview-NVFP4 \
  <WORKER_IP>:~/.cache/huggingface/hub/
```

*(Confirm `params.json` and `tekken.json` are present inside the snapshot folder.)*

---

## 2. Start, Stop & Verify

### 2.1 Manage the Cluster with `nemochonk.sh`

[`nemochonk.sh`](nemochonk.sh) mirrors `qwen38.sh`: it tears down both nodes first, creates persistent JIT cache directories (`~/.cache/flashinfer`, `~/.cache/vllm`, `~/.triton`) on both nodes, syncs Compose files to remote nodes, starts head, waits for Ray head readiness (failing fast with the last 40 log lines if the container exits), starts worker in detached mode (`up -d`), and returns immediately.

**Option A: Run inside `dgx-1` (recommended, one SSH session)**

```bash
cd ~/nemochonk-nano-cluster
bash nemochonk.sh start     # tear down both, sync worker, start head -> worker in background
bash nemochonk.sh status    # compose ps on both nodes, Ray status, and API health
bash nemochonk.sh restart   # same as start
bash nemochonk.sh stop      # stop worker then head
```

**Option B: Run from your laptop via `ProxyJump` (no Git clone needed on `dgx-1`)**

Add to `~/.ssh/config` on your laptop (requires `AllowTcpForwarding yes` in `sshd_config` on `dgx-1`):

```sshconfig
Host dgx-1
  HostName <DGX1_HOST>

Host dgx-2
  ProxyJump dgx-1
```

Then run from your local repo:

```bash
HEAD_HOST=dgx-1 WORKER_HOST=dgx-2 bash nemochonk.sh start
HEAD_HOST=dgx-1 WORKER_HOST=dgx-2 bash nemochonk.sh status
HEAD_HOST=dgx-1 WORKER_HOST=dgx-2 bash nemochonk.sh stop
```

Optional overrides: `HEAD_HOST` (empty = local), `WORKER_HOST` (`dgx-2`), `REMOTE_DIR` (`~/nemochonk-nano-cluster`) via environment; `API_HOST` (`0.0.0.0`), `API_PORT` (`8000`), `RAY_PORT` (`6379`), `HF_TOKEN` via `.env` or environment.

<details>
<summary>Manual Docker Compose commands (without nemochonk.sh)</summary>

Run from `~/nemochonk-nano-cluster` on `dgx-1` after copying `worker/docker-compose.yml` and `.env` to `dgx-2:~/nemochonk-nano-cluster/`:

```bash
# Start (head first, then worker)
docker compose -p nemochonk-nano-cluster --env-file .env -f head/docker-compose.yml up -d
ssh dgx-2 "docker compose -p nemochonk-nano-cluster --env-file ~/nemochonk-nano-cluster/.env -f ~/nemochonk-nano-cluster/docker-compose.yml up -d"

# Stop (worker first, then head)
ssh dgx-2 "docker compose -p nemochonk-nano-cluster --env-file ~/nemochonk-nano-cluster/.env -f ~/nemochonk-nano-cluster/docker-compose.yml down"
docker compose -p nemochonk-nano-cluster --env-file .env -f head/docker-compose.yml down
```

</details>

### 2.2 Monitor Startup Logs

Cold start typically takes ~5–10 minutes for weight loading, `sm_121a` FlashInfer CUTLASS NVFP4 kernel compilation, load-time NVFP4 trunk quantization, and CUDA graph capture (subsequent starts reuse `~/.cache/flashinfer`, `~/.cache/vllm`, and `~/.triton`):

```bash
docker logs -f --tail 30 vllm-nemochonk-head
```

### 2.3 Verify Ray Cluster & Loaded Backend

```bash
docker exec vllm-nemochonk-head ray status
docker logs vllm-nemochonk-head 2>&1 | grep -iE "flashinfer|nvfp4|cutlass|mtp|kv cache|all-reduce|error" | tail -n 40
```

Expected:
- `2` active Ray nodes with `2.0/2.0 GPU` allocated.
- FlashInfer CUTLASS NVFP4 MoE selected for `sm_121a` (no fallback to `humming` or `marlin`).
- Available KV cache memory printed for `TP=2` without OOM warnings.

### 2.4 Smoke Test the OpenAI-Compatible API

Mistral's recommended sampling parameters are `temperature=1.0`, `top_p=1.0`, and `min_p=0.005` (vLLM does not apply `min_p` by default, so include it per request), and `reasoning_effort` accepts only `low`, `high` (default), or `max` (thinking cannot be disabled):

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nemochonk-nano-nvfp4",
    "messages": [{"role": "user", "content": "Reply with OK if two-node TP=2 inference is working."}],
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005,
    "reasoning_effort": "low",
    "max_tokens": 256
  }' | python3 -m json.tool
```

*(Using `reasoning_effort: "low"` with `max_tokens: 256` helps keep reasoning tokens from exhausting the budget before returning `OK`.)*

---

## 3. Benchmarking & Reference Baseline

Use the following `.env` file on your client machine for GuideLLM (`dgx-1:8000` exposes the OpenAI-compatible API and coordinates both nodes internally):

```env
LLM_BASE_URL=http://dgx-1:8000
LLM_MODEL=nemochonk-nano-nvfp4
LLM_API_KEY=sk-xxxx
LLM_TOKENIZER=mistralai/NemoChonk-Nano-95B-A7B-Preview
```

> Both `sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4` and `mistralai/NemoChonk-Nano-95B-A7B-Preview` ship the same Mistral `tekken.json` tokenizer. If GuideLLM cannot load `tekken.json` remotely from the repo ID, point `LLM_TOKENIZER` at the local snapshot directory containing `tekken.json`.

### `TP=2` Optimization Limits vs. Single-Spark Baseline

Several of `sojufx`'s single-node speedups require `TP=1` in code (`NEMO_Q2_HEAD=1` and `NEMO_DRAFT_VOCAB` assert `tp_size == 1`; Florian's fused GDP kernels require `24` local heads and silently fall back when sharded to `12` heads at `TP=2`). Compare your measured `TP=2` numbers against the `2 × TP=1` baseline to decide which topology fits your workload:

| Topology | `C=1` Throughput | `C=4` Aggregate | Status |
| --- | --- | --- | --- |
| `1× DGX Spark` (`TP=1`, `MTP=1`, full `sojufx` NVFP4 stack) | **76.1 / 73.3 tok/s** (code / prose) | **170.3 / 165.1 tok/s** | Published by `sojufx` (`50c9389`) |
| `2× DGX Spark` (`TP=2`, `MTP=1`) | **~80 / ~75 tok/s** (code / prose) | Measure via GuideLLM | Verified `C=1` on this setup |
| `2× DGX Spark` (`2 × TP=1` behind load balancer) | ~76 tok/s | ~330–340 tok/s aggregate at `C=8` (estimated ~2× single node) | Validated per-node path |

---

## 4. Day-2 Operations

### Modifying Configuration (Restart Both Nodes Together)

Edit [`head/docker-compose.yml`](head/docker-compose.yml) and/or [`worker/docker-compose.yml`](worker/docker-compose.yml) (keeping the image tag, environment variables, and cache mounts identical across both), then run:

```bash
bash nemochonk.sh restart
```

`restart` destroys both containers, syncs the updated Compose file(s), and brings both nodes back up together (head first, then worker).

> **Important: Avoid running `docker compose up -d --force-recreate` on `dgx-1` alone.**
> Tearing down both containers together prevents stale Ray actor handles and keeps JIT compilation and collective warmup synchronized across `dgx-1` and `dgx-2`.

### Stop the Cluster

```bash
bash nemochonk.sh stop
```

### Inspect Worker Logs

```bash
ssh dgx-2 "docker logs --tail 50 vllm-nemochonk-worker"
```

---

## 5. Troubleshooting & Known Gotchas

| Error / Symptom | Root Cause | Required Fix |
| --- | --- | --- |
| Unknown `PackNvfp4RoutedExperts` or checkpoint load error | Image built from unpatched Mistral fork or upstream `vllm/vllm-openai:nightly` instead of [`vllm-build/`](vllm-build/). | Rebuild `vllm-nemochonk-nvfp4:sm121-local` using `bash build-image.sh`. |
| MoE falls back to `humming` or fails on load | Florian's patch overrides `--moe-backend auto` to `humming` on SM120/121. | Keep `--moe-backend flashinfer_cutlass` in [`head/docker-compose.yml`](head/docker-compose.yml). |
| `NEMO_TRUNK=nvfp4` alignment / sharding error at `TP=2` | Load-time NVFP4 trunk quantization was validated at `TP=1`. | Retry with `NEMO_TRUNK=fp8` in both Compose files; if `TP=2` still fails in `MistralNvfp4FusedMoE`, fall back to **two independent `TP=1` containers** behind a load balancer. |
| `ValueError: NEMO_DRAFT_VOCAB requires the single-GPU...` or `AssertionError` in `DecodeHead` | `NEMO_DRAFT_VOCAB` and `NEMO_Q2_HEAD=1` hard-require `tp_size == 1`. | Keep `NEMO_Q2_HEAD=0` and leave `NEMO_DRAFT_VOCAB` unset at `TP=2`. |
| `cudaErrorUnsupportedPtxVersion` on DGX OS R580 driver | FlashAttention in the wheel ships CUDA 13.2 PTX. | Keep `--mm-encoder-attn-backend TORCH_SDPA` (and `--mm-encoder-tp-mode data`, or `--language-model-only` if vision is unused). |
| `reasoning_effort` rejected (`400 Bad Request`) | NemoChonk accepts only `low`, `high`, or `max`, and thinking cannot be disabled. | Pass `"reasoning_effort": "low" \| "high" \| "max"` and drop `enable_thinking: false`. |
| Repetitive or degraded outputs | Server does not apply `min_p` by default. | Include `"temperature": 1.0, "top_p": 1.0, "min_p": 0.005` in client requests. |
| `RuntimeError: Failed to send fd: No such file or directory` in `symm_mem.rendezvous` (`all_reduce_wide_residual.py`) | Mistral's fused wide-residual all-reduce uses intra-node symmetric memory (`symm_mem` / NVLink IPC), which does not work across two separate DGX Spark nodes over RoCEv2. | Set `VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0` on both Compose services and pass `--disable-custom-all-reduce` on head. |
| `Token authentication is enabled but no authentication token was found` | Newer Ray releases enable token auth by default (`RAY_AUTH_MODE=token`). | Keep `RAY_AUTH_MODE=disabled` on both Compose services for this isolated ConnectX-7 link (or set matching `RAY_AUTH_MODE=token` + `RAY_AUTH_TOKEN` on both nodes). |
| `ray.exceptions.ActorHandleNotFoundError` / Ray startup hang | Missing `ray` in image, stale actor handles from a single-node restart, or wrong interface in `GLOO_SOCKET_IFNAME`. | Rebuild via `build-image.sh`, keep `GLOO_SOCKET_IFNAME=enp1s0f1np1`, and inspect the root error: `docker logs vllm-nemochonk-head 2>&1 \| grep -B 50 "Failed to kill actor" \| tail -n 55` |
| Unified memory pressure / OOM on long prompts or CUDA graph capture | DGX Spark shares ~121 GiB unified memory and PyTorch fragments without expandable segments. | Keep `--gpu-memory-utilization 0.70` and `PYTORCH_ALLOC_CONF=expandable_segments:True,per_process_memory_fraction:0.82` on both nodes. |
| Cold-start timeout (>600 s) | Initial `sm_121a` FlashInfer compilation, weight load, and CUDA graph capture can exceed vLLM's default 600 s readiness timeout. | Keep `VLLM_ENGINE_READY_TIMEOUT_S=3600` and mount `~/.cache/flashinfer`, `~/.cache/vllm`, and `~/.triton` on both nodes. |
