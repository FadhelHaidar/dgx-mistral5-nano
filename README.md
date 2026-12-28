# Two-Node DGX Spark Setup: Mistral 5 Nano NVFP4

This repository deploys `sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4` on two NVIDIA DGX Spark nodes. It uses Docker Compose, Ray, a custom SM121 vLLM image (`TP=2`), and FlashInfer CUTLASS NVFP4 MoE over ConnectX-7 RoCEv2.

This repository adapts the single-node upstream repository [`sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark`](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark) (`6da1891`) for a two-node (`TP=2`) setup. It adds `ray[default]` to the image, head and worker Compose files, ConnectX-7 RoCEv2 settings, and [`nemochonk.sh`](nemochonk.sh).

## Overview

* **Image:** `vllm-nemochonk-nvfp4:sm121-local` (built from [`vllm-build/`](vllm-build/))
* **Model:** `sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4` (~66.2 GB)
* **Served Name:** `nemochonk-nano-nvfp4`
* **Parallelism:** `TP=2` (1 GPU on each node)
* **License:** Model weights use `mistral-5-ecosystem-open-weight-license`. Files in [`vllm-build/`](vllm-build/) use Apache-2.0 (see [`vllm-build/LICENSE`](vllm-build/LICENSE) and [`vllm-build/NOTICE`](vllm-build/NOTICE)).

NVIDIA Sync assigns the node names `dgx-1` and `dgx-2` during cluster setup.

| Node | Role | Host | ConnectX-7 Subnet 1 (`enp1s0f1np1`) | ConnectX-7 Subnet 2 (`enP2p1s0f1np1`) | RDMA HCAs |
| --- | --- | --- | --- | --- | --- |
| `dgx-1` | Ray head and vLLM API (`:8000`) | `dgx-1` | `HEAD_IP` (in `.env`) | `dgx-1` RDMA link 2 | `rocep1s0f1`, `roceP2p1s0f1` |
| `dgx-2` | Ray worker (`TP` rank 1) | `dgx-2` | `WORKER_IP` (in `.env`) | `dgx-2` RDMA link 2 | `rocep1s0f1`, `roceP2p1s0f1` |

| Path | Purpose |
| --- | --- |
| [`.env.example`](.env.example) | Template for cluster IPs, ports, and optional `HF_TOKEN` |
| [`nemochonk.sh`](nemochonk.sh) | Start, stop, restart, and check both nodes |
| [`build-image.sh`](build-image.sh) | Build `vllm-nemochonk-nvfp4:sm121-local` on `dgx-1` and copy it to `dgx-2` |
| [`head/docker-compose.yml`](head/docker-compose.yml) | Head service (`vllm-nemochonk-head`) for `dgx-1` |
| [`worker/docker-compose.yml`](worker/docker-compose.yml) | Worker service (`vllm-nemochonk-worker`), copied to `dgx-2` on start |
| [`vllm-build/`](vllm-build/) | Custom vLLM Docker build context, patches (including `tp2-optimizations.diff`), dual-`MID` `moe4/` sparse kernel, FlashInfer scripts, and tuning files |

---

## 1. One-Time Setup

Run steps 1.2 through 1.5 on **`dgx-1`**. Only `dgx-1` needs this repository.

### 1.1 Stage the Repository and Create `.env`

Upload this repository to `dgx-1` with SFTP or `rsync`, or clone it from GitHub.

```bash
# From your workstation
rsync -av --exclude 'vllm-build/engine' --exclude '.env' --exclude '.git' ./ dgx-1:~/nemochonk-nano-cluster/
```

On `dgx-1`, create `.env` from [`.env.example`](.env.example):

```bash
cd ~/nemochonk-nano-cluster
cp .env.example .env
```

Edit `.env` and set `HEAD_IP` and `WORKER_IP` to the ConnectX-7 Subnet 1 IPs of `dgx-1` and `dgx-2` (and `HF_TOKEN` if needed).

### 1.2 Set Up Passwordless SSH to `dgx-2`

[`nemochonk.sh`](nemochonk.sh) and [`build-image.sh`](build-image.sh) run SSH with `BatchMode=yes`. Configure key-based SSH from `dgx-1` to `dgx-2` and to `<WORKER_IP>`.

```bash
ssh-copy-id dgx-2
ssh -o BatchMode=yes dgx-2 true
ssh -o BatchMode=yes <WORKER_IP> true
```

### 1.3 Check RDMA Links, Docker Compose, Disk, and Memory

Make sure `dgx-1` has at least 120 GB free, `dgx-2` has at least 100 GB free, both ConnectX-7 interfaces use `mtu 9000`, and both RDMA ports show `state ACTIVE`.

```bash
rdma link && ip -o link show | grep -E "enp1s0f1np1|enP2p1s0f1np1"
ping -c 2 <WORKER_IP> && ping -c 2 <DGX2_RDMA_IP_2>
docker compose version && nvidia-smi && df -h ~ && free -h
ssh dgx-2 "rdma link && ip -o link show | grep -E 'enp1s0f1np1|enP2p1s0f1np1' && docker compose version && nvidia-smi && df -h ~ && free -h"
```

### 1.4 Build the Image and Sync to `dgx-2`

[`build-image.sh`](build-image.sh) clones the pinned Mistral vLLM fork, applies [`vllm-build/patches/`](vllm-build/patches/), builds `vllm-nemochonk-nvfp4:sm121-local` (~20–30 minutes on `dgx-1`), and streams the image to `dgx-2` over ConnectX-7 (`WORKER_IP`).

```bash
cd ~/nemochonk-nano-cluster
bash build-image.sh
```

*(Use `SYNC=0 bash build-image.sh` to skip the copy, or `SYNC_HOST=dgx-2 bash build-image.sh` to copy over the `dgx-2` SSH alias.)*

### 1.5 Download and Sync Model Weights

Download the checkpoint on `dgx-1` and copy it to `dgx-2` over ConnectX-7. Make sure `params.json` and `tekken.json` exist in the snapshot folder.

```bash
hf download sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4

ssh dgx-2 "mkdir -p ~/.cache/huggingface/hub"
rsync -a --info=progress2 \
  ~/.cache/huggingface/hub/models--sojufx--NemoChonk-Nano-95B-A7B-Preview-NVFP4 \
  <WORKER_IP>:~/.cache/huggingface/hub/
```

---

## 2. Start, Stop, and Check

### 2.1 Manage the Cluster with `nemochonk.sh`

[`nemochonk.sh`](nemochonk.sh) checks `.env` and both Compose files, stops both nodes, and creates `~/.cache/huggingface`, `~/.cache/flashinfer`, `~/.cache/vllm`, and `~/.triton`. It copies `worker/docker-compose.yml` and `.env` to `dgx-2`, starts the head node, waits for Ray head, and starts the worker node.

**Option A: Run on `dgx-1` (recommended)**

```bash
cd ~/nemochonk-nano-cluster
bash nemochonk.sh start
bash nemochonk.sh status
bash nemochonk.sh restart
bash nemochonk.sh stop
```

**Option B: Run from a laptop with `ProxyJump`**

Enable `AllowTcpForwarding yes` in `sshd_config` on `dgx-1`. Add these entries to `~/.ssh/config` on your laptop:

```sshconfig
Host dgx-1
  HostName <DGX1_HOST>

Host dgx-2
  ProxyJump dgx-1
```

Run from your local repository copy:

```bash
HEAD_HOST=dgx-1 WORKER_HOST=dgx-2 bash nemochonk.sh start
HEAD_HOST=dgx-1 WORKER_HOST=dgx-2 bash nemochonk.sh status
HEAD_HOST=dgx-1 WORKER_HOST=dgx-2 bash nemochonk.sh stop
```

Optional overrides: `HEAD_HOST` (empty for local), `WORKER_HOST` (`dgx-2`), and `REMOTE_DIR` (`~/nemochonk-nano-cluster`) in the shell environment or `.env`. Set all cluster/model runtime overrides in `.env` so [`nemochonk.sh`](nemochonk.sh) syncs identical values to `dgx-2`: `API_HOST` (`0.0.0.0`), `API_PORT` (`8000`), `RAY_PORT` (`6379`), `MAX_NUM_SEQS` (`16`), `DRAFT_SAMPLING` (`probabilistic` or `greedy`), `NEMO_B12X_DECODE` (`1`), `NEMO_MOE4` (`1`), `NEMO_KEEP_ROWS` (`28`), `NEMO_MEMORY_CAP` (`0.82`), `NEMO_OVERLAP` (`1`), `NEMO_OVERLAP_PRIORITY` (`experts`), `NEMO_PROMPT_GATE` (`1`), `NEMO_DECODE_GATE` (`1`), `VLLM_ML5_FAST_GDP_DECODE` (`1`), `VLLM_ML5_GDP_DECODE_FUSE_GATES` (`1`), `VLLM_ML5_GDP_PREFILL_PACK_QK` (`1`), `VLLM_ML5_GDP_PREFILL_CONV_PACK` (`1`), and `HF_TOKEN`.

<details>
<summary>Manual Docker Compose commands</summary>

Copy `worker/docker-compose.yml` and `.env` to `dgx-2:~/nemochonk-nano-cluster/`, then run on `dgx-1`:

```bash
# Start (head first, then worker)
docker compose -p nemochonk-nano-cluster --env-file .env -f head/docker-compose.yml up -d
ssh dgx-2 "docker compose -p nemochonk-nano-cluster --env-file ~/nemochonk-nano-cluster/.env -f ~/nemochonk-nano-cluster/docker-compose.yml up -d"

# Stop (worker first, then head)
ssh dgx-2 "docker compose -p nemochonk-nano-cluster --env-file ~/nemochonk-nano-cluster/.env -f ~/nemochonk-nano-cluster/docker-compose.yml down"
docker compose -p nemochonk-nano-cluster --env-file .env -f head/docker-compose.yml down
```

</details>

### 2.2 Check Startup, Ray, and API

First startup takes 5–10 minutes for weight load, `sm_121a` FlashInfer compile, FlashInfer autotuning (cached under `~/.cache/flashinfer/autotune` on each node), and CUDA graph capture. Later starts reuse the mounted cache directories.

```bash
docker logs -f --tail 30 vllm-nemochonk-head
docker exec vllm-nemochonk-head ray status
docker logs vllm-nemochonk-head 2>&1 | grep -iE "flashinfer|nvfp4|cutlass|mtp|kv cache|all-reduce|error" | tail -n 40
```

Expected output:
* `2` active Ray nodes with `2.0/2.0 GPU` assigned.
* FlashInfer CUTLASS NVFP4 MoE selected for `sm_121a` (no fallback to `humming` or `marlin`).

Run a quick API test. Set `temperature=1.0`, `top_p=1.0`, and `min_p=0.005` on each request, and set `reasoning_effort` to `low`, `high`, or `max`:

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

---

## 3. Benchmarks

Client `.env` for GuideLLM (if GuideLLM cannot load `tekken.json` remotely, set `LLM_TOKENIZER` to the local snapshot path):

```env
LLM_BASE_URL=http://dgx-1:8000
LLM_MODEL=nemochonk-nano-nvfp4
LLM_API_KEY=sk-xxxx
LLM_TOKENIZER=mistralai/NemoChonk-Nano-95B-A7B-Preview
```

### Throughput Comparison

`NEMO_Q2_HEAD=1` and `NEMO_DRAFT_VOCAB` still require `TP=1` and stay off at `TP=2`. The other `sojufx` `6da1891` optimizations are enabled at `TP=2` via [`vllm-build/patches/tp2-optimizations.diff`](vllm-build/patches/tp2-optimizations.diff) and dual-`MID` [`vllm-build/moe4/`](vllm-build/moe4/): `NEMO_MOE4=1` (`MID=2048`), `NEMO_OVERLAP=1` (with `side_all_reduce_max_tokens=0` so NCCL stays on the main stream), `NEMO_B12X_DECODE=1` (for the MTP drafter layer), 12-head fused GDP decode/prefill kernels, `prompt-reading.diff`, `drafter-shortcut.diff`, `decode-router.diff`, FlashInfer autotune, `draft_sample_method`, and shared-prefix checkpointing from `sojufx`'s Lean recipe (`--prefix-cache-retention-interval None`, `--prefix-match-unit 64`, `--enable-mamba-shared-prefix-checkpoint`).

| Topology | `C=1` Throughput | `C=4` Aggregate | Status |
| --- | --- | --- | --- |
| `1× DGX Spark` (`TP=1`, `MTP=1`, sparse experts + overlap) | **91.9 / 91.6 tok/s** (code / prose) | **204.0 / 204.6 tok/s** | Published by `sojufx` (`5e348e7`, pre-`6da1891` router/drafter fixes) |
| `1× DGX Spark` (`TP=1`, `MTP=1`, FlashInfer CUTLASS) | **76.1 / 73.3 tok/s** (code / prose) | **170.3 / 165.1 tok/s** | Published by `sojufx` (`50c9389`) |
| `2× DGX Spark` (`TP=2`, `MTP=1`, `6da1891` + prefix cache) | **84.1 output tok/s** (`84.2–87.5` per-cat) | **217.7 output tok/s** (`317.4` at `C=8`) | Verified with GuideLLM mixed-ramp (`0` errors / `303` reqs) |
| `2× DGX Spark` (`2 × TP=1` behind load balancer) | ~91 tok/s (single) | ~400+ tok/s at `C=8` (estimated) | Uses full `TP=1` `sojufx` stack |

### Measured `TP=2` Ramp (`6da1891`, `--max-num-seqs 8`)

GuideLLM mixed workload (`chat`, `coding`, `document`) against `/v1/chat/completions` (`nemochonk-nano-nvfp4`, `0` errors across `303` requests). At `c=16`, `--max-num-seqs 8` queued 8 requests (`ttft_p50` rose to `48.0 s` while `itl_p95` stayed flat at `26.0 ms`); [`head/docker-compose.yml`](head/docker-compose.yml) now defaults to `MAX_NUM_SEQS=16` to avoid that cap.

| Concurrency | Requests (`ok`/`err`) | Server Output tok/s | `ttft_p50` | `tpot_p50` | `itl_p95` | Prefix Cache |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `c=1` | `23 / 0` | **84.1** | `112 ms` | `11.8 ms` | `12.4 ms` | — |
| `c=2` | `37 / 0` | **140.7** | `139 ms` | `14.1 ms` | `15.0 ms` | `53%` |
| `c=4` | `60 / 0` | **217.7** | `152 ms` | `18.3 ms` | `19.0 ms` | `93%` |
| `c=8` | `87 / 0` | **317.4** | `203 ms` | `25.3 ms` | `26.3 ms` | `93%` |
| `c=16` | `96 / 0` | **319.7** | `47,994 ms` | `38.2 ms` | `26.0 ms` | `92%` |

---

## 4. Day-2 Operations

* **Change configuration:** Edit [`head/docker-compose.yml`](head/docker-compose.yml) or [`worker/docker-compose.yml`](worker/docker-compose.yml) identically on both services, then run `bash nemochonk.sh restart`.
* **Do not recreate only `dgx-1`:** Always restart both nodes together to avoid stale Ray actors and startup skew.
* **Read worker logs:** `ssh dgx-2 "docker logs --tail 50 vllm-nemochonk-worker"`

---

## 5. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| Unknown `PackNvfp4RoutedExperts` error | Wrong vLLM image instead of [`vllm-build/`](vllm-build/). | Rebuild with `bash build-image.sh`. |
| MoE falls back to `humming` | Patch sets `--moe-backend auto` to `humming` on SM120/121. | Keep `--moe-backend flashinfer_cutlass` on head. |
| `NEMO_TRUNK=nvfp4` error at `TP=2` | Trunk quantization was tuned for `TP=1`. | Set `NEMO_TRUNK=fp8` on both nodes, or run two `TP=1` containers. |
| `NEMO_DRAFT_VOCAB` or `DecodeHead` assertion | Those two options still hardcode `TP=1` vocab shapes. | Keep `NEMO_Q2_HEAD=0` and leave `NEMO_DRAFT_VOCAB` unset. |
| `moe4` cosine/expand error, `b12x` error, or side-stream hang at `TP=2` | First-run issue with a newly ported `TP=2` optimization. | Rebuild to pick up `libnemo_moe4_2048.so`, or bisect in `.env` by setting `NEMO_OVERLAP=0`, `NEMO_MOE4=0`, `NEMO_B12X_DECODE=0`, or `VLLM_ML5_FAST_GDP_DECODE=0`. |
| `cudaErrorUnsupportedPtxVersion` | FlashAttention wheel targets CUDA 13.2 PTX. | Keep `--mm-encoder-attn-backend TORCH_SDPA`. |
| `400 Bad Request` on `reasoning_effort` | Only `low`, `high`, and `max` are valid. | Use `low`, `high`, or `max` and remove `enable_thinking: false`. |
| Poor or repetitive output | Server does not apply `min_p` by default. | Send `temperature=1.0`, `top_p=1.0`, and `min_p=0.005`. |
| `Failed to send fd` in `all_reduce_wide_residual.py` | Symmetric memory all-reduce only works inside one node. | Keep `VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0` and `--disable-custom-all-reduce`. |
| Ray token auth error | Newer Ray enables token auth by default. | Keep `RAY_AUTH_MODE=disabled` on this isolated ConnectX-7 link, or set matching `RAY_AUTH_TOKEN` on both nodes. |
| `ActorHandleNotFoundError` or Ray hang | Stale Ray actors or wrong Gloo interface. | Keep `GLOO_SOCKET_IFNAME=enp1s0f1np1`, restart both nodes, and check logs above `Failed to kill actor`. |
| OOM or cold-start timeout (>600 s) | Unified memory pressure or first-run kernel compile. | Keep `--gpu-memory-utilization 0.70`, `PYTORCH_ALLOC_CONF=expandable_segments:True,per_process_memory_fraction:0.82`, and `VLLM_ENGINE_READY_TIMEOUT_S=3600`. |
