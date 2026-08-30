# Qwen3.8-Flash-Next NVFP4 on 2× GB10 — config, method and numbers

![Qwen3.8-Flash-Next on 2x GB10](docs/hero.png)

**Write-up:** [176B on two desktops: running Qwen3.8-Flash-Next across a pair of GB10s](https://superstatus.io/blog/176b-on-two-desktops-running-qwen3-8-flash-next-across-a-pair-of-gb10s/)

Serving **`RadixArk/Qwen3.8-Flash-Next-NVFP4`** (~176B params, 6B active) as **one model across two
GB10 boxes** (NVIDIA DGX Spark / ASUS Ascent GX10, SM121) with **SGLang tensor-parallel over a direct
ConnectX-7 200 Gb RoCEv2 cable**.

This repo is the **configuration, systemd glue and benchmark harness** from a production cutover, plus
the numbers that came out of it — including the ones that contradict the advertised figures.

> **The serving recipe itself is not mine.** All the hard kernel work lives in
> [`MiaAI-Lab/Qwen3.8-Flash-Next-Dual-DGX-Sparks`](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Dual-DGX-Sparks)
> (MIT). This repo holds only what sits *around* it: the tuned `.env`, a reboot-safe systemd unit with
> guards, a benchmark harness that measures honestly, and the measured results.

---

## Why TP=2 at all

The 135 GB NVFP4 checkpoint **does not fit in one box.** A GB10 has 128 GB of unified memory
(~121.7 GB usable), and the weights alone need more than that once you want a KV cache too. Split
across two ranks it fits comfortably:

| Component | Where | Size |
|---|---|---|
| NVFP4 expert + dense/MTP/vision weights | GPU device | ~62.5 GB |
| PLE n-gram table (fp8, `cudaHostAlloc`) | **pinned host** — invisible to `nvidia-smi`, same physical DRAM on GB10 | ~11 GB |
| KV cache (NVFP4) | GPU device | ~11 GB → **2.85M tokens** |
| Mamba/GDN state | GPU device | ~3.6 GB |
| CUDA graphs + NCCL/cuBLAS | GPU device | ~8 GB |
| **Total CUDA-visible** | | **~95.6 GB** of 121.7 GB |

The model is 125B main + **51B n-gram (PLE)** + 4B MTP, with only **6B activated per token**, across 48
layers arranged as `12 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE))`, 512 experts
(10 routed + 1 shared), hidden dim 2560.

### The counter-intuitive part

The box pair previously ran a **dense 27B**, and for that model TP=2 measured **38–58% *slower*** than
two independent single-box replicas. That result does **not** generalise, and assuming it does would
have been the wrong call:

- The dense 27B has a wide hidden dim, so every decode round pays a **full-width all-reduce** over the
  cable.
- Flash-Next activates 6B with **hidden dim 2560**, and **three of every four layers are Gated DeltaNet**
  (recurrent, no attention all-reduce). The cross-box payload per token is a fraction of it.

Measured on this cluster, the interconnect contributes **~0.27 ms of a ~35 ms token** — under 1%.

---

## Measured performance

Idle server, 5 distinct prompts per case, exact `usage.completion_tokens`, prefill excluded
(`tokens / (wall − TTFT)`). Harness: [`bench/bench-decode.py`](bench/bench-decode.py).

| Case | Median | Range | Dense 27B on the same hardware |
|---|---|---|---|
| German prose, thinking **off** | **28.8 tok/s** | 21.1–30.2 | 19.7 (**+46%**) |
| Code, thinking **off** | **37.9 tok/s** | 20.7–49.3 | 30.2 (**+25%**) |
| German prose, thinking **on** | 16.2 tok/s | 14.0–17.1 | — |

**Thinking costs ~44% of decode rate** *on top of* spending tokens on reasoning. Latency-sensitive
callers should send `chat_template_kwargs: {"enable_thinking": false}`.

### Fabric and utilisation

| Measurement | Result |
|---|---|
| `ib_write_lat`, 4 KB messages | **2.84 µs typical**, 2.97 µs p99, 3.50 µs p99.9 |
| Link | 200 Gb/s (25 GB/s), `PORT_ACTIVE`, RoCE v2, GID 3 |
| GPU utilisation during decode (both boxes, sampled concurrently) | **94–95%** on head *and* worker |
| Power draw at that utilisation | **~19 W**, clocks 2073 MHz |
| ssh bulk transfer over RoCE / management | ~655 MB/s / ~110 MB/s (both **ssh-AES-bound**, not link-bound) |

High "utilisation" at low power means the SMs are **resident but stalling on memory** — expected for a
6B-active MoE with a host-pinned n-gram table. **The bottleneck is memory latency, not the fabric.**
Tuning the network will not buy you tok/s here.

---

## Benchmarking traps

Every one of these was hit for real during the cutover, and each produced a confidently wrong number:

1. **Never benchmark a busy server.** A single in-flight generation halves throughput. One run of this
   exact harness reported 17.0 tok/s prose — *slower than the 27B it replaced* — purely because a
   1500-token generation was still streaming. Check `sglang:num_running_reqs` is `0` first.
2. **Do not count SSE chunks as tokens.** Speculative decoding packs several accepted tokens into one
   chunk; chunk-counting undercounts by 2–3×. Use `stream_options.include_usage` and trust `usage`.
3. **One sample is meaningless.** Speculative **accept rate swings from 0.00 to 0.86** with content and
   dominates throughput. Take ≥5 samples and report the spread, not a single median.
4. **Published headline figures may not be reproducible as general numbers.** The upstream recipe's
   64.4 tok/s comes from `sglang bench_serving` on synthetic prompts at `temperature=0.0`, which
   maximises speculative acceptance. Real chat workloads land at 29–38 tok/s. That is not a criticism
   of the recipe — it is a reminder to reproduce a benchmark's *conditions* before comparing to it.

---

## Configuration

See [`env.example`](env.example) for the full file. The values that differ from the upstream defaults:

```sh
HEAD_CX7_IP=10.10.10.1            # head's RoCE IP (direct cable, no switch)
WORKER_CX7_IP=10.10.10.2          # worker's RoCE IP
WORKER_HOST=10.0.0.12             # worker MANAGEMENT address — the control path
MEM_FRACTION_STATIC=0.82          # 0.85 wedged the box; see the memory cliff below
MAMBA_FULL_MEMORY_RATIO=0.3       # default 0.9 over-provisions mamba ~47% of budget
```

Everything else is the recipe default and should stay that way: `CHUNKED_PREFILL_SIZE=1024`,
`NVFP4_KV_CACHE=1`, `CONTEXT_LENGTH=1048576`, `KERNEL_PATCH=1`, `CPUSET=5-9,15-19`, NEXTN
speculative decode `3/1/4`.

### RoCE MTU must be 9000

The recipe's preflight fails at MTU 1500. Raise it on **both** ports and persist it in netplan:

```sh
sudo ip link set dev <roce-if> mtu 9000        # runtime, safe — does not touch the mgmt NIC
ping -c2 -M do -s 8972 <peer-roce-ip>          # must succeed unfragmented
```

The launcher re-verifies this with a real jumbo ping at boot and refuses to start otherwise, because a
NIC that silently comes back at 1500 halves NCCL rather than failing.

### Bulk transfers go over the wrong link by default

The recipe rsyncs weights to `WORKER_HOST`, which is the *management* address — ~110 MB/s on 1 GbE.
Push the 135 GB over the RoCE rail instead:

```sh
WORKER_HOST=10.10.10.2 ./start.sh download     # measured 422 MB/s avg, 1.24 GB/s peak
```

Keep `.env` pointed at the management address for the control path, so the worker is still reachable
when the RoCE rail is down.

---

## Reboot safety

[`systemd/qwen38-flashnext.service`](systemd/qwen38-flashnext.service) +
[`systemd/qwen38-flashnext-up.sh`](systemd/qwen38-flashnext-up.sh).

**Only the head gets a unit.** It launches the worker over ssh. Putting a unit on both nodes means two
processes racing for the same port and the same memory pool on every power event.

The readiness gate lives **inside the script**, so `active` means *serving*, not *started*. Guards:

1. Wait for the management IP to appear (a DHCP lease landing 3 s late once killed a server with
   `[Errno 99]` while systemd still read `active`).
2. Wait for docker.
3. Wait for the worker over ssh — TP=2 cannot start without rank 1.
4. Wait for the RoCE peer, then **verify MTU 9000 with a real 8972 B unfragmented ping**.
5. Wait for the GPU to drain **on both boxes**.

> ⚠️ **`nvidia-smi` reporting zero compute apps is not proof the device is releasable.** The first boot
> of this deployment died with `torch.AcceleratorError: CUDA error: CUDA-capable device(s) is/are busy
> or unavailable` at `set_device`, seconds after the previous engine stopped and *after* `nvidia-smi`
> was already clean. The drain guard dwells beyond that check.

Verified by cold-rebooting both boxes: MTU held, the unit auto-started, brought the worker up
unattended, and was serving in **8 minutes**.

---

## The GB10 memory cliff

Two boots during upstream's development **hard-froze both machines** — no kernel panic, no Xid, power
cycle required. All three causes are guarded by the shipped config; do not "optimise" past them:

1. **Never `--load-format dummy`.** The dummy initializer upcasts the 51 GB fp8 PLE table to fp16 as a
   temporary copy → >150 GB demanded on a 121 GB part → wedge.
2. **The PLE table must stay CPU-offloaded.** Forcing it onto the device adds ~26 GB/rank and
   overcommits the box.
3. **Keep `CHUNKED_PREFILL_SIZE` ≤ 1024.** The QSA indexer allocates an `fp32 [chunk × history]` logits
   matrix per sparse layer per chunk; at chunk 4096 with 300k history that is ~8–10 GB transient.

---

## SM121 kernel patches are mandatory

GB10 is SM121 and the Qwen4Exp QSA attention path is broken there upstream:

- FlashInfer's TRT-LLM paged decode **silently corrupts long-context decode** — long prompts return
  token id 0 (`!!!!!!`) while the server happily returns **HTTP 200**.
- Excluding SM121 from TRT-LLM falls through to packed FA4 CuTe varlen, which **fails to compile** on
  GB10 with an MLIR layout-congruence error.

`KERNEL_PATCH=1` builds a derivative image carrying
[sglang#36806](https://github.com/sgl-project/sglang/pull/36806) (never TRT-LLM on SM121) and
[sglang#36845](https://github.com/sgl-project/sglang/pull/36845) (Triton packed-varlen fallback). This
is the difference between serving and serving silent garbage at long context.

**Verified context envelope: 128k** (NIAH passkey at 0/50/100% depth). The engine is configured for 1M
via YaRN and advertises it, but retrieval above 128k is **not** verified here — and given the failure
mode is silent, treat that as a real caveat rather than a formality.

## Host NCCL

Stage **NCCL 2.30.7** on both boxes (`USE_HOST_NCCL=1` expects `~/nccl-2.30.7/libnccl.so.2.30.7`);
without it the run silently falls back to the image's 2.29.7.

```sh
pip download --no-deps --only-binary=:all: nvidia-nccl-cu13==2.30.7 -d /tmp/nccl
# extract nvidia/nccl/lib/libnccl.so.2, then VERIFY before trusting the filename:
python3 -c "import ctypes;l=ctypes.CDLL('<so>');v=ctypes.c_int();l.ncclGetVersion(ctypes.byref(v));print(v.value)"
# 23007 == 2.30.7
install -m644 <so> ~/nccl-2.30.7/libnccl.so.2.30.7
```

Confirm at boot with `sglang is using nccl==2.30.7`.

---

## Known quirks

- **Greedy decoding is not bit-reproducible** — near-tie tokens flip run to run (FP reduction variance
  in the NVFP4 MoE GEMMs on SM121). `--moe-runner-backend triton` buys determinism at a speed cost.
- **Reasoning and answer tokens share one `max_tokens`** — a tight cap returns empty `content` with
  `finish_reason: "length"`.
- **Boot takes ~8–10 minutes** (135 GB weight load + JIT + CUDA-graph capture across two nodes).

## Hardware

2× GB10 (NVIDIA DGX Spark / ASUS Ascent GX10), 128 GB unified memory each, Ubuntu 24.04 aarch64,
ConnectX-7 dual-port, connected **directly** with no switch. Note the port asymmetry the recipe
expects: head on `enp1s0f1np1`/`rocep1s0f1`, worker on `enp1s0f0np0`/`rocep1s0f0`.

## Credits

- [MiaAI-Lab](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Dual-DGX-Sparks) — the dual-Spark recipe
  and the SM121 kernel work that makes this boot at all.
- [SGLang](https://github.com/sgl-project/sglang) — serving stack.
- [RadixArk](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4) — the NVFP4 checkpoint.
- Qwen — the model. Note it ships under the **Qwen Community License 1.0**, not Apache-2.0.

## Licence

MIT for the contents of this repo (config, systemd glue, benchmark harness). The model weights, the
upstream recipe and SGLang carry their own licences.

---

*Cover art generated locally on an RTX 5090 with Ideogram 4 (NVFP4) and animated with SANA-WM ([`docs/hero.mp4`](docs/hero.mp4), 81 frames, 1280×704, 236 s) — the same box that serves this stack's image and video routes.*
