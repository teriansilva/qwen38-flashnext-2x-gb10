# Qwen3.8-Flash-Next NVFP4 on 2× GB10 — config, method and numbers

![Qwen3.8-Flash-Next on 2x GB10](docs/hero.png)

**Write-up:** [176B on two desktops: running Qwen3.8-Flash-Next across a pair of GB10s](https://superstatus.io/blog/176b-on-two-desktops-running-qwen3-8-flash-next-across-a-pair-of-gb10s/)

Serving **`RadixArk/Qwen3.8-Flash-Next-NVFP4`** (~176B params, 6B active) as **one model across two
GB10 boxes** (NVIDIA DGX Spark / ASUS Ascent GX10, SM121) with **vLLM tensor-parallel over a direct
ConnectX-7 200 Gb RoCEv2 cable**.

This repo is the **configuration, systemd glue and benchmark harness** from a production deployment,
plus the numbers that came out of it — including the ones that contradict the advertised figures.

> **The serving recipe itself is not mine.** All the hard kernel and bring-up work lives in
> [`MiaAI-Lab/Qwen3.8-Flash-Next-Dual-DGX-Sparks`](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Dual-DGX-Sparks)
> (MIT). This repo holds only what sits *around* it: the tuned `.env`, a reboot-safe systemd unit with
> guards, a benchmark harness that measures honestly, and the measured results.

> ### 2026-08-31 — this deployment moved from SGLang to vLLM
> Upstream replaced its SGLang deployment with vLLM, and so did this one. It was not a cosmetic
> change: **SGLang was aborting 20–80% of every JSON-mode request** on this hardware, and the
> failure was invisible through an OpenAI-compatible proxy. Everything below is re-measured on
> vLLM. See [Why the stack changed](#why-the-stack-changed-sglang--vllm) for the root cause —
> it is the most useful thing in this repo.

---

## Why the stack changed: SGLang → vLLM

**Symptom.** Structured-output calls (`response_format: {"type": "json_object"}`) returned truncated
JSON — sometimes 1 token, sometimes 500, roughly one call in three but as high as 4 in 5 in a bad
window. Plain-text calls looked fine.

**Two things hid the cause for hours, and both are worth stealing:**

1. **A proxy rewrote the finish reason.** Through LiteLLM every truncated reply reported
   `finish_reason: "stop"` — a normal end-of-turn. Queried *directly* against the engine the same
   replies reported **`finish_reason: "abort"`**. The requests were not stopping early, they were
   being **killed**. If you are debugging generation quality through any OpenAI-compatible gateway,
   **re-probe the engine directly before you believe the finish reason.**
2. **The engine log already said it**, in words nobody greps for. Searching for
   `abort|preempt|evict|OOM` found nothing. The actual line was:

   ```
   Warning: GrammarMatcher cannot accept special token id 248319: . Rejecting the token.
   [TP0] Grammar accept_token failed for req <rid> with token [248319]
   Key string: {"type": "object"}
   ```

**Root cause — an unmasked vocab-padding gap:**

```
config.json  →  text_config.vocab_size = 248320
tokenizer.json →           vocab size = 248044      # 276-slot padding gap
```

The `lm_head` emits 248,320 logits; only 248,044 are real tokens. The remaining **276 padding slots
are not masked**, so the model can sample a token id that does not exist — 248319 is exactly
`248320 − 1`, the last slot of a vocab padded to a multiple of 256 for TP alignment. xgrammar then
*correctly* refuses a token outside the vocabulary, and SGLang turns that refusal into
`set_finish_with_abort`.

**The grammar is what makes it fatal.** Without a grammar there is nothing to reject, so the phantom
id is decoded to nothing and generation continues — which is why only JSON-mode traffic broke. Same
box, same prompt, same model, back to back:

| | valid JSON | aborts |
|---|---|---|
| SGLang, `response_format: json_object` | 20–70% | up to 8/10 |
| SGLang, no `response_format` | 10/10 | 0 |
| **vLLM, `response_format: json_object`** | **16/16** | **0** |

It also explains a result that otherwise makes no sense: **greedy decoding was *worse* than
temperature 1.0** (accept length 1.22 vs 1.56, 4/4 truncated). If a padding logit sits systematically
high, argmax picks it more often than sampling does.

**What did *not* cause it** — each tested and ruled out, so nobody repeats the work: the MTP draft
config (the drafter ships in-checkpoint; all 31 `mtp.*` tensors are BF16, `hf_quant_config.json`
excludes `mtp.*`), scheduler load, prefix-cache reuse over the 4-bit KV cache, sampling temperature,
and `--sampling-backend pytorch` (which made it worse: 14/20).

**Fixes that did not work**, for the record: `logit_bias` banning 248044–248319 made it *worse*
(11/12), and overriding `vocab_size` to 248044 refuses to boot —
`AssertionError: self.org_vocab_size=248044 ... loaded_weight.shape[output_dim]=248320`. vLLM simply
does not have the bug.

**Second SGLang defect, fixed by the same move.** Client disconnects left **unkillable zombie
requests**: the scheduler kept decoding forever, `POST /abort_request` returned 200 and did nothing,
and each zombie permanently held 1 of only 14 scheduler slots. Observed 13,434 orphan log lines in 30
minutes and single-stream throughput collapsing from 33 → 10 tok/s within an hour of a restart. That
is upstream [MiaAI-Lab#24](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Dual-DGX-Sparks/issues/24).
A two-line `tokenizer_manager.py` patch fixed it (orphan lines 13,434 → 1, slot released in 16 s),
but it is moot now: vLLM does not leak them.

---

## Why TP=2 at all

The 126 GB NVFP4 checkpoint **does not fit in one box.** A GB10 has 128 GB of unified memory
(~121.6 GB usable), and the weights alone need more than that once you want a KV cache too. Split
across two ranks it fits comfortably.

**Per-GPU accounting, read off the running container (`gpu_worker.py:919`), TP=2, EP, MTP3,
`GPU_MEMORY_UTILIZATION=0.835`, `MAX_MODEL_LEN=262144`:**

| Line | GiB |
|---|---|
| Total visible to CUDA | 121.63 |
| Free at startup | 110.24 |
| Budgeted at GMU 0.835 | 101.56 |
| Weights + non-torch | 64.99 |
| Peak activation | 2.04 |
| CUDA graphs | 0.26 |
| **KV cache (bf16)** | **34.52** |

That KV pool is **2,183,588 tokens → 8.33× concurrency at 262,144 ctx** — i.e. all 8 configured
sequences stay resident with headroom.

The model is 125B main + **51B n-gram (PLE)** + 4B MTP, with only **6B activated per token**, across 48
layers arranged as `12 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE))`, 512 experts
(10 routed + 1 shared), hidden dim 2560.

**Why the KV cache is so cheap:** of the 48 layers only every 4th is full attention → 12 KV-bearing
layers + 1 MTP draft layer. The other 36 are Gated DeltaNet — constant-size recurrent state per
*request*, not per token.

### The counter-intuitive part

The box pair previously ran a **dense 27B**, and for that model TP=2 measured **38–58% *slower*** than
two independent single-box replicas. That result does **not** generalise:

- The dense 27B has a wide hidden dim, so every decode round pays a **full-width all-reduce** over the
  cable.
- Flash-Next activates 6B with **hidden dim 2560**, and **three of every four layers are Gated DeltaNet**
  (recurrent, no attention all-reduce). The cross-box payload per token is a fraction of it.

Measured on this cluster, the interconnect contributes **~0.27 ms of a ~30 ms token** — under 1%.

---

## Measured performance

Idle server, 5 distinct prompts per case, exact `usage.completion_tokens`, prefill excluded
(`tokens / (wall − TTFT)`). Harness: [`bench/bench-decode.py`](bench/bench-decode.py). Same harness,
same prompts, same method as the SGLang numbers it replaces.

| Case | vLLM median | Range | SGLang (same harness) | Dense 27B |
|---|---|---|---|---|
| German prose, thinking **off** | **34.0 tok/s** | 32.6–35.6 | 28.8 (**+18%**) | 19.7 |
| Code, thinking **off** | **57.4 tok/s** | 36.5–59.3 | 37.9 (**+51%**) | 30.2 |
| German prose, thinking **on** | **36.5 tok/s** | 29.4–40.5 | 16.2 (**+125%**) | — |

Two things changed materially:

- **Thinking no longer costs decode *rate*.** On SGLang it cost ~44% (28.8 → 16.2). On vLLM the
  thinking and non-thinking rates are indistinguishable (34.0 vs 36.5, overlapping ranges). Reasoning
  still costs *tokens* — and reasoning and answer share one `max_tokens`, so a tight cap returns empty
  `content` with `finish_reason: "length"` — but it no longer costs throughput.
- **The spread tightened.** Prose ranged 21.1–30.2 on SGLang and 32.6–35.6 here: the worst case
  improved more than the median.

### Fabric and utilisation

| Measurement | Result |
|---|---|
| `ib_write_lat`, 4 KB messages | **2.84 µs typical**, 2.97 µs p99, 3.50 µs p99.9 |
| Link | 200 Gb/s (25 GB/s), `PORT_ACTIVE`, RoCE v2, GID 3 |
| GPU utilisation during decode (both boxes, sampled concurrently) | **95–96%** on head *and* worker |
| Power draw at that utilisation | **~25–28 W**, clocks ~2073–2093 MHz of 3003 max |
| ssh bulk transfer over RoCE / management | ~655 MB/s / ~110 MB/s (both **ssh-AES-bound**, not link-bound) |

High "utilisation" at low power means the SMs are **resident but stalling on memory** — expected for a
6B-active MoE. **The bottleneck is memory latency, not the fabric.** Tuning the network will not buy
you tok/s here.

---

## Benchmarking traps

Every one of these was hit for real, and each produced a confidently wrong number:

1. **Never benchmark a busy server.** A single in-flight generation halves throughput. One run of this
   exact harness reported 17.0 tok/s prose — *slower than the 27B it replaced* — purely because a
   1500-token generation was still streaming. The harness checks the in-flight gauge first.
2. **The in-flight gauge is named differently per engine.** vLLM exposes
   `vllm:num_requests_running`, SGLang `sglang:num_running_reqs`. Check for the wrong one and the
   guard silently returns `-1` and benchmarks a busy server anyway. The harness accepts both.
3. **So is the streamed reasoning field.** vLLM streams `reasoning`, SGLang `reasoning_content`.
   Checking only one means TTFT never fires, every thinking run scores 0 tok/s, and the case
   *silently vanishes from the results table* rather than failing. That is exactly how the thinking
   row went missing on the first vLLM run here.
4. **Do not count SSE chunks as tokens.** Speculative decoding packs several accepted tokens into one
   chunk; chunk-counting undercounts by 2–3×. Use `stream_options.include_usage` and trust `usage`.
5. **One sample is meaningless.** Speculative accept rate swings hugely with content and dominates
   throughput. Take ≥5 samples and report the spread, not a single median.
6. **Published headline figures may not be reproducible as general numbers.** The SGLang-era recipe's
   64.4 tok/s came from `bench_serving` on synthetic prompts at `temperature=0.0`, which maximises
   speculative acceptance. Real chat workloads landed at 29–38 tok/s. That is not a criticism of the
   recipe — it is a reminder to reproduce a benchmark's *conditions* before comparing to it.

---

## Configuration

See [`env.example`](env.example) for the full file — it is the live `.env` from this deployment. The
values chosen against the upstream defaults:

```sh
HEAD_IP=10.10.10.1                # head's RoCE IP (direct cable, no switch)
WORKER_IP=10.10.10.2              # worker's RoCE IP — ALSO the ssh/rsync target AND VLLM_HOST_IP
IFACE=enp1s0f1np1                 # head port; the pair is cross-wired
WORKER_IFACE=enp1s0f0np0          # worker port
IB_HCA==rocep1s0f1                # head HCA (leading = means exact match, one device)
WORKER_IB_HCA==rocep1s0f0         # worker HCA
SERVED_MODEL_NAME=Qwen3.8-Flash-Next-NVFP4   # NOT the recipe default; see below
MAX_MODEL_LEN=262144              # native, no YaRN
YARN_ENABLE=false
MAX_NUM_SEQS=8
```

**`WORKER_IP` is not just an ssh target.** The recipe uses it for ssh, rsync, scp *and* as
`VLLM_HOST_IP` for NCCL, so it must be the RoCE address. This is a change from the SGLang recipe,
which took a separate management address for the control path.

**Context: 262144, not 1M.** The upstream default is `MAX_MODEL_LEN=1000000` with YaRN. This
deployment serves chat and structured-generation traffic with ~400-token prompts, so 1M context buys
nothing and costs two things: YaRN accuracy beyond the checkpoint's trained range, and concurrency
(the default asks for 8M cache tokens against a 2.18M pool, so only ~2 requests stay resident and the
rest get preempted and re-prefilled). At 262144 all 8 sequences are resident at 8.33×. `start.sh`
force-disables YaRN at ≤262144 anyway. **If you need deep context, take the upstream default and drop
`MAX_NUM_SEQS` to 2 instead.**

**`SERVED_MODEL_NAME` deliberately keeps the SGLang-era name** so an upstream gateway that already
routes to `Qwen3.8-Flash-Next-NVFP4` needs no change. The recipe default is `qwen3.8-flash-next`.

**Do not set `KV_CACHE_DTYPE=fp8`** — this checkpoint only supports bf16 KV.

**`PLE_OFFLOAD=false`, and this is inverted from the SGLang setup.** Under SGLang the 51 GB PLE
n-gram table had to stay CPU-offloaded or it overcommitted the box. Under vLLM the FP8 PLE shard fits
on the GPU, and *offloading* is the dangerous option: it needs ~51 GB of free CPU RAM against the
~42–45 GB actually free here, so it OOMs or thrashes swap. Same table, opposite advice — check which
stack you are reading.

### RoCE MTU must be 9000

Raise it on **both** ports and persist it in netplan:

```sh
sudo ip link set dev <roce-if> mtu 9000        # runtime, safe — does not touch the mgmt NIC
ping -c2 -M do -s 8972 <peer-roce-ip>          # must succeed unfragmented
```

The launcher re-verifies this with a real jumbo ping at boot and refuses to start otherwise, because a
NIC that silently comes back at 1500 halves NCCL rather than failing.

### Drop page caches before every launch

The upstream README says `start.sh` does this. **It does not** — verified 2026-08-31, there is no
`drop_caches` anywhere in the script. On GB10 unified memory this is the usual cause of a "CUDA out of
memory that worked yesterday", so the systemd wrapper here does it on **both** nodes:

```sh
sync; sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'
```

---

## Reboot safety

[`systemd/qwen38-flashnext-vllm.service`](systemd/qwen38-flashnext-vllm.service) +
[`systemd/qwen38-flashnext-vllm-up.sh`](systemd/qwen38-flashnext-vllm-up.sh).

**Only the head gets a unit.** It launches the worker over ssh. Putting a unit on both nodes means two
processes racing for the same GPUs on every power event.

The readiness gate lives **inside the script**, so `active` means *serving*, not *started*. Guards:

1. Wait for the management IP (a DHCP lease landing 3 s late once killed a server with `[Errno 99]`
   while systemd still read `active`).
2. Wait for docker.
3. Wait for the worker over ssh — TP=2 cannot start without rank 1.
4. Wait for the RoCE peer, then **verify MTU 9000 with a real 8972 B unfragmented ping**.
5. Wait for the GPU to drain **on both boxes**.
6. **Drop page caches on both nodes** (see above).

> ⚠️ **`nvidia-smi` reporting zero compute apps is not proof the device is releasable.** An early boot
> died with `CUDA error: CUDA-capable device(s) is/are busy or unavailable` at `set_device`, seconds
> after the previous engine stopped and *after* `nvidia-smi` was already clean. The drain guard dwells
> beyond that check.

The unit runs as the login user, not root — `start.sh` sshes to the worker and the keys belong to that
user. Cold start is **~11 minutes** (126 GB weight load ≈ 458 s + MTP drafter + engine init 88 s +
FlashInfer autotune + graph capture).

---

## The GB10 memory cliff

Two boots during upstream's SGLang development **hard-froze both machines** — no kernel panic, no Xid,
power cycle required. The causes are hardware-level, not stack-level; do not "optimise" past them:

1. **Never `--load-format dummy`.** The dummy initializer upcasts the 51 GB fp8 PLE table to fp16 as a
   temporary copy → >150 GB demanded on a 121 GB part → wedge.
2. **Respect the PLE placement your stack wants** (see the inversion note above).
3. **Keep prefill chunks modest.** The QSA indexer allocates an `fp32 [chunk × history]` logits matrix
   per sparse layer per chunk; large chunks at deep history are multi-GB transient.

---

## Known quirks

- **Greedy decoding is not bit-reproducible** — near-tie tokens flip run to run (FP reduction variance
  in the NVFP4 MoE GEMMs on SM121).
- **Reasoning and answer tokens share one `max_tokens`** — a tight cap returns empty `content` with
  `finish_reason: "length"`. At `max_tokens=900` a thinking prose request here spent all 900 on
  reasoning tokens and returned no content.
- **The MTP drafter does not support multimodal embeddings** — image/video prompts draft from
  text-only inputs, so acceptance (and speed) drops on those requests.
- **Boot takes ~11 minutes.**

## Hardware

2× GB10 (NVIDIA DGX Spark / ASUS Ascent GX10), 128 GB unified memory each, Ubuntu 24.04 aarch64,
ConnectX-7 dual-port, connected **directly** with no switch. Note the port asymmetry: head on
`enp1s0f1np1`/`rocep1s0f1`, worker on `enp1s0f0np0`/`rocep1s0f0`.

## Credits

- [MiaAI-Lab](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Dual-DGX-Sparks) — the dual-Spark recipe,
  the PLE resolver shim and the bring-up work that makes this boot at all.
- [vLLM](https://github.com/vllm-project/vllm) — serving stack.
- [RadixArk](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4) — the NVFP4 checkpoint.
- Qwen — the model. Note it ships under the **Qwen Community License 1.0**, not Apache-2.0.

## Licence

MIT for the contents of this repo (config, systemd glue, benchmark harness). The model weights, the
upstream recipe and vLLM carry their own licences.

---

*Cover art generated locally on an RTX 5090 with Ideogram 4 (NVFP4) and animated with SANA-WM ([`docs/hero.mp4`](docs/hero.mp4), 81 frames, 1280×704, 236 s) — the same box that serves this stack's image and video routes.*
