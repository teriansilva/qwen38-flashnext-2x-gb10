#!/usr/bin/env python3
"""Clean decode benchmark: idle server, 5 runs, full spread reported.

Override the target with env vars:
    HOST=192.168.15.29 PORT=8888 MODEL=Qwen3.8-Flash-Next-NVFP4 ./bench-decode.py
"""
import json, os, statistics, time, urllib.request

HOST = os.environ.get("HOST", "10.0.0.11")
PORT = os.environ.get("PORT", "8888")
BASE = f"http://{HOST}:{PORT}/v1/chat/completions"
METRICS = f"http://{HOST}:{PORT}/metrics"
MODEL = os.environ.get("MODEL", "Qwen3.8-Flash-Next-NVFP4")

# vLLM and SGLang name the in-flight gauge differently. Trap #1 below only works
# if we can actually read it, so accept either rather than silently returning -1
# and benchmarking a busy server.
RUNNING_KEYS = ("vllm:num_requests_running", "sglang:num_running_reqs")


def running():
    try:
        m = urllib.request.urlopen(METRICS, timeout=8).read().decode()
        for key in RUNNING_KEYS:
            for l in m.splitlines():
                if l.startswith(key):
                    return float(l.rsplit(" ", 1)[1])
    except Exception:
        pass
    return -1


def run(prompt, thinking, mx):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": mx, "temperature": 0.7, "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": bool(thinking)}}
    r = urllib.request.Request(BASE, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); ttft = None; usage = None
    with urllib.request.urlopen(r, timeout=400) as resp:
        for raw in resp:
            l = raw.decode("utf-8", "replace").strip()
            if not l.startswith("data:"):
                continue
            b = l[5:].strip()
            if b == "[DONE]":
                break
            try:
                d = json.loads(b)
            except Exception:
                continue
            if d.get("usage"):
                usage = d["usage"]
            c = d.get("choices") or []
            # vLLM streams the reasoning trace as `reasoning`; SGLang uses
            # `reasoning_content`. Checking only one silently scores every
            # thinking run as 0 tok/s (TTFT never fires) and the case vanishes
            # from the table instead of failing loudly.
            if c and any((c[0].get("delta") or {}).get(k)
                         for k in ("content", "reasoning_content", "reasoning")) and ttft is None:
                ttft = time.perf_counter() - t0
    tot = time.perf_counter() - t0
    n = (usage or {}).get("completion_tokens", 0)
    return (n / (tot - ttft)) if n and ttft and tot > ttft else 0


TOPICS = ["das Meer", "die Berge", "den Wald", "die Wueste", "den Fluss"]
CASES = [
    ("German prose OFF", [f"Schreibe einen zusammenhaengenden Absatz von etwa 150 Woertern ueber {t}." for t in TOPICS], False, 400),
    ("Code OFF", [f"Write a Python {x} class with three unit tests." for x in
                  ["LRU cache", "ring buffer", "trie", "priority queue", "connection pool"]], False, 400),
    ("German prose ON", [f"Schreibe einen zusammenhaengenden Absatz von etwa 150 Woertern ueber {t}." for t in TOPICS], True, 900),
]

print(f"\n=== clean benchmark (idle server, running_reqs={running():.0f}) ===\n")
print(f"{'case':<20}{'median':>9}{'min':>8}{'max':>8}   all runs")
print("-" * 70)
for label, prompts, think, mx in CASES:
    rs = []
    for p in prompts:
        rs.append(run(p, think, mx))
        time.sleep(2)
    rs = [r for r in rs if r]
    if rs:
        print(f"{label:<20}{statistics.median(rs):9.1f}{min(rs):8.1f}{max(rs):8.1f}   "
              f"{[round(x,1) for x in rs]}")
print("\nBar to beat (Qwen3.8-27B): 19.7 German prose / 30.2 code\n")
