#!/usr/bin/env bash
# Qwen3.8-Flash-Next NVFP4 — vLLM TP2+EP+MTP3 across gx10-ae87 (head, rank 0)
# and gx10-b0f4 (worker, rank 1). Replaces the SGLang deployment (2026-08-31).
#
# Runs on the HEAD box only; start.sh brings the worker up over ssh. Each guard
# below exists because its absence cost a real boot on the SGLang deployment.
set -euo pipefail
IP=10.10.10.1
WORKER_ROCE=10.10.10.2
RECIPE=/home/marcusbraun/qwen38-flash-vllm
MGMT_IF_IP=192.168.15.29

log() { echo "[$(date -Is)] $*"; }

# 1. Management IP present (the 2026-07-28 DHCP race: the server bound before
#    the lease landed and died with [Errno 99] while systemd read active).
for i in $(seq 1 60); do ip -4 addr show | grep -q "$MGMT_IF_IP/" && break; sleep 2; done

# 2. docker
for i in $(seq 1 30); do docker info >/dev/null 2>&1 && break; sleep 2; done
docker info >/dev/null 2>&1 || { log "docker never came up"; exit 1; }

# 3. Worker reachable over the RoCE link — start.sh sshes to WORKER_IP for
#    rsync/scp/launch AND uses it as VLLM_HOST_IP, so this address must work.
for i in $(seq 1 60); do
  ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new "$WORKER_ROCE" true 2>/dev/null && break
  sleep 5
done
ssh -o BatchMode=yes -o ConnectTimeout=5 "$WORKER_ROCE" true 2>/dev/null || { log "worker $WORKER_ROCE unreachable over ssh"; exit 1; }

# 4. Jumbo frames on the RoCE rail. NCCL rendezvous rides this cable; a NIC that
#    came up at 1500 must fail loudly here, not silently halve NCCL.
if ! ping -c2 -M do -s 8972 -W2 "$WORKER_ROCE" >/dev/null 2>&1; then
  log "jumbo frames not working to $WORKER_ROCE — check MTU 9000 on enp1s0f1np1 / enp1s0f0np0"
  exit 1
fi

# 5. GPU drain, both nodes. A just-stopped engine holds ~110GB of unified memory
#    for seconds; starting into that yields a misleading CUDA error.
for i in $(seq 1 40); do
  [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ] && break; sleep 3
done
for i in $(seq 1 40); do
  [ "$(ssh -o BatchMode=yes -o ConnectTimeout=5 "$WORKER_ROCE" nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)" -eq 0 ] && break; sleep 3
done

# 6. Drop page caches on BOTH nodes. MANDATORY on GB10 unified memory and the
#    usual cause of a "CUDA out of memory that worked yesterday". The upstream
#    README claims start.sh does this — it does NOT (verified 2026-08-31), so
#    it is done here.
sync; sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches' || log "WARN: head drop_caches failed"
ssh -o BatchMode=yes -o ConnectTimeout=5 "$WORKER_ROCE" 'sync; sudo sh -c "echo 3 > /proc/sys/vm/drop_caches"' || log "WARN: worker drop_caches failed"

# 7. Launch. Weights are already on both nodes, so --launch skips download+rsync.
cd "$RECIPE"
log "launching vLLM TP=2 (rank 1 then rank 0)"
./start.sh --launch >> /home/marcusbraun/vllm-launch.log 2>&1

# 8. Readiness gate. Cold start ~11 min (weight load 458s + engine init + graph
#    capture). 40 min ceiling, then fail honestly.
for i in $(seq 1 240); do
  if curl -fsS -m 4 "http://$IP:8888/health" >/dev/null 2>&1; then
    log "vLLM healthy on $IP:8888"; exit 0
  fi
  sleep 10
done
log "vLLM did not become healthy within 40 minutes"
exit 1
