#!/usr/bin/env bash
# Qwen3.8-Flash-Next NVFP4 — SGLang TP=2 across BOTH GX10 boxes.
# head = spark1 (this box, rank 0, serves the API); worker = spark2 (rank 1).
# Supersedes the two single-box qwen3.8-27b replicas (issue #315, 2026-08-29).
#
# Unlike the replica era, this unit owns BOTH machines: the model does not run at all
# unless the worker is reachable over ssh AND the RoCE rail is up at MTU 9000. Each
# guard below is here because its absence cost a real boot.
set -euo pipefail
IP=10.0.0.11
WORKER=10.0.0.12
WORKER_ROCE=10.10.10.2
RECIPE=/home/ubuntu/qwen38-flash-mia

log() { echo "[$(date -Is)] $*"; }

# 1. Boot race guard — the 2026-07-28 laguna incident: the DHCP lease landed 3s AFTER the
#    server tried to bind, dying with [Errno 99] while systemd still read active.
for i in $(seq 1 60); do ip -4 addr show enP7s7 | grep -q "$IP/" && break; sleep 2; done
ip -4 addr show enP7s7 | grep -q "$IP/" || { log "mgmt IP $IP never appeared on enP7s7"; exit 1; }

# 2. docker
for i in $(seq 1 30); do docker info >/dev/null 2>&1 && break; sleep 2; done
docker info >/dev/null 2>&1 || { log "docker never came up"; exit 1; }

# 3. Worker reachable over the management LAN — start.sh launches rank 1 over ssh.
for i in $(seq 1 60); do
  ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new "$WORKER" true 2>/dev/null && break
  sleep 5
done
ssh -o BatchMode=yes -o ConnectTimeout=5 "$WORKER" true 2>/dev/null || { log "worker $WORKER unreachable over ssh"; exit 1; }

# 4. RoCE rail up. NCCL rendezvous happens over this cable; without it the cluster hangs
#    in "fitting params" rather than failing honestly.
for i in $(seq 1 60); do ping -c1 -W2 "$WORKER_ROCE" >/dev/null 2>&1 && break; sleep 5; done
ping -c1 -W2 "$WORKER_ROCE" >/dev/null 2>&1 || { log "RoCE peer $WORKER_ROCE unreachable"; exit 1; }

# 5. MTU 9000 both ends, verified with a real unfragmented jumbo frame — netplan carries
#    it, but a NIC that came up at 1500 must fail loudly here, not silently halve NCCL.
if ! ping -c2 -M do -s 8972 -W2 "$WORKER_ROCE" >/dev/null 2>&1; then
  log "jumbo frames not working to $WORKER_ROCE — check MTU 9000 on enp1s0f1np1 / enp1s0f0np0"
  exit 1
fi

# 6. GPU drain guard, both boxes. A just-stopped engine holds ~110GB of unified memory for
#    seconds; starting into that yields a misleading cudaErrorNotPermitted deep in the
#    mamba pool rather than an honest OOM. Cost the replica deployment one boot.
for i in $(seq 1 40); do
  [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ] && break
  sleep 3
done
for i in $(seq 1 40); do
  [ "$(ssh -o BatchMode=yes -o ConnectTimeout=5 "$WORKER" nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)" -eq 0 ] && break
  sleep 3
done

# 7. Launch. start.sh tails container logs in a background pipeline that outlives it, so
#    exec'ing it would hold ExecStart open until TimeoutStartSec killed a healthy cluster.
#    Detach it and run our own readiness gate, so `active` means "serving".
cd "$RECIPE"
export PATH="/home/ubuntu/.local/bin:$PATH"
log "launching TP=2 cluster"
setsid nohup ./start.sh serve > /home/ubuntu/qwen38-flashnext.log 2>&1 < /dev/null &

# 8. Readiness gate. First load streams 135GB of weights + JIT + CUDA-graph capture across
#    two nodes: ~10 min warm, longer cold. 40 min ceiling, then fail honestly.
for i in $(seq 1 240); do
  if curl -fsS -m 4 "http://$IP:8888/health" >/dev/null 2>&1; then
    log "flash-next healthy on $IP:8888"
    exit 0
  fi
  sleep 10
done
log "flash-next did not become healthy within 40 minutes"
exit 1
