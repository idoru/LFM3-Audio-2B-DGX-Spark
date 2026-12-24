#!/usr/bin/env bash
# Run the public Pi gateway and a private, local-only GPU worker.
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x node_modules/.bin/tsc || package-lock.json -nt node_modules/.package-lock.json ]]; then
  npm ci --include=dev --ignore-scripts
fi
npm run build
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-$PWD/.hf_modules}"
if [[ ! -f certs/cert.pem ]]; then
  mkdir -p certs
  ips=$(hostname -I | tr ' ' '\n' | grep -E '^[0-9.]+$' | sed 's/^/IP:/' | paste -sd, -)
  openssl req -x509 -newkey rsa:2048 -nodes -days 825 -keyout certs/key.pem -out certs/cert.pem \
    -subj "/CN=$(hostname)" -addext "subjectAltName=DNS:$(hostname),DNS:localhost,IP:127.0.0.1,${ips}"
fi
runtime=$(mktemp -d)
worker=
gateway=
cleanup() {
  if [[ -n $gateway ]]; then kill "$gateway" 2>/dev/null || true; fi
  if [[ -n $worker ]]; then kill "$worker" 2>/dev/null || true; fi
  wait || true
  rm -f "$runtime/model.sock"
  rmdir "$runtime"
}
trap cleanup EXIT
trap 'exit 0' TERM INT
uv run --locked --no-dev python -m server.app --socket "$runtime/model.sock" &
worker=$!
until [[ -S $runtime/model.sock ]]; do
  kill -0 "$worker"
  sleep .2
done
node agent/server.ts --socket "$runtime/model.sock" --port "${PORT:-8766}" --host "${HOST:-0.0.0.0}" \
  --cert certs/cert.pem --key certs/key.pem "$@" &
gateway=$!
wait -n "$worker" "$gateway"
