#!/usr/bin/env bash
# Launch the LFM3-Audio-2B live demo (HTTPS so browsers allow the microphone off-localhost).
set -euo pipefail
cd "$(dirname "$0")"
# Compile the browser modules with the locked local compiler.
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
exec uv run --locked --no-dev python -m server.app --port "${PORT:-8766}" --ssl-cert certs/cert.pem --ssl-key certs/key.pem "$@"
