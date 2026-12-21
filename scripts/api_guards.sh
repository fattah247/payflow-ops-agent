#!/bin/sh
# The HTTP API's checks, against `ops-agent serve` on this machine. None of these reaches the
# model, so it costs nothing. The key comes from the environment and is never printed.
#
#   OPS_AGENT_API_KEY=<the server's key> sh scripts/api_guards.sh [http://localhost:8000]
set -eu
base=${1:-http://localhost:8000}
key=${OPS_AGENT_API_KEY:?set OPS_AGENT_API_KEY to the key the server runs with}
status=' -> %{http_code}\n'

printf '%s\n' '# health, no key needed'
curl -s "$base/healthz"
printf '\n\n%s\n' '# a diagnosis request without the key: refused before the body is read'
curl -s -w "$status" -X POST "$base/diagnoses" -H 'Content-Type: application/json' \
  -d '{"transaction_id": "not-a-uuid"}'
printf '\n%s\n' '# with the key, but not a payment id'
curl -s -w "$status" -X POST "$base/diagnoses" -H "X-API-Key: $key" \
  -H 'Content-Type: application/json' -d '{"transaction_id": "not-a-uuid"}'
printf '\n%s\n' '# asking for proposals on a server that does not allow them'
curl -s -w "$status" -X POST "$base/diagnoses" -H "X-API-Key: $key" \
  -H 'Content-Type: application/json' \
  -d '{"transaction_id": "4fdd85d7-4c1e-4de5-8eae-607d3cec88fa", "allow_proposals": true}'
