Hand-made PayFlow responses, shaped from PayFlow's Java DTOs at commit 9213724. They stand in
until stress's recorded fixtures (S-FIXTURES) land in `tests/fixtures/payflow/`; then the tool
tests switch to those and this folder is removed.

One payment, `6f1c2d3e-0a4b-4c5d-8e9f-0123456789ab`: captured, settled in batch
`b7a1c2d3-…`, then held for review when a reversal's provider call came back with an unknown
outcome. Its webhook endpoint answers 503.
