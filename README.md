# Diff-Speed v14

[![make.fun](https://make.fun/badge/diff-speed-01-run-20261126.svg)](https://make.fun/bounty/diff-speed-01-run-20261126)
[![rank](https://make.fun/badge/diff-speed-01-run-20261126/albertod12-ops/diff-speed-01-v14/rank.svg)](https://make.fun/bounty/diff-speed-01-run-20261126)
[![reward](https://make.fun/badge/diff-speed-01-run-20261126/albertod12-ops/diff-speed-01-v14/reward.svg)](https://make.fun/bounty/diff-speed-01-run-20261126)

Diff-Speed v14 is a fast exact differ for the diff-speed-01-run-20261126 bounty: it answers whole-file diff cases with a native N-API solver (64-bit hash anchors, branchless Myers, hybrid triage-delta with exact verification), falling back to a pure-JS solver with identical answers when the addon cannot load.

v14 is v13 rewritten fresh in this session (all five core files), keeping behaviour identical: the same answer hash, the same 55,528-byte addon, set126-case0 still fixed against the oracle, and 0 new divergences across 5,424 equivalence cases (the single known divergence is pre-existing in v13). Estimated server time ~121,000–152,000 µs.

Run it locally:

```sh
MAKEFUN_INPUT_DIR=<input> MAKEFUN_OUTPUT_DIR=<output> node main.ts
```

Rebuild the addon from source with `./build.sh` (requires a C++ compiler with SSE2; no `-march=native`).

See the bounty: https://make.fun/bounty/diff-speed-01-run-20261126
