# Local experiment archive — 2026-12-13

All 17,492 files under the local `results/` directory are preserved in the GitHub release assets, including datasets, batch diagnostic CSV files, checkpoints, logs, protocol files and persistent queue states (3,056,485,530 uncompressed bytes).

Download: https://github.com/likeabies/URT_wNN/releases/tag/experiment-results-20261213

Download all four `.tar.gz` assets plus `SHA256SUMS`, run `shasum -a 256 -c SHA256SUMS`, then extract each archive into a separate checkout. Each archive contains paths beginning with `results/`. Do not extract over an active experiment directory.

`results_manifest.json` records the original relative path, byte count and SHA-256 of every result file. This is a preservation snapshot, not a claim that all experiments completed successfully; saved state and interruption records are retained without alteration.

## Code and machine configuration

- `../lstm_cpu_pytorch_runtime_20261125/`: standalone standard PyTorch Adam CPU LSTM runtime, preserved unchanged.
- `safe_adam_cpu_scripts/`: five CPU runner/controller support scripts from `/Users/joganghyeon/URT_wNN_cpu_20261125`, whose upstream base was `edf07ab4f1469fb2043c5081ecb22b6797d3e7ad`.
- `launchagents/`: copies of the local experiment LaunchAgent plists. Paths are machine-specific; archiving does not register or enable these jobs.
- Existing tracked source is retained in the tagged commit.

No experiment was started, resumed, stopped or scientifically modified for this upload. Virtual environments and Python bytecode are not part of the source snapshot.
