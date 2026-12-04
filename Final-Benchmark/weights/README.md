# Download Isolation Graph weights

These are the nine validation-selected Isolation Graph R-on checkpoints used in M3.2. A repository clone includes them. To download one separately on GitHub, open its file link and use **Download raw file**. The [weight manifest](manifest.json) records the epoch, path and SHA-256 for each file. These PyTorch state dictionaries contain finite tensors and model configuration masks. Replay reconstructs the isolation trees and normalization from the prepared training observations. [Replay and refit commands](../../benchmarks/README.md#replay-weights-or-refit-isolation-graph)

| Dataset | Seed 42 | Seed 43 | Seed 44 |
| --- | --- | --- | --- |
| CERT r5.2 | [Epoch 3](cert/42/epoch-3.pt) | [Epoch 3](cert/43/epoch-3.pt) | [Epoch 5](cert/44/epoch-5.pt) |
| ATLASv2 EDR | [Epoch 1](atlas/42/epoch-1.pt) | [Epoch 1](atlas/43/epoch-1.pt) | [Epoch 1](atlas/44/epoch-1.pt) |
| SPEDIA v2 | [Epoch 1](spedia/42/epoch-1.pt) | [Epoch 1](spedia/43/epoch-1.pt) | [Epoch 1](spedia/44/epoch-1.pt) |

Use the checkpoint for the matching dataset and seed. The loader verifies its digest and uses PyTorch’s weights-only mode. The scores rank events for review and do not estimate incident probabilities. [Expected test results](../README.md#recorded-isolation-graph-result)
