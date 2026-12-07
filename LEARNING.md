# RockyLM learning plan

Use 30% of each session for theory and 70% for a small experiment.

| Session | Concept | Build and verify |
| --- | --- | --- |
| 1 | Neuron, activation, loss, gradient | Train a small two-layer network. Compare one autograd gradient against a finite difference. |
| 2 | Token IDs and next-token probability | Build a character tokenizer and bigram baseline. Inspect shifted examples and record baseline loss. |
| 3 | Queries, keys, values, causal masking | Implement a small attention head. Change a future token and show earlier logits stay unchanged in evaluation mode. |
| 4 | Residuals, normalization, feed-forward layers | Assemble the decoder. Print shape transitions and overfit one batch as a sanity check. |
| 5 | Training, validation, checkpoints, sampling | Run a short CPU training session. Save run config, validation loss, and one generated sample. Reload the checkpoint and reproduce greedy output. |

First milestone is a reproducible CPU run. Later explore subword tokenization, better datasets, and optional GPU acceleration one change at a time.
