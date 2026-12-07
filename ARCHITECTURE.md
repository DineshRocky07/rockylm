# RockyLM architecture

## High-level design

An autoregressive language model estimates the next token from preceding tokens. A neural network represents that estimate as trainable weights. A forward pass computes predictions, a loss scores them, and backpropagation computes the gradients used by the optimizer. A GPT-style model uses causal self-attention so predictions at each position depend only on preceding context and the current input token.

~~~mermaid
flowchart LR
    Text[Licensed text] --> Tokens[Tokenizer]
    Tokens --> Data[Shifted training windows]
    Data --> Model[Decoder-only Transformer]
    Model --> Loss[Next-token loss]
    Loss --> Back[Backpropagation and AdamW]
    Back --> Model
    Model --> Checkpoint[Checkpoint and tokenizer]
    Checkpoint --> Generate[Autoregressive generation]
~~~

## Low-level design

| Module | Contract |
| --- | --- |
| data.py | Split by source before tokenizing. Fit a character vocabulary on training text with a documented unknown token. Return x and y shaped B×T from T+1 consecutive IDs, with y shifted one position. |
| model.py | Map B×T token IDs to B×T×D embeddings and add learned positions. Each pre-norm block uses Q, K, V projections, scaled dot-product causal attention, residual addition, and a GELU feed-forward layer with another residual. Final norm and linear head return B×T×V logits. |
| train.py | Compute cross entropy on flattened logits and targets. Clear gradients, run backward, clip if needed, and step AdamW. Evaluate with model.eval and no_grad. Save config, vocabulary, seed, step, weights, and validation loss. |
| generate.py | Load a trusted checkpoint. Encode a prompt, truncate context to T, sample using last-position logits, append a token, and repeat up to the generation limit. Support greedy decoding and temperature. |
| tests/ | Check shifted windows, shapes, future-token isolation in eval mode, one training step, tiny-batch overfit, trusted checkpoint round trip, and deterministic greedy output. |

Start with B=4, T=64, D=64, two blocks and four attention heads. Record the measured runtime before changing size. Begin on CPU and treat the GTX 1650 as an optional follow-up once CPU results are repeatable. Pin dependencies, keep raw private text out of the corpus, record data licenses, and load weights only from trusted checkpoints. Prefer tensor-only formats for sharing.

A better model should beat a bigram baseline on held-out cross entropy. Report corpus split, seed, loss, and one sample together. A falling training loss alone can indicate memorization.

[PyTorch autograd tutorial](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)
