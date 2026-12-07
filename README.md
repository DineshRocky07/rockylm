# RockyLM / TinyGPT

**First deliverable:** train a tiny next-token predictor on CPU, reload its checkpoint, and generate one sample. The training result still needs verification.

[Architecture and tensor shapes](ARCHITECTURE.md) · [Learning sessions](LEARNING.md) · [Project tracker](https://github.com/DineshRocky07/project-tracker)

## Follow one prediction

Take the text **chat**. A character tokenizer might assign c=0, h=1, a=2, t=3. For one training example the inputs are [0,1,2] and the target IDs are [1,2,3]. At the second position the model sees **ch** and should give **a** a higher probability. Masked attention prevents later characters from leaking into that prediction.

A neuron learns weights and a bias. Layers combine neurons to transform token embeddings into scores for each possible next token. Cross entropy measures the prediction error. Backpropagation computes how the weights affected that error, and the optimizer updates them. In generation, append one predicted token to the input and repeat.

| Build in order | What to inspect | Checkpoint |
| --- | --- | --- |
| Tokenizer and shifted windows | Print one input and target pair | Decode both by hand |
| Bigram model | Record held-out loss and one sample | Establish a baseline |
| Attention head | Change a later input token | Earlier logits stay equal in evaluation mode |
| Decoder and optimizer | Train repeatedly on one tiny batch | Loss falls and gradients remain finite |
| Checkpoint and generation | Reload weights and the exact vocabulary | Same prompt gives the same greedy sample |

**First session:** create the four-character example above and print each input prefix beside its target. Once the pairs make sense, implement the bigram baseline. Save the seed, data split, and loss so the next experiment has a fair comparison.
