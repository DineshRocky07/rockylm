# RockyLM / TinyGPT

**[V1 core logic · Start here for the worked examples and path to chat](READ-ME-FIRST.md)**

**Start here:** [Build your first tiny language model in nine stages](LEARNING.md) · [Run the single-neuron and tokenizer lab](first_steps.py)

**First deliverable:** train a tiny next-token predictor on CPU, reload its checkpoint, and generate one sample. The training result still needs verification.

[Architecture and tensor shapes](ARCHITECTURE.md) · [Learning sessions](LEARNING.md) · [Project tracker](https://github.com/DineshRocky07/project-tracker)

## Inside a tiny language model

![Encode → Embed → Attend → Predict → Learn](architecture-flow.svg)

| Stage | What to learn and verify |
| --- | --- |
| Encode | Turn “chat” into IDs. Shift the sequence by one token to make targets. |
| Embed | Each token and position supplies a learned vector. Inspect the B × T × D tensor. |
| Attend | Each position mixes earlier information. Modify a future token and compare the earlier outputs. |
| Predict | Project each hidden vector to vocabulary scores. For the prefix “ch”, inspect the score for “a”. |
| Learn | Compare scores with targets using cross entropy. Backpropagate and take one optimizer step. |

Inference takes a different path: load the checkpoint, run Encode through Predict, append the selected token, and repeat. The weights stay fixed.

<details>
<summary>Explore the high-level architecture</summary>

```mermaid
flowchart LR
  corpus[Training text] --> ids[Inputs and shifted targets]
  ids --> decoder[Causal decoder]
  decoder --> logits[Vocabulary scores]
  logits --> loss[Cross entropy]
  ids --> loss
  loss --> update[Backpropagation and optimizer]
  update --> decoder
  logits --> sample[Select next token at inference]
  sample --> context[Append to context]
  context --> decoder
```

</details>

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
