# RockyLM · A tiny language model from scratch

## Morning self-test

**V1–V5 experiments complete.** Use the saved checkpoints on this laptop. The commands below run inference and checks without training. Read [V5 results](v5/README.md) for the pretrained comparison.

~~~mermaid
flowchart LR
 A["V1 · Mix clues"] --> B["V2 · Generate"]
 B --> C["V3 · Compare losses"]
 C --> D["V4 · Try new wording"]
 D --> E["V5 · Explain the difference"]
~~~

~~~powershell
cd C:\Void\RockyLM
py -3 model.py
.\.venv\Scripts\python.exe -B v2/generate.py "rocky "
.\.venv\Scripts\python.exe -B v3/compare.py
.\.venv\Scripts\python.exe -B v4/personal.py --test
~~~

| Check | Expected on the saved run | Explain in your own words |
| --- | --- | --- |
| V1 | [5, 6] | Why does changing a hidden future letter have zero effect? |
| V2 | rocky cuts the cake. | How does one predicted character become part of the next input? |
| V3 | New-phrase loss 1.269 to 0.587, original loss 0.555 to 0.641 | What improved and what slipped? |
| V4 | 14/14 practiced answers, then mistakes on new wording | Why can a low training loss hide poor generalization? |
| V5 | Compare the sampling table in the linked guide | What changes when k goes from 1 to 3? |

For a live conversation run **.\.venv\Scripts\python.exe -B v4/personal.py**. Type **what is an epoch**, then **example**, then **/reset**, then **explain epoch**. Finish with **/quit**. The last question exposes the model's difficulty with paraphrases. A working experiment can produce a wrong answer.

Future work includes personal document retrieval, live information and more reliable conversations.


**[V5 · Sampling, overfitting and three local models](v5/README.md)**

**[V4 · Try the personal conversation experiment](v4/README.md)**

**[V3 · Fine-tune a copy and compare the two checkpoints](v3/README.md)**

**V2 complete.** We trained a 16,246-parameter character Transformer on CPU and verified that its saved weights reproduce a continuation. [Open the illustrated V2 review](v2/README.md) · [Revisit the V1 examples](READ-ME-FIRST.md) · [See the architecture](ARCHITECTURE.md)

## Morning review · From one neuron to a sentence

Read the rows in order. Cover the last column first and try to predict the result.

| Step | What to do | What to look for |
| --- | --- | --- |
| 1. [Neuron](first_steps.py) | Multiply an input by its weight and add the bias. | With weight 2 and bias 1, input 3 gives 7. Training adjusts those two numbers. |
| 2. [Tokens](v2/data.py) | Assign each character an ID. Shift the row by one position. | For cup, the inputs are cu and the targets are up. The original text supplies the answer key. |
| 3. [Baseline](bigram.py) | Count which letters follow the current letter. | A bigram sees only the last character. It gives us a simple comparison. |
| 4. [Attention](model.py) | Score the visible clues and mix their values. | At u, equal shares of [8,8] and [2,4] give [5,6]. Future letters contribute zero. |
| 5. [Output](output_layer.py) | Apply a different row of weights for each possible next letter. | In the two-letter exercise, p scores 3 and t scores 1. |
| 6. [Training](train_output.py) | Check the target probability, calculate loss, and update the weights. | For cut, one step raises the probability of t from 11.9% to 28.4%. |
| 7. [Full decoder](v2/model.py) | Connect embeddings, position, attention, feed-forward layers and output scores. | Gradients can now reach the earlier layers as well. |
| 8. [Validation](v2/train.py) | Score four held-out sentences without updating the model. | Final loss was 0.555 versus 1.796 for the bigram baseline. Best recorded loss was 0.489 at step 80. |
| 9. [Generation](v2/generate.py) | Reload the saved weights and append one character per pass. | The prompt “rocky cuts ” produced “the cake.” |

## Try it · Predict the next letter before RockyLM does

On the original Windows machine, use the checkpoint already saved in v2. For a fresh checkout, create a Python virtual environment named .venv, install PyTorch there, then run v2/train.py once with that interpreter. The training script creates a new local checkpoint.

~~~powershell
cd C:\Void\RockyLM
.\.venv\Scripts\python.exe v2/explore.py
~~~

Try **rocky cuts** with a space after cuts, then **what is your name?**. [The explorer](v2/explore.py) shows the top three choices for the first new character among known characters, then prints the generated ending. Each prompt starts fresh. Type /quit to stop.

| Verified prompt | Top next character | Generated ending |
| --- | --- | --- |
| "rocky cuts " | t at 98.93% | "the cake." |
| "what is your name?" | k at 92.54% | "k." |

The second example shows why a high next-letter probability can still produce a poor answer. The training set contained twelve name-and-action sentences. Both w and ? map to the unknown ID. The model learned patterns in those sentences and has no examples of how to answer a question.

## Where the neuron formula lives

Open [train_neuron in first_steps.py](first_steps.py) and find the line below.

~~~python
errors = [weight * x + bias - y for x, y in points]
~~~

Read it in two pieces. First compute the prediction, **weight × input + bias**. Then subtract the known answer, **y**, to get the signed error. The script learns a weight of 2 and a bias of 1. For input 3 it predicts 2 × 3 + 1 = 7. The square-and-average calculation on the next line scores those predictions. The weight and bias updates change how the neuron responds on the next pass.

Now open [next_letter_scores in output_layer.py](output_layer.py). Look for this expression:

~~~python
sum(x * w for x, w in zip(vector, weights, strict=True))
~~~

This is the same idea with **two inputs**. Take the attention vector [5, 6]. Each possible letter has one output unit with its own pair of weights. For p, the score is 5 × 0 + 6 × 0.5 = 3. For t, it is 5 × 0.2 + 6 × 0 = 1. This exercise omits a bias term, equivalent to setting it to zero. The two scores go into softmax. In a full network, the outputs of earlier layers become the inputs of later layers, and training adjusts weights throughout that chain.

## What each lesson does and why it exists

| File | What goes in and what comes out | Why we use it |
| --- | --- | --- |
| [first_steps.py](first_steps.py) | Number pairs → predictions → errors → updated weight and bias. | Learn what a trainable parameter does before dealing with text. |
| [data.py](data.py) | A word becomes IDs. For cut, the input letters are cu and their targets are ut. | Each position needs a known answer so training can score the guess. |
| [bigram.py](bigram.py) | Adjacent-letter counts become next-letter probabilities. | Gives us a simple baseline for judging whether extra context helps. |
| [model.py](model.py) | The visible queries, keys and values produce a weighted mix. At u the example gives [5, 6]. | Earlier letters can influence the guess while the future letter stays hidden. |
| [unequal_attention.py](unequal_attention.py) | Change one key and rerun the same attention function. The mix moves toward the letter with the better match. | See exactly what changes when one clue receives more attention. |
| [output_layer.py](output_layer.py) | Calls attention, then turns its vector into scores for p and t. | A context vector needs to become a choice among vocabulary entries. |
| [train_output.py](train_output.py) | Reuses the scoring function with the known vector. One update increases the probability of t from 11.9% to 28.4%. | Shows where learning changes the weights and lowers the loss. |

## How the pieces become one chatbot

**What runs today.** The output lesson calls the attention function directly. The training lesson imports the same scoring function and supplies its input vector by hand. The bigram script runs independently as a comparison. The next build milestone is a single trainable decoder that accepts arbitrary supported text.

1. **Build and train the decoder.** Tokenize training text and create shifted targets. Look up a learned vector for each ID and add position information. Learned linear layers produce queries, keys and values. Causal attention mixes the visible clues. A feed-forward network applies a linear layer, an activation and another linear layer to each position. The output layer scores every vocabulary token. Cross entropy and backpropagation teach all these layers together.
2. **Save and generate.** Check loss on held-out text with weights fixed. Save the trained weights, dimensions and vocabulary together. Reload them, encode a prompt, pick one next token, append it, and repeat. The first end-to-end demonstration is a text continuation.
3. **Teach conversation.** Train on examples with consistently marked user and assistant turns and an end-of-turn marker. This gives the model examples of what an answer looks like. Reply quality depends on the training data and model capacity.
4. **Handle one live turn.** For a user message such as “Hi”, the chat program formats the history and the new user turn, then starts an assistant turn. It runs generation until the end marker or token limit, displays the decoded answer, and adds it to the history for the next turn.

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
