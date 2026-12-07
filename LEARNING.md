# Build your first tiny language model

Start in the repository folder with **py -3 first_steps.py** on Windows or **python3 first_steps.py** on Linux/macOS. Python 3.10+ is sufficient for the first lab. Stages 1 and 3 have working examples in [first_steps.py](first_steps.py). The remaining stages are exercises for your own implementation.

## 1 · Train a single neuron

A neuron combines an input x with a weight w and bias b. Its prediction is w × x + b. Start both parameters at zero and use the examples (0,1), (1,3), (2,5). The first prediction for x=2 is zero. The target is five. Squaring the error makes the penalty 25. Average the three penalties to get the loss.

Run the script and watch the loss fall. The gradient gives the direction of increasing loss. Subtract a small multiple of it from each parameter. Your trained neuron should predict about seven for x=3. Change the examples to y=3x+1, update the assertion to expect ten, and rerun.

## 2 · Connect neurons into a network

Try inputs −1, 0, 1 with targets 1, 0, 1. Draw them: one straight line cannot hit all three. Build two hidden neurons with the activation ReLU(z)=max(0,z). Compute ReLU(x)+ReLU(−x) by hand for each input. The result is |x|. The bend at zero is what the activation adds. In PyTorch, reproduce this with two linear layers and a ReLU between them. First set the weights by hand, then train them. Save predictions before and after training.

## 3 · Split documents and make a tokenizer

Reserve entire documents for validation before making training windows. In the starter, “chat” and “chin” are training documents and “chip” is held out. Build a vocabulary from training characters only. A token ID is a lookup key. Its numerical size says nothing about meaning. Inspect the last target for “chip”: p maps to the unknown ID. Explain why adding p to the vocabulary after looking at validation would blur the evaluation boundary.

## 4 · Build next-token examples and batches

For “chat”, x is “cha” and y is “hat”. At position two the prefix “ch” predicts “a”. For longer documents slide a window of T+1 IDs, then split each window into input and target as above. Stack B windows into a B×T batch. Start with B=2 and T=3. Print both rows before training and check that each target is one position ahead within the same document. Follow the [bigram lab](HANDS-ON.md) to establish a baseline.

## 5 · Turn IDs into vectors

Create an embedding table with V rows (vocabulary size) and D columns (features). Looking up a B×T array of IDs produces B×T×D values. Add a position embedding for each index. Compare the same token in two positions before and after the addition. This is how sequence order first enters this decoder.

## 6 · Build causal attention

Project the input vectors into queries, keys and values. A query scores available keys. Divide the dot products by the square root of the head width, mask future positions, then apply softmax along the key dimension. The weighted sum of values becomes the context vector. For a three-token example draw a 3×3 grid and cross out future cells. Check each probability row sums to one and every crossed-out cell has zero weight.

## 7 · Assemble a decoder

Use one attention block first. Add its output to its input through a residual connection. Follow with normalization and a feed-forward network using the exact pre-norm order in the [design](ARCHITECTURE.md). Project the final hidden state at each position to V scores. Print input IDs, hidden states and logits and verify shapes B×T, B×T×D and B×T×V. In evaluation mode, modifying the last input must leave earlier logits unchanged.

## 8 · Train, validate and debug

Compute cross entropy between logits and shifted targets. Clear gradients, run the forward pass, backpropagate and take one optimizer step. First overfit one tiny batch to check wiring. Then train on the training split and measure loss on held-out documents with gradients disabled. Record both losses beside the bigram baseline. If training improves while validation worsens, inspect split overlap, corpus size and overfitting before increasing model size.

## 9 · Generate, reload and show your result

Encode a prompt and read only the final position's logits. Pick the highest-scoring token, append it and repeat within the context limit. Save weights, model dimensions and the exact vocabulary. Reload the checkpoint in evaluation mode and compare greedy outputs for the same prompt. Your first project report should contain the run command, seed, split, baseline and model validation losses, one generated sample and one failure you can explain.
