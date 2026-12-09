# RockyLM V2 · Build one connected model

[Review the V1 lessons](https://github.com/DineshRocky07/rockylm/tree/v1-core-logic)

V1 showed the individual calculations using small, visible examples. In V2 we will connect them so you can type a prompt, train the model and reload it later. Each section gets a separate file as we work through it.

| Planned file | What we will build | How we will check it |
| --- | --- | --- |
| data.py | Learn a vocabulary from training text and create shifted inputs and targets. | Decode one row and check each next letter by hand. |
| model.py | Connect token and position embeddings, masked attention, a feed-forward network and the vocabulary output layer. | Pass one input through the decoder and inspect its scores. Changing a later token should preserve earlier predictions. |
| train.py | Train on batches, measure held-out loss and save the weights, model settings and vocabulary. | Record baseline and model losses on the same validation text. |
| generate.py | Load the checkpoint, accept a prompt and append one predicted token at a time. | Reproduce greedy output after reloading. |

## First session

Start with the word cup. Give c, u and p token IDs, then print the inputs c u above the targets u p. Next, pass the input through the model and inspect the scores after u. The correct training target there is p. A new model may guess any letter before training.

The first V2 finish line is a reproducible text continuation. Dialogue examples and a chat loop come after that checkpoint.
