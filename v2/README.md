# RockyLM V2 · Build one connected model

[Review the V1 lessons](https://github.com/DineshRocky07/rockylm/tree/v1-core-logic)

V1 showed the individual calculations using small, visible examples. In V2 we will connect them so you can type a prompt, train the model and reload it later. Each section gets a separate file as we work through it.

| File | What we will build | How we will check it |
| --- | --- | --- |
| [data.py](data.py) | Learn a vocabulary from training text and create shifted inputs and targets. | Decode one row and check each next letter by hand. |
| model.py | Connect token and position embeddings, masked attention, a feed-forward network and the vocabulary output layer. | Pass one input through the decoder and inspect its scores. Changing a later token should preserve earlier predictions. |
| train.py | Train on batches, measure held-out loss and save the weights, model settings and vocabulary. | Record baseline and model losses on the same validation text. |
| generate.py | Load the checkpoint, accept a prompt and append one predicted token at a time. | Reproduce greedy output after reloading. |

## First session

Start with the word cup. Give c, u and p token IDs, then print the inputs c u above the targets u p. Next, pass the input through the model and inspect the scores after u. The correct training target there is p. A new model may guess any letter before training.

The first V2 finish line is a reproducible text continuation. Dialogue examples and a chat loop come after that checkpoint.

### Lesson 1 is runnable

From the RockyLM folder run **py -3 v2/data.py**. The vocabulary reserves ID 0 for unknown characters, then assigns IDs in training-text order. For cup the inputs are [1, 2] and the targets are [2, 3]. For cut the last target changes to 4. A held-out letter such as b in cub uses the existing unknown ID. Keeping the vocabulary fixed lets validation and generation interpret IDs consistently.

### Lesson 2 · Run the decoder

From the repository root run **.\.venv\Scripts\python.exe v2/model.py** using the PyTorch environment. [model.py](model.py) converts the two input IDs into vectors, applies masked attention and a feed-forward layer, and produces five scores at each position. These are initial, untrained scores. The demo checks the shape and verifies that changing the later token cannot change the earlier scores. Next, train these scores against the shifted targets.

### Lesson 3 · Train and save the model

Run **.\.venv\Scripts\python.exe v2/train.py** from the repository root. [Read train.py](train.py). The script combines four names with four actions, reserving four whole sentences for validation. The vocabulary comes from the twelve training sentences. Each update compares every predicted letter with its shifted target and uses the resulting gradients to adjust the decoder weights. Padding positions are excluded from the loss.

Read the step-zero and step-120 validation losses together. Lower means the decoder assigned higher probability, on average in log space, to the actual next letters. The smoothed bigram predictor uses only the previous letter and is scored on the same validation targets. This small experiment tests new combinations of familiar phrases. The script saves rockylm-v2.pt locally and checks that reloading it reproduces the scores. The next lesson uses that file to generate text.

### Lesson 4 · Generate a sentence

Run **.\.venv\Scripts\python.exe v2/generate.py "rocky "** from the RockyLM folder after training. [The generator](generate.py) loads rockylm-v2.pt, which stores the weights, vocabulary and model settings. It picks the highest-scoring known character, appends it and repeats until a period or 40 new characters. The practice data covers short sentences with names and actions. A conversation needs dialogue examples and a loop that tracks turns.
