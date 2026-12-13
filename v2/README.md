# RockyLM V2 · From text to a generated sentence

**V2 complete.** We trained a tiny character-level Transformer from scratch, saved it, reloaded it and reproduced the same continuation twice. It has 16,246 trainable parameters. A language model learns to predict the next token from earlier tokens. Here, one token is one character. An LLM is a large language model. RockyLM demonstrates that prediction process at a scale we can inspect on a laptop.

[Review the V1 exercises](https://github.com/DineshRocky07/rockylm/tree/v1-core-logic) · [Study the architecture](../ARCHITECTURE.md)

## Five-minute review

Follow the arrows once with the prompt **rocky** followed by a space. The first generated character is **c**. On the next pass the model reads **rocky c** and adds **u**. The weights stay fixed while the text grows.

```mermaid
flowchart TD
    A["Load rockylm-v2.pt once"] --> B["Restore weights, settings and vocabulary"]
    B --> C["Read the prompt and look up character IDs"]
    C --> D["Combine token and position embeddings"]
    D --> E["Mix visible clues with causal attention"]
    E --> F["Feed-forward network and output layer"]
    F --> G["Pick the highest-scoring known character"]
    G --> H["Append it to the text and the ID sequence"]
    H --> I{"Period or 40 new characters?"}
    I -->|No| J["Use the latest 64 IDs at most"]
    J --> D
    I -->|Yes| K["Print the full text, e.g. rocky cuts the cake."]
    style A fill:#183153,color:#fff
    style G fill:#52367a,color:#fff
    style K fill:#12584b,color:#fff
```

| File | What it does | Why we need it |
| --- | --- | --- |
| [data.py](data.py) | Maps characters to IDs and shifts the target row by one. | Each position gets a known next character for training. |
| [model.py](model.py) | Applies embeddings, attention, a feed-forward network and a vocabulary projection. | Every output unit multiplies input features by learned weights and adds a bias to produce a character score. |
| [train.py](train.py) | Measures loss, updates weights and saves the checkpoint. | The model learns patterns from twelve sentences and checks them against four held-out sentences. |
| [generate.py](generate.py) | Loads the checkpoint and repeatedly picks the highest-scoring known character. | We can try a prompt without training again. |

## Why did my questions produce strange endings?

The program prints the original prompt followed by the generated characters. Quotation marks below make the spaces visible.

| What you typed | What the model added |
| --- | --- |
| "rocky " | "cuts the cake." |
| "what is you name" | " ck." |
| "what is you do " | "cupe." |

Training examples combine a name with an action. The model saw phrases such as “cuts the cake” and “takes the cup”. It had no question-and-answer examples, and the letter w in what maps to the unknown token. More examples of names and actions would still teach sentence completion. Answering questions requires relevant examples and enough capacity to learn from them.

## How to read the results

Held-out loss measures the next-character errors on four sentences kept out of training. Lower is better on the same examples. The bigram baseline scored 1.796. RockyLM started at 3.264, reached 0.489 at step 80 and finished at 0.555 at step 120. The saved checkpoint contains step 120. The best measured validation loss came earlier. This small test covers familiar words in new combinations.

To review tomorrow, run these from the project folder with the existing checkpoint. Keep the spaces inside the quotes.

```powershell
.\.venv\Scripts\python.exe v2/generate.py "rocky "
.\.venv\Scripts\python.exe v2/generate.py "what is you name"
.\.venv\Scripts\python.exe v2/generate.py "what is you do "
```

On a fresh checkout, run the training lesson first to create the local checkpoint.

## First session

Start with the word cup. Give c, u and p token IDs, then print the inputs c u above the targets u p. Next, pass the input through the model and inspect the scores after u. The correct training target there is p. A new model may guess any letter before training.

V2 ends with reproducible text continuation. Conversational training and a chat interface are separate future work.

### Lesson 1 is runnable

From the RockyLM folder run **py -3 v2/data.py**. The vocabulary reserves ID 0 for unknown characters, then assigns IDs in training-text order. For cup the inputs are [1, 2] and the targets are [2, 3]. For cut the last target changes to 4. A held-out letter such as b in cub uses the existing unknown ID. Keeping the vocabulary fixed lets validation and generation interpret IDs consistently.

### Lesson 2 · Run the decoder

From the repository root run **.\.venv\Scripts\python.exe v2/model.py** using the PyTorch environment. [model.py](model.py) converts the two input IDs into vectors, applies masked attention and a feed-forward layer, and produces five scores at each position. These are initial, untrained scores. The demo checks the shape and verifies that changing the later token cannot change the earlier scores. Next, train these scores against the shifted targets.

### Lesson 3 · Train and save the model

Run **.\.venv\Scripts\python.exe v2/train.py** from the repository root. [Read train.py](train.py). The script combines four names with four actions, reserving four whole sentences for validation. The vocabulary comes from the twelve training sentences. Each update compares every predicted letter with its shifted target and uses the resulting gradients to adjust the decoder weights. Padding positions are excluded from the loss.

Read the step-zero and step-120 validation losses together. Lower means the decoder assigned higher probability, on average in log space, to the actual next letters. The smoothed bigram predictor uses only the previous letter and is scored on the same validation targets. This small experiment tests new combinations of familiar phrases. The script saves rockylm-v2.pt locally and checks that reloading it reproduces the scores. The next lesson uses that file to generate text.

### Lesson 4 · Generate a sentence

Run **.\.venv\Scripts\python.exe v2/generate.py "rocky "** from the RockyLM folder after training. [The generator](generate.py) loads rockylm-v2.pt, which stores the weights, vocabulary and model settings. It picks the highest-scoring known character, appends it and repeats until a period or 40 new characters. The practice data covers short sentences with names and actions. A conversation needs dialogue examples and a loop that tracks turns.
