# V3 · Fine-tuning RockyLM

**Question for this experiment:** can the model learn “bakes the cake” and “packs the box” while retaining its older phrases?

Fine-tuning means starting with weights learned in an earlier run and updating them on new examples. We reuse all 16,246 parameters, the same architecture and the same character IDs. Both checkpoints stay local. V3 is a small experiment in adapting a text predictor.

~~~mermaid
flowchart TD
  A[V2 checkpoint] --> B[Load a working copy]
  C[Six training sentences] --> D[Predict next letters]
  B --> D
  D --> E[Measure cross entropy]
  E --> F[Update weights with AdamW]
  F -->|Repeat for 60 epochs total| D
  F --> G[Save and reload V3]
  G --> H[Compare on identical held-out sentences]
  A --> H
~~~

## Run the comparison first

From Windows PowerShell with both local checkpoints present:

~~~powershell
cd C:\Void\RockyLM
.\.venv\Scripts\python.exe -B v3/compare.py
~~~

Read each pair of numbers going from V2 to V3. Lower loss means better next-character predictions on average on that set.

| Held-out set | V2 | V3 | Interpretation |
| --- | ---: | ---: | --- |
| Two new combinations | 1.269 | 0.587 | Better scores on the new patterns |
| Four original V2 combinations | 0.555 | 0.641 | Some old performance was lost |

A loss increase on four old examples is a warning sign for forgetting. A larger evaluation would help distinguish that from random variation. Severe loss of previous abilities after new training is called catastrophic forgetting.

## Trace the files in order

1. [dataset.txt](dataset.txt) contains six lines. The word “bakes” appears with three names, but never with Asha. “Packs” appears with three names, but never with Rocky. These two missing combinations are the new quiz.
2. [finetune.py](finetune.py) loads V2 into memory. The V2 batch function shifts the input characters by one position to create targets. A batch is the group of examples used for one update. Here the batch contains all six sentences.
3. Each epoch is one pass through the dataset. For this full batch, 60 epochs mean 60 updates. The optimizer clears old gradients, computes loss, runs backward to calculate new gradients, then adjusts every trainable layer. The learning rate 0.0005 controls step size. V2 used 0.003.
4. The script saves a temporary checkpoint, reloads it, checks the scores and replaces the local V3 checkpoint. [compare.py](compare.py) loads each model with gradients disabled. Both see the same six held-out sentences and three prompts.

## Read the actual completions

| Prompt | V2 | V3 |
| --- | --- | --- |
| asha b | asha bohes the cup. | asha backs the box. |
| rocky p | rocky peads the book. | rocky peads the box. |
| rocky cuts | rocky cuts the cake. | rocky cuts the cake. |

Why can the loss improve while a word is still wrong? During scoring the model sees the correct prefix at every step. During generation it feeds its own guesses back in. One wrong character can send the rest of the sentence in a different direction. Also, the average loss includes easier letters such as those in “the”.

## Repeat the training

On a fresh clone use the V2 training lesson first to create the base checkpoint. With the existing V2 file, run these commands. The first refreshes only the V3 checkpoint. The second reads both files.

~~~powershell
.\.venv\Scripts\python.exe -B v3/finetune.py
.\.venv\Scripts\python.exe -B v3/compare.py
~~~

**Review question:** which set improved and which set became harder? Explain that trade-off before moving to the dialogue lesson.

## Morning review · Epochs, batches and an office example

**One epoch means one pass through the training set.** A batch is a group processed together. In our loop, each batch produces one weight update. A sentence presentation means one encounter with one sentence, including repeats.

| Example | Sentences | Batch size | Epochs | Updates per epoch | Total updates | Sentence presentations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V2 | 12 | 12 | 120 | 1 | 120 | 1,440 |
| V3 | 6 | 6 | 60 | 1 | 60 | 360 |
| Practice | 100 | 5 | 5 | 20 | 100 | 500 |

In the practice row, 100 divided by 5 gives 20 batches in one pass. Five complete passes give 5 epochs and 100 × 5 = 500 presentations. With a batch size of 100 instead, the same five passes take just five updates.

V2 started with random weights. V3 loaded those 16,246 learned numbers and adjusted them using six new sentences. The parameter count stayed the same because the network kept its shape. AdamW used a smaller learning rate (0.0005 versus 0.003) to make more gradual adjustments.

### How to read both losses

Treat the two sets as two quizzes. On new patterns the loss fell from 1.269 to 0.587. On original patterns it rose from 0.555 to 0.641. Lower loss means the actual next letters received better probability scores on average. The two quizzes have only two and four examples respectively. Check individual completions too.

### Office example · Route a support ticket

An IT team collects reviewed tickets, removes sensitive details and labels each request with a team. The example “my account is locked” gets the label “access”. The team fine-tunes a copy of a model on these pairs. It then tests fresh phrasings and measures how often the predicted team matches a human label. Once deployed, a new ticket gets a prediction using saved weights. Staff review unclear cases and can add corrected examples to a future training run.

[Next lesson · Format a request and the expected reply](../v4/README.md)

## Why fine-tune if a system prompt can give instructions?

A **system prompt** gives a model instructions when it receives a request. The weights stay fixed. **Fine-tuning** changes the saved weights by training on examples of the behavior you want. You can use both together.

### Try a prompt first

Imagine an office ticket assistant built on a model that already follows instructions. Its system prompt says:

> Return one label. Use access for login problems, hardware for broken devices, and review for unclear requests.

An employee writes “I forgot my password.” The expected reply is “access”. Test the prompt on fresh tickets that people have already labeled. If the results meet your accuracy and cost goals, keep using the prompt.

### When is training worth trying?

Suppose the model repeatedly misroutes “badge reader offline” even after you explain that the office classifies broken readers as hardware. Collect reviewed examples of the confusing cases and fine-tune a copy. Compare it with the prompted model on the same unseen tickets. Check wrong routes, unnecessary reviews and performance on previously easy cases. Keep the tuned model only if the results justify the extra work. A changing on-call roster belongs in a live lookup.

### How this applies to RockyLM

V3 practiced changing weights on six new sentences. V4 begins with examples of requests and replies. The tiny character decoder has learned sentence continuations and has no built-in system role. Writing an instruction into its input gives it more characters to continue. It needs examples or prior training to learn what those instructions mean. The ticket example above is a proposed experiment.
