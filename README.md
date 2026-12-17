# RockyLM · From one neuron to a conversation

## 10-minute quick start

**RockyLM predicts one character at a time.** During training it sees the correct next character and adjusts its weights. During generation it adds its own prediction to the text and repeats.

~~~mermaid
flowchart LR
    A["Read cu"] --> B["Score possible letters"]
    B --> C["Training: check against t in cut"]
    C --> D["Adjust weights"]
    B --> E["Generation: choose p"]
    E --> F["Read cup and predict again"]
~~~

**Setup · 1 minute.** On the original laptop, open PowerShell. Run these lines once and keep the same window open. The exercises use your saved models. For a fresh checkout, see [Build from scratch](#build-from-scratch).

~~~powershell
cd C:\Void\RockyLM
$python = ".\.venv\Scripts\python.exe"
~~~

### 1 · See learning happen · 2 minutes

Imagine the practice word is **cut**. Show the model **cu**. How much probability does it give the correct letter **t**?

~~~powershell
& $python -B train_output.py
~~~

| One update | Probability of t | Loss (mistake score) |
| --- | ---: | ---: |
| Before | 11.9% | 2.127 |
| After | 28.4% | 1.259 |

The model still prefers p, but the chance it gives t has grown. This tiny example changes two rows of weights in memory. Your saved checkpoints stay intact.

### 2 · Generate a sentence · 2 minutes

~~~powershell
& $python -B v2/generate.py "rocky "
~~~

Keep the space after rocky. The saved model printed **rocky cuts the cake.** You supplied the first word. The model added c, then u, then t, continuing until the period. A **checkpoint** is the saved file containing its learned weights, settings and vocabulary.

### 3 · Test understanding · 4 minutes

~~~powershell
& $python -B v4/personal.py
~~~

Once you see **You:**, type the entries in the left column one at a time. Try predicting the reply before looking right.

| You type | Observed result |
| --- | --- |
| what is an epoch | one pass over the data. |
| example | read all six lines once. |
| /reset | Clears the previous question |
| explain epoch | am rockylm. |
| /quit | Returns to PowerShell |

The first question was in the training set. The last asks for the same idea using new wording. RockyLM reproduced a practiced reply and struggled with the paraphrase. This is what **generalization** tests.

### 4 · Explain it back · 1 minute

<details>
<summary>What changes during training? What grows during generation? Why did the last reply fail?</summary>

Training adjusts the weights. Generation grows the text while the weights stay fixed. RockyLM practiced just 14 dialogue examples, so a familiar answer can be easy to repeat and hard to produce when the wording changes.

</details>

**Finished the quick start?** [Open the eight lessons](#morning-self-test) for the math and code, or [compare RockyLM with Gemma and Qwen](v5/README.md).

---

**Revision guide · V1–V5**

Open one lesson at a time. Predict what the code will print, run it, then expand **Check your answer**. All results below come from the original laptop runs unless marked as examples.

~~~mermaid
flowchart LR
    A["V1 · Learn the math"] --> B["V2 · Generate text"]
    B --> C["V3 · Fine-tune"]
    C --> D["V4 · Chat"]
    D --> E["V5 · Test new wording"]
~~~

## Morning self-test

Open PowerShell and run these two lines once. The lessons below use the saved checkpoints.

~~~powershell
cd C:\Void\RockyLM
$python = ".\.venv\Scripts\python.exe"
~~~

**Five minutes?** Open steps 5 and 7. See how a sentence grows, then test whether the model understands a differently worded question. **Full review?** Start at step 1.

<details>
<summary><strong>Step 1 · V1 · Why does the neuron change its prediction?</strong></summary>

Start with **prediction = weight × input + bias**. The script practices on (0, 1), (1, 3) and (2, 5). Each step of 1 in the input adds 2 to the output. At input zero the output is 1. What should input 3 produce?

~~~powershell
& $python -B first_steps.py
~~~

[Open the code](first_steps.py)

<details>
<summary>Check your answer</summary>

The learned weight is **2** and bias is **1**, giving 2 × 3 + 1 = **7**. The line below combines prediction and error.

~~~python
errors = [weight * x + bias - y for x, y in points]
~~~

Squaring each error keeps positive and negative mistakes from cancelling. The average is **mean squared error**. For scores 49, 16 and 1, the average is 66 ÷ 3 = **22**. Gradients tell us how loss changes as each parameter moves. The optimizer uses those gradients to update the parameters.

[Review the original exercises](READ-ME-FIRST.md)

</details>

</details>

<details>
<summary><strong>Step 2 · V1 · How does text supply the answers?</strong></summary>

Write **c u t** on paper. After c comes u. After cu comes t. The training word provides both correct answers. What should each row contain?

~~~powershell
& $python -B data.py
~~~

[Open the code](data.py)

<details>
<summary>Check your answer</summary>

| Position | First | Second |
| --- | --- | --- |
| Input token | c | u |
| Context available to a causal decoder | c | cu |
| Target | u | t |

The root exercise uses c=0, u=1, p=2, t=3. For cut, inputs are [0, 1] and targets are [1, 3]. In Python, `ids[:-1]` drops the final ID and `ids[1:]` skips the first.

**Vocabulary check.** [V2 data](v2/data.py) reserves 0 for unknown characters. There c=1, u=2, p=3 and t=4. For cup, targets [2, 3] decode to **u p**. For cut they are [2, 4]. Always use the vocabulary printed by that exercise.

**Try the baseline** with `py -3 bigram.py`. The [bigram counter](bigram.py) sees two a’s and two u’s after c. Each gets 50%. The first encountered tied letter wins. A longer context can distinguish clues that a single previous character misses.

</details>

</details>

<details>
<summary><strong>Step 3 · V1 · How do masking and attention work?</strong></summary>

At u in **cup**, the query compares with the keys of c and u. The future p is hidden. Both visible keys score 1, so softmax gives each a 50% share. What is half of [8, 8] plus half of [2, 4]?

~~~powershell
& $python -B model.py
~~~

[Open the code](model.py)

<details>
<summary>Check your answer</summary>

**[5, 6]**. The first column gives 4 + 1. The second gives 4 + 2. Even a huge value for p has zero influence.

~~~mermaid
flowchart LR
  Q["Query at u"] --> S["Compare visible keys"]
  S --> W["Softmax shares"]
  W --> M["Mix value vectors"]
  M --> R["Context at u"]
~~~

Run `py -3 unequal_attention.py`. Increasing the key for c raises its share to **73.11%**. The mix moves toward [8, 8] and reaches [6.39, 6.92]. The key controls the match. The value carries the information. [Inspect the experiment](unequal_attention.py)

</details>

</details>

<details>
<summary><strong>Step 4 · V1 · Where does the neuron formula appear again?</strong></summary>

The vector [5, 6] feeds two output units. For p the score is 5 × 0 + 6 × 0.5 = 3. For t it is 5 × 0.2 + 6 × 0 = 1. This is the neuron formula with two inputs and zero bias. If the training word is cut, which letter does the model guess and which one does the loss score?

~~~powershell
& $python -B output_layer.py
~~~

[Open the code](output_layer.py)

<details>
<summary>Check your answer</summary>

The model guesses **p** at 88.1%. The correct letter is **t** at 11.9%. Cross entropy scores that target using −ln(0.119), about **2.127**.

Run `py -3 train_output.py`. One update raises t to 28.4% and lowers loss to 1.259. The top guess still favors p. That is measurable improvement before the winning letter changes. [Read the update](train_output.py)

</details>

</details>

<details>
<summary><strong>Step 5 · V2 · How does one model generate a sentence?</strong></summary>

Start with the prompt “rocky ”, including the space. The model loads the vocabulary, configuration and learned weights from the .pt checkpoint. Each pass adds just one character. Predict the continuation before running it.

~~~powershell
& $python -B v2/generate.py
~~~

[Open the code](v2/generate.py)

<details>
<summary>Check your answer</summary>

The saved CPU run produced **rocky cuts the cake.** The decoder has 16,246 parameters. Run `& $python -B v2/model.py` to check the tiny shape example. Its output (1, 2, 5) means one sequence, two positions and five vocabulary scores at each position.

~~~mermaid
flowchart TD
  A["Token IDs"] --> B["Token and position embeddings"]
  B --> C["Masked attention and feed-forward layers"]
  C --> D["Scores for each character"]
  D --> E["Training: compare with target"]
  E --> F["Backpropagation and weight update"]
  F --> B
  D --> G["Generation: append one character"]
  G --> A
~~~

Training used 12 sentences. Validation scored four held-out sentences with weights fixed. Lower loss is better on the same examples. The bigram baseline scored **1.796**. The best recorded decoder loss was **0.489** at step 80. The saved step-120 model scored **0.555**.

Run `& $python -B v2/explore.py` and enter **rocky cuts** followed by a space. The top letter was t at 98.93%. Type /quit to exit. [V2 diagram and walkthrough](v2/README.md)

</details>

</details>

<details>
<summary><strong>Step 6 · V3 · What changed after fine-tuning?</strong></summary>

Fine-tuning starts from learned weights. V3 practiced six new sentences for 60 epochs. One epoch is one full pass, giving 360 sentence presentations. The batch contained all six sentences, so each pass produced one update. Which examples became easier?

~~~powershell
& $python -B v3/compare.py
~~~

[Open the code](v3/compare.py)

<details>
<summary>Check your answer</summary>

| Held-out examples | V2 loss | V3 loss |
| --- | ---: | ---: |
| New combinations | 1.269 | 0.587 |
| Original combinations | 0.555 | 0.641 |

The new patterns improved. Some earlier performance slipped. Even with a better average score, V3 completed “asha b” as “asha backs the box.” During generation each mistake becomes part of the next input.

The learning rate controls the update size. V3 used 0.0005 after V2 used 0.003. [Review epochs, fine-tuning and prompting](v3/README.md)

</details>

</details>

<details>
<summary><strong>Step 7 · V4 · What does the chatbot remember?</strong></summary>

The dialogue lesson trains on 14 examples. Ask yourself why **example** might produce two different replies after two different questions.

~~~powershell
& $python -B v4/personal.py --test
~~~

[Open the code](v4/personal.py)

<details>
<summary>Check your answer</summary>

The program includes one previous user question. After “what is an epoch”, the reply to “example” was **read all six lines once.** After “what is a token”, it was **a letter in cup.**

Run `& $python -B v4/personal.py`. Enter these lines one at a time.

~~~text
what is an epoch
example
/reset
explain epoch
/quit
~~~

The model reproduced 14/14 practiced replies. For “explain epoch” it produced “am rockylm.” This is a useful check for memorization.

**Choose a demo.** [Personal dialogue](v4/personal.py) generates freely. [Local profile Q&A](v4/ask_me.py) checks the question and generated reply against your private examples and can return “I don’t know yet.” [Ticket classification](v4/chat.py) is an optional office exercise. [V4 diagrams and commands](v4/README.md)

</details>

</details>

<details>
<summary><strong>Step 8 · V5 · Why do the answers change?</strong></summary>

Try “what is an epoch” several times with /reset between attempts and /quit at the end. **Top-k** limits the candidate list. **Temperature** changes how strongly sampling favors the highest scores. What happens when only one candidate is allowed?

~~~powershell
& $python -B v4/personal.py --temperature 1.5 --top-k 10
~~~

[Open the code](v4/personal.py)

<details>
<summary>Check your answer</summary>

With k = 1 only one character is available. At temperature zero RockyLM directly picks the highest score. In the recorded trials, temperature 1.5 and k = 10 produced five distinct replies in ten attempts on the familiar question. Six matched the expected answer exactly.

**Generalization** means applying learning to new examples. **Overfitting** can show up as excellent practice scores and weak results on unfamiliar wording. A model that memorizes a definition can still fail when asked to explain it another way.

Read the [six-question comparison with Gemma and Qwen](v5/README.md). Compare “what is an epoch” with “what is an epoch in machine learning”. The second prompt supplies the intended topic. Five Qwen replies reached the length limit. This small test has limited scope.

The saved results are enough for revision. Running [benchmark.py](v5/benchmark.py) requires the local Ollama models and rewrites the three JSON result files.

</details>

</details>

## Build from scratch

<details>
<summary>Set up a fresh Windows checkout and train the checkpoints</summary>

From the repository root, use Python 3.12 and a compatible PyTorch installation. The original environment used PyTorch 2.5.1. Skip setup if your existing environment works. Training replaces each script’s local checkpoint.

~~~powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install torch
& $python -B v2/train.py
& $python -B v3/finetune.py
& $python -B v4/personal.py --train --test
~~~

V2 starts with random weights. V3 loads V2. Personal dialogue loads V3. The optional [private profile exercise](v4/README.md#local-personal-question-experiment) needs your local questions file. The office classifier is independent of personal dialogue.

</details>

## Reference shelf

[Worked examples](READ-ME-FIRST.md) · [Nine-stage curriculum](LEARNING.md) · [Bigram lab](HANDS-ON.md) · [Architecture](ARCHITECTURE.md) · [Project tracker](https://github.com/DineshRocky07/project-tracker)

**Completed:** V1–V5 learning experiments, checkpoint reload, personal dialogue practice and local model comparison.

**Future work:** personal document retrieval, live information and more reliable answers to unfamiliar questions.
