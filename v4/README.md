# V4 · Personal conversations with RockyLM

**[V5 · Sampling, overfitting and three local models](../v5/README.md)**

**Run a two-turn experiment.** Ask about an epoch, then type the single word “example”. Repeat with a token. The same follow-up can lead to different answers because the program includes the previous question.

~~~mermaid
flowchart TD
  A["V3 weights"] --> C["Learn the answer characters"]
  B["14 example dialogues"] --> C
  C --> D["Save personal.pt"]
  D --> E["Load the personal model"]
  F["Previous question + current question"] --> G["Encode characters"]
  G --> H["Predict next character"]
  E --> H
  H --> I{"Newline or 36 characters?"}
  I -->|No| J["Append character to context"]
  J --> H
  I -->|Yes| K["Display reply and remember current question"]
  K -->|Next turn| F
~~~

## Try it now

Run from the project root with the existing local checkpoint. On a fresh checkout, build V2 and V3 first, then run the training command below.

~~~powershell
.\.venv\Scripts\python.exe -B v4/personal.py
~~~

| Type this in order | Observed result |
| --- | --- |
| what is an epoch? | one pass over the data. |
| example | read all six lines once. |
| /reset | Clears the previous question |
| what is a token? | a piece of text. |
| example | a letter in cup. |
| /quit | Ends the session |

## How the parts fit

1. [personal.json](personal.json) contains example triples — previous question, current question and desired response. An empty first field starts a topic. These are teaching examples, never a lookup table for live answers.
2. [personal.py](personal.py) loads the V3 checkpoint and reuses the vocabulary expansion and answer masking functions from [train_chat.py](train_chat.py). The ticket checkpoint is a separate experiment. The training loop uses 600 full-batch updates on 14 examples. The loss applies to the reply and its closing newline.
3. At inference, the prompt can look like “what is an epoch|example:”. The decoder predicts a character, appends it and repeats. It uses the most recent 64 characters. Only the previous user question is carried into the next turn. Use /reset when switching topics.
4. The default temperature of zero chooses the highest score. With positive temperature, top-k keeps the highest k candidates and temperature changes how evenly probability is spread among them. Lower positive values favor the strongest choice.

## Reproduce the checks

~~~powershell
.\.venv\Scripts\python.exe -B v4/personal.py --test
.\.venv\Scripts\python.exe -B v4/personal.py --temperature 0.7 --top-k 3
~~~

To retrain from V3 and replace the local personal checkpoint:

~~~powershell
.\.venv\Scripts\python.exe -B v4/personal.py --train --test
~~~

## Why reuse old weights, and what is an epoch?

~~~mermaid
flowchart LR
    A["V3 learned weights"] --> B["Copy into V4 and initialize new character rows"]
    B --> C["Read all 14 examples in one batch"]
    C --> D["One weight update completes one epoch here"]
    D -->|Repeat until 600 epochs| C
    D -->|Finished| E["Save personal.pt"]
~~~

We started from V3 because it had already practiced predicting characters. Fine-tuning lets us test whether those learned patterns help with dialogue. Training from random weights on the same examples would be the comparison needed to measure that benefit.

One epoch means one complete pass through the dataset. Clock time is measured in seconds or minutes. Here 14 examples × 600 passes = 8,400 example presentations. Each pass used a single batch, so the optimizer updated the weights 600 times. Repetition gave the model more practice with the same 14 conversations.

**Quick revision:** ask “what is an epoch?” Then use /reset and ask “explain epoch”. The meaning is similar. Compare the replies to see whether the model can handle a change of wording.

## Why does it answer one question well and another badly?

~~~mermaid
flowchart LR
    A["14 examples repeated 600 times"] --> B["who are you"]
    A --> C["who is dinesh"]
    B --> D["Practiced reply: i am rockylm."]
    C --> E["Unfamiliar question: garbled reply"]
~~~

Imagine practicing the same 14 flashcards 600 times. You might remember every answer but still get stuck on a new question. RockyLM saw “who are you” paired with “i am rockylm.” Its examples never explained who Dinesh is. It still chooses one character at a time, so it can produce nonsense. Repeating the same cards gives more practice with those cards. Learning to handle different wording needs varied examples, and answering personal questions needs access to the relevant facts.

## What did it actually learn?

The model reproduced 14 of 14 training replies exactly. All three new prompts in the first check produced incorrect answers. For example, “explain epoch” produced “am rockylm.” The successful dialogue shows memorization and use of a supplied previous question. Reliable answers to unfamiliar questions remain an open problem. Personal document retrieval and live lookups are future work.

**V5 comparison prompts:** start a fresh session for each of “what is an epoch”, “explain epoch”, “what is a neuron” and “what is two plus two”. Record the raw replies, check factual correctness, and flag the first prompt as a familiar example.

## Optional lab · Office ticket classification

The original scripts and commands below remain available for studying supervised fine-tuning. The local file rockylm-v4.pt contains the ticket experiment.

## Quick visual review

~~~mermaid
flowchart TD
    A["V3 learned weights"] --> B["Add rows for new characters"]
    C["44 fictional requests and answers"] --> D["Format user and assistant turns"]
    B --> E["Train on answer letters only"]
    D --> E
    E --> F["Save rockylm-v4.pt"]
    F --> G["Load once for the terminal"]
    H["You type a ticket"] --> I["Format the prompt"]
    G --> I
    I --> J["Generate a label one letter at a time"]
    J --> K{"Complete known label?"}
    K -->|Yes| L["access or hardware"]
    K -->|No| M["review"]
    style E fill:#25456c,color:#fff
    style F fill:#205344,color:#fff
~~~

Each turn is a separate ticket. The training script updates weights. The terminal loads those weights and predicts a label. Unsupported characters and overlong prompts go straight to review. A missing or malformed label also produces review. This fallback is a code check, not a measured confidence score.

## Try it on Windows

From the RockyLM root, use the local V4 checkpoint:

~~~powershell
.\.venv\Scripts\python.exe -B v4/chat.py
~~~

Enter one line at a time. Type /quit to exit.

| Example | Observed reply | Was the exact ticket in training? |
| --- | --- | --- |
| my account is locked | access | Yes |
| the printer is jammed | hardware | Yes |
| my login is blocked | review | No |

## How the answer becomes a lesson

[dialogue.py](dialogue.py) formats the [four starter examples](conversations.json). [train_chat.py](train_chat.py) adds 40 generated examples from ten subjects and four templates. It preserves V3 token IDs, copies the old weights and initializes new token rows. The vocabulary now has 29 entries.

~~~mermaid
flowchart LR
    A["user: my account is locked"] --> B["assistant: "]
    B --> C["a"] --> D["c"] --> E["c"] --> F["e"] --> G["s"] --> H["s"] --> I["newline"]
~~~

The request stays visible to attention. We ignore the prompt positions when scoring errors so the model practices writing the answer. The first target is a. After seeing a, the next target is c. The final target is the newline that ends the turn.

## Did it learn to handle new wording?

The training loss fell from 5.0440 to 0.0090 after 300 updates. On six unseen ticket wordings, two received the correct label and four went to review. All three access cases went to review. Two hardware cases succeeded. The small test shows that low training loss alone cannot establish reliability on new wording.

Run the check in [chat.py](chat.py):

~~~powershell
.\.venv\Scripts\python.exe -B v4/chat.py --test
~~~

**Revision question:** Why might “my account is locked” work while “my login is blocked” goes to review? Check the training examples, then inspect how chat.py handles an incomplete answer. A future experiment can compare generated labels with scoring both complete candidate labels.

## Rebuild from scratch

Use a Python virtual environment with PyTorch. Run the scripts in order if starting from a fresh checkout. Each training command replaces its own local checkpoint. If V3 already exists, only the final training command is needed for V4.

~~~powershell
.\.venv\Scripts\python.exe -B v2/train.py
.\.venv\Scripts\python.exe -B v3/finetune.py
.\.venv\Scripts\python.exe -B v4/train_chat.py
~~~

## Where does my personal data go?

**Question:** What should I study today?

~~~mermaid
flowchart LR
    A["Training examples"] --> B["Learn a short reply with one exercise"]
    C["Current project notes"] --> D["Retrieve the next topic"]
    B --> E["Generate a reply"]
    D --> E
    E --> F["Study attention. Try mixing 8 and 2 equally."]
~~~

This is a design example for the personal assistant. The ticket model has a limited set of labels.

| What you want | Example | First approach |
| --- | --- | --- |
| Communication style | Use simple English | Start with a prompt on an instruction-following model. Fine-tune if needed. |
| How to answer | Give one explanation and one exercise | Teach the pattern with example answers during fine-tuning. |
| Current facts | Today's topic is attention | Retrieve the latest note with RAG. |

If tomorrow's note says embeddings, the same answer pattern could produce “Study embeddings. Look up the vector for one token.” Updating the note changes the topic without changing model weights.

**Before V5:** prepare personal dialogue examples, train the RockyLM decoder to write full answers, add short conversation history, and evaluate familiar questions and paraphrases. Save a fixed test set so V5 can compare the same prompts across models. Personal document retrieval comes in V6.

## Local personal question experiment

~~~mermaid
flowchart LR
    A["V4 personal.pt"] --> B["Fine-tune on local examples"]
    B --> C["Separate profile.pt"]
    C --> D["Ask one question"]
    D --> E["Generate the reply character by character"]
~~~

On the training laptop run **.\.venv\Scripts\python.exe -B v4/ask_me.py**. Type /quit to exit. Each question starts with empty history. The program checks local examples before and after generation.

For a new setup, first build personal.pt. Create v4/profile_local/questions.json as a JSON object mapping each short answer to a list of practice questions. For example, {"my favorite color is blue.": ["what color do i like", "my favorite color"]}. Use lowercase prompts without trailing question marks. Keep the formatted example within 64 characters and replies under 36 characters. Run the command above with --train to train from personal.pt and replace the local profile checkpoint. The personal examples and profile weights should stay local.

The first run used 22 practice questions for 600 epochs. All 22 practiced replies matched. Three fresh phrasings produced zero fully correct answers. This demonstrates memorization. Check a new wording before trusting a response.

### Why does an unfamiliar question produce gibberish?

A character model keeps guessing letters even when it lacks a fact. The personal terminal now checks the local question file. It normalizes case, spacing and trailing question marks. A new paraphrase can still be unfamiliar. This is a Python rule added after the original experiment.

~~~mermaid
flowchart LR
    A[Question] --> B{Known wording?}
    B -->|No| C[I don’t know yet.]
    B -->|Yes| D[Generate from weights]
    D --> E{Matches saved answer?}
    E -->|Yes| F[Show generated answer]
    E -->|No| C
~~~

Restart the terminal to load changes. To teach a new fact, add a verified answer and its question variants to the local dataset, then retrain with --train.
