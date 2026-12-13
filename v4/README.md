# V4 · RockyLM personal Q&A

**Goal:** ask RockyLM a question in everyday language, get an answer, and ask a follow-up. This is the planned personal assistant stage. The code currently in this folder is an optional classification exercise.

~~~mermaid
flowchart TD
    A["My question"] --> B["Include recent conversation"]
    B --> C{"What evidence is needed?"}
    C -->|Personal project| D["Look up selected notes or code"]
    C -->|Current facts| E["Fetch current information from a trusted source"]
    C -->|General explanation| F["Use the language model"]
    D --> F
    E --> F
    F --> G["Answer or explain what is missing"]
    G --> H["Use the answer in the next turn"]
~~~

## What should a personal assistant do?

- Explain a concept. Ask “What is an epoch?” then “How many did we use in V3?” Check that it follows the topic and can use the training record.
- Answer a project question. Ask “Which version had lower loss on our original examples?” Check the numbers against the saved comparison.
- Answer a time-sensitive question. Ask “What is the latest commit on my project?” Check the live source and include a link and retrieval time. If the source is unavailable, explain the gap.

## What has actually been built?

V2 and V3 are tiny character-level models. They learn text continuation. The office demo below fine-tunes the V3 weights on narrow labels. It has no conversation history, project lookup or live data connection. A chat loop alone cannot teach general knowledge.

## How do I check what works today?

With the existing checkpoint, open PowerShell and run:

~~~powershell
cd C:\Void\RockyLM
.\.venv\Scripts\python.exe -B v4/chat.py --test
.\.venv\Scripts\python.exe -B v4/chat.py
~~~

The first command after changing folders checks six unseen tickets. The second opens the terminal. Try these inputs one at a time, then enter /quit.

| Input | Verified result | What it shows |
| --- | --- | --- |
| my account is locked | access | Recognizes a familiar example |
| hello | review | No conversational greeting |
| what is an epoch | review | No explanation of the concept |

The program only accepts access or hardware as generated labels. It returns review otherwise. A successful personal Q&A test will need a free-text answer, then a follow-up that uses the previous turn. A current-information question will also need a verified live source.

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
