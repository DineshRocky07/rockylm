# V4 · Teach RockyLM to classify office tickets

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
