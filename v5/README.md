# V5 · Why does the same question get different answers?

~~~mermaid
flowchart TD
    A["Previous question + current question"] --> B["RockyLM scores next characters"]
    B --> C{"Temperature zero?"}
    C -->|Yes| D["Pick highest score"]
    C -->|No| E["Keep top k scores"]
    E --> F["Divide by temperature, then softmax"]
    F --> G["Sample one character"]
    D --> H["Append and repeat"]
    G --> H
~~~

## 1 · Reproduce the terminal mystery

V4 encodes the previous user question, a separator, the current question and a colon. It carries one question of history. At the default temperature of zero, the same full input gives the same greedy answer. The weights stay fixed in chat.

| Previous question | Current question | Observed reply |
| --- | --- | --- |
| who are you | who is dinesh | oer ocete d reeee ocoe. |
| g | who is dinesh | a rockylm ad dicda a insiad onckyy a |
| how | g | r s one paeess  aover e data. |
| g | g | hi r oethie paecescessestter. |
| g | g | hi r oethie paecescessestter. |

The last two inputs are identical. The first two contain different history. The model has no verified biography to retrieve. It learned to reproduce a handful of replies, so it can assemble meaningless fragments on an unfamiliar request. Use /reset before comparing individual questions.

## 2 · Temperature and top-k

Imagine the model has ranked the letters a, b and c. Top-k of 2 keeps a and b. Temperature controls how strongly sampling favors the higher score among the surviving choices. At k = 1 there is only one choice. RockyLM handles temperature 0 by choosing the highest score directly.

Ten repeats per setting per prompt, seed 7. Exact means the answer matched “one pass over the data.” The unfamiliar prompt never produced that exact answer.

| Temperature | k | Different replies to “what is an epoch” | Exact out of 10 | Different replies to “explain epoch” |
| --- | --- | ---: | ---: | ---: |
| 0 | ignored | 1 | 10 | 1 |
| 0.7 | 1 | 1 | 10 | 1 |
| 0.7 | 3 | 1 | 10 | 5 |
| 1.5 | 3 | 3 | 8 | 7 |
| 1.5 | 10 | 5 | 6 | 9 |

To isolate temperature compare the two rows with k = 3 and positive temperature. To isolate top-k compare the last two rows. The model got more varied at the cost of some exact matches. Changing sampling leaves the learned weights fixed.

## 3 · Overfitting and generalization

~~~mermaid
flowchart LR
    A["Same saved V4 model"] --> B["14 practiced dialogues"]
    A --> C["5 unfamiliar prompts"]
    B --> D["14 exact replies"]
    C --> E["0 useful answers in manual review"]
~~~

Overfitting means learning the practice set so closely that performance on new examples suffers. Generalization means using what you learned on fresh wording. Here the model reproduced all 14 training replies. It answered the practiced “what is an epoch” correctly, yet “explain epoch” gave “am rockylm.” That paraphrase is a clearer test of generalization than asking about an entirely new subject. This small experiment suggests memorization. Limited vocabulary, context, model size and narrow training data also matter.

## 4 · Same six questions, three local models

Each question started fresh. RockyLM used greedy generation with a 36-character limit. Ollama used temperature zero and a 120-token output limit. Both pretrained models ran locally. The table summarizes the observed outputs. The linked JSON files preserve exact responses and timings.

| Question | RockyLM | Gemma 3 270M | Qwen 3.5 0.8B |
| --- | --- | --- | --- |
| what is an epoch | Correct practiced answer | Cosmology | Software lifecycle |
| explain epoch | “am rockylm.” | Origin of a process | Incorrect clock-cycle analogy |
| what is a neuron | Garbled | Biological neuron | Biological neuron, unreliable word origin |
| what is two plus two | Garbled | Restated the sum | Correct, four |
| what is a token in a language model | “ce.” | Incorrect fixed-length claim | Partial explanation |
| what is an epoch in machine learning | Garbled | Incorrect evaluation-point claim | Identified a full pass over training examples |

Read ambiguous questions cautiously. “Epoch” has multiple meanings. Adding “in machine learning” clarified the intended domain. Qwen gave the core definition, though evaluation is optional. Five of its six answers reached the output limit. Response times include model loading when applicable and unequal response lengths. Treat this as a small demonstration, not a model ranking.

[RockyLM outputs](RockyLM.json) · [Gemma outputs](gemma3-270m.json) · [Qwen outputs](qwen3.5-0.8b.json)

## Tomorrow’s five-minute review

With the saved V4 checkpoint, run the first command. Ask “what is an epoch”, enter /reset, then ask “explain epoch”. Try the second command for more variation. The full benchmark requires the two installed models and Ollama running locally. It refreshes the three result files.

~~~powershell
cd C:\Void\RockyLM
.\.venv\Scripts\python.exe -B v4/personal.py
.\.venv\Scripts\python.exe -B v4/personal.py --temperature 1.5 --top-k 10
.\.venv\Scripts\python.exe -B v5/benchmark.py
~~~

Use /quit to leave each interactive session. [Read the comparison code](benchmark.py). A fresh checkout needs a locally trained V4 personal checkpoint first. No model weights are stored in the result files.

## How does a large language model learn to chat?

~~~mermaid
flowchart LR
    A["Many kinds of text"] --> B["Practice predicting the next token"]
    B --> C["Learn from instructions and examples of good replies"]
    C --> D["Test on new questions"]
    D --> E["Use a prompt to generate a reply"]
~~~

RockyLM is a real, tiny language model. V2 practiced next-character prediction on twelve sentences. V4 practiced fourteen dialogues. A large model learns from much more varied text with many more adjustable weights. Later training teaches it to follow instructions and give useful replies. Testing with fresh questions checks how well it can apply what it learned.

For example, seeing many ways of asking for a definition can help a model connect “explain epoch” with “what is an epoch?” A personal assistant can also retrieve a relevant note when the answer depends on a private fact, such as your current project.
