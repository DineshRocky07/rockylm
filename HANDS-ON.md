# Lab · Teach a model what comes next

**Outcome:** explain exactly what one training example teaches the model. Start with plain Python. The first exercise runs on CPU with no extra packages.

## 1. Make the target visible

A token is one unit of input. Use characters for this experiment so you can inspect every prediction. Run this in a Python interpreter.

~~~python
text = "chat"
for end in range(1, len(text)):
    print(text[:end], "=>", text[end])
~~~

Expected pairs: **c ⇒ h**, **ch ⇒ a**, **cha ⇒ t**. During training you already have the target. During generation you must choose the next character using the model's output.

## 2. Build a predictor you can check by hand

~~~python
from collections import Counter, defaultdict

counts = defaultdict(Counter)
for word in ("chat", "chat", "chin"):
    for current, following in zip(word, word[1:]):
        counts[current][following] += 1

choices = counts["h"]
for token, count in sorted(choices.items()):
    print(token, round(count / choices.total(), 3))
~~~

Use Python 3.10 or later. Expect **a 0.667** and **i 0.333**. Add another “chin” and predict both numbers before rerunning. This bigram predictor sees only the current character. Give it “ch” and “sh” and explain why its prediction after “h” stays identical.

## 3. Move from counts to a neural network

Replace the count row with trainable scores, one score per possible next token. Softmax converts scores into probabilities. For the observed target, loss is −log(probability). With target probability 0.5, loss is about 0.693. Raising it to 0.8 lowers loss to about 0.223. Backpropagation tells the optimizer which weights contributed to that loss.

| Design decision | Why it matters | How to check |
| --- | --- | --- |
| Shift targets by one position | Defines the next-token task | Print input and target side by side |
| Mask future positions | Prevents the model reading the answer | In eval mode, alter a later token and compare earlier logits |
| Split documents before making windows | Keeps overlapping windows out of validation | Compare source IDs across splits |
| Save vocabulary with weights | Preserves the meaning of output indices | Reload and reproduce greedy output |

**Finish line:** keep the printed pairs, the count experiment and a short explanation of what additional context a Transformer can use. Continue with the [decoder design](ARCHITECTURE.md) and [training sessions](LEARNING.md).
