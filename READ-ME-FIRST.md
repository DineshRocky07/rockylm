# RockyLM · Read me first

## Start with the line you are running

Open [model.py](model.py). Imagine three cards on the desk spelling **c u p**. Each outer list has three rows, one per card. The brackets inside each row hold a vector, which is simply a list of numbers. This lesson chooses the numbers by hand so you can check every step. A trained Transformer creates these vectors from token representations using learned matrices.

| Row (position) | Letter | Query | Key | Value |
| --- | --- | --- | --- | --- |
| 0 | c | [1.0] | [1.0] | [8, 8] |
| 1 | u | [1.0] | [1.0] | [2, 4] |
| 2 | p | [1.0] | [1.0] | [1000, 2000] |

**Query** means the numbers the current letter uses to look for information. A **key** supplies the numbers it compares with. A **value** supplies the information that gets mixed. The 1.0s here are example features. Token IDs are the separate numbers used to look up letters.

### Trace attend(1, queries, keys, values)

1. **Choose a position.** Python starts counting at zero. The argument 1 selects u, so the function reads its query [1.0].
2. **Apply the causal mask.** The slice keys[:2] keeps the rows for c and u. The same slice applies to values. This is how the future p is excluded when computing the output at u.
3. **Score the visible keys.** Multiply corresponding query and key entries, add them, and divide by the square root of the query width. Here the width is 1. Both comparisons give (1 × 1) / √1 = 1.
4. **Apply softmax.** The code subtracts the largest score for numerical stability. The scores become 0 and 0. Each exponential is 1. Divide each by their total, 2, and the shares are [0.5, 0.5].
5. **Mix each column separately.** First column: 0.5 × 8 + 0.5 × 2 = 5. Second column: 0.5 × 8 + 0.5 × 4 = 6. Python's zip(*visible_values) groups the two columns for these calculations.
6. **Return two results.** In weights, mixed = attend(...), weights receives [0.5, 0.5] and mixed receives [5.0, 6.0]. The latter is an internal representation at u. A later output layer will turn representations into scores for possible next letters.

### Why did AssertionError appear?

An assertion is a check written by the programmer. With the original c value [6, 8], the expected mix was [4, 6]. You changed it to [8, 8]. Only the first component changed, by +2. Its share is one half, so the first output increases by +1. Your printed [5, 6] was correct. The assertion still expected the old result.

In the current exercise the first assertion checks [5, 6]. The second changes p from [1000, 2000] to [-7, 42] and checks that the answer at u stays identical. When you edit an example, work out its expected answer on paper before editing the assertion.

## Revisit the lessons in order

| Run in PowerShell from C:\Void\RockyLM | What to watch |
| --- | --- |
| py -3 first_steps.py | A neuron learns a weight and bias. The script also shows a held-out character. |
| py -3 data.py | Each target ID is one place ahead of the corresponding input ID. |
| py -3 bigram.py | Count adjacent letters and turn counts into probabilities. |
| py -3 model.py | Equal scores give equal shares. Changing the hidden future value cannot affect the current mix. |

### 1 · Learn a number

Your paper example uses output = weight × input + bias. With weight 3 and bias 1, inputs 0, 1, 2 produce 1, 4, 7. The weight tells you how much output changes per input step. The bias gives the starting output at zero. The starter script uses a different practice rule, 2x + 1.

For input 2 the paper target is 7. Predicting 6 gives signed error −1 and squared error 1. Predicting 8 gives +1 and squared error 1. At fixed bias 1, weights 2, 2.5 and 3 predict 5, 6 and 7. Their squared errors are 4, 1 and 0. Mean squared error averages examples: (49 + 16 + 1) / 3 = 22.

### 2 · Turn text into an answer key

With c=0, u=1, p=2, t=3, cup becomes [0,1,2]. Drop the last ID for inputs [0,1]. Drop the first for targets [1,2]. Given c, the target is u. Given cu, the target is p. In dog, if the model sees d and guesses g, the actual target is o. The original text supplies that answer.

### 3 · Make a guess

For dog, dot, day, the letter after d is o twice and a once. A count-based predictor gives o a probability of 2/3. This is the baseline. In the neural model, attention mixes visible clues. An output layer and softmax produce probabilities over *next tokens*. The numbers in the attention softmax and output softmax answer different questions.

### 4 · Score, train, validate, generate

If the original word is cut and the model assigns p 80% and t 20%, greedy decoding picks p. Cross entropy scores the true letter using −ln(0.20), about 1.61. Giving t 90% reduces that example's loss to about 0.105.

During training, backpropagation computes gradients and the optimizer updates weights. During validation, score held-out text with weights fixed. During generation, append a selected token and repeat. A checkpoint stores weights alongside the settings and vocabulary needed to reload them.

## Learning log

**Completed exercise · Causal attention.** Predicted the mixed vector at u and checked that changing p has no effect. The current runnable lessons reach one attention head.

**Next exercise · Unequal attention.** Keep the values fixed and try a larger key for c. Predict which value the mix moves toward before running it. Recalculate the expected result for that experiment.

For each future lesson on main, append the file name, one prediction, the observed output and one sentence explaining the result. Keep the earlier exercises so you can revisit them.

### Lesson 4 · Unequal attention

Run **py -3 unequal_attention.py**. [Open the lesson](unequal_attention.py). At the u in cup, the query stays 1 and the visible values stay [8, 8] and [2, 4]. First, both keys equal 1 and the mix is [5, 6]. Then the key for c increases to 2. Predict which direction each component moves.

The visible scores are now 2 and 1. Softmax gives c about 73.11% and u about 26.89%. Mixing the same values produces [6.39, 6.92] after rounding. Both components move toward the value carried by c. These percentages describe attention to the input letters. A later output layer will produce next-letter probabilities.

### Lesson 5 · Turn context into a next-letter guess

Run **py -3 output_layer.py**. [Open the lesson](output_layer.py). Reuse the equal-attention case at u. The vector is [5, 6]. Give each candidate ending a row of example output weights. Multiply matching entries and add them.

| Ending | Calculation | Score | Output probability |
| --- | --- | --- | --- |
| p | 5 × 0 + 6 × 0.5 | 3 | 88.1% |
| t | 5 × 0.2 + 6 × 0 | 1 | 11.9% |

Greedy decoding picks p, giving cup. If the training word is cut, the target is t. Its cross-entropy loss is −ln(0.1192) ≈ 2.127. The example uses two candidate letters and hand-picked weights so you can check it on paper. In the full model there will be one output row per vocabulary token, updated during training.

### Lesson 6 · Learn from one prediction

Run **py -3 train_output.py**. [Open the code](train_output.py). Start with the same vector and output weights as lesson 5. On the training word cut, the desired probability for t is 1 and for p is 0. The gradient of cross entropy with respect to each score is its predicted probability minus its desired probability. For t this is about 0.119 − 1 = −0.881. Multiplying by each input feature gives the gradient for its output weight. Subtracting a small multiple of that gradient updates the weight.

Run the same input before and after this single update. Compare the probability of t and its loss. This experiment trains the output layer on one example; validation on separate text comes later.
