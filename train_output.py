"""Lesson 6: train the two output rows for one example, cu -> t."""
from math import exp, log

from output_layer import next_letter_scores


def evaluate(vector, weights, target):
    scores = next_letter_scores(vector, weights)
    peak = max(scores.values())
    shares = {letter: exp(score - peak) for letter, score in scores.items()}
    total = sum(shares.values())
    probabilities = {letter: share / total for letter, share in shares.items()}
    return probabilities, -log(probabilities[target])


if __name__ == "__main__":
    vector = [5.0, 6.0]  # Same attention output as lesson 5
    weights = {"p": [0.0, 0.5], "t": [0.2, 0.0]}
    target = "t"
    learning_rate = 0.01
    before, old_loss = evaluate(vector, weights, target)

    for letter, row in weights.items():
        desired = 1.0 if letter == target else 0.0
        score_gradient = before[letter] - desired
        for index, feature in enumerate(vector):
            row[index] -= learning_rate * score_gradient * feature

    after, new_loss = evaluate(vector, weights, target)
    print(f"Before: P(t) = {before[target]:.1%}, loss = {old_loss:.3f}")
    print(f"After:  P(t) = {after[target]:.1%}, loss = {new_loss:.3f}")
    assert after[target] > before[target] and new_loss < old_loss
