"""Lesson 5: turn the representation at u into next-letter probabilities."""
from math import exp, log, isclose
from model import attend


def next_letter_scores(vector, output_weights):
    return {
        letter: sum(x * w for x, w in zip(vector, weights, strict=True))
        for letter, weights in output_weights.items()
    }


if __name__ == "__main__":
    _, vector = attend(1, [[1.0], [1.0], [1.0]], [[1.0], [1.0], [1.0]],
                       [[8, 8], [2, 4], [1000, 2000]])
    # Two possible endings for this exercise. Training will learn these rows later.
    scores = next_letter_scores(vector, {"p": [0.0, 0.5], "t": [0.2, 0.0]})
    largest = max(scores.values())
    shares = {letter: exp(score - largest) for letter, score in scores.items()}
    total = sum(shares.values())
    probabilities = {letter: share / total for letter, share in shares.items()}
    target = "cut"[-1]
    print("Attention vector:", vector)
    for letter in scores:
        print(f"{letter}: score {scores[letter]:g}, probability {probabilities[letter]:.1%}")
    print("Guess:", max(scores, key=scores.get))
    print(f"Target: {target}, loss: {-log(probabilities[target]):.3f}")
    assert isclose(sum(probabilities.values()), 1.0)
