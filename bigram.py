"""Lesson 2: predict the next letter by counting adjacent pairs."""
from collections import Counter, defaultdict


def count_pairs(words):
    counts = defaultdict(Counter)
    for word in words:
        for current, following in zip(word, word[1:]):
            counts[current][following] += 1
    return dict(counts)


if __name__ == "__main__":
    counts = count_pairs(["cat", "car", "cup","cut"])
    choices = counts["c"]
    for letter, count in choices.items():
        print(f"c -> {letter}: {count} of {choices.total()} ({count / choices.total():.0%})")
    guess = choices.most_common(1)[0][0]
    print("Prediction after c:", guess)
