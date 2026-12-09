"""Lesson 1: turn a word into next-character training examples."""

def training_rows(word, vocabulary):
    token_ids = [vocabulary[letter] for letter in word]
    inputs = token_ids[:-1]
    targets = token_ids[1:]
    return inputs, targets


if __name__ == "__main__":
    vocabulary = {"c": 0, "u": 1, "p": 2, "t": 3}
    inputs, targets = training_rows("cut", vocabulary)
    print("Input IDs:", inputs)
    print("Target IDs:", targets)
