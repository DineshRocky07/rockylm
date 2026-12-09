"""V2 lesson 1: build a character vocabulary and shift the targets."""


def build_vocabulary(training_words):
    vocabulary = {"<unk>": 0}
    for word in training_words:
        for letter in word:
            if letter not in vocabulary:
                vocabulary[letter] = len(vocabulary)
    return vocabulary


def training_rows(word, vocabulary):
    ids = [vocabulary.get(letter, vocabulary["<unk>"]) for letter in word]
    return ids[:-1], ids[1:]


if __name__ == "__main__":
    vocabulary = build_vocabulary(["cup", "cut"])
    inputs, targets = training_rows("cup", vocabulary)
    print("Vocabulary:", vocabulary)
    print("Input IDs: ", inputs, "  (c u)")
    print("Target IDs:", targets, "  (u p)")
    assert inputs == [1, 2] and targets == [2, 3]
    assert training_rows("cub", vocabulary)[1] == [2, 0]
