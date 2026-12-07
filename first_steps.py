"""Run with Python 3.10+ using py -3 first_steps.py on Windows."""

def train_neuron():
    # Learn y = 2x + 1 from three examples using mean squared error.
    points = [(0, 1), (1, 3), (2, 5)]
    weight = bias = 0.0
    for step in range(501):
        errors = [weight * x + bias - y for x, y in points]
        loss = sum(e * e for e in errors) / len(points)
        if step in (0, 500):
            print(f"step {step}: loss={loss:.6f}, w={weight:.3f}, b={bias:.3f}")
        if step == 500:
            break
        dw = 2 * sum(e * x for e, (x, _) in zip(errors, points)) / len(points)
        db = 2 * sum(errors) / len(points)
        weight -= 0.1 * dw
        bias -= 0.1 * db
    assert abs(weight * 3 + bias - 7) < 0.01


def prepare_tokens():
    train_docs, validation_docs = ["chat", "chin"], ["chip"]
    vocab = {"<unk>": 0}
    for char in sorted(set("".join(train_docs))):
        vocab[char] = len(vocab)
    for text in train_docs + validation_docs:
        ids = [vocab.get(char, 0) for char in text]
        print(text, "input", ids[:-1], "target", ids[1:])
    assert "p" not in vocab


if __name__ == "__main__":
    train_neuron()
    prepare_tokens()
