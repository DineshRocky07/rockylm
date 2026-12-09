"""Lesson 3: train, validate and save a tiny CPU decoder."""
from collections import Counter
from math import log
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from data import build_vocabulary, training_rows
from model import RockyLM


def batch(lines, vocabulary):
    rows = [training_rows(line, vocabulary) for line in lines]
    inputs = pad_sequence([torch.tensor(x) for x, _ in rows], batch_first=True)
    targets = pad_sequence([torch.tensor(y) for _, y in rows], batch_first=True,
                           padding_value=-100)
    return inputs, targets


def loss_on(model, examples):
    inputs, targets = examples
    scores = model(inputs)
    return F.cross_entropy(scores.flatten(0, 1), targets.flatten(), ignore_index=-100)


def bigram_loss(train_lines, validation_lines, vocab_size):
    pairs = Counter(pair for line in train_lines for pair in zip(line, line[1:]))
    totals = Counter(char for line in train_lines for char in line[:-1])
    losses = []
    for line in validation_lines:
        for a, b in zip(line, line[1:]):
            probability = (pairs[a, b] + 1) / (totals[a] + vocab_size)
            losses.append(-log(probability))
    return sum(losses) / len(losses)


if __name__ == "__main__":
    torch.manual_seed(7)
    torch.set_num_threads(1)
    # Reserve complete sentences before building the vocabulary.
    names = ["rocky", "maya", "ravi", "asha"]
    actions = ["takes the cup", "cuts the cake", "opens the box", "reads the book"]
    train_lines, validation_lines = [], []
    for i, name in enumerate(names):
        for j, action in enumerate(actions):
            split = validation_lines if i == j else train_lines
            split.append(f"{name} {action}.")

    vocab = build_vocabulary(train_lines)
    train = batch(train_lines, vocab)
    validation = batch(validation_lines, vocab)
    config = dict(vocab_size=len(vocab), width=32, context_length=64)
    model = RockyLM(**config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    print(f"Held-out bigram loss: {bigram_loss(train_lines, validation_lines, len(vocab)):.3f}")

    for step in range(121):
        if step in (0, 40, 80, 120):
            model.eval()
            with torch.no_grad():
                print(f"Step {step}: train {loss_on(model, train):.3f}, "
                      f"validation {loss_on(model, validation):.3f}")
        if step == 120:
            break
        model.train()
        optimizer.zero_grad()
        loss_on(model, train).backward()
        optimizer.step()

    path = Path(__file__).with_name("rockylm-v2.pt")
    temporary = path.with_suffix(".tmp")
    torch.save(dict(config=config, vocabulary=vocab, weights=model.state_dict()), temporary)
    saved = torch.load(temporary, map_location="cpu", weights_only=True)
    restored = RockyLM(**saved["config"]).eval()
    restored.load_state_dict(saved["weights"])
    with torch.no_grad():
        torch.testing.assert_close(restored(validation[0]), model(validation[0]))
    temporary.replace(path)
    print("Saved and reloaded:", path.name)
