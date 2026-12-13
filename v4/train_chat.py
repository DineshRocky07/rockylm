"""Fine-tune V3 on the answer part of short synthetic tickets."""
import json
from pathlib import Path
import sys

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.nn.functional import cross_entropy

from dialogue import dialogue_pair

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v2"))
from model import RockyLM

CHECKPOINT = HERE / "rockylm-v4.pt"


def examples():
    records = json.loads((HERE / "conversations.json").read_text(encoding="utf-8-sig"))
    groups = {
        "access": ["account", "login", "password", "sign in", "email access"],
        "hardware": ["printer", "monitor", "keyboard", "mouse", "screen"],
    }
    for label, items in groups.items():
        for item in items:
            for template in ["my {} failed", "the {} is broken", "help with my {}", "{} issue"]:
                records.append({"user": template.format(item), "assistant": label})
    return [dialogue_pair(record) for record in records]


def extend_model(saved, pairs):
    vocab = saved["vocabulary"].copy()
    for prompt, answer in pairs:
        for char in prompt + answer:
            vocab.setdefault(char, len(vocab))
    config = dict(saved["config"], vocab_size=len(vocab))
    model = RockyLM(**config)
    # New token rows retain their initial values. All old rows keep their IDs.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            old = saved["weights"][name]
            parameter[:old.size(0)].copy_(old)
    return model, vocab, config


def training_batch(pairs, vocab):
    inputs, targets = [], []
    for prompt, answer in pairs:
        ids = torch.tensor([vocab[c] for c in prompt + answer])
        inputs.append(ids[:-1])
        labels = ids[1:].clone()
        labels[:len(prompt) - 1] = -100
        targets.append(labels)
    return (pad_sequence(inputs, batch_first=True),
            pad_sequence(targets, batch_first=True, padding_value=-100))


if __name__ == "__main__":
    torch.manual_seed(7)
    torch.set_num_threads(1)
    base = torch.load(HERE.parent / "v3" / "rockylm-v3.pt", map_location="cpu", weights_only=True)
    pairs = examples()
    model, vocab, config = extend_model(base, pairs)
    inputs, labels = training_batch(pairs, vocab)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    print(len(pairs), "examples and", len(vocab), "vocabulary entries")
    for step in range(301):
        scores = model(inputs)
        loss = cross_entropy(scores.flatten(0, 1), labels.flatten(), ignore_index=-100)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        if step % 100 == 0:
            print(f"Step {step}: answer loss {loss.item():.4f}")
        if step == 300:
            break
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    temp = CHECKPOINT.with_suffix(".tmp")
    torch.save(dict(config=config, vocabulary=vocab, weights=model.state_dict()), temp)
    temp.replace(CHECKPOINT)
