"""Local question practice with one fresh context per prompt."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from personal import answer, prompt
from train_chat import RockyLM, extend_model, training_batch

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "profile_local"
CHECKPOINT = LOCAL / "profile.pt"


def normalize(text):
    return " ".join(text.lower().rstrip().rstrip("?").split())


def load_questions():
    data = json.loads((LOCAL / "questions.json").read_text(encoding="utf-8-sig"))
    examples = {}
    for expected, questions in data.items():
        for question in questions:
            key = normalize(question)
            if key in examples and examples[key] != expected:
                raise ValueError("Conflicting answers for the same question.")
            examples[key] = expected
    return examples


def checked_reply(model, vocab, question, examples):
    expected = examples.get(question)
    if expected is not None:
        generated = answer(model, vocab, "", question)
        if generated == expected:
            return generated
    return "I don't know yet."


def train():
    torch.manual_seed(7)
    examples = load_questions()
    pairs = [(prompt("", q), a + "\n") for q, a in examples.items()]
    base = torch.load(ROOT / "personal.pt", weights_only=True, map_location="cpu")
    model, vocab, config = extend_model(base, pairs)
    inputs, targets = training_batch(pairs, vocab)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for step in range(1, 601):
        optimizer.zero_grad()
        scores = model(inputs)
        loss = cross_entropy(scores.flatten(0, 1), targets.flatten())
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        loss.backward()
        optimizer.step()
        if step % 200 == 0:
            print(step, round(loss.item(), 5))
    model.eval()
    hits = sum(answer(model, vocab, "", q) == a for q, a in examples.items())
    print("Training matches:", hits, "/", len(pairs))
    temp = CHECKPOINT.with_suffix(".tmp")
    torch.save(dict(config=config, vocabulary=vocab, weights=model.state_dict()), temp)
    temp.replace(CHECKPOINT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.train:
        train()
    saved = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
    model = RockyLM(**saved["config"])
    model.load_state_dict(saved["weights"])
    model.eval()
    examples = load_questions()
    print("Ask a personal question. Type /quit to exit.")
    while True:
        try:
            question = normalize(input("You: "))
        except EOFError:
            break
        if question == "/quit":
            break
        if question:
            print("RockyLM:", checked_reply(model, saved["vocabulary"], question, examples))
