"""Train the personal dialogue checkpoint from V3 and try short conversations."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from train_chat import RockyLM, extend_model, training_batch

HERE = Path(__file__).resolve().parent
PATH = HERE / "personal.pt"


def prompt(previous, question):
    return f"{previous}|{question}:"


def train():
    torch.manual_seed(7)
    rows = json.loads((HERE / "personal.json").read_text(encoding="utf-8-sig"))
    pairs = [(prompt(prev, question), reply + "\n") for prev, question, reply in rows]
    base = torch.load(HERE.parent / "v3" / "rockylm-v3.pt", map_location="cpu", weights_only=True)
    model, vocab, config = extend_model(base, pairs)
    inputs, targets = training_batch(pairs, vocab)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for step in range(1, 601):
        optimizer.zero_grad()
        loss = cross_entropy(model(inputs).flatten(0, 1), targets.flatten())
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        loss.backward()
        optimizer.step()
        if step % 200 == 0:
            print(f"Step {step}, answer loss {loss.item():.4f}")
    temporary = PATH.with_suffix(".tmp")
    torch.save(dict(config=config, vocabulary=vocab, weights=model.state_dict()), temporary)
    temporary.replace(PATH)


@torch.no_grad()
def answer(model, vocab, previous, question, temperature=0, top_k=3):
    letters = {index: char for char, index in vocab.items()}
    ids = [vocab.get(char, 0) for char in prompt(previous, question)]
    reply = ""
    for _ in range(36):
        context = ids[-model.positions.num_embeddings:]
        logits = model(torch.tensor([context]))[0, -1]
        logits[0] = float("-inf")
        if temperature == 0:
            token = logits.argmax().item()
        else:
            scores, candidates = logits.topk(min(top_k, len(vocab) - 1))
            probabilities = (scores / temperature).softmax(dim=0)
            token = candidates[torch.multinomial(probabilities, 1)].item()
        if letters[token] == "\n":
            break
        ids.append(token)
        reply += letters[token]
    return reply


def run(args):
    saved = torch.load(PATH, map_location="cpu", weights_only=True)
    model = RockyLM(**saved["config"])
    model.load_state_dict(saved["weights"])
    model.eval()
    vocab = saved["vocabulary"]
    if args.test:
        rows = json.loads((HERE / "personal.json").read_text(encoding="utf-8-sig"))
        hits = sum(answer(model, vocab, p, q) == expected for p, q, expected in rows)
        print(f"Training replies reproduced: {hits}/{len(rows)}")
        for p, q in [("", "what is an epoch"), ("what is an epoch", "example"),
                     ("what is a token", "example"), ("", "explain epoch"),
                     ("", "what is a neuron"), ("", "what is two plus two")]:
            print(prompt(p, q), answer(model, vocab, p, q))
        return
    previous = ""
    print("Use /reset for a new topic and /quit to exit.")
    while True:
        try:
            question = input("You: ").strip().lower().rstrip("?")
        except EOFError:
            break
        if question == "/quit":
            break
        if question == "/reset":
            previous = ""
            continue
        if question:
            print("RockyLM:", answer(model, vocab, previous, question, args.temperature, args.top_k))
            previous = question


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    if args.temperature < 0 or args.top_k < 1:
        parser.error("Use a nonnegative temperature and positive top-k.")
    torch.set_num_threads(1)
    if args.train:
        train()
    if args.test or not args.train:
        run(args)
