"""Try independent prompts and inspect the first character prediction."""
from pathlib import Path

import torch

from model import RockyLM


@torch.no_grad()
def explore(model, vocab, prompt):
    letters = {index: char for char, index in vocab.items()}
    ids = [vocab.get(char, vocab["<unk>"]) for char in prompt]
    missing = sorted(set(prompt).difference(vocab))
    if missing:
        print("Unseen characters:", missing)
    continuation = ""
    for step in range(40):
        context = ids[-model.positions.num_embeddings:]
        scores = model(torch.tensor([context]))[0, -1]
        scores[vocab["<unk>"]] = float("-inf")
        if step == 0:
            probabilities, indices = scores.softmax(dim=0).topk(3)
            for probability, index in zip(probabilities, indices):
                print(f"  {letters[index.item()]!r}  {probability.item():.2%}")
        token = scores.argmax().item()
        ids.append(token)
        continuation += letters[token]
        if letters[token] == ".":
            break
    print("Model added:", repr(continuation))


if __name__ == "__main__":
    path = Path(__file__).with_name("rockylm-v2.pt")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = RockyLM(**saved["config"])
    model.load_state_dict(saved["weights"])
    model.eval()
    print("Each prompt starts fresh. Type /quit to stop.")
    while True:
        try:
            prompt = input("Your prompt > ")
        except EOFError:
            break
        if prompt == "/quit":
            break
        if prompt:
            explore(model, saved["vocabulary"], prompt)
