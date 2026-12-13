"""Generate one continuation from the saved RockyLM model."""
import argparse
from pathlib import Path

import torch

from model import RockyLM


@torch.no_grad()
def generate(prompt, max_new=40):
    checkpoint = Path(__file__).with_name("rockylm-v2.pt")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = RockyLM(**saved["config"])
    model.load_state_dict(saved["weights"])
    model.eval()
    vocabulary = saved["vocabulary"]
    letters = {index: token for token, index in vocabulary.items()}
    ids = [vocabulary.get(letter, vocabulary["<unk>"]) for letter in prompt]
    for _ in range(max_new):
        context = ids[-saved["config"]["context_length"]:]
        scores = model(torch.tensor([context]))[0, -1]
        scores[vocabulary["<unk>"]] = float("-inf")
        next_id = scores.argmax().item()
        ids.append(next_id)
        prompt += letters[next_id]
        if letters[next_id] == ".":
            break
    return prompt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", default="rocky ")
    args = parser.parse_args()
    if not args.prompt:
        parser.error("Enter at least one character.")
    print(generate(args.prompt))
