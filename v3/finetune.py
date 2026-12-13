"""Continue training the V2 decoder on six new examples."""
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "v2"
sys.path.insert(0, str(V2))
from model import RockyLM
from train import batch, loss_on

BASE = V2 / "rockylm-v2.pt"
TUNED = HERE / "rockylm-v3.pt"


def load(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = RockyLM(**saved["config"])
    model.load_state_dict(saved["weights"])
    return model, saved


def fine_tune():
    model, saved = load(BASE)
    vocab = saved["vocabulary"]
    lines = (HERE / "dataset.txt").read_text(encoding="utf-8-sig").splitlines()
    if not lines or any(len(line) < 2 for line in lines):
        raise ValueError("Supply one complete sentence per line.")
    unknown = set("".join(lines)).difference(vocab)
    if unknown:
        raise ValueError(f"Characters outside the V2 vocabulary: {unknown}")
    examples = batch(lines, vocab)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
    model.train()
    for epoch in range(1, 61):
        optimizer.zero_grad()
        loss = loss_on(model, examples)
        if not torch.isfinite(loss):
            raise ValueError("Training loss is not finite.")
        loss.backward()
        optimizer.step()
    saved["weights"] = model.state_dict()
    temp = TUNED.with_suffix(".tmp")
    torch.save(saved, temp)
    restored, _ = load(temp)
    with torch.no_grad():
        torch.testing.assert_close(model(examples[0]), restored(examples[0]))
    temp.replace(TUNED)
    print(f"Saved {TUNED.name} after 60 passes over {len(lines)} sentences.")


if __name__ == "__main__":
    torch.set_num_threads(1)
    fine_tune()
