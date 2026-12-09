"""V2 lesson 2: a single-block causal decoder."""
import math

import torch
from torch import nn

from data import build_vocabulary, training_rows


class RockyLM(nn.Module):
    def __init__(self, vocab_size, width=32, context_length=64):
        super().__init__()
        self.tokens = nn.Embedding(vocab_size, width)
        self.positions = nn.Embedding(context_length, width)
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attention_output = nn.Linear(width, width)
        self.feed_forward = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4 * width),
            nn.GELU(), nn.Linear(4 * width, width),
        )
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, vocab_size))

    def forward(self, token_ids):
        length = token_ids.size(1)
        if length > self.positions.num_embeddings:
            raise ValueError("Input exceeds the context length")
        positions = torch.arange(length, device=token_ids.device)
        hidden = self.tokens(token_ids) + self.positions(positions)
        query, key, value = self.qkv(self.attention_norm(hidden)).chunk(3, dim=-1)
        scores = query @ key.transpose(-2, -1) / math.sqrt(key.size(-1))
        future = positions[None, :] > positions[:, None]
        shares = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
        hidden = hidden + self.attention_output(shares @ value)
        hidden = hidden + self.feed_forward(hidden)
        return self.output(hidden)


if __name__ == "__main__":
    torch.manual_seed(7)
    vocab = build_vocabulary(["cup", "cut"])
    inputs, targets = training_rows("cup", vocab)
    model = RockyLM(len(vocab)).eval()
    with torch.no_grad():
        scores = model(torch.tensor([inputs]))
        changed = model(torch.tensor([[inputs[0], vocab["t"]]]))
    torch.testing.assert_close(scores[:, 0], changed[:, 0])
    assert scores.shape == (1, len(targets), len(vocab))
    print("Output shape (batch, positions, vocabulary):", tuple(scores.shape))
    print("Passed: changing the second input preserves the first prediction scores.")
