"""Lesson 4: compare equal and unequal keys at the u in cup."""
from math import isclose

from model import attend


if __name__ == "__main__":
    queries = [[1.0], [1.0], [1.0]]
    keys = [[1.0], [1.0], [1.0]]
    values = [[8, 8], [2, 4], [1000, 2000]]

    for c_key in (1.0, 2.0):
        keys[0] = [c_key]
        weights, mixed = attend(1, queries, keys, values)
        print(f"Key for c = {c_key:.0f}")
        print(f"  Shares: c={weights[0]:.2%}, u={weights[1]:.2%}")
        print(f"  Mixed value: [{mixed[0]:.2f}, {mixed[1]:.2f}]")

    assert isclose(sum(weights), 1.0)
    assert weights[0] > weights[1]
    assert 5 < mixed[0] < 8 and 6 < mixed[1] < 8
