"""Lesson 3: one causal attention head, using plain Python."""
from math import exp, sqrt


def attend(position, queries, keys, values):
    query = queries[position]
    visible_keys = keys[:position + 1]
    scores = [
        sum(q * k for q, k in zip(query, key, strict=True)) / sqrt(len(query))
        for key in visible_keys
    ]
    largest = max(scores)
    shares = [exp(score - largest) for score in scores]
    total = sum(shares)
    weights = [share / total for share in shares]
    visible_values = values[:position + 1]
    mixed = [
        sum(weight * component for weight, component in zip(weights, column, strict=True))
        for column in zip(*visible_values, strict=True)
    ]
    return weights, mixed


if __name__ == "__main__":
    # Rows correspond to c, u, p. Equal keys give the visible tokens equal weight.
    queries = [[1.0], [1.0], [1.0]]
    keys = [[1.0], [1.0], [1.0]]
    values = [[8, 8], [2, 4], [1000, 2000]]
    weights, mixed = attend(1, queries, keys, values)
    print("Visible weights at u:", weights)
    print("Mixed value at u:", mixed)
    assert mixed == [5.0, 6.0]
    values[2] = [-7, 42]
    assert attend(1, queries, keys, values) == (weights, mixed)
    print("Passed: changing the future letter's value has no effect at u.")
