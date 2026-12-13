"""Lesson 1: turn an office support example into a prompt and a target."""
import json
from pathlib import Path


def dialogue_pair(example):
    prompt = f"user: {example['user']}\nassistant: "
    target = example["assistant"] + "\n"
    return prompt, target


if __name__ == "__main__":
    path = Path(__file__).with_name("conversations.json")
    examples = json.loads(path.read_text(encoding="utf-8-sig"))
    for example in examples:
        prompt, target = dialogue_pair(example)
        print(prompt + "[predict here]")
        print("Training target:", repr(target))
        print()
