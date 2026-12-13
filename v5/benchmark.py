"""Run from the project root with the RockyLM virtual environment."""
import json
from pathlib import Path
import sys
from time import perf_counter
from urllib.request import Request, urlopen

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v4"))
from personal import PATH, RockyLM, answer

QUESTIONS = [
    "what is an epoch",
    "explain epoch",
    "what is a neuron",
    "what is two plus two",
    "what is a token in a language model",
    "what is an epoch in machine learning",
]


def ask_local(name, question):
    body = dict(model=name, messages=[{"role": "user", "content": question}],
                stream=False, options=dict(temperature=0, num_predict=120, num_ctx=2048),
                keep_alive="2m")
    if name.startswith("qwen"):
        body["think"] = False
    request = Request("http://127.0.0.1:11434/api/chat", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=150) as response:
        data = json.load(response)
    return data["message"]["content"], data.get("done_reason", "unknown")


def benchmark():
    torch.set_num_threads(1)
    saved = torch.load(PATH, map_location="cpu", weights_only=True)
    model = RockyLM(**saved["config"])
    model.load_state_dict(saved["weights"])
    model.eval()
    vocab = saved["vocabulary"]

    def reply(question, previous="", temperature=0, k=3):
        return answer(model, vocab, previous, question, temperature, k)

    rows = json.loads(PATH.with_name("personal.json").read_text(encoding="utf-8-sig"))
    print("Training exact match:", sum(reply(q, p) == a for p, q, a in rows), "/", len(rows))
    for previous in ["", "who are you", "g"]:
        print("History:", repr(previous), "=>", reply("who is dinesh", previous))
    for previous in ["how", "g", "g"]:
        print("Before g:", repr(previous), "=>", reply("g", previous))
    for question in ["what is an epoch", "explain epoch"]:
        for temperature, k in [(0, 3), (0.7, 1), (0.7, 3), (1.5, 3), (1.5, 10)]:
            torch.manual_seed(7)
            samples = [reply(question, temperature=temperature, k=k) for _ in range(10)]
            print(question, temperature, k, "unique", len(set(samples)),
                  "exact", samples.count("one pass over the data."), repr(samples[0]))

    for name in ["RockyLM", "gemma3:270m", "qwen3.5:0.8b"]:
        results = []
        for question in QUESTIONS:
            start = perf_counter()
            if name == "RockyLM":
                text, reason = reply(question), "newline or character limit"
            else:
                text, reason = ask_local(name, question)
            seconds = round(perf_counter() - start, 3)
            results.append(dict(question=question, answer=text, seconds=seconds, stop=reason))
            print(name, question, seconds, repr(text[:150]), reason, flush=True)
        path = HERE / (name.replace(":", "-") + ".json")
        path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    benchmark()
