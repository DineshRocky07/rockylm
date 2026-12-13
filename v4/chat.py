"""Try one independent ticket per turn. Use --test for the review examples."""
import argparse
import torch
from train_chat import CHECKPOINT, RockyLM, examples
from dialogue import dialogue_pair


@torch.no_grad()
def reply(model, vocab, ticket):
    prompt, _ = dialogue_pair({"user": ticket.strip().lower(), "assistant": ""})
    ids = [vocab.get(char, 0) for char in prompt]
    if 0 in ids or len(ids) + 8 > model.positions.num_embeddings:
        return "review"
    letters = {index: char for char, index in vocab.items()}
    answer = ""
    for _ in range(9):
        token = model(torch.tensor([ids]))[0, -1].argmax().item()
        char = letters[token]
        if char == "\n":
            return answer if answer in {"access", "hardware"} else "review"
        answer += char
        ids.append(token)
    return "review"


def evaluate(model, vocab):
    tests = [
        ("my login is blocked", "access"),
        ("the password failed", "access"),
        ("my account is broken", "access"),
        ("the printer failed", "hardware"),
        ("my screen is broken", "hardware"),
        ("my keyboard is broken", "hardware"),
    ]
    seen = {prompt for prompt, _ in examples()}
    correct = 0
    for ticket, expected in tests:
        prompt, _ = dialogue_pair({"user": ticket, "assistant": expected})
        if prompt in seen:
            raise ValueError(f"Training overlap: {ticket}")
        result = reply(model, vocab, ticket)
        print(f"{ticket} => {result} (expected {expected})")
        correct += result == expected
    print(f"Correct: {correct}/{len(tests)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = RockyLM(**saved["config"])
    model.load_state_dict(saved["weights"])
    model.eval()
    vocab = saved["vocabulary"]
    if args.test:
        evaluate(model, vocab)
    else:
        print("Enter a short access or hardware ticket. Type /quit to exit.")
        while True:
            try:
                ticket = input("You: ").strip()
            except EOFError:
                break
            if ticket == "/quit":
                break
            if ticket:
                print("RockyLM:", reply(model, vocab, ticket))
