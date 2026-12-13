"""Score the two saved models on exactly the same examples."""
import torch
from finetune import BASE, TUNED, HERE, batch, load, loss_on

NEW = ["asha bakes the cake.", "rocky packs the box."]
OLD = ["rocky takes the cup.", "maya cuts the cake.",
       "ravi opens the box.", "asha reads the book."]


def complete(model, vocab, prompt):
    letters = {index: letter for letter, index in vocab.items()}
    ids = [vocab[letter] for letter in prompt]
    for _ in range(30):
        scores = model(torch.tensor([ids]))[0, -1]
        scores[vocab["<unk>"]] = float("-inf")
        token = scores.argmax().item()
        ids.append(token)
        if letters[token] == ".":
            break
    return "".join(letters[token] for token in ids)


@torch.no_grad()
def compare():
    training = (HERE / "dataset.txt").read_text(encoding="utf-8-sig").splitlines()
    if set(training).intersection(NEW + OLD):
        raise ValueError("Keep evaluation sentences out of the training file.")
    for path in (BASE, TUNED):
        model, saved = load(path)
        model.eval()
        vocab = saved["vocabulary"]
        print(path.name)
        for label, lines in [("New phrases", NEW), ("Original phrases", OLD)]:
            print(f"{label} loss: {loss_on(model, batch(lines, vocab)):.3f}")
        for prompt in ["asha b", "rocky p", "rocky cuts "]:
            print(repr(prompt), "=>", complete(model, vocab, prompt))


if __name__ == "__main__":
    torch.set_num_threads(1)
    compare()
