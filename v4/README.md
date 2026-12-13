# V4 · First dialogue lesson

**Goal:** build a small office assistant that reads a support request and replies with a category. The first lesson prepares training examples. The printed answers come from the example file.

~~~powershell
py -3 v4/dialogue.py
~~~

1. [conversations.json](conversations.json) contains four invented tickets with human-written answers. Two describe access issues and two describe hardware issues.
2. [dialogue.py](dialogue.py) places the request after the user label and ends the prompt with the assistant label. This tells the model whose turn comes next.
3. The target is the answer plus a newline. For access, the model should predict a, then c, then c, then e, then s, then s, then the newline to end its turn.
4. During training, score the answer characters. During a real test, supply only the prompt. Hold out a fresh wording such as “my login is blocked” and compare the generated reply with the expected label.

**Next build step:** extend the V3 vocabulary to handle new characters such as the colon and newline, preserving the original token IDs and learned rows. Then train on the examples and test on fresh requests. Four examples are enough to demonstrate formatting. A reliable office system needs many more representative examples and a way to escalate uncertain requests.
