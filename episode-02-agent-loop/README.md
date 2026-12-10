# Episode 2: Write the Agent Loop, Line by Line

Video: [Write the Agent Loop, Line by Line](https://youtu.be/ITcjMpLf15k)

This is Praix as it is at the end of the video, which is the code from chapters 1 to 7 of the book. The agent can call three tools (`calculator`, `current_time` and `word_count`) and run the reason, act, observe loop until it has an answer.

## What you need

- Python 3.11 or newer (tested on 3.11, 3.12 and 3.13). Nothing else to install.
- A free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey). The tests do not need it.

## Run the tests (no key needed)

From this folder:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

All 56 tests should pass. They use a fake model, so they never call the network.

## Run the agent

Load your key into the terminal. Never write it into the code:

```bash
printf "Paste your Gemini API key: "
read -s GEMINI_API_KEY
export GEMINI_API_KEY
printf "\n"
```

Then, from this folder:

```bash
python -m praix.main
```

It asks the three questions from the video and prints every step:

```text
you    > What time is it right now, and how many whole hours are left until midnight?

step 1
praix  > {"tool": "current_time", "args": {}}
ran    > current_time returned:
       > Tuesday 01 September 2026, 14:36

step 2
praix  > {"tool": "calculator", "args": {"expression": "(24 * 60 - (14 * 60 + 36)) // 60"}}
ran    > calculator returned:
       > 9

step 3
praix  > It's 14:36 on Tuesday 1 September 2026, so there are 9 whole hours left until midnight.
```

Your clock will differ, and the model may word things differently or take a different number of steps.

To use another Gemini model, set `GEMINI_MODEL` before you run it.

## Where each part is

| File | What it does | In the video |
| --- | --- | --- |
| `praix/config.py` | Reads the model name and the API key | |
| `praix/model.py` | One call to the Gemini API | |
| `praix/conversation.py` | Keeps the history and sends it on every call | |
| `praix/tools.py` | The three tools and the system prompt | Scene 3 |
| `praix/parser.py` | Finds and checks the tool request in a reply | Scene 4 |
| `praix/registry.py` | Reads each tool from its function and runs it by name | Scene 5 |
| `praix/agent.py` | The loop | Scene 6 |
| `praix/main.py` | The demo you run | Scene 7 |

## Try this

- Add a tool of your own in `praix/tools.py` with `@REGISTRY.tool`. Nothing else needs to change.
- Ask a question that needs no tool, and check that the agent answers in one step.
- Set `max_steps=1` in `ask()` in `main.py` and watch the loop stop without an answer.

## Safety

The calculator never uses `eval`. It reads the expression and refuses anything that is not plain arithmetic. Keep that rule if you add tools: text from the model is untrusted input.
