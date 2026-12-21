# Episode 4: Why AI Agents Get Stuck

Video: *Why AI Agents Get Stuck* on [Deep Clarity](https://www.youtube.com/@DeepClarity-f2s) (English) and [Deep Clarity بالعربي](https://www.youtube.com/@DeepClarityArabic) (Arabic).

This is Praix with the code from chapters 1 to 17 of the book. The new part is `praix/control.py`: one run controller that watches every limit of a run, notices when results stop showing anything new, calls a last step while there is still room for it, and records how the run ended.

## What you need

- Python 3.10 or newer. Nothing else to install.
- The demo and the tests need **no API key**. To ask the agent real questions, you need a free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

## Run the demo (no key needed)

The demo uses a scripted stand-in model that keeps searching for new spellings of `log_level`. A real model gets stuck now and then, never on cue, so the book uses a scripted one too. The tool output is real.

From this folder:

```bash
python stuck_demo.py before   # the "nothing new" check turned off
python stuck_demo.py after    # the check on
```

`before` runs until the step limit: 12 steps and about 14,800 tokens. `after` marks steps 2 to 4 as `stale`, gives the model one last step, and ends with an honest answer:

```text
ended  > cut short because its results stopped showing anything new: 5 steps, 0.0s, 5,969 tokens
```

The exact token count can differ a little on your computer.

## Run the tests (no key needed)

```bash
python -m unittest discover -s tests
```

All 248 tests should pass.

## Compare with a ready-made agent (optional)

```bash
pip install smolagents==1.26.0
python compare/compare_smolagents.py
```

The same scripted model in smolagents' `ToolCallingAgent` with its default settings searches 20 times and ends with `max_steps_error`. smolagents is not broken: it has a step limit and reports how the run ended. What it does not do by default is notice that the results stopped changing.

## Where each part is

| In `praix/control.py` | What it does |
| --- | --- |
| `MAX_STEPS` ... `NOVELTY`, `Limits` | Every limit in one place: steps, time, tokens, repeats, stalls, failures |
| `line_keys`, `is_news`, `stalled` | "Nothing new": compare result lines, not requests |
| `Controller.last_step` | The soft stop: is there room for another step like this one? |
| `Controller.must_stop` | The hard stop: can this one step still fit? |
| `Ending` | How the run ended (done, cut short, gave up) as data |

The folder also has everything from chapters 8 to 16 (file, shell and web tools, prompts, memory and history compaction, failure handling). Other videos cover those parts. The shell tool asks you before it runs a command.

## Try this

With your Gemini key loaded, give a real question a small budget and see how it ends:

```python
from praix.control import Limits
from praix.main import ask

ask("Your question here", limits=Limits(tokens=8_000))
```

Done, cut short, or gave up?
