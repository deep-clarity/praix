# Episode 3: Give Your AI Agent Real Tools

Video: *Give Your AI Agent Real Tools* on [Deep Clarity](https://www.youtube.com/@DeepClarity-f2s) (English) and [Deep Clarity بالعربي](https://www.youtube.com/@DeepClarityArabic) (Arabic).

This is Praix with the code from chapters 1 to 11 of the book. The agent gets real tools: four file tools (`list_dir`, `search_files`, `read_file`, `write_file`) with a fence that keeps it inside one folder, and `http_fetch`, which reads public web pages only and refuses addresses on your own computer or network.

## What you need

- Python 3.10 or newer. Nothing else to install for the agent and the tests.
- A free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey). It is the only key you need. The tests do not need it.

## Run the tests (no key needed)

From this folder:

```bash
python -m unittest discover -s tests
```

All 158 tests should pass.

## Run the agent

Load your key into the terminal. Never write it into the code:

```bash
printf "Paste your Gemini API key: "
read -s GEMINI_API_KEY
export GEMINI_API_KEY
printf "\n"
```

Then go into the small sample project and run `try_it.py` from there. The agent may only look inside the folder you run it from:

```bash
cd sample-project
python ../try_it.py
```

It asks two questions: a trip plan that needs files and live weather from the web, and "Which file in this project sets a timeout, and what is it set to?". You can also pass your own question:

```bash
python ../try_it.py "List the files here and tell me what each one is for."
```

Your answers may be worded differently: models change, and so do web pages. If you see `HTTP Error 429: Too Many Requests`, wait a minute and run again. The free key has a limit per minute.

## Compare with a ready-made agent (optional)

The `compare` folder has the side by side from the video. It needs smolagents:

```bash
pip install "smolagents[toolkit,openai]==1.26.0"
python compare/localhost_check.py   # no key: both web tools try to read a page on your own computer
python compare/smol_demo.py         # needs GEMINI_API_KEY: the same web job with smolagents
```

## Where each part is

| File | What it does |
| --- | --- |
| `praix/files.py` | The four file tools and the folder fence (`safe_path`) |
| `praix/web.py` | `http_fetch`: address checks, page text, the page label, the source log |
| `praix/registry.py` | Each tool is one line in the registry; the loop does not change |
| `praix/agent.py` | The reason, act, observe loop |
| `try_it.py` | This episode's tools and questions |
| `compare/` | The smolagents comparison |

The folder also has `praix/shell.py` from Chapter 10 (running commands). `try_it.py` does not give the agent that tool; a later video covers it, and it asks you before it runs anything.

## Try this

Write one new tool, for example one that counts the lines in a file, add one line for it in `TOOLS` in `try_it.py`, and ask the agent to use it.
