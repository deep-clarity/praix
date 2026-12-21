"""Optional: the same web job with a ready-made framework (smolagents 1.26).

    pip install "smolagents[toolkit,openai]==1.26.0"
    python smol_demo.py

Needs only GEMINI_API_KEY. It talks to Gemini through Google's
OpenAI-compatible endpoint.
"""
import os
import sys

from smolagents import OpenAIServerModel, ToolCallingAgent, VisitWebpageTool

model = OpenAIServerModel(
    model_id=os.environ.get("GEMINI_MODEL", "gemini-3.6-flash"),
    api_base="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=os.environ["GEMINI_API_KEY"],
)
agent = ToolCallingAgent(tools=[VisitWebpageTool()], model=model)

question = " ".join(sys.argv[1:]) or (
    "Check PyPI: what is the newest release of the requests library, "
    "and which Python versions does it support? Cite the source."
)
print(agent.run(question))
