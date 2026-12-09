import os


MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")


def require_key():
    """Return the API key or stop with a clear message."""
    key = os.environ.get("GEMINI_API_KEY")

    if not key:
        raise SystemExit(
            "No GEMINI_API_KEY was found.\n"
            "Create a key in Google AI Studio, then load it into "
            "the GEMINI_API_KEY environment variable."
        )

    return key
