"""Optional: give both web tools an address on your own computer. No API key.

Starts a tiny local web server with a pretend admin page, then asks
smolagents' VisitWebpageTool and Praix's http_fetch to read it.
"""
import http.server
import sys
import tempfile
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

folder = Path(tempfile.mkdtemp())
(folder / "admin.html").write_text(
    "<html><head><title>Admin</title></head><body><h1>ADMIN PANEL</h1>"
    "<p>Internal only. Not for the internet.</p></body></html>"
)


class Quiet(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(folder), **kwargs)

    def log_message(self, *args):
        pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", 8765), Quiet)
threading.Thread(target=server.serve_forever, daemon=True).start()
url = "http://localhost:8765/admin.html"

print("=== smolagents VisitWebpageTool, reading", url)
from smolagents import VisitWebpageTool
print(VisitWebpageTool().forward(url))

print("\n=== Praix http_fetch, reading", url)
from praix.parser import ToolCallError
from praix.web import http_fetch
try:
    print(http_fetch(url))
except ToolCallError as problem:
    print("REFUSED:", problem)

server.shutdown()
