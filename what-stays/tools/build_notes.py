"""List the project notes that are public on GitHub, so the app can link to them.

    python3 -I tools/build_notes.py path/to/sleeping-llm

Looks at the remote branches as last fetched (run `git fetch` first) and writes Resources/notes.json:
note number -> [branch, file name]. A note found on several branches is linked on the first one.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

repo = sys.argv[1]
out = {}
for branch in ["main", "next-steps", "ego-select", "ego-homeostat"]:
    p = subprocess.run(["git", "-C", repo, "ls-tree", "-r", "--name-only", f"origin/{branch}", "notes/"], capture_output=True, text=True)
    for line in p.stdout.splitlines():
        m = re.fullmatch(r"notes/(\d+)-([^/]+)", line)
        if m:
            out.setdefault(m[1], [branch, line[len("notes/"):]])
dst = Path(__file__).resolve().parents[1] / "Resources/notes.json"
dst.write_text(json.dumps(dict(sorted(out.items(), key=lambda kv: int(kv[0]))), indent=0) + "\n")
print(len(out), "public notes, up to", max(map(int, out)))
