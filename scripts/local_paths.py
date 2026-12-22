"""Remove this machine's home folder from text that the verifiers record (stdout, stderr, notebook outputs)."""

from __future__ import annotations

import re
from pathlib import Path


def scrub_local_paths(text: str) -> str:
    """Replace the current user's home folder, in any slash style, with "~"."""
    home = str(Path.home())
    variants = {home, home.replace("\\", "/"), home.replace("\\", "\\\\")}
    for v in sorted(variants, key=len, reverse=True):
        text = re.sub(re.escape(v), "~", text, flags=re.IGNORECASE)
    return text


def scrub_notebook_outputs(nb) -> int:
    """Scrub every text output of an nbformat notebook in place; return how many outputs changed."""
    changed = 0
    for cell in nb.cells:
        for out in cell.get("outputs", []) if cell.cell_type == "code" else []:
            if "text" in out:
                new = scrub_local_paths(out["text"])
                changed += new != out["text"]
                out["text"] = new
            if "traceback" in out:
                new_tb = [scrub_local_paths(t) for t in out["traceback"]]
                changed += new_tb != out["traceback"]
                out["traceback"] = new_tb
            data = out.get("data", {})
            for key in ("text/plain", "text/html", "text/markdown"):
                if key in data:
                    new = scrub_local_paths(data[key])
                    changed += new != data[key]
                    data[key] = new
    return changed
