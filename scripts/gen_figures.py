"""Lesson figures for every course except Xử lý ảnh (which has scripts/gen_xla_figures.py).

    .venv/Scripts/python.exe scripts/gen_figures.py            # every group
    .venv/Scripts/python.exe scripts/gen_figures.py ml dl      # some groups

Each picture is drawn from real computation on seeded or hand-written data (see scripts/figlib/).
Writes public/images/fig/<group>/*.png and public/images/fig/figures.json (size and the numbers each
figure shows). A rerun gives the same files.
"""

from __future__ import annotations

import importlib
import pkgutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figlib  # noqa: E402


def main() -> None:
    for mod in pkgutil.iter_modules(figlib.__path__):
        importlib.import_module(f"figlib.{mod.name}")
    wanted = sys.argv[1:] or sorted(figlib.GROUPS)
    unknown = [g for g in wanted if g not in figlib.GROUPS]
    if unknown:
        raise SystemExit(f"unknown groups {unknown}; known: {sorted(figlib.GROUPS)}")
    for g in wanted:
        for fn in figlib.GROUPS[g]:
            fn()
        print(f"[{g}] {sum(1 for k in figlib.META if k.split('/')[3] == g)} figures")
    figlib.write_manifest(wanted)


if __name__ == "__main__":
    main()
