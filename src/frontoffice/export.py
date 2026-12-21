"""Export a split for release. The public split goes to Hugging Face; the private split is retained.

Output layout (a Hugging Face dataset repo):
  <out>/README.md                 dataset card with the canary string
  <out>/<domain>/db.json          starting world
  <out>/<domain>/policy.md
  <out>/<domain>/tasks.jsonl      one task per line
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from frontoffice import CANARY, __version__
from frontoffice.registry import DOMAINS, get_domain

CARD = """---
license: apache-2.0
pretty_name: frontofficebench
tags: [agents, benchmark, tool-use, customer-service]
---

# FrontOfficeBench v{version} (public split)

{canary}

Can an AI agent complete the job of a new front-office hire? Each task is a phone call: the agent must follow a written policy and use
tools to look up, book, move and cancel appointments. Tasks are graded on the final state of the business's records.

A private held-out split is kept back and used for official scores, so results on this public split alone are not comparable to
leaderboard numbers.

Domains: {domains}. Tasks: {count}.
"""


def export(split: str, out: str | Path) -> Path:
    if split == "private":
        raise SystemExit("Refusing to export the private split: it must stay held out.")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for name in DOMAINS:
        dom = get_domain(name)
        tasks = [t for t in dom.get_tasks("public") if t.meta.split == "public"]
        d = out / name
        d.mkdir(exist_ok=True)
        shutil.copy(dom.DATA / "db.json", d / "db.json")
        shutil.copy(dom.DATA / "policy.md", d / "policy.md")
        with open(d / "tasks.jsonl", "w") as f:
            for t in tasks:
                f.write(json.dumps(t.model_dump(), sort_keys=True) + "\n")
        total += len(tasks)
    (out / "README.md").write_text(CARD.format(version=__version__, canary=CANARY, domains=", ".join(DOMAINS), count=total))
    return out
