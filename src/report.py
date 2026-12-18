"""Write one named section of a Markdown report without touching the other sections."""
import re

PART_D_ORDER = ["triage", "index", "retrieval", "grounded", "guardrails", "evaluation"]


def table(headers, rows):
    lines = ["| " + " | ".join(map(str, headers)) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return lines + [""]


def write_section(path, key, lines, order=PART_D_ORDER, title="# Part D: Support assistant"):
    try:
        old = open(path).read()
    except FileNotFoundError:
        old = ""
    sections = dict(re.findall(r"<!-- section:(\w+) -->\n(.*?)<!-- end -->\n", old, flags=re.S))
    sections[key] = "\n".join(lines) + "\n"
    body = "".join(f"<!-- section:{k} -->\n{sections[k]}<!-- end -->\n" for k in order if k in sections)
    with open(path, "w") as f:
        f.write(title + "\n\n" + body)
