import base64
import html
import logging
import re
from pathlib import Path

log = logging.getLogger(__name__)

STYLE = """
body{font:16px/1.6 "Helvetica Neue",Helvetica,Arial,sans-serif;color:#1a1a19;background:#fff;max-width:1000px;margin:0 auto;padding:32px 20px}
code{font-family:Menlo,Monaco,Consolas,"Courier New",monospace;font-size:.9em}
h1{line-height:1.25}h2{margin-top:48px;border-bottom:1px solid #ddd;padding-bottom:6px}
.scroll{overflow-x:auto}table{border-collapse:collapse;font-size:13px;margin:12px 0;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #e5e5e2;padding:5px 10px;text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{background:#f6f6f4}
.verdict{border:1px solid #ddd;border-left:5px solid #2a78d6;border-radius:6px;padding:4px 18px;margin:16px 0}
.question{color:#5f5e59;margin-bottom:0}img{max-width:100%}
"""


class HtmlReport:
    """One self-contained HTML page: a verdict per experiment, then the full results."""

    def __init__(self, folder: Path):
        self.folder = folder

    def write(self, markdown: str, verdicts: list[dict]) -> Path:
        cards = "".join(self.card(v) for v in verdicts)
        body = self.convert(markdown.split("\n", 1)[1])
        page = (f"<!DOCTYPE html><html lang='en'><meta charset='utf-8'>"
                f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
                f"<title>Qdrant 1.21 hybrid search: final report</title><style>{STYLE}</style><body>"
                f"<h1>Qdrant 1.21 hybrid search: does reading less lose anything that matters?</h1>"
                f"<p>TREC-COVID, 171,332 documents, 50 queries with human relevance judgements.</p>"
                + (f"<h2>Final verdict</h2>{cards}" if cards else "") + f"{body}</body></html>")
        path = self.folder / "report.html"
        path.write_text(page)
        log.info("HTML report written to %s", path)
        return path

    def card(self, verdict: dict) -> str:
        points = "".join(f"<li>{self.inline(p)}</li>" for p in verdict["evidence"])
        return (f"<div class='verdict'><h3>{self.inline(verdict['title'])}</h3>"
                f"<p class='question'>Question: {self.inline(verdict['question'])}</p>"
                f"<p><strong>Verdict: {self.inline(verdict['verdict'])}</strong></p><ul>{points}</ul></div>")

    @staticmethod
    def inline(text: str) -> str:
        return re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(text, quote=False))

    def image(self, name: str) -> str:
        data = base64.b64encode((self.folder / name).read_bytes()).decode()
        return f"<img alt='{name[:-4]}' src='data:image/png;base64,{data}'>"

    def convert(self, markdown: str) -> str:
        """Handles only what report.md uses: headings, tables, bullets, images, paragraphs."""
        out = []
        for block in re.split(r"\n\s*\n", markdown.strip()):
            lines = block.split("\n")
            if block.startswith("#"):
                level = len(block) - len(block.lstrip("#"))
                out.append(f"<h{level}>{self.inline(lines[0].lstrip('# '))}</h{level}>")
                lines = lines[1:]
            if not lines:
                continue
            if lines[0].startswith("|"):
                rows = [[self.inline(c.strip()) for c in line.strip("|").split("|")] for line in lines]
                head = "".join(f"<th>{c}</th>" for c in rows[0])
                body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows[2:])
                out.append(f"<div class='scroll'><table><tr>{head}</tr>{body}</table></div>")
            elif lines[0].startswith("- "):
                out.append("<ul>" + "".join(f"<li>{self.inline(line[2:])}</li>" for line in lines) + "</ul>")
            elif lines[0].startswith("!["):
                out.append(self.image(lines[0].split("(")[1].rstrip(")")))
            else:
                out.append(f"<p>{self.inline(' '.join(lines))}</p>")
        return "\n".join(out)
