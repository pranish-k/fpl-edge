"""Local read-only viewer for the Markdown reports in `reports/`.

The report stays the source of truth (D2): this only renders it, re-reading
the file on every request so a fresh `fpl report` shows up on refresh.
Bound to 127.0.0.1, since reports hold private account data.
"""
from __future__ import annotations

import html
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from markdown_it import MarkdownIt

from .config import ROOT

REPORTS = ROOT / "reports"

_md = MarkdownIt("commonmark", {"html": False}).enable("table")

CSS = """
:root{--bg:#f6f7f9;--panel:#fff;--line:#e3e6eb;--text:#151a22;--muted:#5f6b7a;
--accent:#2563eb;--you:#eef4ff;--good:#0f7b4f;--warn:#a15c00}
@media (prefers-color-scheme:dark){:root{--bg:#0b1220;--panel:#121c2f;--line:#26334d;
--text:#e9eef7;--muted:#97a3b8;--accent:#7aa8ff;--you:#1a2c4f;--good:#4ad69a;--warn:#f5c451}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);
font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;-webkit-font-smoothing:antialiased}
nav{display:flex;gap:6px;flex-wrap:wrap;align-items:center;max-width:1000px;margin:0 auto;
padding:16px 16px 0}
nav .brand{font-weight:700;margin-right:10px;letter-spacing:.01em}
nav a{color:var(--muted);text-decoration:none;font-size:13px;padding:4px 10px;border-radius:999px;
border:1px solid var(--line)}
nav a.on{color:var(--text);background:var(--panel);border-color:var(--accent)}
main{max-width:1000px;margin:0 auto;padding:8px 16px 64px}
h1{font-size:26px;line-height:1.2;margin:22px 0 6px}
h2{font-size:18px;margin:34px 0 10px;padding-top:4px}
h3{font-size:15px;margin:22px 0 8px;color:var(--muted)}
p,li{color:var(--text)}
main>p:first-of-type{color:var(--muted);margin-top:0}
strong{font-weight:650}
.table{overflow-x:auto;background:var(--panel);border:1px solid var(--line);border-radius:10px;
margin:10px 0 14px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:8px 12px;border-bottom:1px solid var(--line);white-space:nowrap;
vertical-align:top}
th{font-size:11px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.05em;
white-space:normal;min-width:64px}
td:first-child{white-space:normal}
tr:last-child td{border-bottom:0}
tr.you td{background:var(--you)}
ul{padding-left:20px}li{margin:6px 0}
.empty{color:var(--muted);margin-top:40px}
.tabs{position:sticky;top:0;z-index:1;display:flex;gap:4px;margin:18px -16px 8px;
padding:10px 16px;background:var(--bg);border-bottom:1px solid var(--line)}
.tabs a{padding:7px 16px;border-radius:8px;text-decoration:none;color:var(--muted);
font-weight:600;font-size:14px}
.tabs a.on{background:var(--panel);color:var(--text);box-shadow:inset 0 0 0 1px var(--line)}
.part>h2:first-child{margin-top:18px}
footer{max-width:1000px;margin:0 auto;padding:0 16px 32px;color:var(--muted);font-size:12px}
"""


def _reports() -> list[Path]:
    """Report files, newest first."""
    if not REPORTS.exists():
        return []
    return sorted(REPORTS.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)


def render(md_text: str) -> str:
    """Report Markdown to an HTML fragment, with tables made scrollable."""
    body = _md.render(md_text)
    body = body.replace("<table>", '<div class="table"><table>').replace(
        "</table>", "</table></div>")
    # Highlight the user's own row in the standings table.
    body = re.sub(r"<tr>(?=(?:(?!</tr>).)*←you)", '<tr class="you">', body, flags=re.DOTALL)
    return _tabs(body)


def _tabs(body: str) -> str:
    """Turn every top-level heading after the title into a tab.

    A report with one `#` heading renders unchanged. With more (the scan's
    "Actions" and "Report"), each becomes a section behind a tab bar, the
    first one shown. Without JavaScript every section simply stays visible.
    """
    parts = re.split(r"(<h1>.*?</h1>)", body, flags=re.DOTALL)
    heads = [i for i, p in enumerate(parts) if p.startswith("<h1>")]
    if len(heads) < 3:
        return body
    intro = "".join(parts[: heads[1]])
    tabs, sections = [], []
    starts = heads[1:]
    for n, i in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(parts)
        title = re.sub(r"<[^>]+>", "", parts[i]).strip()
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        content = "".join(parts[i + 1:end])
        tabs.append(f'<a href="#{slug}" data-tab="{slug}"'
                    f'{" class=on" if n == 0 else ""}>{html.escape(title)}</a>')
        # The id differs from the URL hash on purpose, so opening #report does
        # not make the browser jump past the title and under the tab bar.
        sections.append(f'<section class="part" id="part-{slug}" data-part="{slug}"'
                        f'{"" if n == 0 else " hidden"}>{content}</section>')
    return (intro + f'<div class="tabs" role="tablist">{"".join(tabs)}</div>'
            + "".join(sections) + TAB_JS)


TAB_JS = """<script>
(function(){
  var tabs=document.querySelectorAll('.tabs a'), parts=document.querySelectorAll('.part');
  function show(id){
    if(!document.getElementById('part-'+id)) id=tabs[0].dataset.tab;
    parts.forEach(function(p){p.hidden=p.dataset.part!==id;});
    tabs.forEach(function(t){t.classList.toggle('on',t.dataset.tab===id);});
  }
  tabs.forEach(function(t){t.addEventListener('click',function(e){
    e.preventDefault(); history.replaceState(null,'','#'+t.dataset.tab);
    show(t.dataset.tab); window.scrollTo(0,0);});});
  show(location.hash.slice(1));
})();
</script>"""


def page(current: Path | None, reports: list[Path]) -> str:
    links = "".join(
        f'<a href="/r/{html.escape(p.name)}"{" class=on" if p == current else ""}>'
        f"{html.escape(p.stem)}</a>"
        for p in reports
    )
    if current is None:
        title, body = "FPL Edge", (
            '<p class="empty">No reports yet. Run '
            "<code>fpl report --out reports/gw.md</code>.</p>")
    else:
        text = current.read_text()
        m = re.search(r"^# (.+)$", text, flags=re.MULTILINE)
        title = m.group(1) if m else current.stem
        body = render(text)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>{CSS}</style></head>
<body><nav><span class="brand">FPL Edge</span>{links}</nav>
<main>{body}</main>
<footer>Rendered from reports/{html.escape(current.name) if current else ""}. Refresh after
running <code>fpl report</code> to see a new one.</footer></body></html>"""


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        reports = _reports()
        path = unquote(self.path.split("?", 1)[0])
        if path == "/":
            current = reports[0] if reports else None
        elif path.startswith("/r/"):
            current = next((p for p in reports if p.name == path[3:]), None)
            if current is None:
                return self._send(404, "<h1>Not found</h1>")
        else:
            return self._send(404, "<h1>Not found</h1>")
        self._send(200, page(current, reports))

    def _send(self, code: int, body: str):
        data = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def serve(port: int = 8000) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
