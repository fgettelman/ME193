"""
Build Snow-Q_writeup.pdf from WRITEUP.md + the two movie scripts (Chrome headless prints the HTML).

    python3 writeup/build_pdf.py

Edit the .md files, then run this again. Needs Google Chrome; no Python packages.
Supports the Markdown used here: headings, paragraphs, lists, tables, blockquotes, **bold**,
*italic*, `code`, [links](url), --- and ![diagram](arch).
"""

import html
import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = ["WRITEUP.md", "MOVIE_1_SYSTEM.md", "MOVIE_2_TRANSFORMER.md"]
OUT_HTML = os.path.join(HERE, "Snow-Q_writeup.html")
OUT_PDF = os.path.join(HERE, "Snow-Q_writeup.pdf")
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

ARCH_SVG = """<svg viewBox="0 -22 720 322" xmlns="http://www.w3.org/2000/svg" class="arch" role="img"
 aria-label="Snow-Q architecture">
<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
<path d="M0,0 L10,5 L0,10 z" fill="#444"/></marker></defs>
<style>.b{fill:#f4f7fb;stroke:#4a6fa5;stroke-width:1.5;rx:8}.g{fill:#eef7ee;stroke:#4a8a4a}
.r{fill:#fdf1ec;stroke:#c0623a}.t{font:13px Helvetica,Arial,sans-serif;fill:#222}
.s{font:11px Helvetica,Arial,sans-serif;fill:#555}.l{stroke:#444;stroke-width:1.4;fill:none;marker-end:url(#a)}</style>
<rect class="b" x="10" y="20" width="130" height="62" rx="8"/><text class="t" x="22" y="44">Laptop / instructor</text>
<text class="s" x="22" y="62">MQTT ws :8080</text><text class="s" x="22" y="76">cmd → / replies ←</text>
<rect class="b" x="185" y="20" width="120" height="62" rx="8"/><text class="t" x="197" y="44">MQTT router</text>
<text class="s" x="197" y="62">/status /stop</text><text class="s" x="197" y="76">fast path (regex)</text>
<rect class="b r" x="350" y="20" width="160" height="62" rx="8"/><text class="t" x="362" y="44">LLM: Qwen2.5-0.5B</text>
<text class="s" x="362" y="62">llama.cpp, 4-bit, on board</text><text class="s" x="362" y="76">+ GBNF grammar → JSON plan</text>
<rect class="b" x="555" y="20" width="155" height="62" rx="8"/><text class="t" x="567" y="44">Validator → Executor</text>
<text class="s" x="567" y="62">allowlist, ranges, ≤ 8 steps</text><text class="s" x="567" y="76">{var} result passing</text>
<rect class="b g" x="185" y="125" width="170" height="62" rx="8"/><text class="t" x="197" y="149">Camera + CNN</text>
<text class="s" x="197" y="167">SSD-MobileNet, ~2.3 fps</text><text class="s" x="197" y="181">person near → greet</text>
<rect class="b g" x="400" y="125" width="150" height="62" rx="8"/><text class="t" x="412" y="149">10 Hz behaviors</text>
<text class="s" x="412" y="167">tap, tip-over, visitors</text><text class="s" x="412" y="181">state + /status</text>
<rect class="b" x="185" y="225" width="525" height="62" rx="8"/>
<text class="t" x="197" y="249">MCU (STM32U585) — sketch.ino, reached over Bridge RPC (~6 ms)</text>
<text class="s" x="197" y="267">LED-matrix sign · 5 scarf LEDs (timer PWM) · servo arm (0–120°, 150°/s) · MPU-6050 in the hat</text>
<text class="s" x="197" y="281">hard limits · watchdog (3 s) · e-stop button · tip-over cutoff (45°)</text>
<text class="s" x="14" y="150">Linux side (QRB2210,</text><text class="s" x="14" y="164">Python app in</text><text class="s" x="14" y="178">App Lab container)</text>
<path class="l" d="M140,45 H183"/><path class="l" d="M305,45 H348"/><path class="l" d="M510,45 H553"/>
<path class="l" d="M632,82 V223"/><path class="l" d="M245,82 C245,100 245,105 245,123"/>
<path class="l" d="M300,187 V223"/><path class="l" d="M475,187 V223"/>
<path class="l" d="M632,20 V-8 H75 V18" stroke-dasharray="4 3"/>
<text class="s" x="290" y="-12">reply "I am done" / values → topic fiona</text>
</svg>"""


def inline(t):
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", t)
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', t)
    return t.replace("&lt;br&gt;", "<br>")


def md_to_html(md):
    out, lines, i = [], md.splitlines(), 0
    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            i += 1
            continue
        m = re.match(r"^(#{1,3}) (.*)", ln)
        if m:
            n = len(m.group(1))
            out.append(f"<h{n}>{inline(m.group(2))}</h{n}>")
            i += 1
            continue
        if ln.strip() == "---":
            out.append("<hr>")
            i += 1
            continue
        if ln.startswith("!["):
            out.append(ARCH_SVG)
            i += 1
            continue
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", lines[i].strip().strip("|"))])
                i += 1
            head, body = rows[0], [r for r in rows[1:] if not re.match(r"^:?-+:?$", r[0] or "-")]
            out.append("<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body)
                       + "</tbody></table>")
            continue
        if ln.startswith(">"):
            buf = []
            while i < len(lines) and lines[i].startswith(">"):
                buf.append(lines[i][1:].strip())
                i += 1
            out.append(f"<blockquote>{inline(' '.join(buf))}</blockquote>")
            continue
        if re.match(r"^(\d+\.|-) ", ln):
            tag = "ol" if ln[0].isdigit() else "ul"
            items = []                    # [text, [sub-bullets]]
            while i < len(lines) and lines[i].strip() and (
                    re.match(r"^(\d+\.|-) ", lines[i]) or lines[i].startswith("  ")):
                cur = lines[i]
                if re.match(r"^(\d+\.|-) ", cur):
                    items.append([re.sub(r"^(\d+\.|-) ", "", cur), []])
                elif re.match(r"^\s{2,}- ", cur):
                    items[-1][1].append(re.sub(r"^\s+- ", "", cur))
                elif items[-1][1]:
                    items[-1][1][-1] += " " + cur.strip()
                else:
                    items[-1][0] += " " + cur.strip()
                i += 1
            lis = []
            for text, subs in items:
                sub = ("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in subs) + "</ul>") if subs else ""
                lis.append(f"<li>{inline(text)}{sub}</li>")
            out.append(f"<{tag}>" + "".join(lis) + f"</{tag}>")
            continue
        buf = []
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#{1,3} |\||>|---$|!\[|(\d+\.|-) )", lines[i]):
            buf.append(lines[i].strip())
            i += 1
        out.append(f"<p>{inline(' '.join(buf))}</p>")
    return "\n".join(out)


CSS = """
@page { size: Letter; margin: 0.7in 0.75in; }
body { font: 10.5pt/1.45 Georgia, 'Times New Roman', serif; color: #1d1d1f; }
h1 { font: 600 20pt Helvetica, Arial, sans-serif; margin: 0 0 4pt; color: #17324d; }
h2 { font: 600 13.5pt Helvetica, Arial, sans-serif; color: #17324d; margin: 16pt 0 5pt;
     border-bottom: 1px solid #c9d6e3; padding-bottom: 2pt; break-after: avoid; }
h3 { font: 600 11pt Helvetica, Arial, sans-serif; margin: 12pt 0 4pt; break-after: avoid; }
p { margin: 0 0 7pt; } ul, ol { margin: 0 0 7pt; padding-left: 18pt; } li { margin-bottom: 2.5pt; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 9pt; font: 8.6pt/1.35 Helvetica, Arial, sans-serif;
        break-inside: avoid; }
th, td { border: 1px solid #d3dbe4; padding: 3pt 5pt; text-align: left; vertical-align: top; }
th { background: #eef3f8; }
code { font: 8.6pt Menlo, Consolas, monospace; background: #f3f4f6; padding: 0 2pt; border-radius: 2pt; }
blockquote { margin: 3pt 0 9pt; padding: 5pt 10pt; background: #f7f4ec; border-left: 3px solid #c9a55a;
             font-style: italic; break-inside: avoid; }
a { color: #1f5fa8; text-decoration: none; }
hr { border: 0; border-top: 1px solid #d3dbe4; margin: 10pt 0; }
.arch { width: 100%; margin: 4pt 0 10pt; }
.part { break-before: page; }
"""


def main():
    body = []
    for n, name in enumerate(PARTS):
        with open(os.path.join(HERE, name)) as f:
            body.append(f'<section class="{"part" if n else ""}">{md_to_html(f.read())}</section>')
    with open(OUT_HTML, "w") as f:
        f.write(f"<!doctype html><html><head><meta charset='utf-8'><title>Snow-Q write-up</title>"
                f"<style>{CSS}</style></head><body>{''.join(body)}</body></html>")
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={OUT_PDF}", "file://" + OUT_HTML],
                   check=True, capture_output=True, timeout=120)
    print("wrote", OUT_PDF)


if __name__ == "__main__":
    main()
