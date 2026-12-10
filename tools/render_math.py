#!/usr/bin/env python3
"""Prerender the LaTeX equations in index.html with KaTeX (no math JavaScript at page runtime).

Equations are written in index.html as

    <span class="tex" data-tex="z_t = a_t z + \\sigma_t \\epsilon"></span><!--/tex-->          (inline)
    <div class="tex-display" data-tex="\\mathcal{L} = ... \\tag{8}"></div><!--/tex-->          (display)

This script fills each element with KaTeX HTML + MathML (screen-reader friendly) and is idempotent:
edit only the data-tex attribute, then rerun. The page loads static/katex/katex.min.css and its fonts.

Requirements (build time only): `pip install mini-racer` and tools/vendor/katex-0.16.11.min.js.
"""
import html
import re
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent
KATEX_JS = Path(__file__).resolve().parent / "vendor" / "katex-0.16.11.min.js"
PATTERN = re.compile(
    r'(<(span|div) class="(tex|tex-display)" data-tex="([^"]*)">)(.*?)(</\2><!--/tex-->)', re.S)


def main():
    try:
        from py_mini_racer import MiniRacer
    except ImportError:
        sys.exit("render_math.py needs the 'mini-racer' package: pip install mini-racer")
    ctx = MiniRacer()
    ctx.eval(KATEX_JS.read_text())
    src_path = WEB / "index.html"
    src = src_path.read_text()
    count = 0

    def render(m):
        nonlocal count
        tex = html.unescape(m.group(4))
        display = m.group(3) == "tex-display"
        out = ctx.call("katex.renderToString", tex,
                       {"displayMode": display, "throwOnError": True, "output": "htmlAndMathml", "strict": "error"})
        count += 1
        return m.group(1) + out + m.group(6)

    new = PATTERN.sub(render, src)
    if new != src:
        src_path.write_text(new)
    print(f"rendered {count} equations ({'updated' if new != src else 'unchanged'} index.html)")


if __name__ == "__main__":
    main()
