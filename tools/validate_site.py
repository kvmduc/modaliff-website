#!/usr/bin/env python3
"""Validate the Modaliff site: scientific accuracy against the paper PDF, data integrity,
media decoding, and deployment hygiene. Exits non-zero on any failure.

  python3 tools/validate_site.py              # from website/
  python3 tools/validate_site.py --pdf PATH   # paper to check against (default ../paper/main.pdf)

Requires: Python 3.9+, Pillow, ffprobe, pdftotext (poppler-utils).
"""
import argparse
import json
import os
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

from PIL import Image

WEB = Path(__file__).resolve().parents[1]
DEPLOY_EXCLUDE = {"tools", "README.md", ".gitignore"}   # not needed at runtime; still scanned
FORBIDDEN_EXT = {".pt", ".pth", ".ckpt", ".bin", ".safetensors", ".npy", ".npz", ".pkl",
                 ".h5", ".onnx", ".tar", ".zip", ".gz", ".wav", ".flac"}
PRIVATE_PATTERNS = [r"/scratch/", r"/weka/", r"/home/[a-z]", r"s2237\d+", r"[\w.+-]+@[\w-]+\.[\w.]+",
                    r"login-[a-z]\.", r"\.deakin\.edu\.au", r"claude-\d+"]

failures, notes = [], []


def ok(cond, msg):
    (notes if cond else failures).append(("PASS " if cond else "FAIL ") + msg)
    return cond


def norm(s):
    s = s.replace("’", "'").replace("‘", "'").replace("ﬁ", "fi").replace("ﬂ", "fl")
    s = re.sub(r"-\s*\n\s*", "", s)          # de-hyphenate line breaks
    return re.sub(r"\s+", " ", s).strip()


def pdf_text(pdf, layout):
    args = ["pdftotext"] + (["-layout"] if layout else []) + [str(pdf), "-"]
    return subprocess.run(args, capture_output=True, text=True, check=True).stdout


NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])")


# ------------------------------------------------------------------ 1. metrics vs paper
def check_metrics(layout_text):
    m = json.load(open(WEB / "data/metrics.json"))
    lines = [NUM.findall(l) for l in layout_text.splitlines()]

    def contiguous_in_some_line(seq):
        for nums in lines:
            for i in range(len(nums) - len(seq) + 1):
                if nums[i:i + len(seq)] == seq:
                    return True
        return False

    n = 0
    for key, t in m["tables"].items():
        cols = [c["key"] for c in t["columns"]]
        for r in t["rows"]:
            seq = [r["values"][c] for c in cols if c in r["values"]]
            ok(contiguous_in_some_line(seq), f"{t['paper_ref']} row '{r['method']}' values {seq} appear in that order in the PDF")
            n += 1
    for r in m["denoiser_size"]["rows"]:
        ok(f"({r['label']})" in layout_text, f"Table 5 size '{r['method']} {r['label']}' found in PDF")
    flat = norm(layout_text)
    for r in m["training_data"]["rows"]:
        for k in ("text_image", "text_audio"):
            ok(r[k] in flat, f"Table 6 {r['method']} {k}={r[k]} found in PDF")
    notes.append(f"INFO checked {n} metric rows against the PDF")
    return m


# ------------------------------------------------------------------ 2. prose vs paper
class TextExtract(HTMLParser):
    def __init__(self):
        super().__init__(); self.parts, self.skip = [], 0
        self.abstract, self.in_abs = [], False
    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"): self.skip += 1
        if dict(attrs).get("id") == "abstract": self.in_abs = True
    def handle_endtag(self, tag):
        if tag in ("script", "style"): self.skip -= 1
        if tag == "p": self.in_abs = False
    def handle_data(self, d):
        if not self.skip:
            self.parts.append(d)
            if self.in_abs: self.abstract.append(d)


def check_prose(raw_text, metrics):
    html = (WEB / "index.html").read_text()
    p = TextExtract(); p.feed(html)
    flat_pdf = norm(raw_text)
    abstract = norm("".join(p.abstract))
    # pdftotext drops hyphens at PDF line breaks ("role-" + "based" -> "rolebased"), so the
    # comparison ignores hyphens; every other character must match exactly.
    nohy = lambda x: x.replace("-", "")
    ok(len(abstract) > 500 and nohy(abstract) in nohy(flat_pdf), "abstract on the page is verbatim from the PDF")
    title = "Modaliff: A Unified Token Diffusion Model for Any-to-Any Generation"
    ok(title in norm(re.sub(r"<[^>]+>", "", html)), "exact paper title present")
    authors = ["Duc Kieu", "Kien Do", "Minh Khoa Le", "Tung Kieu", "Dang Nguyen", "Thin Nguyen"]
    AUTH = r'<span class="author-block">(?:<a [^>]*>)?([^<]+?)(?:</a>)?<sup>(\d)</sup>,?</span>'
    found = [(m.start(), m.group(1), m.group(2)) for m in re.finditer(AUTH, html)]
    pos = [next((p for p, n, _ in found if n == a), -1) for a in authors]
    ok(all(x >= 0 for x in pos) and pos == sorted(pos), "author list complete and in paper order")
    sup = [(n, s) for _, n, s in found]
    ok(sup[:6] == [("Duc Kieu", "1"), ("Kien Do", "2"), ("Minh Khoa Le", "1"), ("Tung Kieu", "3"),
                   ("Dang Nguyen", "1"), ("Thin Nguyen", "1")], "affiliation superscripts match the paper")
    for a in ["Applied Artificial Intelligence Initiative, Deakin University", "VinSmart Future", "Aalborg University"]:
        ok(a in html, f"affiliation '{a}' present")
    # every decimal number written in the page prose or JS strings must exist in the paper
    js = (WEB / "scripts/main.js").read_text()
    svg_path = re.compile(r"^[MmLlHhVvCcSsQqTtAaZz0-9.,\-\s]+$")   # icon geometry, not prose
    prose = " ".join(p.parts) + " " + " ".join(s for s in re.findall(r'"([^"\n]*)"', js) if not svg_path.match(s))
    pdf_nums = set(NUM.findall(raw_text)) | set(NUM.findall(pdf_text_layout_cache[0]))
    decimals = sorted(set(re.findall(r"(?<![\w.])\d+\.\d+(?![\w])", prose)))
    allowed = {"0.2", "0.4", "0.8", "2.5"}   # hyperparameters stated in the paper text or notebook settings
    arxiv_id = re.search(r"arxiv\.org/abs/(\d{4}\.\d{4,5})", json.dumps(json.load(open(WEB / "data/links.json"))))
    if arxiv_id:
        allowed.add(arxiv_id.group(1))       # the arXiv identifier, not a result
    unknown = [d for d in decimals if d not in pdf_nums and d not in allowed]
    ok(not unknown, f"all {len(decimals)} decimal numbers in page text occur in the paper" +
       (f" (unknown: {unknown})" if unknown else ""))


# ------------------------------------------------------------------ 3. data + media
def walk_media(o, out):
    if isinstance(o, dict):
        if "src" in o and "type" in o:
            out.append(o)
        for v in o.values():
            walk_media(v, out)
    elif isinstance(o, list):
        for v in o:
            walk_media(v, out)


def exists_exact_case(rel):
    cur = WEB
    for part in Path(rel).parts:
        if part not in os.listdir(cur):
            return False
        cur = cur / part
    return cur.is_file()


def check_data():
    s = json.load(open(WEB / "data/samples.json"))
    ids, counts = [], {}
    for task, sets in s["sets"].items():
        counts[task] = 0
        for st in sets:
            ok(len(st["samples"]) > 0, f"{task}/{st['id']} set is non-empty")
            for smp in st["samples"]:
                ids.append(smp["id"]); counts[task] += 1
                ok(smp["conditions"] and smp["outputs"], f"{smp['id']} has conditions and outputs")
                for c in smp["conditions"]:
                    ok(c["type"] in ("text", "image", "audio"), f"{smp['id']} condition type valid")
    ok(len(ids) == len(set(ids)), f"{len(ids)} sample IDs are unique")
    media = []
    walk_media(s, media)
    for fig in s["figures"].values():
        media.append({"type": "image", **fig})
    bad = []
    for m in media:
        src = m["src"]
        if src.startswith("/") or ".." in src or "://" in src:
            bad.append(f"non-relative {src}"); continue
        if not exists_exact_case(src):
            bad.append(f"missing/case-mismatch {src}"); continue
        f = WEB / src
        if m["type"] == "image":
            with Image.open(f) as im:
                im.load()
                if (m.get("width"), m.get("height")) != im.size:
                    bad.append(f"size mismatch {src}")
        elif m["type"] == "audio":
            r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name",
                                "-of", "csv=p=0", str(f)], capture_output=True, text=True)
            if r.returncode or "mp3" not in r.stdout:
                bad.append(f"audio decode {src}")
    ok(not bad, f"{len(media)} media files exist (exact case), decode, and match declared sizes" +
       (f": {bad[:5]}" if bad else ""))
    used = {m["src"] for m in media}
    on_disk = {str(p.relative_to(WEB)) for p in (WEB / "assets").rglob("*") if p.is_file()}
    ok(on_disk <= used, f"no orphan files under assets/ ({len(on_disk - used)} orphans)")
    notes.append("INFO samples per task: " + json.dumps(counts))
    # every local href/src in index.html resolves
    html = (WEB / "index.html").read_text()
    refs = re.findall(r'(?:href|src)="([^"#][^"]*)"', html)
    local = [r for r in refs if not r.startswith(("http://", "https://", "data:", "mailto:"))]
    missing = [r for r in local if not exists_exact_case(r)]
    ok(not missing, f"{len(local)} local links in index.html resolve" + (f": {missing}" if missing else ""))
    ok(not re.search(r'(?:href|src)="/', html), "no root-absolute URLs (GitHub Pages subpath safe)")
    links = json.load(open(WEB / "data/links.json"))
    ok(all(v is None or isinstance(v, (str, dict)) for v in links.values()), "links.json uses null for unreleased links")
    if links.get("paper_pdf"):
        ok((WEB / links["paper_pdf"]).is_file(), "paper PDF referenced in links.json exists")
    if links.get("paper"):
        ok(re.fullmatch(r"https://arxiv\.org/abs/\d{4}\.\d{4,5}", links["paper"]) is not None, "paper link is an arXiv abstract URL")
        ok(f'href="{links["paper"]}"' in html, "hero Paper button and links.json agree")
    # equations: every LaTeX source is prerendered by tools/render_math.py
    tex = re.findall(r'<(span|div) class="tex(?:-display)?" data-tex="[^"]*">(.*?)</\1><!--/tex-->', html, re.S)
    ok(tex and all('class="katex' in body for _, body in tex), f"all {len(tex)} equations are prerendered with KaTeX")


# ------------------------------------------------------------------ 4. deployment hygiene
def check_deploy():
    total, count, big, sym, hidden, forbidden, leaks = 0, 0, [], [], [], [], []
    for root, dirs, files in os.walk(WEB, followlinks=False):
        if Path(root) == WEB:
            dirs[:] = [d for d in dirs if d != ".git"]   # git metadata is not part of the site
        for d in list(dirs):
            if (Path(root) / d).is_symlink():
                sym.append(str(Path(root) / d))
        for fn in files:
            p = Path(root) / fn
            rel = p.relative_to(WEB)
            if p.is_symlink():
                sym.append(str(rel)); continue
            if fn.startswith(".") and fn != ".gitignore":
                hidden.append(str(rel))
            if rel.parts[0] != ".github" and any(part.startswith(".") for part in rel.parts[:-1]):   # .github/ holds the Pages workflow, excluded from the artifact
                hidden.append(str(rel))
            if p.suffix.lower() in FORBIDDEN_EXT:
                forbidden.append(str(rel))
            sz = p.stat().st_size
            total += sz; count += 1
            if sz > 25 * 1024 * 1024:
                big.append(f"{rel} ({sz / 1e6:.1f} MB)")
            if p.suffix in (".html", ".css", ".js", ".json", ".md", ".py", ".txt", ".yml"):
                txt = p.read_text(errors="ignore")
                for pat in PRIVATE_PATTERNS:
                    for hit in re.findall(pat, txt):
                        if rel.name == "validate_site.py":
                            continue      # this file lists the patterns themselves
                        leaks.append(f"{rel}: {hit}")
    ok(not sym, f"no symlinks in website/ {sym[:3]}")
    ok(not hidden, f"no hidden files or directories besides .gitignore and .github/ {hidden[:3]}")
    ok(not forbidden, f"no checkpoints, raw audio or archives {forbidden[:3]}")
    ok(not big, f"no file over 25 MB {big}")
    ok(not leaks, f"no machine paths, usernames or e-mail addresses in text files {leaks[:5]}")
    notes.append(f"INFO website/: {count} files, {total / 1e6:.1f} MB total")
    media = sum(p.stat().st_size for p in (WEB / "assets").rglob("*") if p.is_file())
    notes.append(f"INFO media under assets/: {media / 1e6:.1f} MB")


pdf_text_layout_cache = [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default=str(WEB.parent / "paper" / "main.pdf"))
    a = ap.parse_args()
    pdf = Path(a.pdf)
    if not pdf.is_file() and (WEB / "static/paper.pdf").is_file():
        pdf = WEB / "static/paper.pdf"
    layout = pdf_text(pdf, True); raw = pdf_text(pdf, False)
    pdf_text_layout_cache[0] = layout
    m = check_metrics(layout)
    check_prose(raw, m)
    check_data()
    check_deploy()
    for n in notes:
        if n.startswith("INFO"):
            print(n)
    print(f"{sum(n.startswith('PASS') for n in notes)} checks passed, {len(failures)} failed")
    for f in failures:
        print(f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
