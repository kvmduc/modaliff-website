#!/usr/bin/env python3
"""Curate the public media and sample data for the Modaliff project page.

Reads the research tree READ-ONLY and writes only inside:
  website/assets/{figures,images,audio}/   converted media (WebP / MP3)
  website/data/samples.json                public sample data (no source paths)
  website/static/paper.pdf                 copy of paper/main.pdf (only with --with-pdf; the page links to arXiv)
  ../website_private/                      provenance, missing-asset report, rsync request

Every sample is joined to its manifest by explicit ID (tools/selection.json). A sample is
emitted only when all of its input and output files exist; otherwise it is skipped and listed
in website_private/missing_assets.json together with the remote relative path to fetch.

Usage (from the website/ directory):
  python3 tools/prepare_assets.py            # full rebuild of generated media + samples.json
  python3 tools/prepare_assets.py --with-pdf # also ship a local copy of the paper PDF

Requires: Python 3.9+, Pillow (with WebP), ffmpeg/ffprobe, pdftoppm (poppler-utils).
No GPU, no model weights, no network.
"""
import argparse
import ast
import csv
import base64
import json
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

# ---------------------------------------------------------------- roots (no absolute paths)
WEB = Path(__file__).resolve().parents[1]            # website/
MB = WEB.parent                                      # modal_bridge/  (project root)
MR = MB.parent                                       # ModalRouter/   (holds datasets/)
DDPM = MB / "ddpm"
PF = DDPM / "asset" / "paper_figures"
PRIVATE = MB / "website_private"
APPROVED_ROOTS = [DDPM, MB / "paper", MR / "datasets", PRIVATE / "gen" / "out", PRIVATE / "gen" / "inputs",
                  PRIVATE / "gen" / "remote_t3"]

MAIN_RUN = "results/Any2Any-v1_DiT-L_CLIP-Qwen36Llava-LAION2M_x0_wVGG_bagpos"

IMG_QUALITY = 90          # identical WebP settings for every method
AUDIO_ARGS = ["-codec:a", "libmp3lame", "-q:a", "2"]   # VBR ~170-210 kbps, sample rate kept

missing = []              # [{task, sample, role, local, remote}]
provenance = {}           # sample_id -> {role: source path relative to ModalRouter/}
stats = {"images": 0, "audio": 0, "figures": 0}


# ---------------------------------------------------------------- path helpers
def resolve_src(p):
    """Map a manifest path to a local file under an approved root.

    Manifests store historical absolute paths; we keep only the part after '/ModalRouter/'
    and re-root it locally, so no machine-specific prefix is needed here. Paths relative to
    paper_figures/ are resolved against it. Anything resolving outside the approved roots
    (e.g. through a symlink) is rejected.
    """
    p = str(p)
    if p.startswith("/"):
        if "/ModalRouter/" not in p:
            raise ValueError(f"unmappable absolute path: {p}")
        local = MR / p.split("/ModalRouter/", 1)[1]
    else:
        local = PF / p
    real = local.resolve()
    if not any(real == r.resolve() or r.resolve() in real.parents for r in APPROVED_ROOTS):
        raise ValueError(f"path escapes approved roots: {p}")
    return local


def rel_mr(local):
    """Path relative to ModalRouter/ — the form used in the private provenance + rsync list."""
    return str(Path(local).resolve().relative_to(MR.resolve()))


def need(task, sample, role, local):
    """Return True if the file exists; otherwise record it as missing."""
    if Path(local).is_file():
        return True
    missing.append(dict(task=task, sample=str(sample), role=role, remote=rel_mr_safe(local)))
    return False


def rel_mr_safe(local):
    try:
        return str(Path(local).relative_to(MR))
    except ValueError:
        return str(local)


def out_path(*parts):
    p = WEB.joinpath(*parts)
    assert WEB in p.resolve().parents, p
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def web_rel(p):
    return str(Path(p).relative_to(WEB)).replace("\\", "/")


# ---------------------------------------------------------------- media conversion
def convert_image(src, task, sid, role):
    dst = out_path("assets", "images", task, sid, f"{role}.webp")
    with Image.open(src) as im:
        im = im.convert("RGB")
        im.save(dst, "WEBP", quality=IMG_QUALITY, method=6)
        w, h = im.size
    stats["images"] += 1
    return {"type": "image", "src": web_rel(dst), "width": w, "height": h}


def probe_duration(path):
    """Decoded length in seconds (counts PCM samples; immune to MP3 header estimates)."""
    pcm = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
                          "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
                         capture_output=True, check=True).stdout
    return len(pcm) / 32000.0


def convert_audio(src, task, sid, role):
    dst = out_path("assets", "audio", task, sid, f"{role}.mp3")
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(src), "-vn", "-map_metadata", "-1", *AUDIO_ARGS, str(dst)],
                   check=True)
    d_src, d_dst = probe_duration(src), probe_duration(dst)
    # LAME writes gapless info, so the decoded length must match the source.
    if abs(d_src - d_dst) > 0.01:
        raise RuntimeError(f"duration changed {src}: {d_src:.3f}s -> {d_dst:.3f}s")
    stats["audio"] += 1
    return {"type": "audio", "src": web_rel(dst), "duration": round(d_src, 2)}


def text(v):
    return {"type": "text", "value": v}


# ---------------------------------------------------------------- figures from the PDF
def crop_figures(sel):
    pdf = MB / "paper" / "main.pdf"
    tmp = PRIVATE / "staging" / "figures"
    tmp.mkdir(parents=True, exist_ok=True)
    figs = {}
    for name, f in sel["figures"].items():
        if name.startswith("_"):
            continue
        x0, y0, x1, y1 = f["box"]
        dpi = f["dpi"]
        s = dpi / 72.0
        stem = tmp / name
        subprocess.run(["pdftoppm", "-f", str(f["page"]), "-l", str(f["page"]), "-r", str(dpi),
                        "-x", str(int(x0 * s)), "-y", str(int(y0 * s)),
                        "-W", str(int((x1 - x0) * s)), "-H", str(int((y1 - y0) * s)),
                        "-png", "-singlefile", str(pdf), str(stem)], check=True)
        im = Image.open(f"{stem}.png").convert("RGB")
        # trim surrounding white, keep a small margin
        gray = im.convert("L").point(lambda v: 255 if v < 245 else 0)
        bbox = gray.getbbox()
        if bbox:
            m = int(0.04 * dpi)
            bbox = (max(0, bbox[0] - m), max(0, bbox[1] - m),
                    min(im.width, bbox[2] + m), min(im.height, bbox[3] + m))
            im = im.crop(bbox)
        dst = out_path("assets", "figures", f"{name}.webp")
        im.save(dst, "WEBP", quality=88, method=6)
        figs[name] = {"src": web_rel(dst), "width": im.width, "height": im.height,
                      "paper_ref": f["paper_ref"]}
        stats["figures"] += 1
    return figs


# ---------------------------------------------------------------- one-to-one tasks
def load_json(p):
    with open(p) as f:
        return json.load(f)


def build_t2i(sel):
    man = load_json(PF / "aligned_t2i.json")
    recs = {r["id"]: r for r in man["records"]}
    samples = []
    for i in sel["paper_ids"]:
        r = recs[i]
        sid = f"{i:07d}"
        srcs = {m: resolve_src(p) for m, p in r["methods"].items()}
        if not all(need("t2i", i, m, s) for m, s in srcs.items()):
            continue
        samples.append({
            "id": f"t2i-{sid}", "source_id": f"MSCOCO-val #{i}",
            "conditions": [text(r["prompt"].strip())],
            "outputs": {m: convert_image(s, "t2i", sid, m) for m, s in srcs.items()},
        })
        provenance[f"t2i-{sid}"] = {m: rel_mr(s) for m, s in srcs.items()}
    return [{"id": "paper", "label": "Paper examples", "note": "The 8 prompts of paper Fig. 12.",
             "samples": samples}]


def i2t_baseline_captions():
    src = PF / "baseline_i2t" / "_source"
    omni = {}
    for line in open(src / "captions_0_5000.jsonl"):
        r = json.loads(line)
        omni[r["id"]] = r["pred"].strip()
    flow = {}
    for shard in sorted(src.glob("i2t_manifest_*_*.json")):
        for r in load_json(shard):
            flow[r["id"]] = r["gen_caption"].strip()
    return flow, omni


def i2t_sample(i, img, ref, caps, origin):
    sid = f"{i:07d}"
    out = {m: text(c) for m, c in caps.items() if c}
    s = {"id": f"i2t-{sid}", "source_id": f"MSCOCO-val #{i}",
         "conditions": [convert_image(img, "i2t", sid, "input")],
         "reference": {"label": "Reference caption (MSCOCO)", "value": ref},
         "outputs": out}
    provenance[f"i2t-{sid}"] = {"input": rel_mr(img), "captions": origin}
    return s


def build_i2t(sel, seed):
    man = load_json(PF / "aligned_i2t.json")
    sets = []
    paper = []
    for r in man["records"]:
        if r["id"] not in sel["paper_ids"]:
            continue
        img = resolve_src(r["input_image"])
        if need("i2t", r["id"], "input", img):
            paper.append(i2t_sample(r["id"], img, r["ref"], r["methods"],
                                    "paper_figures/aligned_i2t.json"))
    order = {i: k for k, i in enumerate(sel["paper_ids"])}
    paper.sort(key=lambda s: order[int(s["id"].split("-")[1])])
    sets.append({"id": "paper", "label": "Paper examples",
                 "note": "The 8 images of paper Fig. 13.", "samples": paper})

    pool = load_json(PF / "i2t_pool_top.json")
    ranked = []
    for i in pool["ranked"]:
        if len(ranked) >= sel["ranked_extra_n"]:
            break
        if i in sel["paper_ids"]:
            continue
        r = pool["records"][str(i)]
        img = resolve_src(r["image"])
        if not need("i2t", i, "input", img):
            continue
        caps = {m: r["methods"][m]["caption"] for m in ("ours", "flowbind", "omniflow")}
        ranked.append(i2t_sample(i, img, r["ref"], caps, "paper_figures/i2t_pool_top.json"))
    sets.append({"id": "ranked", "label": "More examples (ranked)",
                 "note": ("Highest-ranked IDs of a 5,000-image pool, ranked by Modaliff's own CLIP "
                          "score and caption fluency. This ranking favours Modaliff."),
                 "samples": ranked})

    # reproducible random draw over the full pool (not ranked by any score)
    scores = load_json(PF / "i2t_pool_scores.json")
    flow, omni = i2t_baseline_captions()
    universe = sorted(int(k) for k in scores if int(k) not in sel["paper_ids"])
    pick = sorted(random.Random(seed).sample(universe, sel["random_n"]))
    rnd = []
    for i in pick:
        local_pool = PF / "baseline_i2t" / "input" / f"id_{i:07d}.png"
        img = local_pool if local_pool.is_file() else \
            DDPM / MAIN_RUN / "tmp_eval_step_400000_cs6.0" / "real_img" / f"real_r0_{i:07d}.png"
        if not need("i2t", i, "input", img):
            continue
        caps = {"ours": scores[str(i)]["caption"], "flowbind": flow.get(i, ""),
                "omniflow": omni.get(i, "")}
        rnd.append(i2t_sample(i, img, scores[str(i)]["ref"], caps,
                              "i2t_pool_scores.json + baseline_i2t/_source"))
    sets.append({"id": "random", "label": f"Random draw (seed {seed})",
                 "note": f"IDs drawn uniformly at random from the 5,000-image pool with seed {seed}; not filtered by quality.",
                 "samples": rnd})
    return sets


def build_a2i(sel):
    man = load_json(PF / "aligned_a2i.json")
    recs = {r["idx"]: r for r in man["records"]}

    def mk(ids):
        out = []
        for i in ids:
            r = recs[i]
            sid = f"{i:07d}"
            wav = resolve_src(r["audio"])
            # manifest key 'ours_wvgg' is the full model -> public key 'ours'
            srcs = {("ours" if m == "ours_wvgg" else m): resolve_src(p) for m, p in r["methods"].items()}
            ok = need("a2i", i, "input", wav) and all(need("a2i", i, m, s) for m, s in srcs.items())
            if not ok:
                continue
            out.append({
                "id": f"a2i-{sid}", "source_id": f"VGGSound-test #{i}",
                "conditions": [convert_audio(wav, "a2i", sid, "input")],
                "reference": {"label": "VGGSound class (not given to the model)", "value": r["label"]},
                "outputs": {m: convert_image(s, "a2i", sid, m) for m, s in srcs.items()},
            })
            provenance[f"a2i-{sid}"] = {"input": rel_mr(wav), **{m: rel_mr(s) for m, s in srcs.items()}}
        return out

    return [{"id": "paper", "label": "Paper examples", "note": "The 8 clips of paper Fig. 14.",
             "samples": mk(sel["paper_ids"])},
            {"id": "extra", "label": "More examples",
             "note": "Additional VGGSound-test clips prepared with the same pipeline as Fig. 14 but not shown in the paper.",
             "samples": mk(sel["extra_ids"])}]


def a2t_baselines():
    src = PF / "baseline_a2t" / "_source"
    flow, stem = {}, {}
    for f in sorted((src / "flowbind_a2t").glob("a2t_manifest_*.json")):
        for r in load_json(f):
            flow[r["id"]] = r["gen_caption"].strip()
            stem[r["id"]] = Path(r["audio_path"]).name
    codi = {r["id"]: r["gen_caption"].strip()
            for r in load_json(src / "codi_a2t_manifest.json")["records"]}
    omni = {r["id"]: r["pred"].strip()
            for r in load_json(src / "omniflow_a2t_manifest.json")["records"]}
    return flow, codi, omni, stem


def a2t_sample(i, audio, ref, caps, origin):
    sid = f"{i:07d}"
    s = {"id": f"a2t-{sid}", "source_id": f"AudioCaps-test #{i}",
         "conditions": [convert_audio(audio, "a2t", sid, "input")],
         "reference": {"label": "Reference caption (AudioCaps)", "value": ref},
         "outputs": {m: text(c) for m, c in caps.items() if c}}
    provenance[f"a2t-{sid}"] = {"input": rel_mr(audio), "captions": origin}
    return s


def build_a2t(sel, seed):
    man = load_json(PF / "aligned_a2t.json")
    recs = {r["id"]: r for r in man["records"]}
    paper = []
    for i in sel["paper_ids"]:
        r = recs[i]
        a = resolve_src(r["audio"])
        if need("a2t", i, "input", a):
            paper.append(a2t_sample(i, a, r["ref"], r["methods"], "paper_figures/aligned_a2t.json"))

    flow, codi, omni, stem = a2t_baselines()
    pool = load_json(PF / "a2t_pool_top.json")
    ranked = []
    for i in pool["ranked"]:
        if len(ranked) >= sel["ranked_extra_n"]:
            break
        if i in sel["paper_ids"]:
            continue
        r = pool["records"][str(i)]
        a = resolve_src(r["audio"])
        if not need("a2t", i, "input", a):
            continue
        caps = {"ours": r["ours"], "flowbind": r["flowbind"], "codi": r["codi"],
                "omniflow": omni.get(i, "")}
        ranked.append(a2t_sample(i, a, r["ref"], caps, "paper_figures/a2t_pool_top.json"))

    scores = load_json(PF / "a2t_pool_scores.json")
    universe = sorted(int(k) for k in scores if int(k) not in sel["paper_ids"])
    pick = sorted(random.Random(seed).sample(universe, sel["random_n"]))
    rnd = []
    for i in pick:
        local_pool = PF / "baseline_a2t" / "pool_audio" / f"id_{i:07d}.flac"
        a = local_pool if local_pool.is_file() else \
            MR / "datasets/AudioCaps/AUDIOCAPS/audio_32000Hz/test" / stem.get(i, f"missing_{i}")
        if not need("a2t", i, "input", a):
            continue
        caps = {"ours": scores[str(i)]["caption"], "flowbind": flow.get(i, ""),
                "codi": codi.get(i, ""), "omniflow": omni.get(i, "")}
        rnd.append(a2t_sample(i, a, scores[str(i)]["ref"], caps,
                              "a2t_pool_scores.json + baseline_a2t/_source"))
    return [{"id": "paper", "label": "Paper examples", "note": "The 8 clips of paper Fig. 15.",
             "samples": paper},
            {"id": "ranked", "label": "More examples (ranked)",
             "note": ("Highest-ranked IDs of the 699-clip AudioCaps test pool, ranked by Modaliff's "
                      "own CLAP score and caption fluency. This ranking favours Modaliff."),
             "samples": ranked},
            {"id": "random", "label": f"Random draw (seed {seed})",
             "note": f"IDs drawn uniformly at random from the 699-clip pool with seed {seed}; not filtered by quality.",
             "samples": rnd}]


def build_t2a(sel):
    """The single Text->Audio output stored in the one-to-one demo notebook (model-400000.pt)."""
    nb = load_json(DDPM / sel["notebook"])
    staging = PRIVATE / "staging" / "t2a"
    staging.mkdir(parents=True, exist_ok=True)
    samples = []
    for k, cell in enumerate(nb["cells"]):
        src = "".join(cell.get("source", []))
        if cell["cell_type"] != "code" or sel["notebook_cell_marker"] not in src \
                or "decode_audio" not in src:
            continue
        prompts = None   # read the literal list without executing notebook code
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign) and any(
                    getattr(t, "id", None) == "prompts_t2a" for t in node.targets):
                prompts = ast.literal_eval(node.value)
        assert prompts, "prompts_t2a literal not found"
        printed = "".join("".join(o.get("text", [])) for o in cell["outputs"]
                          if o.get("output_type") == "stream")
        clips = []
        for o in cell["outputs"]:
            html = "".join(o.get("data", {}).get("text/html", []))
            if "data:audio/wav;base64," in html:
                b64 = html.split("data:audio/wav;base64,", 1)[1].split('"', 1)[0]
                clips.append(base64.b64decode(b64))
        assert len(clips) == len(prompts), (len(clips), prompts)
        for j, (p, wav) in enumerate(zip(prompts, clips)):
            assert f"[{p}]" in printed, "prompt label not printed next to the audio"
            sid = f"nb{k:02d}-{j}"
            w = staging / f"{sid}.wav"
            w.write_bytes(wav)
            samples.append({"id": f"t2a-{sid}", "source_id": "demo notebook",
                            "conditions": [text(p)],
                            "outputs": {"ours": convert_audio(w, "t2a", sid, "ours")}})
            provenance[f"t2a-{sid}"] = {"notebook": f"modal_bridge/ddpm/{sel['notebook']}",
                                        "cell": k, "checkpoint": f"{MAIN_RUN}/model-400000.pt"}
    return [{"id": "notebook", "label": "Demo-notebook output",
             "note": ("The only Text→Audio output available locally: stored in "
                      "demo_one2one_generation.ipynb, generated with model-400000.pt "
                      "(50 sampling steps, CFG 6.0; AudioLDM-S decoder, 200 DDIM steps, guidance 2.5)."),
             "samples": samples}]


def build_generated(task, sel):
    """Text->Audio / Image->Audio samples generated for the page by website_private/gen/gen_one2one.py
    (model-400000.pt, 50 sampling steps, guidance 5; AudioLDM-S decoder, 200 DDIM steps, guidance 2.5).
    Only the IDs in show_ids are converted; candidates and their scores stay private."""
    g = sel["generated"]
    cands = {c["id"]: c for c in load_json(PRIVATE / g["candidates"])[task]}
    samples = []
    for sid in sel["show_ids"]:
        c, short = cands[sid], sid.split("-", 1)[1]
        wav = PRIVATE / g["outputs"] / f"{sid}.wav"
        if task == "t2a":
            if not need(task, sid, "ours", wav):
                continue
            cond, ref = [text(c["prompt"])], None
        else:
            img = PRIVATE / g["inputs"] / f"{sid}.jpg"
            if not (need(task, sid, "input", img) and need(task, sid, "ours", wav)):
                continue
            cond = [convert_image(img, task, short, "input")]
            ref = {"label": "VGGSound class (not given to the model)", "value": c["label"]}
        outs, prov = {"ours": convert_audio(wav, task, short, "ours")}, {"ours": rel_mr(wav)}
        # baselines: official repos + checkpoints run on the same input (website_private/gen/baselines/)
        for m, d in g.get("baselines", {}).items():
            bw = PRIVATE / d / task / f"{sid}.wav"
            if need(task, sid, m, bw):
                outs[m], prov[m] = convert_audio(bw, task, short, m), rel_mr(bw)
        smp = {"id": sid, "source_id": c["source_id"], "conditions": cond, "outputs": outs}
        if ref:
            smp["reference"] = ref
        samples.append(smp)
        provenance[sid] = {**prov, "checkpoint": f"{MAIN_RUN}/model-400000.pt",
                           "generator": "modal_bridge/website_private/gen/gen_one2one.py",
                           "baseline_generators": "modal_bridge/website_private/gen/baselines/run_{codi,flowbind,omniflow}.py"}
    return [{"id": "generated", "label": "Generated for this page", "note": "", "samples": samples}]


def apply_show_ids(task, task_sets, ids):
    """Keep only the displayed examples, in the listed order, as one set."""
    by_id = {s["id"]: s for st in task_sets for s in st["samples"]}
    ids = [i if i in by_id else f"{task}-{i}" for i in ids]   # multi-condition show_ids are bare stems
    lost = [i for i in ids if i not in by_id]
    if lost:
        print(f"[warn] {task}: show_ids not available: {lost}")
    return [{"id": "selected", "label": "Examples", "note": "",
             "samples": [by_id[i] for i in ids if i in by_id]}]


def build_generated_multi(task, sel):
    """Many-to-one examples on items of the paper's composed test sets.

    Inputs: rebuilt by website_private/gen/build_inputs.py (same layout as make_testset.py).
    Outputs: generated by website_private/gen/gen_multi.py (CFG: model-400000.pt; Finetuned: the
    composable LoRA runs, model-60000.pt), except (I+A)->T, which uses the paper's stored outputs
    (aligned_ia2t.json, all four methods)."""
    GI, GO = PRIVATE / "gen" / "inputs", PRIVATE / "gen" / "out"
    if task == "ti2i":
        rows = {r["stem"]: r for r in csv.DictReader(open(GI / "img_img_testset" / "test.csv"))}
    else:
        rows = {f"{r['youtube_id']}_{r['start_time']}": r
                for r in csv.DictReader(open(GI / "img_audio_testset" / "test.csv"))}
    ia2t = {r["stem"]: r for r in load_json(PF / "aligned_ia2t.json")} if task == "ia2t" else {}
    gen_task = {"ti2a": "it2a"}.get(task, task)
    samples = []
    for stem in sel["show_ids"]:
        r, sid = rows[stem], f"{task}-{stem}"
        img = GI / "img_audio_testset" / "images" / f"{stem}.png"
        aud = GI / "img_audio_testset" / "audio" / f"{stem}.flac"
        ref, outs, prov = None, {}, {}
        if task == "ta2i":
            srcs = {"ours_ft": GO / "ta2i" / "ft" / f"{stem}.png", "ours_cfg": GO / "ta2i" / "cfg" / f"{stem}.png"}
            if not all([need(task, stem, "input_audio", aud)] + [need(task, stem, m, v) for m, v in srcs.items()]):
                continue
            conds = [text(r["caption_image"]), convert_audio(aud, task, stem, "input")]
            ref = {"label": "AudioCaps caption of the input audio (not given to the model)", "value": r["caption_audio"]}
            outs = {m: convert_image(v, task, stem, m) for m, v in srcs.items()}
        elif task == "ti2a":
            srcs = {"ours_ft": GO / gen_task / "ft" / f"{stem}.wav", "ours_cfg": GO / gen_task / "cfg" / f"{stem}.wav"}
            if not all([need(task, stem, "input_image", img)] + [need(task, stem, m, v) for m, v in srcs.items()]):
                continue
            conds = [text(r["caption_audio"]), convert_image(img, task, stem, "input")]
            outs = {m: convert_audio(v, task, stem, m) for m, v in srcs.items()}
        elif task == "ia2t":
            if not (need(task, stem, "input_image", img) & need(task, stem, "input_audio", aud)):
                continue
            srcs = {}
            conds = [convert_image(img, task, stem, "input"), convert_audio(aud, task, stem, "input")]
            # captions as printed in the paper figure (Fig. 2 / 18) when the row is shown there
            pt = sel.get("paper_text", {}).get(stem, {})
            outs = {m: text(pt.get(m, ia2t[stem][m])) for m in ("ours_ft", "ours_cfg", "flowbind", "codi")}
            prov["captions"] = f"paper/main.pdf {pt['figure']}" if pt else "paper_figures/aligned_ia2t.json"
        else:  # ti2i: composed caption + reference image -> image (Finetuned only)
            cond_img = GI / "img_img_testset" / "images" / f"{stem}_b.png"
            srcs = {"ours_ft": GO / "ti2i" / "ft" / f"{stem}.png"}
            if not all([need(task, stem, "input_image", cond_img)] + [need(task, stem, m, v) for m, v in srcs.items()]):
                continue
            conds = [text(r["caption"]), convert_image(cond_img, task, stem, "input")]
            outs = {m: convert_image(v, task, stem, m) for m, v in srcs.items()}
        smp = {"id": sid, "source_id": stem, "conditions": conds, "outputs": outs}
        if ref:
            smp["reference"] = ref
        samples.append(smp)
        provenance[sid] = {**{m: rel_mr(v) for m, v in srcs.items()}, **prov,
                           "inputs": "modal_bridge/website_private/gen/inputs (build_inputs.py)"}
    return [{"id": "generated", "label": "Examples", "note": "", "samples": samples}]


_pdf_cache = {}


def pdf_page_images(page):
    """Images embedded in one page of paper/main.pdf, in drawing order (pdfimages -png)."""
    if page not in _pdf_cache:
        tmp = Path(tempfile.mkdtemp(prefix="modaliff_pdfimg_"))
        subprocess.run(["pdfimages", "-png", "-f", str(page), "-l", str(page), str(MB / "paper" / "main.pdf"),
                        str(tmp / "im")], check=True)
        _pdf_cache[page] = sorted(tmp.glob("im-*.png"))
    return _pdf_cache[page]


def build_paper_pdf(task, sel):
    """Rows of the paper's (T+A)->I and (T+I)->I figures, shown exactly as printed: every image
    cell (condition image, Modaliff, baselines) is taken from the PDF itself (pdfimages), and the
    text/audio conditions are the ones the model received (aligned_imgcap.json / aligned_ti2i.json,
    audio from the rebuilt test items). selection.json `pdf_rows` maps each stem to its page and to
    the image index of every cell; the index order is checked against the rendered figure."""
    GI = PRIVATE / "gen" / "inputs"
    recs = {r["stem"]: r for r in load_json(PF / ("aligned_imgcap.json" if task == "ta2i" else "aligned_ti2i.json"))}
    samples = []
    for stem in sel["show_ids"]:
        row, r, sid = sel["pdf_rows"][stem], recs[stem], f"{task}-{stem}"
        imgs = pdf_page_images(row["page"])
        cells = {k: imgs[i] for k, i in row["cells"].items()}
        outs = {m: convert_image(p, task, stem, m) for m, p in cells.items() if m != "input"}
        prov = {m: f"paper/main.pdf p.{row['page']} image #{i} ({row['figure']})" for m, i in row["cells"].items()}
        if task == "ta2i":
            aud = Path(row["audio"]) if "audio" in row else GI / "img_audio_testset" / "audio" / f"{stem}.flac"
            aud = aud if aud.is_absolute() else MB / aud
            if not need(task, stem, "input_audio", aud):
                continue
            conds = [text(row.get("text", r["cap_i"])), convert_audio(aud, task, stem, "input")]
            ref = {"label": "AudioCaps caption of the input audio (not given to the model)", "value": r["cap_j"]}
            prov["input_audio"] = rel_mr(aud)
        else:
            conds = [text(row.get("text", r["caption"])), convert_image(cells["input"], task, stem, "input")]
            ref = None
        smp = {"id": sid, "source_id": stem, "figure": row["figure"], "conditions": conds, "outputs": outs}
        if ref:
            smp["reference"] = ref
        samples.append(smp)
        provenance[sid] = prov
    return [{"id": "paper", "label": "Paper examples", "note": "", "samples": samples}]


def build_t3_ti2a(sel):
    """(T+I)->A on the paper's composed test items, using the stored outputs behind Table 3
    (score_composed_table.py): Finetuned = composable_GATED_step60000_imgAudioTestset_AUDCAP,
    CFG = composable_ditl_bagpos_imgAudioTestset_audcap_wt2_wa2_wi2, FlowBind / CoDi =
    _fb_table_composed/{flowbind,codi}_ti2a_composed_audcap (manifest gen_audio_path).
    Copied selectively from the RDS into website_private/gen/remote_t3/."""
    GI, T3 = PRIVATE / "gen" / "inputs", PRIVATE / "gen" / "remote_t3"
    rows = {f"{r['youtube_id']}_{r['start_time']}": r
            for r in csv.DictReader(open(GI / "img_audio_testset" / "test.csv"))}
    man = {}
    for m in ("flowbind", "codi"):
        man[m] = {}
        for f in sorted((T3 / f"{m}_ti2a").glob("*.json")):
            for r in load_json(f):
                man[m][r["stem"]] = r["gen_audio_path"]
    go = T3 / "gen_outputs"
    samples = []
    for stem in sel["show_ids"]:
        r, sid = rows[stem], f"ti2a-{stem}"
        img = GI / "img_audio_testset" / "images" / f"{stem}.png"
        srcs = {"ours_ft": go / "composable_GATED_step60000_imgAudioTestset_AUDCAP" / "image+text2audio" / f"{stem}.wav",
                "ours_cfg": go / "composable_ditl_bagpos_imgAudioTestset_audcap_wt2_wa2_wi2" / "image+text2audio" / f"{stem}.wav",
                "flowbind": go / "_fb_table_composed" / "flowbind_ti2a_composed_audcap" / man["flowbind"][stem],
                "codi": go / "_fb_table_composed" / "codi_ti2a_composed_audcap" / man["codi"][stem]}
        if not all([need("ti2a", stem, "input_image", img)] + [need("ti2a", stem, m, v) for m, v in srcs.items()]):
            continue
        samples.append({"id": sid, "source_id": stem,
                        "conditions": [text(r["caption_audio"]), convert_image(img, "ti2a", stem, "input")],
                        "reference": {"label": "Caption of the input image (not given to the model)", "value": r["caption_image"]},
                        "outputs": {m: convert_audio(v, "ti2a", stem, m) for m, v in srcs.items()}})
        provenance[sid] = {**{m: rel_mr(v) for m, v in srcs.items()}, "input_image": rel_mr(img)}
    return [{"id": "table3", "label": "Examples", "note": "", "samples": samples}]


# ---------------------------------------------------------------- multi-condition tasks
def build_ta2i(sel):
    recs = {r["stem"]: r for r in load_json(PF / "aligned_imgcap.json")}
    sets = []
    for set_id, ids, note in (("paper", sel["main_ids"], "Rows of paper Fig. 2 (left)."),
                              ("appendix", sel["appendix_ids"], "Rows of paper Fig. 16.")):
        out = []
        for stem in ids:
            r = recs[stem]
            audio = resolve_src(r["audio"])
            srcs = {"ours_ft": resolve_src(r["ours_ft"]),
                    "ours_cfg": resolve_src(r["ours_poe"]),
                    "flowbind": PF / "baseline_ta2i_composed_imgcap" / "flowbind" / Path(r["flowbind"]).name,
                    "codi": PF / "baseline_ta2i_composed_imgcap" / "codi" / Path(r["codi"]).name}
            ok = [need("ta2i", stem, "input_audio", audio)] + \
                 [need("ta2i", stem, m, s) for m, s in srcs.items()]
            if not all(ok):
                continue
            out.append({"id": f"ta2i-{stem}", "source_id": stem,
                        "conditions": [text(r["cap_i"]), convert_audio(audio, "ta2i", stem, "input")],
                        "reference": {"label": "AudioCaps caption of the input audio (not given to the model)",
                                      "value": r["cap_j"]},
                        "outputs": {m: convert_image(s, "ta2i", stem, m) for m, s in srcs.items()}})
            provenance[f"ta2i-{stem}"] = {"audio": rel_mr(audio), **{m: rel_mr(s) for m, s in srcs.items()}}
        sets.append({"id": set_id, "label": "Paper examples" if set_id == "paper" else "Appendix examples",
                     "note": note, "samples": out})
    return sets


def build_ia2t(sel):
    recs = {r["stem"]: r for r in load_json(PF / "aligned_ia2t.json")}
    sets, verbatim = [], []
    for set_id, ids, note in (("paper", sel["main_ids"], "Rows of paper Fig. 2 (right)."),
                              ("appendix", sel["appendix_ids"], "Rows of paper Fig. 18.")):
        out = []
        for stem in ids:
            r = recs[stem]
            caps = {m: r[m] for m in ("ours_ft", "ours_cfg", "flowbind", "codi")}
            verbatim.append({"id": stem, "figure": note.split("paper ")[1].rstrip("."),
                             "image_caption": r["cap_i"], "audio_caption": r["cap_j"],
                             "outputs": caps})
            img, audio = resolve_src(r["image"]), resolve_src(r["audio"])
            if not (need("ia2t", stem, "input_image", img) & need("ia2t", stem, "input_audio", audio)):
                continue
            out.append({"id": f"ia2t-{stem}", "source_id": stem,
                        "conditions": [convert_image(img, "ia2t", stem, "input"),
                                       convert_audio(audio, "ia2t", stem, "input")],
                        "reference": {"label": "Dataset captions of the inputs (not given to the model)",
                                      "value": f"Image: {r['cap_i']} · Audio: {r['cap_j']}"},
                        "outputs": {m: text(c) for m, c in caps.items()}})
            provenance[f"ia2t-{stem}"] = {"image": rel_mr(img), "audio": rel_mr(audio),
                                          "captions": "paper_figures/aligned_ia2t.json"}
        sets.append({"id": set_id, "label": "Paper examples" if set_id == "paper" else "Appendix examples",
                     "note": note, "samples": out})
    return sets, verbatim


def build_ti2i(sel):
    recs = {r["stem"]: r for r in load_json(PF / "aligned_ti2i.json")}
    sets = []
    for set_id, ids, note in (("paper", sel["main_ids"], "Rows of paper Fig. 3."),
                              ("appendix", sel["appendix_ids"], "Rows of paper Fig. 17.")):
        out = []
        for stem in ids:
            r = recs[stem]
            img = resolve_src(r["input_img"])
            srcs = {m: resolve_src(r[m]) for m in ("ours_ft", "flowbind", "codi") if r.get(m)}
            ok = [need("ti2i", stem, "input_image", img)] + \
                 [need("ti2i", stem, m, s) for m, s in srcs.items()]
            if not all(ok):
                continue
            out.append({"id": f"ti2i-{stem}", "source_id": stem,
                        "conditions": [text(r["caption"]), convert_image(img, "ti2i", stem, "input")],
                        "outputs": {m: convert_image(s, "ti2i", stem, m) for m, s in srcs.items()}})
            provenance[f"ti2i-{stem}"] = {"image": rel_mr(img), **{m: rel_mr(s) for m, s in srcs.items()}}
        sets.append({"id": set_id, "label": "Paper examples" if set_id == "paper" else "Appendix examples",
                     "note": note, "samples": out})
    return sets


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--with-pdf", action="store_true", help="also copy paper/main.pdf to static/ (the page links to arXiv)")
    args = ap.parse_args()

    sel = load_json(WEB / "tools" / "selection.json")
    seed = sel["random_seed"]
    for d in ("images", "audio", "figures"):
        shutil.rmtree(WEB / "assets" / d, ignore_errors=True)
    PRIVATE.mkdir(exist_ok=True)

    figs = crop_figures(sel)
    o2o, mc = sel["one_to_one"], sel["multi_condition"]
    ia2t_sets, ia2t_verbatim = build_ia2t(mc["ia2t"])
    sets = {
        "t2i": build_t2i(o2o["t2i"]),
        "i2t": build_i2t(o2o["i2t"], seed),
        "a2i": build_a2i(o2o["a2i"]),
        "a2t": build_a2t(o2o["a2t"], seed),
        "t2a": build_generated("t2a", o2o["t2a"]) if "generated" in o2o["t2a"] else build_t2a(o2o["t2a"]),
        "i2a": build_generated("i2a", o2o["i2a"]) if "generated" in o2o.get("i2a", {}) else [],
        "ta2i": build_paper_pdf("ta2i", mc["ta2i"]) if "pdf_rows" in mc["ta2i"] else build_generated_multi("ta2i", mc["ta2i"]),
        "ia2t": build_generated_multi("ia2t", mc["ia2t"]) if "show_ids" in mc["ia2t"] else ia2t_sets,
        "ti2i": build_paper_pdf("ti2i", mc["ti2i"]) if "pdf_rows" in mc["ti2i"] else build_generated_multi("ti2i", mc["ti2i"]),
        "ti2a": build_t3_ti2a(mc["ti2a"]) if mc["ti2a"].get("source") == "table3" else build_generated_multi("ti2a", mc["ti2a"]),
    }
    # drop empty sets so the page never renders an empty list
    # A random draw is only unbiased if complete: locally available IDs are the top-ranked
    # pool, so a partial draw would silently favour Modaliff. Emit it whole or not at all.
    for task, v in sets.items():
        for s in v:
            if s["id"] == "random" and len(s["samples"]) < o2o[task]["random_n"]:
                print(f"[info] {task}: random draw incomplete ({len(s['samples'])}/"
                      f"{o2o[task]['random_n']}), omitted until the inputs are fetched")
                s["samples"] = []
    # equal number of displayed examples per task (selection.json show_ids)
    for task, v in sets.items():
        ids = o2o.get(task, {}).get("show_ids") or mc.get(task, {}).get("show_ids")
        if ids:
            sets[task] = apply_show_ids(task, v, ids)
    sets = {k: [s for s in v if s["samples"]] for k, v in sets.items()}

    # Text-only facts for the multi-condition figure fallbacks: the paper figures shorten the
    # text conditions for layout, so the page lists the full inputs the model received.
    imgcap = {r["stem"]: r for r in load_json(PF / "aligned_imgcap.json")}
    ti2i = {r["stem"]: r for r in load_json(PF / "aligned_ti2i.json")}
    fallback_text = {
        "ta2i": [{"id": i, "text_condition": imgcap[i]["cap_i"], "audio_caption": imgcap[i]["cap_j"]}
                 for i in mc["ta2i"]["main_ids"] + mc["ta2i"]["appendix_ids"]],
        # only rows visible in the PDF figures (Fig. 3 shows its first 3 rows)
        "ti2i": [{"id": i, "text_condition": ti2i[i]["caption"]}
                 for i in mc["ti2i"]["main_ids"][:mc["ti2i"]["fig3_visible_rows"]]
                 + mc["ti2i"]["appendix_ids"]],
        "ia2t": ia2t_verbatim,
    }
    data = {"generated_by": "tools/prepare_assets.py", "random_seed": seed,
            "figures": figs, "sets": sets, "fallback_text": fallback_text}
    with open(out_path("data", "samples.json"), "w") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)

    if args.with_pdf:
        shutil.copyfile(MB / "paper" / "main.pdf", out_path("static", "paper.pdf"))

    # remove media that no emitted sample references (e.g. an omitted partial random draw)
    used = set()
    def walk(o):
        if isinstance(o, dict):
            if "src" in o:
                used.add(o["src"])
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(data)
    for f in list((WEB / "assets").rglob("*")):
        if f.is_file() and web_rel(f) not in used:
            f.unlink()
    for d in sorted((WEB / "assets").rglob("*"), reverse=True):
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()

    # private reports (outside the deployable site)
    with open(PRIVATE / "provenance.json", "w") as f:
        json.dump(provenance, f, indent=1)
    with open(PRIVATE / "missing_assets.json", "w") as f:
        json.dump(missing, f, indent=1)
    remote = sorted({m["remote"] for m in missing})
    with open(PRIVATE / "rsync_missing_files.txt", "w") as f:
        f.write("\n".join(remote) + ("\n" if remote else ""))

    counts = {k: sum(len(s["samples"]) for s in v) for k, v in sets.items()}
    print("samples per task:", json.dumps(counts))
    print("converted:", stats)
    print(f"missing files: {len(remote)} (see website_private/rsync_missing_files.txt)")


if __name__ == "__main__":
    sys.exit(main())
