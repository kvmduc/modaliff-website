"""Write the "one token sequence" animation into index.html (between the seq-anim markers).

The animation is an inline SVG driven by CSS keyframes in styles/main.css (.tza*, one 14 s loop):
  1 encode      text / audio condition tokens (clean) and image target tokens (pure noise), apart
  2 concatenate the three segments slide together into one token sequence
  3 denoise     every token feeds the shared denoiser; only the target segment is updated (3 steps)
  4 decode      the clean target latent is decoded into an image
Without animation (prefers-reduced-motion) the SVG shows a static summary frame.
Run:  python3 tools/make_seq_anim.py
"""
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "index.html"
START, END = "<!-- seq-anim:start -->", "<!-- seq-anim:end -->"

# final (concatenated) geometry, token bottoms on y = 82
SEGS = [  # cls, label, role, frame x, frame w, token xs, token w, token h, initial dx
    ("t", "Text", "condition", 20, 83, [26, 45, 64, 83], 14, 20, 0),
    ("a", "Audio", "condition", 115, 91, [121, 142, 163, 184], 16, 32, 75),
    ("i", "Image", "target", 218, 107, [224, 249, 274, 299], 20, 44, 162),
]
BOTTOM, FY, FH = 82, 32, 56


def noise_pattern():
    rnd = random.Random(7)
    cols = ["#0f766e", "#14a090", "#5cc3b3", "#a8e0d6", "#e3f5f2", "#ffffff", "#2b3346"]
    cells = "".join(f'<rect x="{x}" y="{y}" width="3" height="3" fill="{rnd.choice(cols)}"/>'
                    for y in range(0, 12, 3) for x in range(0, 12, 3))
    return f'<pattern id="tza-noise" width="12" height="12" patternUnits="userSpaceOnUse">{cells}</pattern>'


def svg():
    o = []
    o.append('<svg class="tza__svg" viewBox="0 0 500 258" role="img" aria-labelledby="tza-title">')
    o.append('<title id="tza-title">Animation: text and audio condition tokens and pure-noise image tokens are '
             'concatenated into one token sequence; a single shared denoiser (token-wise AdaLN on each token\'s role, modality and timestep; role-based RoPE positions within each segment) reads every token and repeatedly '
             'denoises only the image target tokens, which are finally decoded into an image.</title>')
    o.append(f"<defs>{noise_pattern()}"
             + "".join(f'<marker id="tza-ah-{k}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
                       f'<path d="M1 1L9 5L1 9" fill="none" stroke="{col}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></marker>'
                       for k, col in (("i", "#0f766e"), ("m", "#5f667a")))
             + "</defs>")
    # "one token sequence" outline + tag (phase 2)
    o.append('<g class="tza__outline"><rect x="10" y="4" width="325" height="112" rx="12"/>'
             '<text x="347" y="54">one token</text><text x="347" y="72">sequence</text></g>')
    # input lines: every token feeds the denoiser (phase 3)
    o.append('<g class="tza__in">')
    for c, *_r, xs, w, h, _dx in SEGS:
        for x in xs:
            cx = x + w / 2
            o.append(f'<line class="tza__l tza__l--{c}" x1="{cx:g}" y1="120" x2="{cx:g}" y2="170"/>')
    o.append("</g>")
    # denoiser
    o.append('<g class="tza__dn"><rect class="tza__glow" x="4" y="166" width="337" height="88" rx="14"/>'
             '<rect class="tza__box" x="10" y="172" width="325" height="76" rx="10"/>'
             '<text class="tza__dn-h" x="172.5" y="195" text-anchor="middle">Shared denoiser</text>'
             '<text class="tza__dn-s" x="172.5" y="216" text-anchor="middle"><tspan class="tza__dn-k">token-wise AdaLN</tspan>: role · modality · timestep</text>'
             '<text class="tza__dn-s" x="172.5" y="235" text-anchor="middle"><tspan class="tza__dn-k">role-based RoPE</tspan>: positions within each segment</text></g>')
    # step counter
    for k, lab in enumerate(["step 1 / 3", "step 2 / 3", "step 3 / 3"], 1):
        o.append(f'<text class="tza__step tza__step--{k}" x="392" y="182">{lab}</text>')
    # return arrow: the denoiser updates only the target segment
    o.append('<g class="tza__ret"><path d="M335 210 C 388 210, 388 60, 334 60" marker-end="url(#tza-ah-i)"/>'
             '<text x="392" y="126">update</text><text x="392" y="142">target only</text></g>')
    # token segments
    for c, label, role, fx, fw, xs, w, h, dx in SEGS:
        o.append(f'<g class="tza__seg tza__seg--{c}">')
        o.append(f'<text class="tza__mod" x="{fx + fw / 2:g}" y="22" text-anchor="middle">{label}</text>')
        o.append(f'<rect class="tza__frame" x="{fx}" y="{FY}" width="{fw}" height="{FH}" rx="7"/>')
        for x in xs:
            o.append(f'<rect class="tza__tk" x="{x}" y="{BOTTOM - h}" width="{w}" height="{h}" rx="2"/>')
        if c == "i":
            o.append('<g class="tza__noise">' + "".join(
                f'<rect x="{x}" y="{BOTTOM - h}" width="{w}" height="{h}" rx="2"/>' for x in xs) + "</g>")
        o.append(f'<text class="tza__role" x="{fx + fw / 2:g}" y="106" text-anchor="middle">{role}</text></g>')
    # decode (phase 4)
    o.append('<g class="tza__dec"><line x1="331" y1="60" x2="390" y2="60" marker-end="url(#tza-ah-m)"/>'
             '<text class="tza__dec-l" x="360" y="50" text-anchor="middle">decode</text>'
             '<rect class="tza__pic" x="398" y="31" width="72" height="58" rx="8"/>'
             '<circle class="tza__sun" cx="417" cy="47" r="6"/>'
             '<path class="tza__mtn" d="M403 85 L426 59 L440 73 L451 63 L466 85 Z"/>'
             '<text class="tza__pic-l" x="434" y="106" text-anchor="middle">image</text></g>')
    o.append("</svg>")
    return "".join(o)


STEPS = [
    ("Encode", "Each condition keeps its native tokens; the target starts as pure noise."),
    ("Concatenate", "Conditions and the noisy target form one token sequence."),
    ("Denoise", "One shared denoiser reads every token, guided by token-wise AdaLN (role, modality, timestep) "
                "and role-based RoPE (each segment keeps its structure), and updates only the target."),
    ("Decode", "The clean target latent is decoded into the output."),
]


def block():
    lis = "".join(f'<li class="tza__s tza__s--{k}"><p><b>{t}.</b> {d}</p></li>'
                  for k, (t, d) in enumerate(STEPS, 1))
    return (f'{START}\n          <div class="tza">\n            {svg()}\n'
            f'            <ol class="tza__steps">{lis}</ol>\n          </div>\n          {END}')


html = INDEX.read_text()
if START in html:
    a, b = html.index(START), html.index(END) + len(END)
    html = html[:a] + block() + html[b:]
else:
    anchor = '<p class="tz__how-h">How Modaliff works</p>\n'
    assert html.count(anchor) == 1
    html = html.replace(anchor, anchor + "          " + block() + "\n")
INDEX.write_text(html)
print("seq animation written")
