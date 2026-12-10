/* Modaliff project page. Vanilla JS, no dependencies.
 * Renders example carousels, tables and figures from data/{samples,metrics,links}.json.
 * All dataset/model text is inserted with textContent (never innerHTML). */
(function () {
  "use strict";

  // ------------------------------------------------------------------ configuration
  const METHOD_LABEL = {
    ours: "Modaliff", ours_novgg: "Modaliff (no\u00a0A\u2060–\u2060I)", ours_ft: "Modaliff (Finetuned)",
    ours_cfg: "Modaliff (CFG)", flowbind: "FlowBind", codi: "CoDi", omniflow: "OmniFlow",
  };
  const OURS = new Set(["ours", "ours_novgg", "ours_ft", "ours_cfg"]);
  const MOD = { text: "Text", image: "Image", audio: "Audio" };


  // marks: [symbol, explanation]
  const ONE2ONE = [
    { id: "t2i", inputs: ["text"], output: "image", methods: ["ours", "flowbind", "codi", "omniflow"],
      marks: {},
      intro: "" },
    { id: "i2t", inputs: ["image"], output: "text", methods: ["ours", "flowbind", "codi", "omniflow"],
      marks: {},
      intro: "" },
    { id: "a2i", inputs: ["audio"], output: "image", methods: ["ours", "ours_novgg", "flowbind", "codi", "omniflow"],
      marks: {},
      intro: "" },
    { id: "a2t", inputs: ["audio"], output: "text", methods: ["ours", "flowbind", "codi", "omniflow"],
      marks: {},
      intro: "" },
    { id: "t2a", inputs: ["text"], output: "audio", methods: ["ours", "flowbind", "codi", "omniflow"], marks: {},
      intro: "" },
    { id: "i2a", inputs: ["image"], output: "audio", methods: ["ours", "flowbind", "codi", "omniflow"], marks: {}, intro: "" },
  ];

  const MULTI = [
    { id: "ta2i", inputs: ["text", "audio"], output: "image",
      methods: ["ours_ft", "ours_cfg", "flowbind", "codi"], marks: {}, figures: ["fig2_ta2i", "fig16_ta2i"],
      intro: "" },
    { id: "ia2t", inputs: ["image", "audio"], output: "text",
      methods: ["ours_ft", "ours_cfg", "flowbind", "codi"], marks: {}, figures: ["fig2_ia2t", "fig18_ia2t"],
      intro: "" },
    { id: "ti2i", inputs: ["text", "image"], output: "image",
      methods: ["ours_ft", "flowbind", "codi"], marks: {}, figures: ["fig3_ti2i", "fig17_ti2i"],
      intro: "" },
    { id: "ti2a", inputs: ["text", "image"], output: "audio",
      methods: ["ours_ft", "ours_cfg", "flowbind", "codi"], marks: {}, figures: [],
      intro: "" },
  ];

  const FIG_ALT = {
    fig1_architecture: "Paper Figure 1. (a) Overall architecture: clean condition tokens and noised target tokens from per-modality encoders are projected, concatenated and processed by L transformer blocks conditioned on per-token attributes (role, modality, timestep). (b) A transformer block with token-wise AdaLN, QK-norm, role-based RoPE, masked self-attention and a SwiGLU feed-forward. (c) Token attributes and role-based positional indices for conditions and target.",
    fig5_text_ae: "Paper Figure 5. Text autoencoder: Qwen3-0.6B-Embedding, linear projection and resampler produce a 32 × 256 text latent, which a linear projector and Qwen3-1.7B decode back to text; right, the resampler block with cross-attention from learnable queries.",
    fig4_role_pe: "Paper Figure 4. Learning curves over 100K–500K steps: role-based positional embedding gives higher CIDEr on I→T and A→T and lower FID-5K on T→I than local indexing.",
    fig10_cfg_scale: "Paper Figure 10. Fidelity and alignment versus guidance scale 1, 3, 5, 7 for text-to-image, image-to-text, text-to-audio and audio-to-text.",
    fig11_poe_weights: "Paper Figure 11. Trade-off between alignment to each condition when varying composition weights for (T+A)→I and (A+I)→T, with the selected configurations marked.",
    fig2_ta2i: "Paper Figure 2 (left). Three text-plus-audio to image examples comparing Modaliff (Finetuned), Modaliff (CFG), FlowBind and CoDi.",
    fig2_ia2t: "Paper Figure 2 (right). Three image-plus-audio to text examples comparing generated captions of Modaliff (Finetuned), Modaliff (CFG), FlowBind and CoDi.",
    fig16_ta2i: "Paper Figure 16. Four further text-plus-audio to image examples.",
    fig18_ia2t: "Paper Figure 18. Four further image-plus-audio to text examples.",
    fig3_ti2i: "Paper Figure 3. Text-plus-image to image examples comparing Modaliff (Finetuned), FlowBind and CoDi.",
    fig17_ti2i: "Paper Figure 17. Four further text-plus-image to image examples.",
  };

  const ICONS = {
    pdf: "M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8l-6-6zm0 1.8L18.2 8H14V3.8zM8 12h8v1.6H8V12zm0 3.4h8V17H8v-1.6zm0-6.8h4v1.6H8V8.6z",
    arxiv: "M4 3h11l5 5v13H4V3zm2 2v14h12V9h-4V5H6zm2.2 4.5h1.9l1.4 2.3 1.4-2.3h1.9l-2.3 3.4 2.4 3.6h-1.9l-1.5-2.4-1.5 2.4H8.1l2.4-3.6-2.3-3.4z",
    github: "M12 .5C5.65.5.5 5.65.5 12c0 5.08 3.29 9.39 7.86 10.91.58.1.79-.25.79-.56v-1.97c-3.2.7-3.87-1.54-3.87-1.54-.52-1.33-1.28-1.68-1.28-1.68-1.04-.71.08-.7.08-.7 1.15.08 1.76 1.18 1.76 1.18 1.03 1.76 2.69 1.25 3.35.96.1-.75.4-1.25.73-1.54-2.55-.29-5.24-1.28-5.24-5.69 0-1.26.45-2.28 1.18-3.09-.12-.29-.51-1.46.11-3.05 0 0 .97-.31 3.17 1.18a11 11 0 0 1 5.77 0c2.2-1.49 3.17-1.18 3.17-1.18.62 1.59.23 2.76.11 3.05.74.81 1.18 1.83 1.18 3.09 0 4.42-2.69 5.4-5.26 5.68.41.36.78 1.06.78 2.14v3.17c0 .31.21.67.8.56A11.51 11.51 0 0 0 23.5 12C23.5 5.65 18.35.5 12 .5z",
    model: "M12 2 3 7v10l9 5 9-5V7l-9-5zm0 2.3L18.6 8 12 11.7 5.4 8 12 4.3zM5 9.7l6 3.4v6.6l-6-3.3V9.7zm8 10v-6.6l6-3.4v6.7l-6 3.3z",
  };

  const state = { samples: null, metrics: null, links: null, specialists: {} };

  // ------------------------------------------------------------------ helpers
  function el(tag, attrs, children) {
    const n = document.createElement(tag);
    if (attrs) for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === "class") n.className = v;
      else if (k === "text") n.textContent = v;
      else n.setAttribute(k, v === true ? "" : v);
    }
    for (const c of [].concat(children || [])) if (c != null) n.append(c);
    return n;
  }
  const svgNS = "http://www.w3.org/2000/svg";
  function icon(path, cls) {
    const s = document.createElementNS(svgNS, "svg");
    s.setAttribute("viewBox", "0 0 24 24"); s.setAttribute("aria-hidden", "true");
    if (cls) s.setAttribute("class", cls);
    const p = document.createElementNS(svgNS, "path"); p.setAttribute("d", path);
    s.append(p);
    return s;
  }
  const num = (s) => parseFloat(String(s).replace(/[^0-9.\-]/g, ""));
  const routeOf = (t) => t.inputs.map((m) => MOD[m]).join(" + ") + " → " + MOD[t.output];
  // route heading with modality-coloured words, e.g. "Text + Audio → Image"
  function routeTitle(t) {
    const word = (m) => el("span", { class: `mod mod--${m}`, text: MOD[m] });
    const parts = [];
    t.inputs.forEach((m, i) => { if (i) parts.push(el("span", { class: "route-op", text: " + " })); parts.push(word(m)); });
    parts.push(el("span", { class: "route-op route-arrow", text: " → " }), word(t.output));
    return el("h3", { class: "title is-4 task__title" }, parts);
  }
  const getLink = (path) => path.split(".").reduce((o, k) => (o == null ? o : o[k]), state.links);
  const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ------------------------------------------------------------------ media
  function media(item, label) {
    if (!item) return el("span", { class: "ex__na", text: "not available" });
    if (item.type === "image") {
      return el("img", { src: item.src, width: item.width, height: item.height, loading: "lazy",
        decoding: "async", alt: label });
    }
    if (item.type === "audio") {
      const a = el("audio", { controls: true, preload: "none", src: item.src, "aria-label": label });
      a.append("Your browser does not support audio playback.");
      return a;
    }
    if (item.type === "text") {
      return item.value ? el("p", { class: "ex__caption", text: `“${item.value}”` }) : media(null);
    }
    return media(null);
  }
  // only one player at a time
  document.addEventListener("play", (e) => {
    document.querySelectorAll("audio").forEach((a) => { if (a !== e.target) a.pause(); });
  }, true);

  // ------------------------------------------------------------------ carousel
  function carousel(slides, label, opts) {
    const n = slides.length;
    const fit = !!(opts && opts.fitHeight);   // viewport follows the current slide's height (paper figures)
    const root = el("div", { class: "carousel" + (fit ? " carousel--figs" : ""), role: "region", "aria-roledescription": "carousel", "aria-label": label });
    const vp = el("div", { class: "carousel__viewport", tabindex: n > 1 ? "0" : null });
    const slideEls = slides.map((content, i) => el("div", { class: "carousel__slide", role: "group",
      "aria-roledescription": "slide", "aria-label": `${i + 1} of ${n}` }, content));
    slideEls.forEach((s) => vp.append(s));
    root.append(vp);
    if (n <= 1) return root;

    const chevron = (dir) => {
      const s = document.createElementNS(svgNS, "svg");
      s.setAttribute("viewBox", "0 0 16 16"); s.setAttribute("aria-hidden", "true");
      const p = document.createElementNS(svgNS, "path");
      p.setAttribute("d", dir < 0 ? "M10 3 5 8l5 5" : "M6 3l5 5-5 5");
      s.append(p); return s;
    };
    const prev = el("button", { class: "carousel__nav carousel__nav--prev", type: "button", "aria-label": "Previous example" }, chevron(-1));
    const next = el("button", { class: "carousel__nav carousel__nav--next", type: "button", "aria-label": "Next example" }, chevron(1));
    const dots = el("div", { class: "carousel__dots", role: "group", "aria-label": "Choose example" });
    const dotEls = slideEls.map((_, i) => {
      const d = el("button", { class: "carousel__dot", type: "button", "aria-label": `Example ${i + 1}` });
      d.addEventListener("click", () => go(i));
      dots.append(d);
      return d;
    });
    const count = el("span", { class: "carousel__count", "aria-live": "polite" });
    root.append(prev, next, el("div", { class: "carousel__footer" }, [dots, count]));

    let idx = -1;
    function fitHeight() {
      const h = slideEls[Math.max(idx, 0)].offsetHeight;
      if (h) vp.style.height = h + "px";
    }
    if (fit && "ResizeObserver" in window) {
      const ro = new ResizeObserver(() => fitHeight());
      slideEls.forEach((s) => ro.observe(s));
    }
    function setIndex(i) {
      if (i === idx) return;
      idx = i;
      dotEls.forEach((d, j) => d.setAttribute("aria-current", String(j === i)));
      slideEls.forEach((s, j) => {
        if (j === i) s.removeAttribute("inert"); else s.setAttribute("inert", "");
        if (j !== i) s.querySelectorAll("audio").forEach((a) => a.pause());
      });
      count.textContent = `${i + 1} / ${n}`;
      if (fit) fitHeight();
      prev.disabled = i === 0;
      next.disabled = i === n - 1;
    }
    // While a button-driven smooth scroll is running, ignore the intermediate positions so that
    // slides passed on the way are not treated as current (which would pause their audio).
    let target = null, targetTimer = 0;
    const settle = () => { target = null; if (vp.clientWidth) setIndex(Math.round(vp.scrollLeft / vp.clientWidth)); };
    function go(i) {
      i = Math.max(0, Math.min(n - 1, i));
      target = i;
      clearTimeout(targetTimer);
      targetTimer = setTimeout(settle, 1200);   // fallback if the animation is interrupted
      vp.scrollTo({ left: slideEls[i].offsetLeft - vp.offsetLeft, behavior: reduceMotion ? "auto" : "smooth" });
      setIndex(i);
    }
    let raf = 0;
    vp.addEventListener("scroll", () => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => {
        if (!vp.clientWidth) return;   // inside a hidden tab panel
        const cur = Math.round(vp.scrollLeft / vp.clientWidth);
        if (target != null) { if (cur === target) { target = null; clearTimeout(targetTimer); } return; }
        setIndex(cur);
      });
    }, { passive: true });
    vp.addEventListener("scrollend", () => { clearTimeout(targetTimer); settle(); });
    const sync = () => {   // after resize or when a hidden tab panel is shown: jump, don't animate
      vp.style.scrollBehavior = "auto";
      vp.scrollLeft = idx * vp.clientWidth;
      requestAnimationFrame(() => { vp.style.scrollBehavior = ""; });
    };
    window.addEventListener("resize", sync);
    root.addEventListener("carousel:sync", sync);
    prev.addEventListener("click", () => go(idx - 1));
    next.addEventListener("click", () => go(idx + 1));
    vp.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") { e.preventDefault(); go(idx + 1); }
      else if (e.key === "ArrowLeft") { e.preventDefault(); go(idx - 1); }
    });
    setIndex(0);
    return root;
  }

  // ------------------------------------------------------------------ one example (Input Conditions | Generated Results)
  function exampleBox(task, set, s, methods) {
    const textOut = task.output === "text";
    const inputs = el("div", { class: "ex__inputs" }, [el("div", { class: "ex__h", text: s.conditions.length > 1 ? "Input Conditions" : "Input Condition" })]);
    s.conditions.forEach((c, i) => {
      if (i) inputs.append(el("div", { class: "ex__plus", "aria-hidden": "true", text: "+" }));
      if (c.type === "text") inputs.append(el("p", { class: "ex__prompt", text: `“${c.value}”` }));
      else inputs.append(media(c, `Input ${c.type}, ${s.source_id}`));
    });
    if (s.reference) inputs.append(el("p", { class: "ex__ref" }, [el("b", { text: (/class/i.test(s.reference.label) ? "Sound" : "Reference") + ": " }), s.reference.value]));

    const audioGrid = task.output === "audio" && methods.length > 2;   // 2 x 2 so players keep their timeline
    const outs = el("div", { class: "ex__methods" + (textOut ? " is-text" : "") + (audioGrid ? " is-audio" : "") });
    outs.style.setProperty("--n", audioGrid ? 2 : methods.length);
    let first = true;
    for (const m of methods) {
      const mark = task.marks[m];
      const base = !OURS.has(m);
      const name = el("div", { class: "ex__name" }, [METHOD_LABEL[m], mark ? el("span", { class: "mark", text: mark[0] }) : null]);
      outs.append(el("figure", { class: "ex__out" + (base ? "" : " is-ours") + (base && first ? " is-first-base" : "") },
        [name, media(s.outputs[m], `${METHOD_LABEL[m]} output for ${s.source_id}`)]));
      if (base) first = false;
    }
    const results = el("div", {}, [el("div", { class: "ex__h", text: "Generated Results" }), outs]);
    const grid = el("div", { class: "ex__grid" + (methods.length >= 5 ? " is-wide-input" : "") }, [inputs, results]);
    return el("div", { class: "box ex" }, [grid]);
  }


  // ------------------------------------------------------------------ paper-figure fallback (multi-condition)
  function figImg(f, key, loading) {
    const img = el("img", { src: f.src, width: f.width, height: f.height, loading, decoding: "async", alt: FIG_ALT[key] || f.paper_ref });
    return el("a", { class: "fig-link", href: f.src, target: "_blank", rel: "noopener", title: `Open ${f.paper_ref} at full resolution` }, img);
  }
  function figureSlides(task) {
    return task.figures.map((key) => {
      const f = state.samples.figures[key];
      if (!f) return null;
      return el("figure", { class: "box figslide" }, [figImg(f, key, "lazy"),
        el("figcaption", { text: `${f.paper_ref} from the paper (click to enlarge).` })]);
    }).filter(Boolean);
  }

  // ------------------------------------------------------------------ qualitative tabs
  const SHORT = { text: "T", image: "I", audio: "A" };
  const shortRoute = (t) => t.inputs.map((m) => SHORT[m]).join("+") + "→" + SHORT[t.output];

  function taskPanel(task) {
    const sets = state.samples.sets[task.id] || [];
    const samples = sets.flatMap((set) => set.samples.map((s) => ({ set, s })));
    const title = routeOf(task);
    let body;
    if (samples.length) {
      const methods = task.methods.filter((m) => samples.some(({ s }) => s.outputs[m]));
      body = carousel(samples.map(({ set, s }) => exampleBox(task, set, s, methods)), `${title} examples`, { fitHeight: true });
    } else if (task.figures && task.figures.length) {
      body = carousel(figureSlides(task), `${title} figures from the paper`, { fitHeight: true });
    } else {
      return null;
    }
    return el("div", { class: "task" }, [routeTitle(task),
      task.intro ? el("p", { class: "task__intro", text: task.intro }) : null, body]);
  }

  function renderQual() {
    const host = document.getElementById("qual-host");
    const groups = [["Many-to-one", MULTI], ["One-to-one", ONE2ONE]];
    const list = el("div", { class: "qtabs__list", role: "tablist", "aria-label": "Generation route" });
    const panels = el("div", { class: "qtabs__panels" });
    const tabs = [];
    for (const [gname, tasks] of groups) {
      const grp = el("div", { class: "qtabs__group", role: "presentation" }, [el("span", { class: "qtabs__glabel", "aria-hidden": "true", text: gname })]);
      for (const t of tasks) {
        const panel = taskPanel(t);
        if (!panel) continue;
        const pid = `qual-${t.id}`, tid = `qtab-${t.id}`;
        const btn = el("button", { class: "qtabs__tab", type: "button", role: "tab", id: tid,
          "aria-controls": pid, "aria-selected": "false", tabindex: "-1", title: routeOf(t) },
          [el("span", { "aria-hidden": "true", text: shortRoute(t) }), el("span", { class: "visually-hidden", text: routeOf(t) })]);
        const p = el("div", { class: "qtabs__panel", role: "tabpanel", id: pid, "aria-labelledby": tid, hidden: true }, panel);
        tabs.push({ btn, p, id: t.id });
        grp.append(btn); panels.append(p);
      }
      list.append(grp);
    }
    function select(i, focus) {
      tabs.forEach((t, j) => {
        const on = j === i;
        t.btn.setAttribute("aria-selected", String(on));
        t.btn.tabIndex = on ? 0 : -1;
        t.p.hidden = !on;
        if (!on) t.p.querySelectorAll("audio").forEach((a) => a.pause());
      });
      tabs[i].p.querySelectorAll(".carousel").forEach((c) => c.dispatchEvent(new Event("carousel:sync")));
      if (focus) tabs[i].btn.focus();
    }
    tabs.forEach((t, i) => {
      t.btn.addEventListener("click", () => select(i));
      t.btn.addEventListener("keydown", (e) => {
        const k = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 }[e.key];
        if (k == null) return;
        e.preventDefault();
        select((k + tabs.length) % tabs.length, true);
      });
    });
    host.append(el("div", { class: "qtabs" }, [list, panels]));
    const fromHash = tabs.findIndex((t) => location.hash === `#qual-${t.id}`);
    select(Math.max(fromHash, 0));
    window.addEventListener("hashchange", () => {
      const i = tabs.findIndex((t) => location.hash === `#qual-${t.id}`);
      if (i >= 0) select(i);
    });
  }

  // ------------------------------------------------------------------ tables
  function renderTable(key) {
    const t = state.metrics.tables[key];
    const tbl = document.getElementById(`tbl-${key}`);
    if (!tbl) return;
    const showSpec = !!state.specialists[key];
    const rows = t.rows.filter((r) => showSpec || r.group !== "specialist");
    const best = {};
    for (const c of t.columns) {
      const vals = rows.map((r) => r.values[c.key]).filter((v) => v != null).map(num);
      if (!vals.length) continue;
      best[c.key] = c.dir === "lower" ? Math.min(...vals) : Math.max(...vals);
    }
    tbl.replaceChildren();
    const thead = el("thead");
    const dir = (c) => el("span", { class: "dir", text: c.dir === "lower" ? "↓" : "↑" });
    if (t.column_groups) {
      const g = el("tr", { class: "grp" }, [el("th", { scope: "col" })]);
      t.column_groups.forEach((cg) => g.append(el("th", { scope: "colgroup", colspan: cg.span, text: cg.label })));
      thead.append(g);
      thead.append(el("tr", {}, [el("th", { scope: "col", text: t.row_header || "Method" }),
        ...t.columns.map((c) => el("th", { scope: "col" }, [c.metric + " ", dir(c)]))]));
    } else {
      thead.append(el("tr", {}, [el("th", { scope: "col", text: t.row_header || "Method" }),
        ...t.columns.map((c) => el("th", { scope: "col" }, [`${c.route} `, el("br"), c.metric + " ", dir(c)]))]));
    }
    tbl.append(thead);
    const body = el("tbody");
    let prev = null;
    for (const r of rows) {
      const cls = [r.group === "ours" && !["gamma_band", "parameterization", "attributes"].includes(key) ? "is-ours" : "",
        r.group === "specialist" ? "is-specialist" : "", prev && prev !== r.group ? "group-start" : ""].join(" ").trim();
      prev = r.group;
      const tr = el("tr", { class: cls || null }, [el("th", { scope: "row", text: r.method })]);
      for (const c of t.columns) {
        const v = r.values[c.key];
        if (v == null) { tr.append(el("td", { class: "na", text: "–" })); continue; }
        const isBest = num(v) === best[c.key];
        tr.append(el("td", {}, isBest ? el("strong", { text: v }) : v));
      }
      body.append(tr);
    }
    tbl.append(body);
    tbl.prepend(el("caption", { class: "visually-hidden", text: `${t.paper_ref}. ${t.caption}` }));
  }

  function renderDataTable() {
    const d = state.metrics.training_data;
    const tbl = document.getElementById("tbl-data");
    tbl.append(el("caption", { class: "visually-hidden", text: `${d.paper_ref}. ${d.caption}` }));
    tbl.append(el("thead", {}, el("tr", {}, ["Method", "Data format", "Text–image", "Text–audio", "Image–audio"].map((h) => el("th", { scope: "col", text: h })))));
    const b = el("tbody");
    for (const r of d.rows) {
      b.append(el("tr", { class: r.method === "Modaliff" ? "is-ours" : null }, [
        el("th", { scope: "row", text: r.method }), el("td", { text: r.format }),
        el("td", { text: r.text_image }), el("td", { text: r.text_audio }), el("td", { text: r.image_audio })]));
    }
    tbl.append(b);
  }

  function renderSizeTiles() {
    const host = document.getElementById("size-tiles");
    for (const r of state.metrics.denoiser_size.rows) {
      host.append(el("div", { class: "stat" + (r.group === "ours" ? " is-ours" : "") }, [
        el("div", { class: "stat__v", text: r.label }), el("div", { class: "stat__l", text: r.method })]));
    }
  }

  // ------------------------------------------------------------------ static figures
  function placeFigures() {
    const put = (id, key, cap) => {
      const host = document.getElementById(id);
      const f = state.samples.figures[key];
      if (!host || !f) return;
      host.append(figImg(f, key, id === "fig-arch" ? "eager" : "lazy"));
      host.append(el("figcaption", { text: cap }));
    };
    put("fig-arch", "fig1_architecture", "Figure 1. (a) Overall architecture: clean condition tokens and noisy target tokens share one sequence, (b) a transformer block with token-wise AdaLN and role-based RoPE, (c) token attributes and role-based positional indices.");
  }

  // ------------------------------------------------------------------ links, citation
  function applyLinks() {
    document.querySelectorAll("#hero-links [data-link]").forEach((n) => {
      const key = n.dataset.link;
      const url = getLink(key);
      const label = n.textContent.trim();
      const ic = icon(ICONS[n.dataset.icon] || ICONS.pdf);
      const repl = url
        ? el("a", { class: "button is-dark is-rounded", href: url, "data-link": key }, [ic, el("span", { text: label })])
        : el("span", { class: "button is-dark is-rounded is-soon", "aria-disabled": "true", "data-link": key,
            title: `${label}: coming soon` }, [ic, el("span", { text: label }), el("span", { class: "soon", text: "(soon)" })]);
      n.replaceWith(repl);
    });
  }

  function setupCopy() {
    const btn = document.getElementById("copy-bib");
    const status = document.getElementById("copy-status");
    btn.addEventListener("click", async () => {
      const text = document.getElementById("bibtex").innerText.trim();
      let ok = false;
      try { await navigator.clipboard.writeText(text); ok = true; } catch (e) {
        const r = document.createRange(); r.selectNodeContents(document.getElementById("bibtex"));
        const s = window.getSelection(); s.removeAllRanges(); s.addRange(r);
        try { ok = document.execCommand("copy"); } catch (e2) { ok = false; }
      }
      status.textContent = ok ? "Copied" : "Press Ctrl/Cmd+C to copy";
      setTimeout(() => { status.textContent = ""; }, 2500);
    });
  }

  // ------------------------------------------------------------------ boot
  async function load(path) {
    const r = await fetch(path, { cache: "no-cache" });
    if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
    return r.json();
  }
  async function main() {
    try {
      [state.samples, state.metrics, state.links] = await Promise.all(
        ["data/samples.json", "data/metrics.json", "data/links.json"].map(load));
    } catch (e) {
      ["qual-host"].forEach((id) => document.getElementById(id).append(el("p", { class: "empty task",
        text: "Could not load the example data. If you opened index.html directly from disk, serve the folder instead (python3 -m http.server)." })));
      console.error(e);
      return;
    }
    applyLinks();
    placeFigures();
    renderQual();
    ["fidelity", "alignment", "multi_condition"].forEach(renderTable);
    renderDataTable();
    renderSizeTiles();
    document.querySelectorAll("[data-specialists]").forEach((cb) => cb.addEventListener("change", () => {
      state.specialists[cb.dataset.specialists] = cb.checked; renderTable(cb.dataset.specialists);
    }));
    setupCopy();
    if (location.hash) { const t = document.getElementById(location.hash.slice(1)); if (t) t.scrollIntoView(); }
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", main);
  else main();
})();
