(function () {
  "use strict";

  const dataEl = document.getElementById("corpus-data");
  const themesEl = document.getElementById("corpus-themes");
  const analysisEl = document.getElementById("corpus-analysis");
  if (!dataEl) return;

  const DOC = JSON.parse(dataEl.textContent);
  const THEMES = themesEl ? JSON.parse(themesEl.textContent) : {};
  const ANALYSIS = analysisEl ? JSON.parse(analysisEl.textContent) : { compute: { blocks: {} }, repeated_groups: [], health_by_snapshot: {} };
  const REPEATED_GROUPS = ANALYSIS.repeated_groups || [];
  const REPEAT_BY_MEMBER = Object.create(null);
  for (const grp of REPEATED_GROUPS) {
    for (const mid of grp.member_ids || []) REPEAT_BY_MEMBER[mid] = grp;
  }
  const GRAPH = DOC.graph;
  const BLOCK_MAP = Object.create(null);
  for (const blk of GRAPH.blocks) {
    BLOCK_MAP[blk.id] = blk;
  }

  const SNAPSHOTS = (DOC.snapshots && DOC.snapshots.snapshots) || [];
  const SNAP_MAP = Object.create(null);
  for (const s of SNAPSHOTS) {
    SNAP_MAP[s.id] = s;
  }

  const initialSkin =
    document.body.getAttribute("data-initial-skin") ||
    (THEMES[DOC.theme] ? DOC.theme : "davinci");

  const state = {
    view: "graph",
    skin: THEMES[initialSkin] ? initialSkin : (Object.keys(THEMES)[0] || "davinci"),
    expandedIds: new Set(DOC.initial_expanded_ids || []),
    outlineCollapsed: new Set(),
    selectedId: GRAPH.root_id,
    focusRootId: null,
    activeSnapshotId: SNAPSHOTS.length ? SNAPSHOTS[SNAPSHOTS.length - 1].id : null,
    compareMode: false,
    baselineSnapshotId: SNAPSHOTS.length > 1 ? SNAPSHOTS[0].id : (SNAPSHOTS[0] ? SNAPSHOTS[0].id : null),
    colorMode: "role",
    flowMode: "forward",
    abstraction: "math",
    foldRepeats: false,
    anomaliesOnly: false,
    foldedCount: 0,
    searchQuery: "",
    searchMatches: [],
    searchIndex: -1,
    corpusScope: "visible",
    tableScope: "visible",
    tableQuery: "",
    inspectorTab: "overview",
    sortCol: "qualified_name",
    sortAsc: true,
    zoom: 1,
    panX: 28,
    panY: 28,
    graphBounds: { minX: 0, minY: 0, maxX: 600, maxY: 600 },
    renderedPositions: Object.create(null),
  };

  const maxDepth = Math.max(1, ...GRAPH.blocks.map((b) => b.depth || 0));

  function esc(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtNum(val, digits = 4) {
    if (val == null || !Number.isFinite(val)) return "\u2014";
    if (Math.abs(val) > 0 && Math.abs(val) < 1e-3) return val.toExponential(2);
    return Number(val).toFixed(digits).replace(/\.?0+$/, (m) => (m.startsWith(".") ? "" : m));
  }

  function toRoman(num) {
    const table = [
      [1000, "M"], [900, "CM"], [500, "D"], [400, "CD"],
      [100, "C"], [90, "XC"], [50, "L"], [40, "XL"],
      [10, "X"], [9, "IX"], [5, "V"], [4, "IV"], [1, "I"],
    ];
    let n = Math.max(1, Math.floor(num));
    let out = "";
    for (const [val, sym] of table) {
      while (n >= val) {
        out += sym;
        n -= val;
      }
    }
    return out;
  }

  function formatShape(specs) {
    if (!specs || !specs.length) return "";
    return specs.map((s) => (s && s.shape ? s.shape.join(" \u00d7 ") : "?")).join(", ");
  }

  function renderTex(tex, displayMode = false) {
    if (!tex) return "<span class='muted'>\u2014</span>";
    if (window.katex && typeof window.katex.renderToString === "function") {
      try {
        return window.katex.renderToString(String(tex), {
          displayMode: Boolean(displayMode),
          throwOnError: false,
          strict: false,
        });
      } catch (_err) {
        // Fallback below
      }
    }
    return `<code class="mono">${esc(tex)}</code>`;
  }

  function isPlumbingBlock(blk) {
    if (!blk) return false;
    if (blk.children_ids && blk.children_ids.length > 0) return false;
    if (blk.parameters && blk.parameters.some((p) => p.kind === "parameter")) return false;
    const protectedRoles = new Set([
      "input", "output", "loss", "optimizer", "scheduler",
      "merge", "activation", "normalization", "attention", "embedding", "recurrent",
    ]);
    if (protectedRoles.has(blk.role)) return false;
    if (blk.role === "reshape" || blk.op === "get_attr") return true;
    const rawTarget = String(blk.target || blk.name || "").split(".").pop().toLowerCase();
    return /^(getattr|getitem|size|view|reshape|transpose|permute|squeeze|unsqueeze|contiguous|full|triu|tril|arange|flatten|split|chunk|unbind)$/.test(
      rawTarget
    );
  }

  function inlineNodeMath(blk, backwardMode) {
    const op = (blk.module_type || blk.label || "").replace(/ \(F\)$/, "");
    const hp = blk.math?.hyperparameters || {};
    const select = (forward, backward) => backwardMode ? backward : forward;
    const dim = hp.dim ?? 0;
    if (blk.role === "loss") {
      const reduction = hp.reduction;
      if (!reduction) return select("L = ℓ(ŷ,y)", "Gŷ = Jℓᵀg");
      const factor = reduction === "none" ? "gᵢ" : reduction === "sum" ? "g" : "g/D";
      if (op === "MSELoss") {
        const scale = reduction === "mean" ? "g/numel(ℓ)" : factor;
        return select(reduction + "((ŷ−y)²)", "Gŷ = 2(ŷ−y)·" + scale);
      }
      return select(reduction + "(ℓ)", "Gzᵢ = (" + factor + ")·∂ℓᵢ/∂zᵢ");
    }
    switch (op) {
      case "Linear":
        return select((hp.has_bias ?? (blk.parameters || []).some(p => p.name === "bias")) ? "y = xWᵀ + b" : "y = xWᵀ", "Gx = Gy W");
      case "Embedding": {
        const mask = hp.padding_idx == null ? "" : "1[k≠pad]·";
        const reduce = hp.scale_grad_by_freq ? "mean" : "sum";
        return select("y = E[x]", "GEₖ=" + mask + reduce + "(gₜ:xₜ=k)");
      }
      case "LayerNorm": return select("y = γ⊙x̂ + β", "q=γ⊙g; Gx=(q−q̄−x̂·avg(qx̂))/s");
      case "BatchNorm": case "BatchNorm1d": case "BatchNorm2d": case "BatchNorm3d":
        return hp.batch_stats
          ? select("y = γ⊙x̂batch + β", "Gx=γ(g−ḡ−x̂·avg(gx̂))/s")
          : select("y = γ⊙x̂run + β", "Gx = γ⊙g/√(v_run+ε)");
      case "Dropout": case "Dropout1d": case "Dropout2d": case "Dropout3d":
        if (!hp.active) return select("y = x", "Gx = Gy");
        if (hp.p === 1) return select("y = 0", "Gx = 0");
        return select("y = m⊙x/(1−p)", "Gx = m⊙Gy/(1−p)");
      case "LeakyReLU": return select("y = x>0 ? x : αx", "Gx = (x>0 ? 1 : α)g");
      case "ReLU": return select("y = max(0,x)", "Gx = 1{x>0}⊙g");
      case "GELU": return hp.approximate === "tanh"
        ? select("y = GELU_tanh(x)", "Gx = GELU_tanh′(x)⊙g")
        : select("y = xΦ(x)", "Gx = (Φ(x)+xφ(x))⊙g");
      case "SiLU": return select("y = xσ(x)", "Gx = (σ+xσ′)⊙g");
      case "Sigmoid": return select("y = σ(x)", "Gx = y(1−y)⊙g");
      case "Tanh": return select("y = tanh(x)", "Gx = (1−y²)⊙g");
      case "LogSoftmax": return select("y = log softmax(x)", "Gx = g−exp(y)·Σg");
      case "Softmax": return select("p = softmax(x)", "Gx = p⊙(g−p·g)");
      case "Add": return select("y = a+b", "Ga=Rₐ(g), Gb=Rᵦ(g)");
      case "Subtract": return select("y = a−b", "Ga=Rₐ(g), Gb=Rᵦ(−g)");
      case "Multiply": return select("y = a⊙b", "Ga=Rₐ(g⊙b), Gb=Rᵦ(g⊙a)");
      case "Divide": return select("y = a/b", "Ga=Rₐ(g/b), Gb=Rᵦ(−ga/b²)");
      case "MatMul": case "BatchMatMul": return select("Y = AB", "GA=R_A(gBᵀ), GB=R_B(Aᵀg)");
      case "Concatenate": return select("cat(x, dim="+dim+")", "Gxᵢ = sliceᵢ(g, dim="+dim+")");
      case "Stack": return select("stack(x, dim="+dim+")", "Gxᵢ = unstackᵢ(g, dim="+dim+")");
      case "Scaled Dot-Product Attention":
        return select("D(softmax(aQKᵀ+M))V", "GV = D(softmax(aQKᵀ+M))ᵀg");
      case "MultiheadAttention": return select("y = MHA(Q,K,V,M)", "G = J_MHAᵀ g");
      case "Masked Fill": case "MaskedFill": return select("y = where(mask,v,x)", "Gx = (¬mask)⊙g");
    }
    if (!backwardMode) {
      const lbl = op.toLowerCase();
      const nm = String(blk.name || "").toLowerCase();
      if (lbl.includes("adam")) return "\u03b8 \u2190 \u03b8 \u2212 \u03b7 m\u0302/(\u221av\u0302+\u03b5)";
      if (lbl.includes("sgd")) return "\u03b8 \u2190 \u03b8 \u2212 \u03b7 \u2207L";
      if (lbl.includes("mlp") || nm === "mlp") return "y = W\u2082 \u03c3(W\u2081x)";
    }
    if (blk.role === "input") return select("x ∈ ℝ^{...}", "Gx accumulated");
    if (blk.role === "output") return select("ŷ = f(x; θ)", "Gy = ∂L/∂y");
    if (backwardMode) return "Gx = (∂y/∂x)ᵀ Gy";
    if (blk.children_ids && blk.children_ids.length) {
      return `f(x) \u00b7 ${blk.children_ids.length} sub-blocks`;
    }
    return `op(${blk.role || "fn"})`;
  }

  function wrapEquationHtml(tex, displayMode = true) {
    const rendered = renderTex(tex, displayMode);
    if (!tex) return `<div class="math-box">${rendered}</div>`;
    return (
      `<div class="eq-wrap">` +
        `<button type="button" class="copy-tex-btn" data-copy-tex="${esc(tex)}" title="Copy raw LaTeX">Copy TeX</button>` +
        `<div class="math-box">${rendered}</div>` +
      `</div>`
    );
  }

  function roleVar(role) {
    return `var(--role-${role || "operation"}, var(--accent))`;
  }

  function applySkin(skinName, reRender = true) {
    const skin = THEMES[skinName];
    if (!skin) return;
    state.skin = skinName;
    document.body.className = `skin-${skinName}`;
    document.documentElement.style.colorScheme = skin.is_dark ? "dark" : "light";
    const rootStyle = document.documentElement.style;
    for (const [k, v] of Object.entries(skin.css_vars || {})) {
      rootStyle.setProperty(k, v);
    }
    const sel = document.getElementById("theme-select");
    if (sel && sel.value !== skinName) sel.value = skinName;
    if (reRender) renderAll();
  }

  function getActiveSnapshot() {
    return state.activeSnapshotId ? SNAP_MAP[state.activeSnapshotId] || null : null;
  }

  function getBaselineSnapshot() {
    return state.baselineSnapshotId ? SNAP_MAP[state.baselineSnapshotId] || null : null;
  }

  function updateDepthBadge() {
    const labelEl = document.getElementById("depth-label");
    const slider = document.getElementById("depth-slider");
    if (!labelEl || !slider) return;
    let uniformDepth = null;
    for (let d = 0; d <= maxDepth; d += 1) {
      let match = true;
      for (const blk of GRAPH.blocks) {
        if (!(blk.children_ids && blk.children_ids.length)) continue;
        const shouldExp = (blk.depth || 0) < d;
        if (state.expandedIds.has(blk.id) !== shouldExp) {
          match = false;
          break;
        }
      }
      if (match) {
        uniformDepth = d;
        break;
      }
    }
    if (uniformDepth !== null) {
      labelEl.innerHTML = `Depth <strong id="depth-value">${uniformDepth}</strong>`;
      slider.value = String(uniformDepth);
    } else {
      labelEl.innerHTML = `Depth <strong id="depth-value">Custom</strong>`;
    }
  }

  function computeVisibleSet() {
    const visible = new Set();
    const rootFocus = state.focusRootId;

    function visit(id) {
      if (visible.has(id)) return true;
      const blk = BLOCK_MAP[id];
      if (!blk) return false;
      if (rootFocus) {
        if (id === rootFocus) {
          visible.add(id);
          return true;
        }
        if (blk.parent_id && state.expandedIds.has(blk.parent_id) && visit(blk.parent_id)) {
          visible.add(id);
          return true;
        }
        return false;
      }
      if (blk.parent_id == null) {
        visible.add(id);
        return true;
      }
      if (state.expandedIds.has(blk.parent_id) && visit(blk.parent_id)) {
        visible.add(id);
        return true;
      }
      return false;
    }

    for (const blk of GRAPH.blocks) visit(blk.id);
    return visible;
  }

  function isExpandedContainer(blk, visibleSet) {
    return (
      visibleSet.has(blk.id) &&
      blk.children_ids &&
      blk.children_ids.length > 0 &&
      state.expandedIds.has(blk.id)
    );
  }

  function computeProjectedGraph() {
    const visibleSet = computeVisibleSet();
    const rawContainers = [];
    let cards = [];

    for (const blk of GRAPH.blocks) {
      if (!visibleSet.has(blk.id)) continue;
      if (isExpandedContainer(blk, visibleSet)) rawContainers.push(blk);
      else cards.push(blk);
    }

    const cardSet = new Set(cards.map((b) => b.id));

    function visibleCardEndpoint(id) {
      let cur = id;
      const seen = new Set();
      while (cur && !seen.has(cur)) {
        seen.add(cur);
        if (cardSet.has(cur)) return cur;
        const blk = BLOCK_MAP[cur];
        cur = blk ? blk.parent_id : null;
      }
      return null;
    }

    let edges = [];
    const seenEdges = new Set();
    for (const e of GRAPH.edges) {
      const src = visibleCardEndpoint(e.source);
      const tgt = visibleCardEndpoint(e.target);
      if (!src || !tgt || src === tgt) continue;
      const key = `${src}|${tgt}|${e.kind || "data"}`;
      if (seenEdges.has(key)) continue;
      seenEdges.add(key);
      edges.push({
        id: key,
        source: src,
        target: tgt,
        kind: e.kind || "data",
        tensor: e.tensor,
        label: e.label,
      });
    }

    let foldedCount = 0;
    if (state.abstraction === "math") {
      const matchSet = new Set(state.searchMatches || []);
      const hidden = new Set(
        cards
          .filter((b) => isPlumbingBlock(b) && b.id !== state.selectedId && !matchSet.has(b.id))
          .map((b) => b.id)
      );
      foldedCount = hidden.size;
      if (hidden.size > 0) {
        for (const pid of hidden) {
          const inEdges = edges.filter((e) => e.target === pid);
          const outEdges = edges.filter((e) => e.source === pid);
          const kept = edges.filter((e) => e.source !== pid && e.target !== pid);
          const edgeKeys = new Set(kept.map((e) => `${e.source}|${e.target}|${e.kind || "data"}`));
          if (inEdges.length && outEdges.length && inEdges.length * outEdges.length <= 24) {
            for (const ie of inEdges) {
              for (const oe of outEdges) {
                if (ie.source === oe.target) continue;
                const kind = oe.kind || ie.kind || "data";
                const key = `${ie.source}|${oe.target}|${kind}`;
                if (edgeKeys.has(key)) continue;
                edgeKeys.add(key);
                kept.push({
                  id: key,
                  source: ie.source,
                  target: oe.target,
                  kind,
                  tensor: oe.tensor || ie.tensor,
                  label: oe.label || ie.label,
                });
              }
            }
          }
          edges = kept;
        }
        cards = cards.filter((b) => !hidden.has(b.id));
      }
    }
    state.foldedCount = foldedCount;

    if (state.foldRepeats && REPEATED_GROUPS.length) {
      const hiddenRep = new Set();
      const repMap = Object.create(null);
      for (const grp of REPEATED_GROUPS) {
        const members = (grp.member_ids || []).filter((id) => cards.some((b) => b.id === id));
        if (members.length < 2) continue;
        const head = members[0];
        for (let i = 1; i < members.length; i++) {
          hiddenRep.add(members[i]);
          repMap[members[i]] = head;
        }
      }
      if (hiddenRep.size) {
        const remapped = [];
        const rSeen = new Set();
        for (const e of edges) {
          const src = repMap[e.source] || e.source;
          const tgt = repMap[e.target] || e.target;
          if (src === tgt) continue;
          const key = `${src}|${tgt}|${e.kind || "data"}`;
          if (rSeen.has(key)) continue;
          rSeen.add(key);
          remapped.push({ ...e, id: key, source: src, target: tgt });
        }
        edges = remapped;
        cards = cards.filter((b) => !hiddenRep.has(b.id));
      }
    }

    const visibleCardIds = new Set(cards.map((b) => b.id));
    const hasVisibleDescendant = Object.create(null);
    function checkVisibleDesc(cid) {
      if (hasVisibleDescendant[cid] !== undefined) return hasVisibleDescendant[cid];
      if (visibleCardIds.has(cid)) {
        hasVisibleDescendant[cid] = true;
        return true;
      }
      const b = BLOCK_MAP[cid];
      const ok = Boolean(b && b.children_ids && b.children_ids.some((ch) => checkVisibleDesc(ch)));
      hasVisibleDescendant[cid] = ok;
      return ok;
    }
    const containers = rawContainers.filter((c) => checkVisibleDesc(c.id));

    return { visibleSet, containers, cards, edges };
  }

  function computeLineageSets(selectedId, cards, edges) {
    const cardSet = new Set(cards.map((c) => c.id));
    if (!selectedId || !cardSet.has(selectedId)) return null;
    const up = new Set([selectedId]);
    const down = new Set([selectedId]);
    const rev = Object.create(null);
    const fwd = Object.create(null);
    for (const e of edges) {
      if (!fwd[e.source]) fwd[e.source] = [];
      if (!rev[e.target]) rev[e.target] = [];
      fwd[e.source].push(e.target);
      rev[e.target].push(e.source);
    }
    const qUp = [selectedId];
    while (qUp.length) {
      const cur = qUp.shift();
      for (const p of rev[cur] || []) {
        if (!up.has(p)) {
          up.add(p);
          qUp.push(p);
        }
      }
    }
    const qDown = [selectedId];
    while (qDown.length) {
      const cur = qDown.shift();
      for (const nxt of fwd[cur] || []) {
        if (!down.has(nxt)) {
          down.add(nxt);
          qDown.push(nxt);
        }
      }
    }
    return { nodes: new Set([...up, ...down]) };
  }

  function blockMetric(blkId, snap) {
    if (!snap || !snap.blocks) return null;
    const bs = snap.blocks[blkId];
    if (!bs) return null;
    let actMean = null;
    let actL2 = null;
    if (bs.outputs && bs.outputs.length && bs.outputs[0].stats) {
      actMean = bs.outputs[0].stats.mean;
      actL2 = bs.outputs[0].stats.l2_norm;
    }
    let gradSq = 0;
    let hasGrad = false;
    if (bs.gradients) {
      for (const g of Object.values(bs.gradients)) {
        if (g && g.stats && g.stats.l2_norm != null) {
          gradSq += g.stats.l2_norm * g.stats.l2_norm;
          hasGrad = true;
        }
      }
    }
    return { actMean, actL2, gradL2: hasGrad ? Math.sqrt(gradSq) : null, bs };
  }

  function blockParamDelta(blkId, baseSnap, curSnap) {
    if (!baseSnap || !curSnap || !baseSnap.blocks || !curSnap.blocks) return null;
    const a = baseSnap.blocks[blkId];
    const b = curSnap.blocks[blkId];
    if (!a || !b || !a.parameters || !b.parameters) return null;
    let sq = 0;
    let found = false;
    for (const pName of Object.keys(b.parameters)) {
      const pa = a.parameters[pName];
      const pb = b.parameters[pName];
      if (pa && pb && pa.stats && pb.stats && pa.stats.l2_norm != null && pb.stats.l2_norm != null) {
        const d = pb.stats.l2_norm - pa.stats.l2_norm;
        sq += d * d;
        found = true;
      }
    }
    return found ? Math.sqrt(sq) : null;
  }

  function heatColor(ratio) {
    const t = Math.max(0, Math.min(1, ratio));
    const dark = THEMES[state.skin] ? THEMES[state.skin].is_dark : false;
    if (!dark) {
      const r = Math.round(92 + t * (154 - 92));
      const g = Math.round(108 - t * 50);
      const b = Math.round(122 - t * 86);
      return `rgb(${r}, ${g}, ${b})`;
    }
    const r = Math.round(80 + t * 170);
    const g = Math.round(145 + (1 - Math.abs(t - 0.5) * 2) * 70);
    const b = Math.round(230 - t * 135);
    return `rgb(${r}, ${g}, ${b})`;
  }

  function resolveNodeStroke(blk, scales) {
    const mode = state.colorMode;
    if (mode === "role") return roleVar(blk.role);
    const snap = getActiveSnapshot();
    const base = getBaselineSnapshot();
    if (mode === "activation") {
      const m = blockMetric(blk.id, snap);
      if (m && m.actL2 != null && scales.maxAct > 0) return heatColor(m.actL2 / scales.maxAct);
    } else if (mode === "gradient") {
      const m = blockMetric(blk.id, snap);
      if (m && m.gradL2 != null && scales.maxGrad > 0) return heatColor(m.gradL2 / scales.maxGrad);
    } else if (mode === "delta") {
      const d = blockParamDelta(blk.id, base, snap);
      if (d != null && scales.maxDelta > 0) return heatColor(d / scales.maxDelta);
    }
    return "var(--muted)";
  }

  function activationGlyphSvg(blk, x, y) {
    const lbl = (blk.label || blk.module_type || "").toLowerCase();
    const gx = x;
    const gy = y;
    const gw = 34;
    const gh = 22;
    let curve = `M ${gx + 3} ${gy + gh - 3} L ${gx + gw - 3} ${gy + 3}`;
    if (lbl.includes("leaky")) {
      curve = `M ${gx + 2} ${gy + gh - 2} L ${gx + gw * 0.45} ${gy + gh - 6} L ${gx + gw - 2} ${gy + 3}`;
    } else if (lbl.includes("relu")) {
      curve = `M ${gx + 2} ${gy + gh - 4} L ${gx + gw * 0.45} ${gy + gh - 4} L ${gx + gw - 2} ${gy + 3}`;
    } else if (lbl.includes("sigmoid")) {
      curve = `M ${gx + 2} ${gy + gh - 3} C ${gx + 14} ${gy + gh - 3}, ${gx + 20} ${gy + 3}, ${gx + gw - 2} ${gy + 3}`;
    } else if (lbl.includes("tanh")) {
      curve = `M ${gx + 2} ${gy + gh - 3} C ${gx + 13} ${gy + gh - 3}, ${gx + 21} ${gy + 3}, ${gx + gw - 2} ${gy + 3}`;
    } else if (lbl.includes("gelu") || lbl.includes("silu")) {
      curve = `M ${gx + 2} ${gy + gh - 5} Q ${gx + 13} ${gy + gh - 1}, ${gx + 18} ${gy + gh - 7} L ${gx + gw - 2} ${gy + 3}`;
    } else if (lbl.includes("softmax")) {
      return (
        `<g>` +
          `<rect x="${gx + 4}" y="${gy + 12}" width="6" height="8" fill="var(--accent)" opacity="0.6" />` +
          `<rect x="${gx + 13}" y="${gy + 4}" width="6" height="16" fill="var(--accent)" opacity="0.9" />` +
          `<rect x="${gx + 22}" y="${gy + 9}" width="6" height="11" fill="var(--accent)" opacity="0.7" />` +
        `</g>`
      );
    }
    return (
      `<g>` +
        `<line class="node-glyph-axis" x1="${gx + 2}" y1="${gy + gh / 2}" x2="${gx + gw - 2}" y2="${gy + gh / 2}" />` +
        `<line class="node-glyph-axis" x1="${gx + gw / 2}" y1="${gy + 2}" x2="${gx + gw / 2}" y2="${gy + gh - 2}" />` +
        `<path class="node-glyph-curve" d="${curve}" />` +
      `</g>`
    );
  }

  function mergeSymbolText(blk) {
    const lbl = (blk.label || "").toLowerCase();
    if (lbl.includes("sub")) return "\u2212";
    if (lbl.includes("concat")) return "\u2225";
    if (lbl.includes("stack")) return "\u229e";
    return "+";
  }

  function renderPlateOrnaments(minX, minY, maxX, maxY) {
    const cx = (minX + maxX) / 2;
    const cy = Math.min(maxY, minY + 320);
    const radius = 210;
    if (state.skin === "davinci" || state.skin === "editorial") {
      return (
        `<g class="plate-ornaments">` +
          `<circle class="plate-ornament" cx="${cx}" cy="${cy}" r="${radius}" stroke-width="1" />` +
          `<circle class="plate-ornament" cx="${cx}" cy="${cy}" r="${(radius * 0.618).toFixed(1)}" stroke-dasharray="4 4" stroke-width="0.9" />` +
          `<line class="plate-ornament" x1="${cx - radius * 1.15}" y1="${cy}" x2="${cx + radius * 1.15}" y2="${cy}" stroke-width="0.7" />` +
          `<line class="plate-ornament" x1="${cx}" y1="${cy - radius * 1.15}" x2="${cx}" y2="${cy + radius * 1.15}" stroke-width="0.7" />` +
          `<text class="plate-ornament-label" x="${minX}" y="${minY - 12}">TABULA MATHEMATICA \u00b7 FOLIO I</text>` +
        `</g>`
      );
    }
    if (state.skin === "blueprint") {
      return (
        `<g class="plate-ornaments">` +
          `<text class="plate-ornament-label" x="${minX}" y="${minY - 12}">MLEKTIC CORPUS \u00b7 DWG-01</text>` +
        `</g>`
      );
    }
    return "";
  }

  function layoutAndRenderGraph() {
    const svg = document.getElementById("graph-svg");
    const viewport = document.getElementById("graph-viewport");
    if (!svg || !viewport) return;

    const { containers, cards, edges } = computeProjectedGraph();
    const cardIds = cards.map((b) => b.id);
    const cardSet = new Set(cardIds);

    const incoming = Object.create(null);
    const outgoing = Object.create(null);
    const indeg = Object.create(null);
    for (const id of cardIds) {
      incoming[id] = [];
      outgoing[id] = [];
      indeg[id] = 0;
    }
    for (const e of edges) {
      if (!cardSet.has(e.source) || !cardSet.has(e.target)) continue;
      outgoing[e.source].push(e.target);
      incoming[e.target].push(e.source);
      indeg[e.target] += 1;
    }

    const ranks = Object.create(null);
    for (const id of cardIds) ranks[id] = 0;
    const queue = cardIds.filter((id) => indeg[id] === 0);
    const processed = new Set();
    while (queue.length) {
      const u = queue.shift();
      processed.add(u);
      for (const v of outgoing[u]) {
        ranks[v] = Math.max(ranks[v], ranks[u] + 1);
        indeg[v] -= 1;
        if (indeg[v] === 0) queue.push(v);
      }
    }
    const fallbackRank = Math.max(0, ...Object.values(ranks)) + 1;
    for (const id of cardIds) {
      if (!processed.has(id)) ranks[id] = fallbackRank;
    }

    const rows = new Map();
    for (const id of cardIds) {
      const r = ranks[id];
      if (!rows.has(r)) rows.set(r, []);
      rows.get(r).push(id);
    }

    const colIdx = Object.create(null);
    const sortedRanks = Array.from(rows.keys()).sort((a, b) => a - b);
    for (const r of sortedRanks) {
      const row = rows.get(r);
      if (r > 0) {
        row.sort((a, b) => {
          const pa = BLOCK_MAP[a].parent_id || "";
          const pb = BLOCK_MAP[b].parent_id || "";
          if (pa !== pb) return pa.localeCompare(pb);
          const avgA =
            incoming[a].reduce((acc, s) => acc + (colIdx[s] || 0), 0) / Math.max(1, incoming[a].length);
          const avgB =
            incoming[b].reduce((acc, s) => acc + (colIdx[s] || 0), 0) / Math.max(1, incoming[b].length);
          return avgA - avgB;
        });
      }
      row.forEach((id, i) => {
        colIdx[id] = i;
      });
    }

    const CARD_W = 252;
    const CARD_H = 78;
    const OP_H = 58;
    const MERGE_SIZE = 48;
    const X_GAP = 44;
    const Y_GAP = 48;

    function isInlineOp(blk) {
      return (
        !(blk.children_ids && blk.children_ids.length) &&
        !(blk.parameters && blk.parameters.some((p) => p.kind === "parameter")) &&
        !["input", "output", "loss", "optimizer", "scheduler", "activation", "normalization", "attention", "embedding", "recurrent", "merge"].includes(blk.role)
      );
    }

    function cardSize(blk) {
      if (blk.role === "merge" && !(blk.children_ids && blk.children_ids.length)) {
        return { w: MERGE_SIZE, h: MERGE_SIZE, isMerge: true, isInline: false };
      }
      if (isInlineOp(blk)) {
        return { w: 224, h: OP_H, isMerge: false, isInline: true };
      }
      return { w: CARD_W, h: CARD_H, isMerge: false, isInline: false };
    }

    function ancestorChain(id) {
      const chain = [];
      let cur = BLOCK_MAP[id] ? BLOCK_MAP[id].parent_id : null;
      const seen = new Set();
      while (cur && !seen.has(cur)) {
        seen.add(cur);
        chain.push(cur);
        cur = BLOCK_MAP[cur] ? BLOCK_MAP[cur].parent_id : null;
      }
      return chain;
    }

    const rowHeights = Object.create(null);
    const rowWidths = Object.create(null);
    let maxRowWidth = 0;

    for (const r of sortedRanks) {
      const row = rows.get(r);
      let w = 0;
      let maxH = 0;
      for (let i = 0; i < row.length; i += 1) {
        const sz = cardSize(BLOCK_MAP[row[i]]);
        maxH = Math.max(maxH, sz.h);
        w += sz.w;
        if (i > 0) {
          const prevP = BLOCK_MAP[row[i - 1]].parent_id;
          const curP = BLOCK_MAP[row[i]].parent_id;
          w += X_GAP + (prevP !== curP ? 28 : 0);
        }
      }
      rowHeights[r] = maxH;
      rowWidths[r] = w;
      maxRowWidth = Math.max(maxRowWidth, w);
    }

    const centerX = Math.max(420, 70 + maxRowWidth / 2);
    const pos = Object.create(null);
    let curY = 64;

    for (let rIdx = 0; rIdx < sortedRanks.length; rIdx += 1) {
      const r = sortedRanks[rIdx];
      const row = rows.get(r);

      if (rIdx > 0) {
        const prevRow = rows.get(sortedRanks[rIdx - 1]);
        const prevAnc = new Set(prevRow.flatMap(ancestorChain));
        const curAnc = new Set(row.flatMap(ancestorChain));
        let opened = 0;
        let closed = 0;
        for (const a of curAnc) if (!prevAnc.has(a)) opened += 1;
        for (const a of prevAnc) if (!curAnc.has(a)) closed += 1;
        curY += Y_GAP + opened * 38 + closed * 20;
      }

      let curX = centerX - rowWidths[r] / 2;
      for (let i = 0; i < row.length; i += 1) {
        const id = row[i];
        const sz = cardSize(BLOCK_MAP[id]);
        const y = curY + (rowHeights[r] - sz.h) / 2;
        pos[id] = { x: curX, y, w: sz.w, h: sz.h, isMerge: sz.isMerge, isInline: sz.isInline, rank: r };
        if (i + 1 < row.length) {
          const curP = BLOCK_MAP[id].parent_id;
          const nxtP = BLOCK_MAP[row[i + 1]].parent_id;
          curX += sz.w + X_GAP + (curP !== nxtP ? 28 : 0);
        }
      }
      curY += rowHeights[r];
    }

    // Compute compound container rects bottom-up
    const containerRects = Object.create(null);
    const orderedContainers = [...containers].sort((a, b) => (b.depth || 0) - (a.depth || 0));
    for (const cont of orderedContainers) {
      let minX = Infinity;
      let minY = Infinity;
      let maxX = -Infinity;
      let maxY = -Infinity;
      for (const cid of cont.children_ids || []) {
        const r = pos[cid] || containerRects[cid];
        if (!r) continue;
        minX = Math.min(minX, r.x);
        minY = Math.min(minY, r.y);
        maxX = Math.max(maxX, r.x + r.w);
        maxY = Math.max(maxY, r.y + r.h);
      }
      if (Number.isFinite(minX)) {
        containerRects[cont.id] = {
          x: minX - 24,
          y: minY - 40,
          w: maxX - minX + 48,
          h: maxY - minY + 60,
        };
      }
    }
    state.renderedPositions = { ...pos, ...containerRects };

    const allRects = Object.values(state.renderedPositions);
    const bMinX = allRects.length ? Math.min(...allRects.map((r) => r.x)) : 0;
    const bMinY = allRects.length ? Math.min(...allRects.map((r) => r.y)) : 0;
    const bMaxX = allRects.length ? Math.max(...allRects.map((r) => r.x + r.w)) : 500;
    const bMaxY = allRects.length ? Math.max(...allRects.map((r) => r.y + r.h)) : 500;
    state.graphBounds = {
      minX: bMinX - 44,
      minY: bMinY - 24,
      maxX: bMaxX + 56,
      maxY: bMaxY + 32,
    };

    // Scales for Ink color modes
    const snap = getActiveSnapshot();
    const base = getBaselineSnapshot();
    let maxAct = 0;
    let maxGrad = 0;
    let maxDelta = 0;
    for (const blk of cards) {
      const m = blockMetric(blk.id, snap);
      if (m) {
        if (m.actL2 != null) maxAct = Math.max(maxAct, m.actL2);
        if (m.gradL2 != null) maxGrad = Math.max(maxGrad, m.gradL2);
      }
      const d = blockParamDelta(blk.id, base, snap);
      if (d != null) maxDelta = Math.max(maxDelta, d);
    }
    const scales = { maxAct, maxGrad, maxDelta };

    const lineage = computeLineageSets(state.selectedId, cards, edges);
    const activeMatchId =
      state.searchIndex >= 0 && state.searchIndex < state.searchMatches.length
        ? state.searchMatches[state.searchIndex]
        : null;
    const matchSet = new Set(state.searchMatches);
    const hasSearch = state.searchQuery.trim().length > 0;
    const parts = [renderPlateOrnaments(bMinX, bMinY, bMaxX, bMaxY)];

    const isBackward = state.flowMode === "backward";
    const backBanner = document.getElementById("backward-banner");
    if (backBanner) backBanner.hidden = !isBackward;

    // 1. Containers (shallow to deep): left architectural margin bracket + open header rule
    const shallowContainers = [...containers].sort((a, b) => (a.depth || 0) - (b.depth || 0));
    for (const cont of shallowContainers) {
      const r = containerRects[cont.id];
      if (!r) continue;
      const isSel = state.selectedId === cont.id ? "selected" : "";
      const tickW = 14;
      const titleLabel = `${cont.name} \u00b7 ${cont.label}`;
      const subCount = (cont.children_ids || []).length;
      const bracketD =
        `M ${r.x + tickW} ${r.y} L ${r.x} ${r.y} L ${r.x} ${r.y + r.h} L ${r.x + tickW} ${r.y + r.h}`;
      parts.push(
        `<g class="container-group" data-id="${esc(cont.id)}">` +
          `<rect class="container-wash" x="${r.x}" y="${r.y}" width="${r.w}" height="${r.h}" />` +
          `<line class="container-rule" x1="${r.x}" y1="${r.y + 24}" x2="${r.x + r.w}" y2="${r.y + 24}" />` +
          `<path class="container-margin-bracket ${isSel}" d="${bracketD}" />` +
          `<rect class="container-header-hit" x="${r.x}" y="${r.y}" width="${r.w}" height="26" data-id="${esc(cont.id)}" />` +
          `<text class="compound-title ${isSel}" x="${r.x + 12}" y="${r.y + 17}" data-id="${esc(cont.id)}">${esc(titleLabel)}</text>` +
          `<text class="compound-sub-count" x="${r.x + r.w - 36}" y="${r.y + 16}" text-anchor="end">${subCount} ops</text>` +
          `<rect class="node-toggle-bg" x="${r.x + r.w - 28}" y="${r.y + 2}" width="22" height="19" rx="3" data-toggle="${esc(cont.id)}" />` +
          `<text class="node-toggle-txt" x="${r.x + r.w - 17}" y="${r.y + 15}" text-anchor="middle">-</text>` +
        `</g>`
      );
    }

    // 2. Vertical & Side-Lane Skip Edges (Forward Bottom -> Top OR Backward Top -> Bottom reverse)
    let skipLaneCount = 0;
    for (const e of edges) {
      const a = pos[e.source];
      const b = pos[e.target];
      if (!a || !b) continue;
      const isDirect = state.selectedId && (e.source === state.selectedId || e.target === state.selectedId);
      const inLineage = !lineage || (lineage.nodes.has(e.source) && lineage.nodes.has(e.target));
      const cls =
        `edge-path ${isBackward && e.kind !== "optimization" ? "backward-flow" : ""} ` +
        `${isDirect ? "highlighted" : ""} ` +
        `${!inLineage ? "lineage-muted" : ""} ${e.kind === "optimization" ? "optimization" : ""}`;

      const rankGap = (b.rank || 0) - (a.rank || 0);
      let pathD = "";
      let mx = 0;
      let my = 0;

      if (rankGap > 1) {
        let maxBypassX = Math.max(a.x + a.w, b.x + b.w);
        for (const c of cards) {
          const cr = pos[c.id];
          if (cr && cr.rank >= a.rank && cr.rank <= b.rank) {
            maxBypassX = Math.max(maxBypassX, cr.x + cr.w);
          }
        }
        const laneX = maxBypassX + 26 + (skipLaneCount % 4) * 18;
        skipLaneCount += 1;
        const ax = a.x + a.w;
        const ay = a.y + a.h / 2;
        const bx = b.x + b.w;
        const by = b.y + b.h / 2;
        if (isBackward && e.kind !== "optimization") {
          pathD = `M ${bx} ${by} C ${laneX} ${by}, ${laneX} ${by}, ${laneX} ${(ay + by) / 2} S ${laneX} ${ay}, ${ax} ${ay}`;
        } else {
          pathD = `M ${ax} ${ay} C ${laneX} ${ay}, ${laneX} ${ay}, ${laneX} ${(ay + by) / 2} S ${laneX} ${by}, ${bx} ${by}`;
        }
        mx = laneX;
        my = (ay + by) / 2;
      } else if (b.rank <= a.rank) {
        const ax = a.x + a.w;
        const ay = a.y + a.h / 2;
        const bx = b.x;
        const by = b.y + b.h / 2;
        if (isBackward && e.kind !== "optimization") {
          const dx = Math.max(28, Math.abs(ax - bx) * 0.45);
          pathD = `M ${bx} ${by} C ${bx - dx} ${by}, ${ax + dx} ${ay}, ${ax} ${ay}`;
        } else {
          const dx = Math.max(28, Math.abs(bx - ax) * 0.45);
          pathD = `M ${ax} ${ay} C ${ax + dx} ${ay}, ${bx - dx} ${by}, ${bx} ${by}`;
        }
        mx = (ax + bx) / 2;
        my = (ay + by) / 2 - 8;
      } else {
        const ax = a.x + a.w / 2;
        const ay = a.y + a.h;
        const bx = b.x + b.w / 2;
        const by = b.y;
        const dy = Math.max(24, Math.abs(by - ay) * 0.46);
        if (isBackward && e.kind !== "optimization") {
          pathD = `M ${bx} ${by} C ${bx} ${by - dy}, ${ax} ${ay + dy}, ${ax} ${ay}`;
        } else {
          pathD = `M ${ax} ${ay} C ${ax} ${ay + dy}, ${bx} ${by - dy}, ${bx} ${by}`;
        }
        mx = (ax + bx) / 2;
        my = (ay + by) / 2;
      }

      const rawLbl = e.label || formatShape(e.tensor ? [e.tensor] : []);
      const lbl = rawLbl && isBackward && e.kind !== "optimization" && isDirect ? `\u2207 ${rawLbl}` : rawLbl;
      let lblSvg = "";
      if (lbl && state.zoom >= 0.52) {
        const lw = Math.min(126, lbl.length * 6.0 + 10);
        lblSvg =
          `<rect class="edge-label-bg" x="${mx - lw / 2}" y="${my - 9}" width="${lw}" height="13" rx="1" />` +
          `<text class="edge-label" x="${mx}" y="${my + 1}" text-anchor="middle">${esc(lbl)}</text>`;
      }
      const markerId = isBackward && e.kind !== "optimization" ? "arrow-grad" : "arrow-data";
      parts.push(`<g><path class="${cls}" d="${pathD}" marker-end="url(#${markerId})" />${lblSvg}</g>`);
    }

    // 3. Frameless Monochrome Architectural Nodes
    const useHeatColor = state.colorMode !== "role";
    for (const blk of cards) {
      const r = pos[blk.id];
      if (!r) continue;
      const isSelBool = state.selectedId === blk.id || activeMatchId === blk.id;
      const isSel = isSelBool ? "selected" : "";
      const dimmed = hasSearch && !matchSet.has(blk.id) ? "dimmed" : "";
      const lineageCls = !hasSearch && lineage && !lineage.nodes.has(blk.id) ? "lineage-muted" : "";
      const clsStr = `node-card ${isSel} ${dimmed} ${lineageCls}`;

      const heatTint = useHeatColor ? resolveNodeStroke(blk, scales) : null;
      const inkAccent = isSelBool ? "var(--accent)" : (heatTint || "var(--border-strong)");
      // Role / heat indicator dot (7px). Replaces the former vertical left spine bar.
      const dotTint = heatTint || roleVar(blk.role);
      const dotStyle = !isSelBool ? `style="fill:${dotTint}"` : "";
      const roleDot = (dx, dy) =>
        `<circle class="node-role-dot" cx="${dx}" cy="${dy}" r="3.5" ${dotStyle} />`;

      if (r.isMerge) {
        const cx = r.x + r.w / 2;
        const cy = r.y + r.h / 2;
        const rad = r.w / 2 - 3;
        parts.push(
          `<g class="${clsStr}" data-id="${esc(blk.id)}">` +
            `<circle class="medallion-circle merge-disc" cx="${cx}" cy="${cy}" r="${rad}" />` +
            `<text class="merge-symbol" x="${cx}" y="${cy + 7}" text-anchor="middle">${mergeSymbolText(blk)}</text>` +
            (heatTint ? roleDot(cx + rad * 0.72, cy - rad * 0.72) : "") +
            `<text class="node-sub" x="${cx - rad - 7}" y="${cy + 3}" text-anchor="end">${esc(blk.label)}</text>` +
          `</g>`
        );
        continue;
      }

      const shapeStr = formatShape(blk.outputs && blk.outputs.length ? blk.outputs : blk.inputs);
      const hasChildren = blk.children_ids && blk.children_ids.length > 0;
      const shortPath = blk.qualified_name.length > 30 ? "\u2026" + blk.qualified_name.slice(-29) : blk.qualified_name;
      const titleText = blk.label.length > 23 ? blk.label.slice(0, 22) + "\u2026" : blk.label;
      const eqRaw = inlineNodeMath(blk, isBackward);
      const eqText = eqRaw.length > 32 ? eqRaw.slice(0, 31) + "\u2026" : eqRaw;
      const paramTotal = (blk.parameters || []).reduce(
        (acc, p) => acc + (p.kind === "parameter" ? (p.numel || 0) : 0),
        0
      );
      const bm = snap ? blockMetric(blk.id, snap) : null;
      const gradStamp = isBackward && bm && bm.gradL2 != null ? `|\u2207| ${fmtNum(bm.gradL2, 3)}` : "";
      const rightMeta = gradStamp || (paramTotal > 0 ? `${paramTotal.toLocaleString()}p` : "");

      // Silhouette A: Flat Circular Medallion for Activations (single solid disc, no rings/rules)
      if (blk.role === "activation" && !hasChildren) {
        const cx = r.x + 28;
        const cy = r.y + r.h / 2;
        const rad = 23;
        parts.push(
          `<g class="${clsStr}" data-id="${esc(blk.id)}">` +
            `<rect fill="transparent" x="${r.x}" y="${r.y}" width="${r.w}" height="${r.h}" />` +
            `<circle class="medallion-circle" cx="${cx}" cy="${cy}" r="${rad}" />` +
            activationGlyphSvg(blk, cx - 17, cy - 11) +
            roleDot(r.x + r.w - 10, cy - 14) +
            `<text class="node-title" x="${r.x + 58}" y="${cy - 10}">${esc(titleText)}</text>` +
            `<text class="node-eq-preview ${isBackward ? "grad-eq" : ""}" x="${r.x + 58}" y="${cy + 12}">${esc(eqText)}</text>` +
            `<text class="node-shape" x="${r.x + 58}" y="${Math.min(cy + 27, r.y + r.h - 7)}">${esc(shapeStr || blk.qualified_name)}</text>` +
          `</g>`
        );
        continue;
      }

      // Silhouette B: Flat Terminal Plate for Input / Output / Loss / Optimizer
      if (["input", "output", "loss", "optimizer", "scheduler"].includes(blk.role) && !hasChildren) {
        const yShapeB = r.y + r.h - 9;
        parts.push(
          `<g class="${clsStr}" data-id="${esc(blk.id)}">` +
            `<rect class="node-plate node-plate--terminal" x="${r.x}" y="${r.y}" width="${r.w}" height="${r.h}" rx="3" />` +
            roleDot(r.x + r.w - 10, r.y + 12) +
            `<text class="node-title" x="${r.x + 12}" y="${r.y + 21}">${esc(titleText)}</text>` +
            `<text class="node-sub" x="${r.x + r.w - 20}" y="${r.y + 20}" text-anchor="end">${esc(blk.role)}</text>` +
            `<text class="node-eq-preview ${isBackward ? "grad-eq" : ""}" x="${r.x + 12}" y="${r.y + 42}">${esc(eqText)}</text>` +
            `<text class="node-shape" x="${r.x + 12}" y="${yShapeB}">${esc(shapeStr || shortPath)}</text>` +
            (rightMeta ? `<text class="node-meta-stamp" x="${r.x + r.w - 10}" y="${yShapeB}" text-anchor="end">${esc(rightMeta)}</text>` : "") +
          `</g>`
        );
        continue;
      }

      // Silhouette C: Compact Inline Op (OP_H = 58) on a solid inline plate.
      // Text baselines y+19 / y+36 / y+h-7 keep the shape label (e.g. "1 x 6" for Attr (pos_ids)) inside the box.
      if (r.isInline) {
        const yShapeC = r.y + r.h - 7;
        parts.push(
          `<g class="${clsStr}" data-id="${esc(blk.id)}">` +
            `<rect class="node-plate node-plate--inline" x="${r.x}" y="${r.y}" width="${r.w}" height="${r.h}" rx="3" />` +
            `<circle class="plumbing-dot" cx="${r.x + 11}" cy="${r.y + 15}" r="3.5" ${dotStyle} />` +
            `<text class="node-title" x="${r.x + 21}" y="${r.y + 19}">${esc(titleText)}</text>` +
            `<text class="node-eq-preview ${isBackward ? "grad-eq" : ""}" x="${r.x + 21}" y="${r.y + 36}">${esc(eqText)}</text>` +
            `<text class="node-shape" x="${r.x + 21}" y="${yShapeC}">${esc(shapeStr || shortPath)}</text>` +
          `</g>`
        );
        continue;
      }

      // Silhouette D: Flat Specimen Plate (Learnable / Attention / Norm / Collapsed Composite).
      // No rules, no vertical spine: role/heat is shown as a 7px dot. Bottom lines are anchored to r.h.
      const foldSize = 15;
      const yShape = r.y + r.h - 9;
      const showPath = r.h >= 72;
      const yEq = showPath ? r.y + 53 : r.y + 36;
      const stackMarkup = hasChildren
        ? `<rect class="node-plate-stack" x="${r.x + 4}" y="${r.y + 4}" width="${r.w}" height="${r.h}" rx="3" />`
        : "";
      const foldMarkup = hasChildren
        ? `<polygon class="folio-fold" points="${r.x + r.w - foldSize},${r.y} ${r.x + r.w},${r.y + foldSize} ${r.x + r.w - foldSize},${r.y + foldSize}" />` +
          `<rect class="node-toggle-bg" x="${r.x + r.w - 38}" y="${r.y + 6}" width="20" height="18" rx="3" data-toggle="${esc(blk.id)}" />` +
          `<text class="node-toggle-txt" x="${r.x + r.w - 28}" y="${r.y + 19}" text-anchor="middle">+</text>`
        : "";
      const dotX = hasChildren ? r.x + r.w - 48 : r.x + r.w - 12;

      parts.push(
        `<g class="${clsStr}" data-id="${esc(blk.id)}">` +
          stackMarkup +
          `<rect class="node-plate" x="${r.x}" y="${r.y}" width="${r.w}" height="${r.h}" rx="3" />` +
          foldMarkup +
          roleDot(dotX, r.y + 13) +
          `<text class="node-title" x="${r.x + 12}" y="${r.y + 20}">${esc(titleText)}</text>` +
          (showPath ? `<text class="node-sub" x="${r.x + 12}" y="${r.y + 36}">${esc(shortPath)}</text>` : "") +
          `<text class="node-eq-preview ${isBackward ? "grad-eq" : ""}" x="${r.x + 12}" y="${yEq}">${esc(eqText)}</text>` +
          `<text class="node-shape" x="${r.x + 12}" y="${yShape}">${esc(shapeStr || blk.role)}</text>` +
          (rightMeta
            ? `<text class="node-meta-stamp" x="${r.x + r.w - 9}" y="${yShape}" text-anchor="end" ${inkAccent && !isSelBool ? `fill="${inkAccent}"` : ""}>${esc(rightMeta)}</text>`
            : "") +
        `</g>`
      );
    }

    viewport.innerHTML = parts.join("");
    applyTransform();
    renderBreadcrumbs();
    renderLegend(scales);
    renderOutlineTree();
    updateDepthBadge();
    updateWalkthroughReadout(cards, pos);
  }

  function applyTransform() {
    const viewport = document.getElementById("graph-viewport");
    if (viewport) {
      viewport.setAttribute("transform", `translate(${state.panX}, ${state.panY}) scale(${state.zoom})`);
    }
  }

  function fitReadable() {
    const svg = document.getElementById("graph-svg");
    if (!svg) return;
    const svgRect = svg.getBoundingClientRect();
    if (!svgRect.width || !svgRect.height) return;
    const b = state.graphBounds;
    const contentW = Math.max(240, b.maxX - b.minX);
    const scale = Math.min(1.02, Math.max(0.45, (svgRect.width - 28) / contentW));
    state.zoom = scale;
    const centerGraphX = (b.minX + b.maxX) / 2;
    const centeredPanX = svgRect.width / 2 - centerGraphX * scale;
    state.panX = Math.max(16 - b.minX * scale, centeredPanX);
    state.panY = 44 - b.minY * scale;
    applyTransform();
  }

  function fitAll() {
    const svg = document.getElementById("graph-svg");
    if (!svg) return;
    const svgRect = svg.getBoundingClientRect();
    if (!svgRect.width || !svgRect.height) return;
    const b = state.graphBounds;
    const boxW = Math.max(120, b.maxX - b.minX + 60);
    const boxH = Math.max(120, b.maxY - b.minY + 60);
    const scale = Math.min(1.05, Math.max(0.18, Math.min(svgRect.width / boxW, svgRect.height / boxH)));
    state.zoom = scale;
    state.panX = (svgRect.width - boxW * scale) / 2 - b.minX * scale + 30 * scale;
    state.panY = (svgRect.height - boxH * scale) / 2 - b.minY * scale + 30 * scale;
    applyTransform();
  }

  function centerOnBlock(blockId) {
    const svg = document.getElementById("graph-svg");
    const r = state.renderedPositions[blockId];
    if (!svg || !r) return;
    const svgRect = svg.getBoundingClientRect();
    if (!svgRect.width || !svgRect.height) return;
    if (state.zoom < 0.7) state.zoom = 0.9;
    const cx = r.x + r.w / 2;
    const cy = r.y + r.h / 2;
    state.panX = svgRect.width / 2 - cx * state.zoom;
    state.panY = svgRect.height / 2 - cy * state.zoom;
    applyTransform();
  }

  function navigateToBlock(blockId) {
    const blk = BLOCK_MAP[blockId];
    if (!blk) return;
    // Expand all ancestors so the target block is visible on the canvas
    let cur = blk.parent_id ? BLOCK_MAP[blk.parent_id] : null;
    const seen = new Set();
    while (cur && !seen.has(cur.id)) {
      seen.add(cur.id);
      state.expandedIds.add(cur.id);
      cur = cur.parent_id ? BLOCK_MAP[cur.parent_id] : null;
    }
    if (state.focusRootId && state.focusRootId !== blockId) {
      const focusAncestors = new Set();
      let p = blk;
      while (p) {
        focusAncestors.add(p.id);
        p = p.parent_id ? BLOCK_MAP[p.parent_id] : null;
      }
      if (!focusAncestors.has(state.focusRootId)) state.focusRootId = null;
    }
    state.selectedId = blockId;
    renderAll();
    centerOnBlock(blockId);
  }

  function toggleBlockWithAnchor(tid) {
    const before = state.renderedPositions[tid];
    const screenCx = before ? (before.x + before.w / 2) * state.zoom + state.panX : null;
    const screenY = before ? before.y * state.zoom + state.panY : null;

    if (state.expandedIds.has(tid)) state.expandedIds.delete(tid);
    else state.expandedIds.add(tid);
    state.selectedId = tid;
    renderAll();

    const after = state.renderedPositions[tid];
    if (before && after && screenCx !== null && screenY !== null) {
      const afterCx = (after.x + after.w / 2) * state.zoom + state.panX;
      state.panX += screenCx - afterCx;
      state.panY += screenY - (after.y * state.zoom + state.panY);
      const svg = document.getElementById("graph-svg");
      const svgRect = svg ? svg.getBoundingClientRect() : null;
      const b = state.graphBounds;
      if (svgRect && svgRect.width && (b.maxX - b.minX) * state.zoom <= svgRect.width - 16) {
        const minAllowedPan = 16 - b.minX * state.zoom;
        const maxAllowedPan = svgRect.width - 16 - b.maxX * state.zoom;
        if (minAllowedPan <= maxAllowedPan) {
          state.panX = Math.max(minAllowedPan, Math.min(maxAllowedPan, state.panX));
        } else {
          state.panX = Math.max(minAllowedPan, state.panX);
        }
      }
      applyTransform();
    }
  }

  function renderOutlineTree() {
    const el = document.getElementById("outline-tree");
    if (!el) return;
    const matchSet = new Set(state.searchMatches);
    const activeMatchId =
      state.searchIndex >= 0 && state.searchIndex < state.searchMatches.length
        ? state.searchMatches[state.searchIndex]
        : null;

    const topNodes = GRAPH.blocks.filter((b) => b.parent_id == null);
    const lines = [];

    function walk(blk, indent) {
      const hasChildren = blk.children_ids && blk.children_ids.length > 0;
      const isCollapsedInTree = state.outlineCollapsed.has(blk.id);
      const isSel = state.selectedId === blk.id || activeMatchId === blk.id;
      const isHit = matchSet.has(blk.id);
      const caret = hasChildren ? (isCollapsedInTree ? "\u25b8" : "\u25be") : "\u00b7";
      const pad = 8 + indent * 12;
      lines.push(
        `<div class="outline-row ${isSel ? "selected" : ""} ${isHit ? "search-hit" : ""}" ` +
          `style="padding-left:${pad}px" data-outline-id="${esc(blk.id)}">` +
          `<span class="outline-caret" ${hasChildren ? `data-outline-toggle="${esc(blk.id)}"` : ""}>${caret}</span>` +
          `<span class="outline-dot" style="background:${roleVar(blk.role)}"></span>` +
          `<span class="outline-name" title="${esc(blk.qualified_name)}">${esc(blk.name)}</span>` +
          `<span class="outline-kind">${esc(blk.label)}</span>` +
        `</div>`
      );
      if (hasChildren && !isCollapsedInTree) {
        for (const cid of blk.children_ids) {
          if (BLOCK_MAP[cid]) walk(BLOCK_MAP[cid], indent + 1);
        }
      }
    }

    for (const top of topNodes) walk(top, 0);
    el.innerHTML = lines.join("");
  }

  function renderBreadcrumbs() {
    const el = document.getElementById("breadcrumbs");
    if (!el) return;
    const items = [`<button class="crumb-btn" data-focus="">All Plates</button>`];
    const focusId = state.focusRootId || GRAPH.root_id;
    const chain = [];
    let cur = BLOCK_MAP[focusId];
    const seen = new Set();
    while (cur && !seen.has(cur.id)) {
      seen.add(cur.id);
      chain.unshift(cur);
      cur = cur.parent_id ? BLOCK_MAP[cur.parent_id] : null;
    }
    for (const blk of chain) {
      items.push(`<span class="muted">/</span><button class="crumb-btn" data-focus="${esc(blk.id)}">${esc(blk.name)}</button>`);
    }
    el.innerHTML = items.join("");
  }

  function getOrderedWalkthroughIds() {
    const { cards } = computeProjectedGraph();
    const pos = state.renderedPositions || {};
    const ordered = [...cards].sort((a, b) => {
      const pa = pos[a.id] || { y: 0, x: 0 };
      const pb = pos[b.id] || { y: 0, x: 0 };
      if (Math.abs(pa.y - pb.y) > 4) return pa.y - pb.y;
      return pa.x - pb.x;
    });
    if (state.flowMode === "backward") ordered.reverse();
    return ordered.map((b) => b.id);
  }

  function updateWalkthroughReadout(cards, pos) {
    const el = document.getElementById("step-readout");
    if (!el) return;
    const ordered = [...(cards || [])].sort((a, b) => {
      const pa = (pos && pos[a.id]) || { y: 0, x: 0 };
      const pb = (pos && pos[b.id]) || { y: 0, x: 0 };
      if (Math.abs(pa.y - pb.y) > 4) return pa.y - pb.y;
      return pa.x - pb.x;
    });
    if (state.flowMode === "backward") ordered.reverse();
    const n = ordered.length;
    const idx = ordered.findIndex((b) => b.id === state.selectedId);
    el.textContent = idx >= 0 ? `Step ${idx + 1}/${n}` : `Step \u2014/${n}`;
  }

  function stepWalkthrough(delta) {
    const ids = getOrderedWalkthroughIds();
    if (!ids.length) return;
    const curIdx = ids.indexOf(state.selectedId);
    let nextIdx;
    if (curIdx < 0) nextIdx = delta >= 0 ? 0 : ids.length - 1;
    else nextIdx = (curIdx + delta + ids.length) % ids.length;
    const nextId = ids[nextIdx];
    state.selectedId = nextId;
    renderAll();
    centerOnBlock(nextId);
  }

  function renderLegend(scales) {
    const el = document.getElementById("graph-legend");
    if (!el) return;
    const absNote =
      state.abstraction === "math" && state.foldedCount > 0
        ? ` <span class="legend-item muted mono">&middot; ${state.foldedCount} folded</span>`
        : "";
    if (state.colorMode === "role") {
      el.innerHTML =
        `<span class="legend-item"><span class="legend-glyph legend-glyph--plate"></span> Learnable</span>` +
        `<span class="legend-item"><span class="legend-glyph legend-glyph--disc"></span> Activation</span>` +
        `<span class="legend-item"><span class="legend-glyph legend-glyph--terminal"></span> Terminal</span>` +
        `<span class="legend-item"><span class="legend-glyph legend-glyph--fold"></span> Composite Fold</span>` +
        `<span class="legend-item"><span class="legend-glyph legend-glyph--accent"></span> Active / &nabla;L</span>` +
        absNote;
    } else {
      const maxVal =
        state.colorMode === "activation"
          ? scales.maxAct
          : state.colorMode === "gradient"
            ? scales.maxGrad
            : scales.maxDelta;
      const rampGrad = `linear-gradient(90deg, ${heatColor(0)}, ${heatColor(0.5)}, ${heatColor(1)})`;
      el.innerHTML =
        `<span class="legend-item">Ink: <strong>${esc(state.colorMode)}</strong></span>` +
        `<span class="legend-item mono">0 <span class="ink-ramp" style="background:${rampGrad}"></span> ${fmtNum(maxVal, 3)}</span>` +
        absNote;
    }
  }

  function buildHistogramSvg(tSnap) {
    const counts = tSnap.histogram_counts || [];
    const st = tSnap.stats || {};
    if (!counts.length) return "";
    const maxC = Math.max(1, ...counts);
    const w = 240;
    const h = 48;
    const bw = w / counts.length;
    const bars = counts
      .map((c, idx) => {
        const bh = Math.max(1.5, (c / maxC) * (h - 10));
        return (
          `<rect x="${(idx * bw).toFixed(1)}" y="${(h - 6 - bh).toFixed(1)}" ` +
          `width="${Math.max(1, bw - 1).toFixed(1)}" height="${bh.toFixed(1)}" fill="var(--accent)" opacity="0.82" />`
        );
      })
      .join("");
    let meanLine = "";
    if (st.min != null && st.max != null && st.mean != null && st.max > st.min) {
      const mx = ((st.mean - st.min) / (st.max - st.min)) * w;
      meanLine = `<line x1="${mx.toFixed(1)}" y1="2" x2="${mx.toFixed(1)}" y2="${h - 6}" stroke="var(--text)" stroke-width="1.2" stroke-dasharray="3 2" />`;
    }
    return (
      `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" style="display:block;margin-top:6px;">` +
      `<line x1="0" y1="${h - 6}" x2="${w}" y2="${h - 6}" stroke="var(--border-strong)" stroke-width="0.9" />` +
      `${bars}${meanLine}</svg>` +
      `<div class="mono small muted" style="display:flex;justify-content:space-between;width:${w}px;">` +
      `<span>${fmtNum(st.min, 3)}</span><span>\u03bc=${fmtNum(st.mean, 3)}</span><span>${fmtNum(st.max, 3)}</span></div>`
    );
  }

  function buildPreviewTable(tensorSnap) {
    if (!tensorSnap || tensorSnap.preview == null) return "";
    const p = tensorSnap.preview;
    let rows = [];
    if (Array.isArray(p) && p.length && Array.isArray(p[0])) {
      rows = p.slice(0, 6).map((row) => row.slice(0, 6));
    } else if (Array.isArray(p)) {
      rows = [p.slice(0, 8)];
    } else {
      rows = [[p]];
    }
    const flatNums = rows.flat().map(Number).filter(Number.isFinite);
    const maxAbs = Math.max(1e-9, ...flatNums.map((v) => Math.abs(v)));
    const shownShape = `${rows.length}\u00d7${rows[0] ? rows[0].length : 0}`;
    const fullShape = ((tensorSnap.stats || {}).shape || []).join("\u00d7");
    const label = tensorSnap.is_exact_preview
      ? "Exact values"
      : `Preview slice (${shownShape} of ${fullShape})`;
    const body = rows
      .map(
        (row) =>
          `<tr>${row
            .map((v) => {
              const num = Number(v);
              const mag = Math.min(0.28, (Math.abs(num) / maxAbs) * 0.28);
              const bg =
                num >= 0
                  ? `color-mix(in srgb, var(--positive) ${Math.round(mag * 100)}%, transparent)`
                  : `color-mix(in srgb, var(--negative) ${Math.round(mag * 100)}%, transparent)`;
              return `<td style="background:${bg}">${fmtNum(num, 4)}</td>`;
            })
            .join("")}</tr>`
      )
      .join("");
    return `<div class="annotation-note" style="margin-top:6px;">${esc(label)}</div><div class="matrix-preview"><table><tbody>${body}</tbody></table></div>`;
  }

  function renderTensorSnapCard(title, tSnap) {
    const st = tSnap.stats || {};
    return `
      <div class="monograph-section">
        <h3>${esc(title)} \u00b7 ${(st.shape || []).join(" \u00d7 ")} (${esc(st.dtype || "")})</h3>
        <table class="kv-table">
          <tbody>
            <tr><th>Min / Max</th><td class="mono">${fmtNum(st.min)} / ${fmtNum(st.max)}</td></tr>
            <tr><th>Mean / Std</th><td class="mono">${fmtNum(st.mean)} / ${fmtNum(st.std)}</td></tr>
            <tr><th>L2 Norm / Zeros</th><td class="mono">${fmtNum(st.l2_norm)} / ${st.zero_fraction != null ? (st.zero_fraction * 100).toFixed(1) + "%" : "\u2014"}</td></tr>
          </tbody>
        </table>
        ${buildHistogramSvg(tSnap)}
        ${buildPreviewTable(tSnap)}
      </div>`;
  }

  function renderSparklineSvg(series) {
    const valid = series.filter((pt) => pt.val != null && Number.isFinite(pt.val));
    if (!valid.length) return "";
    const w = 180;
    const h = 40;
    const padX = 8;
    const padY = 7;
    const vals = valid.map((p) => p.val);
    const minV = Math.min(...vals);
    const maxV = Math.max(...vals);
    const span = maxV - minV || 1e-6;
    const coords = series.map((pt, idx) => {
      const x = series.length === 1 ? w / 2 : padX + (idx / (series.length - 1)) * (w - padX * 2);
      const y =
        pt.val == null || !Number.isFinite(pt.val)
          ? null
          : h - padY - ((pt.val - minV) / span) * (h - padY * 2);
      return { ...pt, x, y };
    });
    const linePts = coords.filter((c) => c.y != null).map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
    const dots = coords
      .filter((c) => c.y != null)
      .map((c) => {
        const active = c.id === state.activeSnapshotId;
        return (
          `<circle class="spark-dot" cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="${active ? 4.4 : 3}" ` +
          `fill="${active ? "var(--accent)" : "var(--surface)"}" stroke="${active ? "var(--accent)" : "var(--border-strong)"}" ` +
          `stroke-width="${active ? 2 : 1.3}" data-snap-pick="${esc(c.id)}">` +
          `<title>${esc(c.tag)}: ${fmtNum(c.val, 5)} (click to switch snapshot)</title></circle>`
        );
      })
      .join("");
    return (
      `<svg class="sparkline-svg" viewBox="0 0 ${w} ${h}">` +
        `<polyline fill="none" stroke="var(--border-strong)" stroke-width="1.35" points="${linePts}" />` +
        dots +
      `</svg>`
    );
  }

  function renderTrajectorySparklines(blk) {
    if (SNAPSHOTS.length < 2) return "";
    const cards = [];

    const lossSeries = SNAPSHOTS.map((s) => ({ id: s.id, tag: s.tag, val: s.loss }));
    if (lossSeries.some((p) => p.val != null)) {
      const cur = lossSeries.find((p) => p.id === state.activeSnapshotId);
      cards.push({ title: "Training Loss", series: lossSeries, curVal: cur ? cur.val : null });
    }

    const paramSeries = SNAPSHOTS.map((s) => {
      const bs = s.blocks && s.blocks[blk.id];
      if (!bs || !bs.parameters) return { id: s.id, tag: s.tag, val: null };
      let sq = 0;
      let has = false;
      for (const ps of Object.values(bs.parameters)) {
        if (ps && ps.stats && ps.stats.l2_norm != null) {
          sq += ps.stats.l2_norm * ps.stats.l2_norm;
          has = true;
        }
      }
      return { id: s.id, tag: s.tag, val: has ? Math.sqrt(sq) : null };
    });
    if (paramSeries.some((p) => p.val != null)) {
      const cur = paramSeries.find((p) => p.id === state.activeSnapshotId);
      cards.push({ title: "Param L2", series: paramSeries, curVal: cur ? cur.val : null });
    }

    const actSeries = SNAPSHOTS.map((s) => {
      const m = blockMetric(blk.id, s);
      return { id: s.id, tag: s.tag, val: m ? m.actL2 : null };
    });
    if (actSeries.some((p) => p.val != null)) {
      const cur = actSeries.find((p) => p.id === state.activeSnapshotId);
      cards.push({ title: "Activation L2", series: actSeries, curVal: cur ? cur.val : null });
    }

    const gradSeries = SNAPSHOTS.map((s) => {
      const m = blockMetric(blk.id, s);
      return { id: s.id, tag: s.tag, val: m ? m.gradL2 : null };
    });
    if (gradSeries.some((p) => p.val != null)) {
      const cur = gradSeries.find((p) => p.id === state.activeSnapshotId);
      cards.push({ title: "Gradient L2", series: gradSeries, curVal: cur ? cur.val : null });
    }

    if (!cards.length) return "";
    const firstTag = SNAPSHOTS[0].tag;
    const lastTag = SNAPSHOTS[SNAPSHOTS.length - 1].tag;
    const gridHtml = cards
      .map(
        (c) =>
          `<div class="sparkline-card">` +
            `<div class="sparkline-head"><span class="sparkline-label">${esc(c.title)}</span>` +
            `<span class="sparkline-cur">${fmtNum(c.curVal, 4)}</span></div>` +
            renderSparklineSvg(c.series) +
            `<div class="spark-labels"><span>${esc(firstTag)}</span><span>${esc(lastTag)}</span></div>` +
          `</div>`
      )
      .join("");
    return (
      `<div class="monograph-section">` +
        `<h3>Snapshot Trajectory (Click Point to Switch)</h3>` +
        `<div class="sparkline-grid">${gridHtml}</div>` +
      `</div>`
    );
  }

  function renderInspector() {
    const blk = BLOCK_MAP[state.selectedId] || BLOCK_MAP[GRAPH.root_id];
    if (!blk) return;

    const badges = document.getElementById("inspector-badges");
    const titleEl = document.getElementById("inspector-title");
    const pathEl = document.getElementById("inspector-path");
    const expandBtn = document.getElementById("inspector-expand-btn");
    const focusBtn = document.getElementById("inspector-focus-btn");
    const bodyEl = document.getElementById("inspector-body");

    const math = blk.math || {};
    const status = math.math_status || "generic";
    const metaParts = [blk.role, blk.kind && blk.kind !== blk.role ? blk.kind : null, `${status} math`].filter(Boolean);
    const snapNow = getActiveSnapshot();
    const blkFindings = snapNow && ANALYSIS.health_by_snapshot && ANALYSIS.health_by_snapshot[snapNow.id]
      ? ANALYSIS.health_by_snapshot[snapNow.id].filter((f) => f.block_id === blk.id)
      : [];
    const alertBadge = blkFindings.length
      ? ` <span class="health-pill ${blkFindings.some((f) => f.severity === "error") ? "error" : "warning"}">${blkFindings.length} alert${blkFindings.length > 1 ? "s" : ""}</span>`
      : "";
    const repGroup = REPEAT_BY_MEMBER[blk.id];
    const repBadge = repGroup ? ` <span class="health-pill">&times;${repGroup.count}</span>` : "";
    badges.innerHTML = `<span class="inspector-kicker">${esc(metaParts.join(" \u00b7 "))}</span>${repBadge}${alertBadge}`;
    titleEl.textContent = repGroup && state.foldRepeats ? `${blk.label} \u00d7 ${repGroup.count}` : blk.label;
    pathEl.textContent = `${blk.qualified_name} (depth ${blk.depth})`;

    const isComposite = blk.children_ids && blk.children_ids.length > 0;
    if (isComposite) {
      expandBtn.hidden = false;
      expandBtn.textContent = state.expandedIds.has(blk.id) ? "Collapse" : "Expand";
      focusBtn.hidden = false;
    } else {
      expandBtn.hidden = true;
      focusBtn.hidden = true;
    }

    const tab = state.inspectorTab;
    if (tab === "overview") {
      const glossaryRows = Object.entries(math.glossary || {})
        .map(([k, v]) => `<tr><td>${renderTex(k)}</td><td>${esc(v)}</td></tr>`)
        .join("");
      const paramRows = (blk.parameters || [])
        .map(
          (p) =>
            `<tr><td class="mono">${esc(p.name)}</td><td class="mono">${(p.shape || []).join(" \u00d7 ")} (${esc(p.dtype)})</td><td>${p.trainable ? "trainable" : p.kind}</td></tr>`
        )
        .join("");
      const backwardCallout =
        state.flowMode === "backward" && math.backward
          ? `<div class="monograph-section"><h3>Active Autograd Rule (&nabla;L)</h3>${wrapEquationHtml(math.backward, true)}</div>`
          : "";
      const repPickerHtml =
        repGroup && repGroup.member_ids && repGroup.member_ids.length > 1
          ? `<div class="monograph-section"><h3>Repeated Stack (&times;${repGroup.count})</h3><div class="repeat-picker">` +
            repGroup.member_ids
              .map((mid, idx) => {
                const activeCls = mid === blk.id ? " active" : "";
                return `<button type="button" class="btn small${activeCls}" data-jump-block="${esc(mid)}">Layer ${idx + 1}</button>`;
              })
              .join("") +
            `</div></div>`
          : "";
      const findingsHtml = blkFindings.length
        ? `<div class="monograph-section"><h3>Health Alerts</h3>` +
          blkFindings
            .map((f) => `<p class="annotation-note"><span class="health-pill ${esc(f.severity)}">${esc(f.kind)}</span> ${esc(f.message)}</p>`)
            .join("") +
          `</div>`
        : "";
      bodyEl.innerHTML = `
        ${repPickerHtml}
        ${findingsHtml}
        ${backwardCallout}
        <div class="monograph-section">
          <h3>Tensor Space Map</h3>
          ${wrapEquationHtml(math.domain_map, true)}
        </div>
        <div class="monograph-section">
          <h3>Symbolic Definition</h3>
          ${wrapEquationHtml(math.symbolic, true)}
        </div>
        ${glossaryRows ? `<div class="monograph-section"><h3>Notation Glossary</h3><table class="kv-table"><tbody>${glossaryRows}</tbody></table></div>` : ""}
        ${paramRows ? `<div class="monograph-section"><h3>Parameters &amp; Buffers</h3><table class="kv-table"><tbody>${paramRows}</tbody></table></div>` : ""}
      `;
    } else if (tab === "detailed") {
      const hpRows = Object.entries(math.hyperparameters || {})
        .map(([k, v]) => `<tr><th>${esc(k)}</th><td class="mono">${esc(JSON.stringify(v))}</td></tr>`)
        .join("");
      const notesHtml = (math.notes || []).map((n) => `<p class="annotation-note">${esc(n)}</p>`).join("");
      bodyEl.innerHTML = `
        <div class="monograph-section">
          <h3>Instantiated Equations</h3>
          ${wrapEquationHtml(math.instantiated, true)}
        </div>
        <div class="monograph-section">
          <h3>Backward / Jacobian Rule</h3>
          ${wrapEquationHtml(math.backward, true)}
        </div>
        ${hpRows ? `<div class="monograph-section"><h3>Effective Hyperparameters</h3><table class="kv-table"><tbody>${hpRows}</tbody></table></div>` : ""}
        ${notesHtml ? `<div class="monograph-section"><h3>Margin Notes</h3>${notesHtml}</div>` : ""}
      `;
    } else if (tab === "snapshot") {
      const snap = getActiveSnapshot();
      if (!snap) {
        bodyEl.innerHTML = `<div class="monograph-section"><p class="annotation-note">No numerical snapshots were captured for this corpus.</p></div>`;
        return;
      }
      const parts = [];
      const trajHtml = renderTrajectorySparklines(blk);
      if (trajHtml) parts.push(trajHtml);
      const bs = (snap.blocks && snap.blocks[blk.id]) || null;
      if (!bs) {
        const lossNote =
          blk.kind === "loss" && snap.loss != null
            ? `<p class="mono">Observed loss: ${fmtNum(snap.loss, 6)}</p>`
            : `<p class="annotation-note">No tensor readings recorded directly on this block in snapshot <strong>${esc(snap.tag)}</strong>.</p>`;
        parts.push(`<div class="monograph-section">${lossNote}</div>`);
        bodyEl.innerHTML = parts.join("");
        return;
      }
      if (state.compareMode) {
        const base = getBaselineSnapshot();
        const baseBs = base && base.blocks ? base.blocks[blk.id] : null;
        if (base) {
          const rows = [];
          if (blk.kind === "loss" && base.loss != null && snap.loss != null) {
            const dl = snap.loss - base.loss;
            const cls = dl <= 0 ? "delta-pos" : "delta-neg";
            rows.push(
              `<tr><td class="mono">loss</td><td class="mono">${fmtNum(base.loss, 5)}</td>` +
              `<td class="mono">${fmtNum(snap.loss, 5)}</td>` +
              `<td class="mono ${cls}">${dl >= 0 ? "+" : ""}${fmtNum(dl, 5)}</td></tr>`
            );
          }
          if (baseBs) {
            for (const [pName, pSnap] of Object.entries(bs.parameters || {})) {
              const bSnap = (baseBs.parameters || {})[pName];
              if (bSnap && pSnap.stats && bSnap.stats && pSnap.stats.l2_norm != null && bSnap.stats.l2_norm != null) {
                const delta = pSnap.stats.l2_norm - bSnap.stats.l2_norm;
                const relText =
                  Math.abs(bSnap.stats.l2_norm) < 1e-5
                    ? "from ~0"
                    : `${((delta / Math.abs(bSnap.stats.l2_norm)) * 100).toFixed(1)}%`;
                const cls = delta >= 0 ? "delta-pos" : "delta-neg";
                rows.push(
                  `<tr><td class="mono">${esc(pName)} L2</td><td class="mono">${fmtNum(bSnap.stats.l2_norm)}</td>` +
                  `<td class="mono">${fmtNum(pSnap.stats.l2_norm)}</td>` +
                  `<td class="mono ${cls}">${delta >= 0 ? "+" : ""}${fmtNum(delta)} (${relText})</td></tr>`
                );
              }
            }
            const outA = baseBs.outputs && baseBs.outputs[0] ? baseBs.outputs[0].stats : null;
            const outB = bs.outputs && bs.outputs[0] ? bs.outputs[0].stats : null;
            if (outA && outB && outA.l2_norm != null && outB.l2_norm != null) {
              const dAct = outB.l2_norm - outA.l2_norm;
              const dMean = (outB.mean || 0) - (outA.mean || 0);
              rows.push(
                `<tr><td class="mono">act L2</td><td class="mono">${fmtNum(outA.l2_norm)}</td>` +
                `<td class="mono">${fmtNum(outB.l2_norm)}</td>` +
                `<td class="mono">${dAct >= 0 ? "+" : ""}${fmtNum(dAct)}</td></tr>` +
                `<tr><td class="mono">act mean</td><td class="mono">${fmtNum(outA.mean)}</td>` +
                `<td class="mono">${fmtNum(outB.mean)}</td>` +
                `<td class="mono">${dMean >= 0 ? "+" : ""}${fmtNum(dMean)}</td></tr>`
              );
            }
            const mA = blockMetric(blk.id, base);
            const mB = blockMetric(blk.id, snap);
            if (mA && mB && (mA.gradL2 != null || mB.gradL2 != null)) {
              const ga = mA.gradL2 || 0;
              const gb = mB.gradL2 || 0;
              const dg = gb - ga;
              rows.push(
                `<tr><td class="mono">grad L2</td><td class="mono">${fmtNum(mA.gradL2)}</td>` +
                `<td class="mono">${fmtNum(mB.gradL2)}</td>` +
                `<td class="mono">${dg >= 0 ? "+" : ""}${fmtNum(dg)}</td></tr>`
              );
            }
          }
          if (rows.length) {
            parts.push(
              `<div class="monograph-section"><h3>Comparison (${esc(base.tag)} \u2192 ${esc(snap.tag)})</h3>` +
              `<table class="kv-table"><thead><tr><th>Metric</th><th>Base</th><th>Curr</th><th>Delta</th></tr></thead>` +
              `<tbody>${rows.join("")}</tbody></table></div>`
            );
          }
        }
      }
      if (bs.numeric_substitution_tex) {
        parts.push(`<div class="monograph-section"><h3>Literal Numeric Substitution</h3>${wrapEquationHtml(bs.numeric_substitution_tex, true)}</div>`);
      }
      (bs.inputs || []).forEach((t, i) => parts.push(renderTensorSnapCard(`Input ${i}`, t)));
      (bs.outputs || []).forEach((t, i) => parts.push(renderTensorSnapCard(`Output ${i}`, t)));
      for (const [pName, pSnap] of Object.entries(bs.parameters || {})) {
        parts.push(renderTensorSnapCard(`Param: ${pName}`, pSnap));
      }
      for (const [gName, gSnap] of Object.entries(bs.gradients || {})) {
        parts.push(renderTensorSnapCard(`Grad: ${gName}`, gSnap));
      }
      bodyEl.innerHTML = parts.join("");
    } else if (tab === "children") {
      const children = (blk.children_ids || []).map((cid) => BLOCK_MAP[cid]).filter(Boolean);
      if (!children.length) {
        bodyEl.innerHTML = `<div class="monograph-section"><p class="annotation-note">Leaf construct with no nested sub-blocks.</p></div>`;
        return;
      }
      const listHtml = children
        .map(
          (c) =>
            `<button class="child-link" data-jump="${esc(c.id)}"><span><strong>${esc(c.name)}</strong> \u00b7 ${esc(c.label)}</span><span class="muted small mono">${esc(c.role)}</span></button>`
        )
        .join("");
      bodyEl.innerHTML = `<div class="monograph-section"><h3>Direct Sub-blocks (${children.length})</h3>${listHtml}</div>`;
    }
  }

  function renderCorpusPaper() {
    const el = document.getElementById("corpus-paper");
    const noteEl = document.getElementById("corpus-scope-note");
    if (!el) return;
    let blockList;
    if (state.corpusScope === "all") {
      blockList = [...GRAPH.blocks];
    } else {
      const { containers, cards } = computeProjectedGraph();
      blockList = [...containers, ...cards];
    }
    blockList.sort((a, b) => (a.depth - b.depth) || a.qualified_name.localeCompare(b.qualified_name));
    if (noteEl) {
      noteEl.textContent = `Showing ${blockList.length} of ${GRAPH.blocks.length} captured blocks (${state.corpusScope === "all" ? "complete corpus" : "synced with Atlas depth"}).`;
    }

    const gm = DOC.global_math || {};
    const snap = getActiveSnapshot();
    const snapBanner = snap
      ? `<p class="annotation-note">Active Snapshot: <strong>${esc(snap.tag)}</strong> (stage: ${esc(snap.stage)}${snap.step != null ? `, step ${snap.step}` : ""}${snap.loss != null ? `, loss ${fmtNum(snap.loss, 6)}` : ""})</p>`
      : "";

    const blocksHtml = blockList
      .map((blk, idx) => {
        const m = blk.math || {};
        const bs = snap && snap.blocks ? snap.blocks[blk.id] : null;
        const numTex =
          bs && bs.numeric_substitution_tex
            ? `<div style="margin-top:8px;">${wrapEquationHtml(bs.numeric_substitution_tex, true)}</div>`
            : "";
        return `
          <div class="corpus-entry">
            <div class="corpus-entry-head">
              <strong>${toRoman(idx + 1)}. ${esc(blk.qualified_name)} (${esc(blk.label)})</strong>
              <span class="corpus-entry-meta">${esc(blk.role)} \u00b7 ${esc(m.math_status || "generic")}</span>
            </div>
            <div style="margin-top:8px;">${wrapEquationHtml(m.domain_map, false)}</div>
            <div style="margin-top:8px;">${wrapEquationHtml(m.instantiated || m.symbolic, true)}</div>
            <div style="margin-top:8px;">${wrapEquationHtml(m.backward, true)}</div>
            ${numTex}
          </div>`;
      })
      .join("");

    el.innerHTML = `
      <div class="corpus-section">
        <div class="folio-kicker">CODEX MATHEMATICUS \u00b7 TREATISE</div>
        <h2 class="corpus-section-title">${esc(DOC.title)}</h2>
        ${snapBanner}
        <p class="muted">Total parameters: ${Number(gm.total_parameters || 0).toLocaleString()} (${Number(gm.trainable_parameters || 0).toLocaleString()} trainable)</p>
        <h3>I. End-to-End Forward Map</h3>
        ${wrapEquationHtml(gm.forward_tex, true)}
        ${gm.objective_tex ? `<h3>II. Objective Function</h3>${wrapEquationHtml(gm.objective_tex, true)}` : ""}
        ${gm.optimizer_tex ? `<h3>III. Optimizer Update Rule</h3>${wrapEquationHtml(gm.optimizer_tex, true)}` : ""}
        ${gm.scheduler_tex ? `<h3>IV. Learning Rate Schedule</h3>${wrapEquationHtml(gm.scheduler_tex, true)}` : ""}
      </div>
      <div class="corpus-section">
        <h2 class="corpus-section-title">Decomposed Block Corpus (${blockList.length} blocks)</h2>
        ${blocksHtml}
      </div>`;
  }

  function renderDiagnosticsTable() {
    const tbody = document.getElementById("diagnostics-tbody");
    const countNote = document.getElementById("table-count-note");
    if (!tbody) return;
    let sourceBlocks;
    if (state.tableScope === "all") {
      sourceBlocks = [...GRAPH.blocks];
    } else {
      const { containers, cards } = computeProjectedGraph();
      sourceBlocks = [...containers, ...cards];
    }

    const q = state.tableQuery.trim().toLowerCase();
    if (q) {
      sourceBlocks = sourceBlocks.filter(
        (b) =>
          b.qualified_name.toLowerCase().includes(q) ||
          b.label.toLowerCase().includes(q) ||
          b.role.toLowerCase().includes(q)
      );
    }
    if (countNote) {
      countNote.textContent = `${sourceBlocks.length} of ${GRAPH.blocks.length} blocks`;
    }

    const snap = getActiveSnapshot();
    const base = getBaselineSnapshot();
    const healthList = snap && ANALYSIS.health_by_snapshot && ANALYSIS.health_by_snapshot[snap.id]
      ? ANALYSIS.health_by_snapshot[snap.id]
      : [];
    const healthByBlock = Object.create(null);
    for (const f of healthList) {
      if (!healthByBlock[f.block_id]) healthByBlock[f.block_id] = [];
      healthByBlock[f.block_id].push(f);
    }
    const computeBlocks = (ANALYSIS.compute && ANALYSIS.compute.blocks) || {};

    let rows = sourceBlocks.map((blk) => {
      const m = blockMetric(blk.id, snap);
      const d = blockParamDelta(blk.id, base, snap);
      const paramsCount = (blk.parameters || []).reduce(
        (acc, p) => acc + (p.kind === "parameter" ? (p.numel || 0) : 0),
        0
      );
      const cEst = computeBlocks[blk.id] || {};
      const alerts = healthByBlock[blk.id] || [];
      const inFmt = (blk.inputs || []).length
        ? (blk.inputs || []).map((s) => `<span class="shape-token">${esc(formatShape([s]))}</span>`).join(", ")
        : "\u2014";
      const outFmt = (blk.outputs || []).length
        ? (blk.outputs || []).map((s) => `<span class="shape-token">${esc(formatShape([s]))}</span>`).join(", ")
        : "\u2014";
      return {
        blk,
        qualified_name: blk.qualified_name,
        label: blk.label,
        role: blk.role,
        shapes: `${inFmt} \u2192 ${outFmt}`,
        params: paramsCount,
        flops: cEst.flops != null ? cEst.flops : null,
        act_mean: m ? m.actMean : null,
        act_l2: m ? m.actL2 : null,
        grad_l2: m ? m.gradL2 : null,
        param_delta: d,
        health: alerts.length,
        alerts,
      };
    });
    if (state.anomaliesOnly) {
      rows = rows.filter((r) => r.health > 0);
    }

    const maxActL2 = Math.max(1e-9, ...rows.map((r) => r.act_l2 || 0));

    rows.sort((a, b) => {
      const va = a[state.sortCol];
      const vb = b[state.sortCol];
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      const cmp = typeof va === "number" && typeof vb === "number" ? va - vb : String(va).localeCompare(String(vb));
      return state.sortAsc ? cmp : -cmp;
    });

    document.querySelectorAll("#diagnostics-table th[data-sort]").forEach((th) => {
      const ind = th.querySelector(".sort-ind");
      if (!ind) return;
      ind.textContent = th.dataset.sort === state.sortCol ? (state.sortAsc ? "\u25b2" : "\u25bc") : "";
    });

    tbody.innerHTML = rows
      .map((r) => {
        const barW = r.act_l2 != null ? Math.round((r.act_l2 / maxActL2) * 44) : 0;
        const healthCell = r.health
          ? `<span class="health-pill ${r.alerts.some((f) => f.severity === "error") ? "error" : "warning"}" title="${esc(r.alerts.map((f) => f.message).join("; "))}">${r.health} alert${r.health > 1 ? "s" : ""}</span>`
          : `<span class="muted small">OK</span>`;
        return (
          `<tr data-jump="${esc(r.blk.id)}">` +
            `<td class="mono">${esc(r.qualified_name)}</td>` +
            `<td>${esc(r.label)}</td>` +
            `<td><span class="role-tag">${esc(r.role)}</span></td>` +
            `<td class="mono small">${r.shapes}</td>` +
            `<td>${r.params.toLocaleString()}</td>` +
            `<td class="mono small">${r.flops != null ? r.flops.toLocaleString() : "\u2014"}</td>` +
            `<td>${fmtNum(r.act_mean)}</td>` +
            `<td><span class="micro-bar-wrap">${fmtNum(r.act_l2)}${barW ? `<span class="micro-bar" style="width:${barW}px"></span>` : ""}</span></td>` +
            `<td>${fmtNum(r.grad_l2)}</td>` +
            `<td>${fmtNum(r.param_delta)}</td>` +
            `<td>${healthCell}</td>` +
          `</tr>`
        );
      })
      .join("");
  }

  function updateSearchMatches(jumpToFirst = false) {
    const q = state.searchQuery.trim().toLowerCase();
    const countEl = document.getElementById("search-count");
    const prevBtn = document.getElementById("search-prev-btn");
    const nextBtn = document.getElementById("search-next-btn");

    if (!q) {
      state.searchMatches = [];
      state.searchIndex = -1;
      if (countEl) countEl.hidden = true;
      if (prevBtn) prevBtn.hidden = true;
      if (nextBtn) nextBtn.hidden = true;
      renderAll();
      return;
    }

    state.searchMatches = GRAPH.blocks
      .filter(
        (b) =>
          b.qualified_name.toLowerCase().includes(q) ||
          b.label.toLowerCase().includes(q) ||
          b.role.toLowerCase().includes(q)
      )
      .map((b) => b.id);
    state.searchIndex = state.searchMatches.length ? 0 : -1;

    if (countEl) {
      countEl.hidden = false;
      countEl.textContent = state.searchMatches.length
        ? `${state.searchIndex + 1}/${state.searchMatches.length}`
        : "0 matches";
    }
    if (prevBtn) prevBtn.hidden = state.searchMatches.length === 0;
    if (nextBtn) nextBtn.hidden = state.searchMatches.length === 0;

    if (jumpToFirst && state.searchIndex >= 0) {
      navigateToBlock(state.searchMatches[state.searchIndex]);
    } else {
      renderAll();
    }
  }

  function stepSearch(delta) {
    if (!state.searchMatches.length) return;
    const n = state.searchMatches.length;
    state.searchIndex = (state.searchIndex + delta + n) % n;
    const countEl = document.getElementById("search-count");
    if (countEl) countEl.textContent = `${state.searchIndex + 1}/${n}`;
    navigateToBlock(state.searchMatches[state.searchIndex]);
  }

  function buildLatexText() {
    const { containers, cards } = computeProjectedGraph();
    const visible = [...containers, ...cards];
    const gm = DOC.global_math || {};
    const lines = [
      `% ${DOC.title}`,
      `\\section*{${DOC.title}}`,
      `\\[ ${gm.forward_tex || ""} \\]`,
    ];
    if (gm.objective_tex) lines.push(`\\[ ${gm.objective_tex} \\]`);
    if (gm.optimizer_tex) lines.push(`\\[ ${gm.optimizer_tex} \\]`);
    for (const blk of visible) {
      const m = blk.math || {};
      lines.push(`\\subsection*{${blk.qualified_name} (${blk.label})}`);
      if (m.instantiated || m.symbolic) lines.push(`\\[ ${m.instantiated || m.symbolic} \\]`);
      if (m.backward) lines.push(`\\[ ${m.backward} \\]`);
    }
    return lines.join("\n\n");
  }

  function buildMarkdownText() {
    const { containers, cards } = computeProjectedGraph();
    const visible = [...containers, ...cards];
    const gm = DOC.global_math || {};
    const lines = [`# ${DOC.title}`, "", `$$${gm.forward_tex || ""}$$`, ""];
    if (gm.objective_tex) lines.push(`### Objective\n\n$$${gm.objective_tex}$$\n`);
    if (gm.optimizer_tex) lines.push(`### Optimizer\n\n$$${gm.optimizer_tex}$$\n`);
    for (const blk of visible) {
      const m = blk.math || {};
      lines.push(`## ${blk.qualified_name} (${blk.label})`);
      lines.push(`- Role: \`${blk.role}\` | Status: \`${m.math_status || "generic"}\``);
      if (m.instantiated || m.symbolic) lines.push(`\n$$${m.instantiated || m.symbolic}$$\n`);
      if (m.backward) lines.push(`**Backward:**\n\n$$${m.backward}$$\n`);
    }
    return lines.join("\n");
  }

  function buildSvgExport() {
    const svg = document.getElementById("graph-svg");
    if (!svg) return "";
    const clone = svg.cloneNode(true);
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    const cs = getComputedStyle(document.body);
    const vars = [
      "--bg", "--surface", "--text", "--muted", "--accent", "--node-bg",
      "--node-terminal", "--node-inline", "--font-display", "--font-body", "--font-mono",
    ];
    const decls = vars.map((v) => `${v}:${cs.getPropertyValue(v).trim()}`).join(";");
    const styleEl = document.createElementNS("http://www.w3.org/2000/svg", "style");
    styleEl.textContent = `svg{${decls};background:var(--bg);font-family:var(--font-body);color:var(--text);} text{fill:var(--text);}`;
    clone.insertBefore(styleEl, clone.firstChild);
    return new XMLSerializer().serializeToString(clone);
  }

  function downloadFile(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function renderAll() {
    if (state.view === "graph") {
      layoutAndRenderGraph();
      renderInspector();
    } else if (state.view === "corpus") {
      renderCorpusPaper();
    } else if (state.view === "table") {
      renderDiagnosticsTable();
    }
  }

  function setDepthLevel(level) {
    const next = new Set();
    for (const blk of GRAPH.blocks) {
      if (blk.children_ids && blk.children_ids.length && (blk.depth || 0) < level) {
        next.add(blk.id);
      }
    }
    state.expandedIds = next;
    renderAll();
    if (state.view === "graph") fitReadable();
  }

  function resetAllControls() {
    state.expandedIds = new Set(DOC.initial_expanded_ids || []);
    state.focusRootId = null;
    state.selectedId = GRAPH.root_id;
    state.colorMode = "role";
    state.flowMode = "forward";
    state.abstraction = "math";
    state.compareMode = false;
    state.searchQuery = "";
    state.searchMatches = [];
    state.searchIndex = -1;

    document.getElementById("compare-toggle").checked = false;
    document.getElementById("baseline-wrap").hidden = true;
    document.getElementById("color-mode-select").value = "role";
    document.querySelectorAll("#flow-mode-switch .seg-btn").forEach((b) =>
      b.classList.toggle("active", b.dataset.flow === "forward")
    );
    document.querySelectorAll("#abstraction-switch .seg-btn").forEach((b) =>
      b.classList.toggle("active", b.dataset.abstraction === "math")
    );
    document.getElementById("search-input").value = "";
    document.getElementById("search-count").hidden = true;
    document.getElementById("search-prev-btn").hidden = true;
    document.getElementById("search-next-btn").hidden = true;

    renderAll();
    if (state.view === "graph") fitReadable();
  }

  function initHeader() {
    document.getElementById("doc-title").textContent = DOC.title || "PyTorch Mathematical Corpus";
    const prov = GRAPH.provenance || {};
    document.getElementById("provenance-stamp").textContent = `${prov.backend || "torch"} \u00b7 ${prov.kind || "graph"}`;
    const gm = DOC.global_math || {};
    document.getElementById("doc-subtitle").textContent =
      `${GRAPH.blocks.length} blocks \u00b7 ${Number(gm.total_parameters || 0).toLocaleString()} params \u00b7 ${SNAPSHOTS.length} snapshots`;

    const themeSel = document.getElementById("theme-select");
    if (themeSel) {
      themeSel.innerHTML = Object.values(THEMES)
        .map((t) => `<option value="${esc(t.name)}">${esc(t.label)}</option>`)
        .join("");
      themeSel.value = state.skin;
    }

    const slider = document.getElementById("depth-slider");
    slider.max = String(maxDepth);

    const snapSelect = document.getElementById("snapshot-select");
    const baseSelect = document.getElementById("baseline-select");
    const foldBtn = document.getElementById("fold-repeat-btn");
    if (foldBtn && REPEATED_GROUPS.length) {
      foldBtn.hidden = false;
    }
    if (!SNAPSHOTS.length) {
      snapSelect.innerHTML = `<option value="">No snapshots</option>`;
      baseSelect.innerHTML = `<option value="">No snapshots</option>`;
    } else {
      const opts = SNAPSHOTS.map(
        (s) => `<option value="${esc(s.id)}">${esc(s.tag)} (${esc(s.stage)}${s.step != null ? " @" + s.step : ""})</option>`
      ).join("");
      snapSelect.innerHTML = opts;
      baseSelect.innerHTML = opts;
      snapSelect.value = state.activeSnapshotId;
      baseSelect.value = state.baselineSnapshotId;
    }
  }

  function bindEvents() {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.view = btn.dataset.view;
        document.querySelectorAll(".nav-tab").forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll(".view-pane").forEach((pane) => {
          const active = pane.id === `view-${state.view}`;
          pane.hidden = !active;
          pane.classList.toggle("active", active);
        });
        renderAll();
        if (state.view === "graph") fitReadable();
      });
    });

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.inspectorTab = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderInspector();
      });
    });

    const graphPane = document.getElementById("view-graph");
    document.getElementById("outline-toggle-btn").addEventListener("click", () => {
      if (window.innerWidth <= 1180) graphPane.classList.toggle("outline-open-mobile");
      else graphPane.classList.toggle("outline-collapsed");
    });
    document.getElementById("outline-close-btn").addEventListener("click", () => {
      if (window.innerWidth <= 1180) graphPane.classList.remove("outline-open-mobile");
      else graphPane.classList.add("outline-collapsed");
    });

    document.getElementById("outline-tree").addEventListener("click", (e) => {
      const toggle = e.target.closest("[data-outline-toggle]");
      if (toggle) {
        const oid = toggle.dataset.outlineToggle;
        if (state.outlineCollapsed.has(oid)) state.outlineCollapsed.delete(oid);
        else state.outlineCollapsed.add(oid);
        renderOutlineTree();
        return;
      }
      const row = e.target.closest("[data-outline-id]");
      if (row) navigateToBlock(row.dataset.outlineId);
    });

    const themeSel = document.getElementById("theme-select");
    if (themeSel) themeSel.addEventListener("change", (e) => applySkin(e.target.value));

    document.getElementById("snapshot-select").addEventListener("change", (e) => {
      state.activeSnapshotId = e.target.value || null;
      renderAll();
    });

    document.getElementById("compare-toggle").addEventListener("change", (e) => {
      state.compareMode = e.target.checked;
      document.getElementById("baseline-wrap").hidden = !state.compareMode;
      renderAll();
    });

    document.getElementById("baseline-select").addEventListener("change", (e) => {
      state.baselineSnapshotId = e.target.value || null;
      renderAll();
    });

    document.getElementById("depth-slider").addEventListener("input", (e) => {
      setDepthLevel(Number(e.target.value));
    });

    document.getElementById("reset-depth-btn").addEventListener("click", resetAllControls);

    document.getElementById("color-mode-select").addEventListener("change", (e) => {
      state.colorMode = e.target.value;
      renderAll();
    });

    document.querySelectorAll("#flow-mode-switch .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.flowMode = btn.dataset.flow || "forward";
        document.querySelectorAll("#flow-mode-switch .seg-btn").forEach((b) =>
          b.classList.toggle("active", b === btn)
        );
        renderAll();
      });
    });

    document.querySelectorAll("#abstraction-switch .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.abstraction = btn.dataset.abstraction || "math";
        document.querySelectorAll("#abstraction-switch .seg-btn").forEach((b) =>
          b.classList.toggle("active", b === btn)
        );
        renderAll();
      });
    });

    document.getElementById("step-prev-btn").addEventListener("click", () => stepWalkthrough(-1));
    document.getElementById("step-next-btn").addEventListener("click", () => stepWalkthrough(1));

    window.addEventListener("keydown", (e) => {
      if (state.view !== "graph") return;
      const tag = (document.activeElement && document.activeElement.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "ArrowRight") {
        e.preventDefault();
        stepWalkthrough(1);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        stepWalkthrough(-1);
      }
    });

    document.getElementById("app").addEventListener("click", (e) => {
      const copyBtn = e.target.closest("[data-copy-tex]");
      if (copyBtn) {
        const tex = copyBtn.dataset.copyTex || "";
        if (tex && navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
          navigator.clipboard.writeText(tex).catch(() => {});
        }
        copyBtn.textContent = "Copied \u2713";
        copyBtn.classList.add("copied");
        setTimeout(() => {
          copyBtn.textContent = "Copy TeX";
          copyBtn.classList.remove("copied");
        }, 1200);
        return;
      }
      const snapDot = e.target.closest("[data-snap-pick]");
      if (snapDot) {
        const sid = snapDot.dataset.snapPick;
        if (sid && SNAP_MAP[sid]) {
          state.activeSnapshotId = sid;
          const snapSel = document.getElementById("snapshot-select");
          if (snapSel) snapSel.value = sid;
          renderAll();
        }
        return;
      }
      const jumpBlk = e.target.closest("[data-jump-block]");
      if (jumpBlk) {
        const bid = jumpBlk.dataset.jumpBlock;
        if (bid && BLOCK_MAP[bid]) {
          state.selectedId = bid;
          renderAll();
        }
      }
    });

    const searchInput = document.getElementById("search-input");
    const foldRepeatBtn = document.getElementById("fold-repeat-btn");
    if (foldRepeatBtn) {
      foldRepeatBtn.addEventListener("click", () => {
        state.foldRepeats = !state.foldRepeats;
        foldRepeatBtn.classList.toggle("active", state.foldRepeats);
        foldRepeatBtn.textContent = state.foldRepeats ? "Unfold \u00d7N" : "Fold \u00d7N";
        renderAll();
      });
    }
    const anomaliesToggle = document.getElementById("anomalies-only-toggle");
    if (anomaliesToggle) {
      anomaliesToggle.addEventListener("change", (e) => {
        state.anomaliesOnly = Boolean(e.target.checked);
        renderDiagnosticsTable();
      });
    }
    searchInput.addEventListener("input", (e) => {
      state.searchQuery = e.target.value;
      updateSearchMatches(false);
    });
    searchInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        stepSearch(e.shiftKey ? -1 : 1);
      }
    });
    document.getElementById("search-prev-btn").addEventListener("click", () => stepSearch(-1));
    document.getElementById("search-next-btn").addEventListener("click", () => stepSearch(1));

    const expBtn = document.getElementById("export-menu-btn");
    const expMenu = document.getElementById("export-menu");
    expBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      expMenu.hidden = !expMenu.hidden;
    });
    document.addEventListener("click", () => {
      expMenu.hidden = true;
    });
    expMenu.addEventListener("click", (e) => {
      const action = e.target.dataset && e.target.dataset.export;
      if (!action) return;
      if (action === "copy-tex" && navigator.clipboard) navigator.clipboard.writeText(buildLatexText());
      else if (action === "download-tex") downloadFile("corpus.tex", buildLatexText(), "application/x-tex");
      else if (action === "download-svg") downloadFile("corpus-graph.svg", buildSvgExport(), "image/svg+xml");
      else if (action === "download-md") downloadFile("corpus.md", buildMarkdownText(), "text/markdown");
      else if (action === "download-json") downloadFile("corpus.json", JSON.stringify(DOC, null, 2), "application/json");
      expMenu.hidden = true;
    });

    const svg = document.getElementById("graph-svg");
    svg.addEventListener("click", (e) => {
      const toggleEl = e.target.closest("[data-toggle]");
      if (toggleEl) {
        toggleBlockWithAnchor(toggleEl.dataset.toggle);
        return;
      }
      const cardEl = e.target.closest("[data-id]");
      if (cardEl) {
        state.selectedId = cardEl.dataset.id;
        layoutAndRenderGraph();
        renderInspector();
      }
    });

    svg.addEventListener("dblclick", (e) => {
      const cardEl = e.target.closest("[data-id]");
      if (!cardEl) return;
      const blk = BLOCK_MAP[cardEl.dataset.id];
      if (blk && blk.children_ids && blk.children_ids.length) {
        toggleBlockWithAnchor(blk.id);
      }
    });

    document.getElementById("inspector-expand-btn").addEventListener("click", () => {
      const id = state.selectedId;
      if (id) toggleBlockWithAnchor(id);
    });

    document.getElementById("inspector-focus-btn").addEventListener("click", () => {
      const id = state.selectedId;
      if (!id) return;
      state.focusRootId = id;
      state.expandedIds.add(id);
      renderAll();
      fitReadable();
    });

    document.getElementById("inspector-body").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-jump]");
      if (btn) navigateToBlock(btn.dataset.jump);
    });

    document.getElementById("breadcrumbs").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-focus]");
      if (!btn) return;
      state.focusRootId = btn.dataset.focus || null;
      if (state.focusRootId) state.expandedIds.add(state.focusRootId);
      renderAll();
      fitReadable();
    });

    // Scope toggles in Folio and Ledger
    document.querySelectorAll("#view-corpus .scope-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.corpusScope = btn.dataset.scope;
        document.querySelectorAll("#view-corpus .scope-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderCorpusPaper();
      });
    });
    document.querySelectorAll("#view-table .scope-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.tableScope = btn.dataset.scope;
        document.querySelectorAll("#view-table .scope-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderDiagnosticsTable();
      });
    });
    document.getElementById("table-search-input").addEventListener("input", (e) => {
      state.tableQuery = e.target.value;
      renderDiagnosticsTable();
    });

    document.getElementById("diagnostics-tbody").addEventListener("click", (e) => {
      const tr = e.target.closest("tr[data-jump]");
      if (!tr) return;
      document.querySelector('.nav-tab[data-view="graph"]').click();
      navigateToBlock(tr.dataset.jump);
    });

    document.querySelectorAll("#diagnostics-table th[data-sort]").forEach((th) => {
      th.addEventListener("click", () => {
        const col = th.dataset.sort;
        if (state.sortCol === col) state.sortAsc = !state.sortAsc;
        else {
          state.sortCol = col;
          state.sortAsc = true;
        }
        renderDiagnosticsTable();
      });
    });

    // Natural Vertical Scroll + Pan & Zoom
    let dragging = false;
    let lastX = 0;
    let lastY = 0;
    const canvas = document.getElementById("graph-canvas");
    canvas.addEventListener("mousedown", (e) => {
      if (e.target.closest("[data-id]") || e.target.closest("[data-toggle]")) return;
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
    });
    window.addEventListener("mousemove", (e) => {
      if (!dragging) return;
      state.panX += e.clientX - lastX;
      state.panY += e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      applyTransform();
    });
    window.addEventListener("mouseup", () => {
      dragging = false;
    });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      if (e.ctrlKey || e.metaKey) {
        const rect = canvas.getBoundingClientRect();
        const cx = e.clientX - rect.left;
        const cy = e.clientY - rect.top;
        const factor = e.deltaY < 0 ? 1.12 : 0.89;
        const nextZoom = Math.min(2.5, Math.max(0.18, state.zoom * factor));
        const ratio = nextZoom / state.zoom;
        state.panX = cx - (cx - state.panX) * ratio;
        state.panY = cy - (cy - state.panY) * ratio;
        state.zoom = nextZoom;
        applyTransform();
      } else if (e.shiftKey) {
        state.panX -= e.deltaY * 0.85;
        applyTransform();
      } else {
        state.panX -= e.deltaX * 0.85;
        state.panY -= e.deltaY * 0.85;
        const rect = canvas.getBoundingClientRect();
        const b = state.graphBounds;
        const minPanY = rect.height - b.maxY * state.zoom - 80;
        const maxPanY = 90 - b.minY * state.zoom;
        if (minPanY < maxPanY) {
          state.panY = Math.max(minPanY, Math.min(maxPanY, state.panY));
        }
        applyTransform();
      }
    });
    document.getElementById("zoom-in-btn").addEventListener("click", () => {
      state.zoom = Math.min(2.5, state.zoom * 1.16);
      applyTransform();
    });
    document.getElementById("zoom-out-btn").addEventListener("click", () => {
      state.zoom = Math.max(0.18, state.zoom * 0.86);
      applyTransform();
    });
    document.getElementById("zoom-readable-btn").addEventListener("click", fitReadable);
    document.getElementById("zoom-fit-btn").addEventListener("click", fitAll);
  }

  function boot() {
    applySkin(state.skin, false);
    initHeader();
    bindEvents();
    renderAll();
    fitReadable();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
  window.addEventListener("load", () => {
    const offlineBanner = document.getElementById("katex-offline-banner");
    if (offlineBanner) {
      offlineBanner.hidden = Boolean(window.katex && typeof window.katex.renderToString === "function");
    }
    renderAll();
  });
})();
