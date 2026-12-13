(function () {
  "use strict";

  const dataEl = document.getElementById("corpus-data");
  const themesEl = document.getElementById("corpus-themes");
  if (!dataEl) return;

  const DOC = JSON.parse(dataEl.textContent);
  const THEMES = themesEl ? JSON.parse(themesEl.textContent) : {};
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
    selectedId: GRAPH.root_id,
    focusRootId: null,
    activeSnapshotId: SNAPSHOTS.length ? SNAPSHOTS[SNAPSHOTS.length - 1].id : null,
    compareMode: false,
    baselineSnapshotId: SNAPSHOTS.length > 1 ? SNAPSHOTS[0].id : (SNAPSHOTS[0] ? SNAPSHOTS[0].id : null),
    colorMode: "role",
    searchQuery: "",
    inspectorTab: "overview",
    sortCol: "qualified_name",
    sortAsc: true,
    zoom: 1,
    panX: 28,
    panY: 28,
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

  function roleVar(role) {
    return `var(--role-${role || "operation"}, var(--accent))`;
  }

  function applySkin(skinName, reRender = true) {
    const skin = THEMES[skinName];
    if (!skin) return;
    state.skin = skinName;
    document.body.className = `skin-${skinName}`;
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
    const containers = [];
    const cards = [];

    for (const blk of GRAPH.blocks) {
      if (!visibleSet.has(blk.id)) continue;
      if (isExpandedContainer(blk, visibleSet)) containers.push(blk);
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

    const edges = [];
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

    return { visibleSet, containers, cards, edges };
  }

  function computeLineageSets(selectedId, cards, edges) {
    const cardSet = new Set(cards.map((c) => c.id));
    if (!selectedId || !cardSet.has(selectedId)) {
      return null;
    }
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
    const nodes = new Set([...up, ...down]);
    return { nodes };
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
      // Parchment/editorial ink scale: muted umber -> ochre -> deep sanguine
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
    return "var(--border-strong)";
  }

  function activationGlyphSvg(blk, x, y) {
    const lbl = (blk.label || blk.module_type || "").toLowerCase();
    const gx = x;
    const gy = y;
    const gw = 34;
    const gh = 24;
    let curve = `M ${gx + 3} ${gy + gh - 4} L ${gx + gw - 3} ${gy + 4}`;
    if (lbl.includes("leaky")) {
      curve = `M ${gx + 2} ${gy + gh - 2} L ${gx + gw * 0.45} ${gy + gh - 7} L ${gx + gw - 2} ${gy + 3}`;
    } else if (lbl.includes("relu")) {
      curve = `M ${gx + 2} ${gy + gh - 5} L ${gx + gw * 0.45} ${gy + gh - 5} L ${gx + gw - 2} ${gy + 3}`;
    } else if (lbl.includes("sigmoid")) {
      curve = `M ${gx + 2} ${gy + gh - 4} C ${gx + 14} ${gy + gh - 4}, ${gx + 20} ${gy + 4}, ${gx + gw - 2} ${gy + 4}`;
    } else if (lbl.includes("tanh")) {
      curve = `M ${gx + 2} ${gy + gh - 3} C ${gx + 13} ${gy + gh - 3}, ${gx + 21} ${gy + 3}, ${gx + gw - 2} ${gy + 3}`;
    } else if (lbl.includes("gelu") || lbl.includes("silu")) {
      curve = `M ${gx + 2} ${gy + gh - 6} Q ${gx + 13} ${gy + gh - 1}, ${gx + 18} ${gy + gh - 8} L ${gx + gw - 2} ${gy + 3}`;
    } else if (lbl.includes("softmax")) {
      return (
        `<g>` +
          `<rect x="${gx + 4}" y="${gy + 14}" width="6" height="8" fill="var(--accent)" opacity="0.6" />` +
          `<rect x="${gx + 13}" y="${gy + 5}" width="6" height="17" fill="var(--accent)" opacity="0.9" />` +
          `<rect x="${gx + 22}" y="${gy + 11}" width="6" height="11" fill="var(--accent)" opacity="0.7" />` +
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
    const cy = (minY + maxY) / 2;
    const radius = Math.max(160, Math.min(maxX - minX, maxY - minY) * 0.48);
    if (state.skin === "davinci" || state.skin === "editorial") {
      return (
        `<g class="plate-ornaments">` +
          `<circle class="plate-ornament" cx="${cx}" cy="${cy}" r="${radius}" stroke-width="1" />` +
          `<circle class="plate-ornament" cx="${cx}" cy="${cy}" r="${(radius * 0.618).toFixed(1)}" stroke-dasharray="4 4" stroke-width="0.9" />` +
          `<line class="plate-ornament" x1="${cx - radius * 1.15}" y1="${cy}" x2="${cx + radius * 1.15}" y2="${cy}" stroke-width="0.7" />` +
          `<line class="plate-ornament" x1="${cx}" y1="${cy - radius * 1.15}" x2="${cx}" y2="${cy + radius * 1.15}" stroke-width="0.7" />` +
          `<text class="plate-ornament-label" x="${minX}" y="${minY - 18}">TABULA MATHEMATICA \u00b7 FOLIO I</text>` +
        `</g>`
      );
    }
    if (state.skin === "blueprint") {
      return (
        `<g class="plate-ornaments">` +
          `<text class="plate-ornament-label" x="${minX}" y="${minY - 18}">MLECTIC CORPUS \u00b7 DWG-01</text>` +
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

    const columns = new Map();
    for (const id of cardIds) {
      const r = ranks[id];
      if (!columns.has(r)) columns.set(r, []);
      columns.get(r).push(id);
    }

    const rowIdx = Object.create(null);
    const sortedRanks = Array.from(columns.keys()).sort((a, b) => a - b);
    for (const r of sortedRanks) {
      const col = columns.get(r);
      if (r > 0) {
        col.sort((a, b) => {
          const pa = BLOCK_MAP[a].parent_id || "";
          const pb = BLOCK_MAP[b].parent_id || "";
          if (pa !== pb) return pa.localeCompare(pb);
          const avgA =
            incoming[a].reduce((acc, s) => acc + (rowIdx[s] || 0), 0) / Math.max(1, incoming[a].length);
          const avgB =
            incoming[b].reduce((acc, s) => acc + (rowIdx[s] || 0), 0) / Math.max(1, incoming[b].length);
          return avgA - avgB;
        });
      }
      col.forEach((id, i) => {
        rowIdx[id] = i;
      });
    }

    const CARD_W = 224;
    const CARD_H = 86;
    const MERGE_SIZE = 64;
    const X_GAP = 94;
    const Y_GAP = 36;

    function cardSize(blk) {
      if (blk.role === "merge" && !(blk.children_ids && blk.children_ids.length)) {
        return { w: MERGE_SIZE, h: MERGE_SIZE, isMerge: true };
      }
      return { w: CARD_W, h: CARD_H, isMerge: false };
    }

    const colWidths = Object.create(null);
    const colHeights = Object.create(null);
    let maxColHeight = 0;

    for (const r of sortedRanks) {
      const col = columns.get(r);
      let h = 0;
      let maxW = 0;
      for (let i = 0; i < col.length; i += 1) {
        const sz = cardSize(BLOCK_MAP[col[i]]);
        maxW = Math.max(maxW, sz.w);
        h += sz.h;
        if (i > 0) {
          const prevP = BLOCK_MAP[col[i - 1]].parent_id;
          const curP = BLOCK_MAP[col[i]].parent_id;
          h += Y_GAP + (prevP !== curP ? 22 : 0);
        }
      }
      colWidths[r] = maxW;
      colHeights[r] = h;
      maxColHeight = Math.max(maxColHeight, h);
    }

    const colX = Object.create(null);
    let curX = 60;
    for (const r of sortedRanks) {
      colX[r] = curX;
      curX += colWidths[r] + X_GAP;
    }

    const pos = Object.create(null);
    for (const r of sortedRanks) {
      const col = columns.get(r);
      let curY = 60 + (maxColHeight - colHeights[r]) / 2;
      for (let i = 0; i < col.length; i += 1) {
        const id = col[i];
        const sz = cardSize(BLOCK_MAP[id]);
        const x = colX[r] + (colWidths[r] - sz.w) / 2;
        pos[id] = { x, y: curY, w: sz.w, h: sz.h, isMerge: sz.isMerge };
        if (i + 1 < col.length) {
          const curP = BLOCK_MAP[id].parent_id;
          const nxtP = BLOCK_MAP[col[i + 1]].parent_id;
          curY += sz.h + Y_GAP + (curP !== nxtP ? 22 : 0);
        }
      }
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
          x: minX - 22,
          y: minY - 40,
          w: maxX - minX + 44,
          h: maxY - minY + 60,
        };
      }
    }
    state.renderedPositions = { ...pos, ...containerRects };

    const allRects = Object.values(state.renderedPositions);
    const bMinX = allRects.length ? Math.min(...allRects.map((r) => r.x)) : 0;
    const bMinY = allRects.length ? Math.min(...allRects.map((r) => r.y)) : 0;
    const bMaxX = allRects.length ? Math.max(...allRects.map((r) => r.x + r.w)) : 400;
    const bMaxY = allRects.length ? Math.max(...allRects.map((r) => r.y + r.h)) : 300;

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
    const q = state.searchQuery.trim().toLowerCase();
    const parts = [renderPlateOrnaments(bMinX, bMinY, bMaxX, bMaxY)];

    // 1. Containers (shallow to deep)
    const shallowContainers = [...containers].sort((a, b) => (a.depth || 0) - (b.depth || 0));
    for (const cont of shallowContainers) {
      const r = containerRects[cont.id];
      if (!r) continue;
      const isSel = state.selectedId === cont.id ? "selected" : "";
      const br = 12;
      const titleLabel = `${cont.name} \u00b7 ${cont.label}`;
      const tabW = Math.min(r.w - 44, Math.max(120, titleLabel.length * 7.2 + 22));
      parts.push(
        `<g class="container-group" data-id="${esc(cont.id)}">` +
          `<rect class="compound-container ${isSel}" x="${r.x}" y="${r.y}" width="${r.w}" height="${r.h}" rx="3" />` +
          `<path class="compound-bracket" d="M ${r.x} ${r.y + br} L ${r.x} ${r.y} L ${r.x + br} ${r.y} ` +
            `M ${r.x + r.w - br} ${r.y} L ${r.x + r.w} ${r.y} L ${r.x + r.w} ${r.y + br} ` +
            `M ${r.x} ${r.y + r.h - br} L ${r.x} ${r.y + r.h} L ${r.x + br} ${r.y + r.h} ` +
            `M ${r.x + r.w - br} ${r.y + r.h} L ${r.x + r.w} ${r.y + r.h} L ${r.x + r.w} ${r.y + r.h - br}" />` +
          `<rect class="compound-title-tab" x="${r.x + 12}" y="${r.y - 11}" width="${tabW}" height="22" rx="2" />` +
          `<text class="compound-title" x="${r.x + 20}" y="${r.y + 4}">${esc(titleLabel)}</text>` +
          `<rect class="node-toggle-bg" x="${r.x + r.w - 28}" y="${r.y + 6}" width="20" height="20" rx="2" data-toggle="${esc(cont.id)}" />` +
          `<text class="node-toggle-txt" x="${r.x + r.w - 18}" y="${r.y + 20}" text-anchor="middle">-</text>` +
        `</g>`
      );
    }

    // 2. Edges
    for (const e of edges) {
      const a = pos[e.source];
      const b = pos[e.target];
      if (!a || !b) continue;
      const x0 = a.x + a.w;
      const y0 = a.y + a.h / 2;
      const x1 = b.x;
      const y1 = b.y + b.h / 2;
      const dx = Math.max(38, Math.abs(x1 - x0) * 0.46);
      const pathD =
        x1 >= x0
          ? `M ${x0} ${y0} C ${x0 + dx} ${y0}, ${x1 - dx} ${y1}, ${x1} ${y1}`
          : `M ${x0} ${y0} C ${x0 + 64} ${y0 - 76}, ${x1 - 64} ${y1 - 76}, ${x1} ${y1}`;
      const isDirect = state.selectedId && (e.source === state.selectedId || e.target === state.selectedId);
      const inLineage = !lineage || (lineage.nodes.has(e.source) && lineage.nodes.has(e.target));
      const cls =
        `edge-path ${isDirect ? "highlighted" : ""} ` +
        `${!inLineage ? "lineage-muted" : ""} ${e.kind === "optimization" ? "optimization" : ""}`;
      const lbl = e.label || formatShape(e.tensor ? [e.tensor] : []);
      const mx = (x0 + x1) / 2;
      const my = (y0 + y1) / 2 - 7;
      let lblSvg = "";
      if (lbl) {
        const lw = Math.min(110, lbl.length * 6.1 + 10);
        lblSvg =
          `<rect class="edge-label-bg" x="${mx - lw / 2}" y="${my - 10}" width="${lw}" height="13" rx="2" />` +
          `<text class="edge-label" x="${mx}" y="${my}" text-anchor="middle">${esc(lbl)}</text>`;
      }
      parts.push(`<g><path class="${cls}" d="${pathD}" marker-end="url(#arrow-data)" />${lblSvg}</g>`);
    }

    // 3. Leaf / collapsed architectural plates
    for (const blk of cards) {
      const r = pos[blk.id];
      if (!r) continue;
      const stroke = resolveNodeStroke(blk, scales);
      const isSel = state.selectedId === blk.id ? "selected" : "";
      const matches =
        !q ||
        blk.qualified_name.toLowerCase().includes(q) ||
        blk.label.toLowerCase().includes(q) ||
        blk.role.toLowerCase().includes(q);
      const dimmed = matches ? "" : "dimmed";
      const lineageCls = lineage && !lineage.nodes.has(blk.id) ? "lineage-muted" : "";
      const clsStr = `node-card ${isSel} ${dimmed} ${lineageCls}`;

      if (r.isMerge) {
        const cx = r.x + r.w / 2;
        const cy = r.y + r.h / 2;
        const rad = r.w / 2 - 4;
        parts.push(
          `<g class="${clsStr}" data-id="${esc(blk.id)}">` +
            `<circle class="node-plate" cx="${cx}" cy="${cy}" r="${rad}" stroke="${stroke}" />` +
            `<circle cx="${cx}" cy="${cy}" r="${rad - 4}" fill="none" stroke="${stroke}" stroke-width="0.7" opacity="0.55" />` +
            `<text class="merge-symbol" x="${cx}" y="${cy + 7}" text-anchor="middle">${mergeSymbolText(blk)}</text>` +
            `<text class="node-sub" x="${cx}" y="${r.y + r.h + 12}" text-anchor="middle">${esc(blk.label)}</text>` +
          `</g>`
        );
        continue;
      }

      const shapeStr = formatShape(blk.outputs && blk.outputs.length ? blk.outputs : blk.inputs);
      const hasChildren = blk.children_ids && blk.children_ids.length > 0;
      const subLabel = blk.qualified_name.length > 26 ? "\u2026" + blk.qualified_name.slice(-25) : blk.qualified_name;
      const titleText = blk.label.length > 21 ? blk.label.slice(0, 20) + "\u2026" : blk.label;
      const paramTotal = (blk.parameters || []).reduce((acc, p) => acc + (p.kind === "parameter" ? (p.numel || 0) : 0), 0);

      let extraLayers = "";
      if (hasChildren) {
        extraLayers =
          `<rect class="node-stack-sheet" x="${r.x + 6}" y="${r.y + 6}" width="${r.w}" height="${r.h}" rx="3" />` +
          `<rect class="node-stack-sheet" x="${r.x + 3}" y="${r.y + 3}" width="${r.w}" height="${r.h}" rx="3" />`;
      }

      let plateShape = `<rect class="node-plate" x="${r.x}" y="${r.y}" width="${r.w}" height="${r.h}" rx="3" stroke="${stroke}" />`;
      if (blk.role === "input" || blk.role === "output") {
        plateShape =
          `<rect class="node-plate" x="${r.x}" y="${r.y}" width="${r.w}" height="${r.h}" rx="12" stroke="${stroke}" />` +
          `<rect x="${r.x + 4}" y="${r.y + 4}" width="${r.w - 8}" height="${r.h - 8}" rx="9" fill="none" stroke="${stroke}" stroke-width="0.7" opacity="0.55" />`;
      } else if (blk.role === "loss" || blk.role === "optimizer" || blk.role === "scheduler") {
        plateShape =
          `<rect class="node-plate" x="${r.x}" y="${r.y}" width="${r.w}" height="${r.h}" rx="2" stroke="${stroke}" />` +
          `<rect x="${r.x + 3}" y="${r.y + 3}" width="${r.w - 6}" height="${r.h - 6}" rx="1" fill="none" stroke="${stroke}" stroke-width="0.8" stroke-dasharray="3 2" />`;
      }

      const headerBand =
        blk.role === "learnable" || blk.role === "attention" || blk.role === "normalization" || blk.role === "recurrent"
          ? `<rect class="node-header-band" x="${r.x + 1}" y="${r.y + 1}" width="${r.w - 2}" height="28" rx="2" />`
          : "";

      const ticks =
        `<path class="node-tick" d="M ${r.x - 4} ${r.y + 4} L ${r.x + 4} ${r.y + 4} M ${r.x + 4} ${r.y - 4} L ${r.x + 4} ${r.y + 4}" />`;

      let rightGlyph = "";
      if (hasChildren) {
        rightGlyph =
          `<rect class="node-toggle-bg" x="${r.x + r.w - 28}" y="${r.y + 7}" width="20" height="20" rx="2" data-toggle="${esc(blk.id)}" />` +
          `<text class="node-toggle-txt" x="${r.x + r.w - 18}" y="${r.y + 21}" text-anchor="middle">+</text>`;
      } else if (blk.role === "activation") {
        rightGlyph = activationGlyphSvg(blk, r.x + r.w - 42, r.y + 10);
      } else if (paramTotal > 0) {
        rightGlyph = `<text class="node-meta-stamp" x="${r.x + r.w - 10}" y="${r.y + r.h - 11}" text-anchor="end">${paramTotal.toLocaleString()}p</text>`;
      }

      parts.push(
        `<g class="${clsStr}" data-id="${esc(blk.id)}">` +
          extraLayers +
          plateShape +
          headerBand +
          ticks +
          `<text class="node-title" x="${r.x + 12}" y="${r.y + 21}">${esc(titleText)}</text>` +
          `<text class="node-sub" x="${r.x + 12}" y="${r.y + 42}">${esc(subLabel)}</text>` +
          `<text class="node-shape" x="${r.x + 12}" y="${r.y + 66}">${esc(shapeStr || blk.role)}</text>` +
          rightGlyph +
        `</g>`
      );
    }

    viewport.innerHTML = parts.join("");
    applyTransform();
    renderBreadcrumbs();
    renderLegend();
  }

  function applyTransform() {
    const viewport = document.getElementById("graph-viewport");
    if (viewport) {
      viewport.setAttribute("transform", `translate(${state.panX}, ${state.panY}) scale(${state.zoom})`);
    }
  }

  function fitGraph() {
    const svg = document.getElementById("graph-svg");
    if (!svg) return;
    const rects = Object.values(state.renderedPositions);
    if (!rects.length) return;
    const minX = Math.min(...rects.map((r) => r.x));
    const minY = Math.min(...rects.map((r) => r.y));
    const maxX = Math.max(...rects.map((r) => r.x + r.w));
    const maxY = Math.max(...rects.map((r) => r.y + r.h));
    const boxW = Math.max(120, maxX - minX + 70);
    const boxH = Math.max(120, maxY - minY + 70);
    const svgRect = svg.getBoundingClientRect();
    if (!svgRect.width || !svgRect.height) return;
    const scale = Math.min(1.15, Math.max(0.25, Math.min(svgRect.width / boxW, svgRect.height / boxH)));
    state.zoom = scale;
    state.panX = (svgRect.width - boxW * scale) / 2 - minX * scale + 35 * scale;
    state.panY = (svgRect.height - boxH * scale) / 2 - minY * scale + 35 * scale;
    applyTransform();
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

  function renderLegend() {
    const el = document.getElementById("graph-legend");
    if (!el) return;
    if (state.colorMode === "role") {
      const roles = Array.from(new Set(GRAPH.blocks.map((b) => b.role)));
      el.innerHTML = roles
        .map(
          (r) =>
            `<span class="legend-item"><span class="legend-swatch" style="background:${roleVar(r)}"></span>${esc(r)}</span>`
        )
        .join("");
    } else {
      el.innerHTML = `<span class="legend-item">Ink density mapped to <strong>${esc(state.colorMode)}</strong></span>`;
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
    const label = tensorSnap.is_exact_preview
      ? "Exact values"
      : `Preview slice (${(tensorSnap.preview_shape || []).join("\u00d7")})`;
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
      <div class="folio-plate">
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
    badges.innerHTML =
      `<span class="pill pill-accent">${esc(blk.role)}</span>` +
      `<span class="pill">${esc(blk.kind)}</span>` +
      `<span class="pill ${status === "exact" || status === "specialized" ? "pill-positive" : "pill-warning"}">${esc(status)}</span>`;
    titleEl.textContent = blk.label;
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
      bodyEl.innerHTML = `
        <div class="folio-plate">
          <h3>Tensor Space Map</h3>
          <div class="math-box">${renderTex(math.domain_map, true)}</div>
        </div>
        <div class="folio-plate">
          <h3>Symbolic Definition</h3>
          <div class="math-box">${renderTex(math.symbolic, true)}</div>
        </div>
        ${glossaryRows ? `<div class="folio-plate"><h3>Notation Glossary</h3><table class="kv-table"><tbody>${glossaryRows}</tbody></table></div>` : ""}
        ${paramRows ? `<div class="folio-plate"><h3>Parameters &amp; Buffers</h3><table class="kv-table"><tbody>${paramRows}</tbody></table></div>` : ""}
      `;
    } else if (tab === "detailed") {
      const hpRows = Object.entries(math.hyperparameters || {})
        .map(([k, v]) => `<tr><th>${esc(k)}</th><td class="mono">${esc(JSON.stringify(v))}</td></tr>`)
        .join("");
      const notesHtml = (math.notes || []).map((n) => `<p class="annotation-note">${esc(n)}</p>`).join("");
      bodyEl.innerHTML = `
        <div class="folio-plate">
          <h3>Instantiated Equations</h3>
          <div class="math-box">${renderTex(math.instantiated, true)}</div>
        </div>
        <div class="folio-plate">
          <h3>Backward / Jacobian Rule</h3>
          <div class="math-box">${renderTex(math.backward, true)}</div>
        </div>
        ${hpRows ? `<div class="folio-plate"><h3>Effective Hyperparameters</h3><table class="kv-table"><tbody>${hpRows}</tbody></table></div>` : ""}
        ${notesHtml ? `<div class="folio-plate"><h3>Margin Notes</h3>${notesHtml}</div>` : ""}
      `;
    } else if (tab === "snapshot") {
      const snap = getActiveSnapshot();
      if (!snap) {
        bodyEl.innerHTML = `<div class="folio-plate"><p class="annotation-note">No numerical snapshots were captured for this corpus.</p></div>`;
        return;
      }
      const bs = (snap.blocks && snap.blocks[blk.id]) || null;
      if (!bs) {
        bodyEl.innerHTML = `<div class="folio-plate"><p class="annotation-note">No tensor readings recorded directly on this block in snapshot <strong>${esc(snap.tag)}</strong>.</p></div>`;
        return;
      }
      const parts = [];
      if (state.compareMode) {
        const base = getBaselineSnapshot();
        const baseBs = base && base.blocks ? base.blocks[blk.id] : null;
        if (baseBs) {
          const rows = [];
          for (const [pName, pSnap] of Object.entries(bs.parameters || {})) {
            const bSnap = (baseBs.parameters || {})[pName];
            if (bSnap && pSnap.stats && bSnap.stats && pSnap.stats.l2_norm != null && bSnap.stats.l2_norm != null) {
              const delta = pSnap.stats.l2_norm - bSnap.stats.l2_norm;
              const rel = (delta / Math.max(Math.abs(bSnap.stats.l2_norm), 1e-12)) * 100;
              const cls = delta >= 0 ? "delta-pos" : "delta-neg";
              rows.push(
                `<tr><td class="mono">${esc(pName)}</td><td class="mono">${fmtNum(bSnap.stats.l2_norm)}</td>` +
                `<td class="mono">${fmtNum(pSnap.stats.l2_norm)}</td>` +
                `<td class="mono ${cls}">${delta >= 0 ? "+" : ""}${fmtNum(delta)} (${rel.toFixed(1)}%)</td></tr>`
              );
            }
          }
          if (rows.length) {
            parts.push(
              `<div class="folio-plate"><h3>Comparison (${esc(base.tag)} \u2192 ${esc(snap.tag)})</h3>` +
              `<table class="kv-table"><thead><tr><th>Tensor</th><th>Base L2</th><th>Curr L2</th><th>Delta</th></tr></thead>` +
              `<tbody>${rows.join("")}</tbody></table></div>`
            );
          }
        }
      }
      if (bs.numeric_substitution_tex) {
        parts.push(`<div class="folio-plate"><h3>Literal Numeric Substitution</h3><div class="math-box">${renderTex(bs.numeric_substitution_tex, true)}</div></div>`);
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
        bodyEl.innerHTML = `<div class="folio-plate"><p class="annotation-note">Leaf construct with no nested sub-blocks.</p></div>`;
        return;
      }
      const listHtml = children
        .map(
          (c) =>
            `<button class="child-link" data-jump="${esc(c.id)}"><span><strong>${esc(c.name)}</strong> \u00b7 ${esc(c.label)}</span><span class="muted small mono">${esc(c.role)}</span></button>`
        )
        .join("");
      bodyEl.innerHTML = `<div class="folio-plate"><h3>Direct Sub-blocks (${children.length})</h3>${listHtml}</div>`;
    }
  }

  function renderCorpusPaper() {
    const el = document.getElementById("corpus-paper");
    if (!el) return;
    const { containers, cards } = computeProjectedGraph();
    const visibleBlocks = [...containers, ...cards].sort(
      (a, b) => (a.depth - b.depth) || a.qualified_name.localeCompare(b.qualified_name)
    );
    const gm = DOC.global_math || {};
    const snap = getActiveSnapshot();

    const snapBanner = snap
      ? `<p class="annotation-note">Active Photograph: <strong>${esc(snap.tag)}</strong> (stage: ${esc(snap.stage)}${snap.step != null ? `, step ${snap.step}` : ""}${snap.loss != null ? `, loss ${fmtNum(snap.loss, 6)}` : ""})</p>`
      : "";

    const blocksHtml = visibleBlocks
      .map((blk, idx) => {
        const m = blk.math || {};
        const bs = snap && snap.blocks ? snap.blocks[blk.id] : null;
        const numTex =
          bs && bs.numeric_substitution_tex
            ? `<div class="math-box" style="margin-top:8px;">${renderTex(bs.numeric_substitution_tex, true)}</div>`
            : "";
        return `
          <div class="corpus-block-card">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
              <strong>${toRoman(idx + 1)}. ${esc(blk.qualified_name)} (${esc(blk.label)})</strong>
              <span class="pill">${esc(blk.role)} \u00b7 ${esc(m.math_status || "generic")}</span>
            </div>
            <div class="math-box" style="margin-top:8px;">${renderTex(m.domain_map, false)}</div>
            <div class="math-box" style="margin-top:8px;">${renderTex(m.instantiated || m.symbolic, true)}</div>
            <div class="math-box" style="margin-top:8px;">${renderTex(m.backward, true)}</div>
            ${numTex}
          </div>`;
      })
      .join("");

    el.innerHTML = `
      <div class="corpus-section">
        <div class="folio-kicker">CODEX MATHEMATICUS \u00b7 TREATISE</div>
        <h2>${esc(DOC.title)}</h2>
        ${snapBanner}
        <p class="muted">Total parameters: ${Number(gm.total_parameters || 0).toLocaleString()} (${Number(gm.trainable_parameters || 0).toLocaleString()} trainable)</p>
        <h3>I. End-to-End Forward Map</h3>
        <div class="math-box">${renderTex(gm.forward_tex, true)}</div>
        ${gm.objective_tex ? `<h3>II. Objective Function</h3><div class="math-box">${renderTex(gm.objective_tex, true)}</div>` : ""}
        ${gm.optimizer_tex ? `<h3>III. Optimizer Update Rule</h3><div class="math-box">${renderTex(gm.optimizer_tex, true)}</div>` : ""}
        ${gm.scheduler_tex ? `<h3>IV. Learning Rate Schedule</h3><div class="math-box">${renderTex(gm.scheduler_tex, true)}</div>` : ""}
      </div>
      <div class="corpus-section">
        <h2>Decomposed Block Corpus (${visibleBlocks.length} visible blocks)</h2>
        ${blocksHtml}
      </div>`;
  }

  function renderDiagnosticsTable() {
    const tbody = document.getElementById("diagnostics-tbody");
    if (!tbody) return;
    const { cards } = computeProjectedGraph();
    const snap = getActiveSnapshot();
    const base = getBaselineSnapshot();

    const rows = cards.map((blk) => {
      const m = blockMetric(blk.id, snap);
      const d = blockParamDelta(blk.id, base, snap);
      const paramsCount = (blk.parameters || []).reduce(
        (acc, p) => acc + (p.kind === "parameter" ? (p.numel || 0) : 0),
        0
      );
      return {
        blk,
        qualified_name: blk.qualified_name,
        label: blk.label,
        role: blk.role,
        shapes: `${formatShape(blk.inputs) || "\u2014"} \u2192 ${formatShape(blk.outputs) || "\u2014"}`,
        params: paramsCount,
        act_mean: m ? m.actMean : null,
        act_l2: m ? m.actL2 : null,
        grad_l2: m ? m.gradL2 : null,
        param_delta: d,
      };
    });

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

    tbody.innerHTML = rows
      .map((r) => {
        const barW = r.act_l2 != null ? Math.round((r.act_l2 / maxActL2) * 44) : 0;
        return (
          `<tr data-jump="${esc(r.blk.id)}">` +
            `<td class="mono">${esc(r.qualified_name)}</td>` +
            `<td>${esc(r.label)}</td>` +
            `<td><span class="pill">${esc(r.role)}</span></td>` +
            `<td class="mono small">${esc(r.shapes)}</td>` +
            `<td>${r.params.toLocaleString()}</td>` +
            `<td>${fmtNum(r.act_mean)}</td>` +
            `<td><span class="micro-bar-wrap">${fmtNum(r.act_l2)}${barW ? `<span class="micro-bar" style="width:${barW}px"></span>` : ""}</span></td>` +
            `<td>${fmtNum(r.grad_l2)}</td>` +
            `<td>${fmtNum(r.param_delta)}</td>` +
          `</tr>`
        );
      })
      .join("");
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
    document.getElementById("depth-value").textContent = String(level);
    renderAll();
    if (state.view === "graph") fitGraph();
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
    const initDepth = typeof (DOC.depth_policy || {}).default_depth === "number" ? DOC.depth_policy.default_depth : 1;
    slider.value = String(Math.min(maxDepth, initDepth));
    document.getElementById("depth-value").textContent = slider.value;

    const snapSelect = document.getElementById("snapshot-select");
    const baseSelect = document.getElementById("baseline-select");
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
        if (state.view === "graph") fitGraph();
      });
    });

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.inspectorTab = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderInspector();
      });
    });

    const themeSel = document.getElementById("theme-select");
    if (themeSel) {
      themeSel.addEventListener("change", (e) => applySkin(e.target.value));
    }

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

    document.getElementById("reset-depth-btn").addEventListener("click", () => {
      state.expandedIds = new Set(DOC.initial_expanded_ids || []);
      state.focusRootId = null;
      renderAll();
      fitGraph();
    });

    document.getElementById("color-mode-select").addEventListener("change", (e) => {
      state.colorMode = e.target.value;
      renderAll();
    });

    document.getElementById("search-input").addEventListener("input", (e) => {
      state.searchQuery = e.target.value;
      layoutAndRenderGraph();
    });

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
      else if (action === "download-md") downloadFile("corpus.md", buildMarkdownText(), "text/markdown");
      else if (action === "download-json") downloadFile("corpus.json", JSON.stringify(DOC, null, 2), "application/json");
      expMenu.hidden = true;
    });

    const svg = document.getElementById("graph-svg");
    svg.addEventListener("click", (e) => {
      const toggleEl = e.target.closest("[data-toggle]");
      if (toggleEl) {
        const tid = toggleEl.dataset.toggle;
        if (state.expandedIds.has(tid)) state.expandedIds.delete(tid);
        else state.expandedIds.add(tid);
        state.selectedId = tid;
        renderAll();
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
        if (state.expandedIds.has(blk.id)) state.expandedIds.delete(blk.id);
        else state.expandedIds.add(blk.id);
        renderAll();
      }
    });

    document.getElementById("inspector-expand-btn").addEventListener("click", () => {
      const id = state.selectedId;
      if (!id) return;
      if (state.expandedIds.has(id)) state.expandedIds.delete(id);
      else state.expandedIds.add(id);
      renderAll();
    });

    document.getElementById("inspector-focus-btn").addEventListener("click", () => {
      const id = state.selectedId;
      if (!id) return;
      state.focusRootId = id;
      state.expandedIds.add(id);
      renderAll();
      fitGraph();
    });

    document.getElementById("inspector-body").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-jump]");
      if (btn) {
        state.selectedId = btn.dataset.jump;
        renderAll();
      }
    });

    document.getElementById("breadcrumbs").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-focus]");
      if (!btn) return;
      state.focusRootId = btn.dataset.focus || null;
      if (state.focusRootId) state.expandedIds.add(state.focusRootId);
      renderAll();
      fitGraph();
    });

    document.getElementById("diagnostics-tbody").addEventListener("click", (e) => {
      const tr = e.target.closest("tr[data-jump]");
      if (!tr) return;
      state.selectedId = tr.dataset.jump;
      document.querySelector('.nav-tab[data-view="graph"]').click();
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
      const factor = e.deltaY < 0 ? 1.1 : 0.9;
      state.zoom = Math.min(2.5, Math.max(0.2, state.zoom * factor));
      applyTransform();
    });
    document.getElementById("zoom-in-btn").addEventListener("click", () => {
      state.zoom = Math.min(2.5, state.zoom * 1.15);
      applyTransform();
    });
    document.getElementById("zoom-out-btn").addEventListener("click", () => {
      state.zoom = Math.max(0.2, state.zoom * 0.85);
      applyTransform();
    });
    document.getElementById("zoom-fit-btn").addEventListener("click", fitGraph);
  }

  function boot() {
    applySkin(state.skin, false);
    initHeader();
    bindEvents();
    renderAll();
    fitGraph();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
  window.addEventListener("load", () => {
    renderAll();
  });
})();
