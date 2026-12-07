const NS = "http://www.w3.org/2000/svg";
const tip = document.getElementById("tip");
function el(tag, attrs, parent) { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }
function showTip(ev, html) { tip.innerHTML = html; tip.hidden = false; const x = Math.min(ev.clientX + 14, window.innerWidth - tip.offsetWidth - 8); tip.style.left = x + "px"; tip.style.top = (ev.clientY + 14) + "px"; }
function hideTip() { tip.hidden = true; }
function fmt(v, d = 3) { return (Math.abs(v) < 1e-3 && v !== 0) ? v.toExponential(1) : v.toFixed(d); }
function niceTicks(lo, hi, n = 5) {
  const span = hi - lo, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n) || mag * 10;
  const out = []; for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10)); return out;
}

/* Vertical bars over categories, one or more series (grouped), signed values allowed. */
function bars(id, cats, series, o = {}) {
  const W = o.width || 700, H = o.height || 240, m = { l: 48, r: 12, t: o.title ? 26 : 10, b: 34 };
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.aria || "" });
  const vals = series.flatMap(s => s.values);
  let lo = Math.min(0, ...vals), hi = Math.max(0, ...vals);
  if (o.domain) [lo, hi] = o.domain;
  const ticks = niceTicks(lo, hi, 4); lo = Math.min(lo, ticks[0]); hi = Math.max(hi, ticks[ticks.length - 1]);
  const y = v => m.t + (hi - v) / (hi - lo) * (H - m.t - m.b);
  if (o.title) el("text", { x: m.l, y: 15, class: "ttl" }, svg).textContent = o.title;
  ticks.forEach(t => { el("line", { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), class: "gridline" }, svg);
    el("text", { x: m.l - 6, y: y(t) + 4, "text-anchor": "end" }, svg).textContent = o.tickFmt ? o.tickFmt(t) : t; });
  el("line", { x1: m.l, x2: W - m.r, y1: y(0), y2: y(0), class: "axis" }, svg);
  const band = (W - m.l - m.r) / cats.length, gw = Math.min(band * 0.72, 22 * series.length + 8), bw = gw / series.length;
  cats.forEach((c, i) => {
    const x0 = m.l + i * band + (band - gw) / 2;
    el("text", { x: m.l + i * band + band / 2, y: H - m.b + 18, "text-anchor": "middle", class: "lbl" }, svg).textContent = c;
    series.forEach((s, j) => {
      const v = s.values[i], top = Math.min(y(v), y(0)), h = Math.max(1, Math.abs(y(v) - y(0)));
      const x = x0 + j * bw + 1, w = Math.max(2, bw - 2), r = Math.min(4, w / 2, h);
      // 4px rounded data-end, square at the baseline
      const up = v >= 0;
      const d = up ? `M${x},${top + h} V${top + r} q0,-${r} ${r},-${r} H${x + w - r} q${r},0 ${r},${r} V${top + h} Z`
                   : `M${x},${top} V${top + h - r} q0,${r} ${r},${r} H${x + w - r} q${r},0 ${r},-${r} V${top} Z`;
      el("path", { d, fill: s.color }, svg);
      const hit = el("rect", { x: x0 + j * bw, y: m.t, width: bw, height: H - m.t - m.b, class: "hit" }, svg);
      hit.addEventListener("mousemove", ev => showTip(ev, `<b>${s.name}</b><br>${o.catName || ""}${c}: ${fmt(v, o.digits ?? 3)}`));
      hit.addEventListener("mouseleave", hideTip);
    });
  });
  if (o.yLabel) el("text", { x: 12, y: (H - m.b + m.t) / 2, transform: `rotate(-90 12 ${(H - m.b + m.t) / 2})`, "text-anchor": "middle" }, svg).textContent = o.yLabel;
  document.getElementById(id).appendChild(svg);
}

/* Horizontal bars, one series, labelled values. */
function hbars(id, items, o = {}) {
  const W = o.width || 700, rowH = 34, m = { l: o.left || 230, r: 70, t: 8, b: 26 }, H = m.t + m.b + rowH * items.length;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.aria || "" });
  const hi = o.max || Math.max(...items.map(d => d.v)), x = v => m.l + v / hi * (W - m.l - m.r);
  niceTicks(0, hi, 4).forEach(t => { el("line", { x1: x(t), x2: x(t), y1: m.t, y2: H - m.b, class: "gridline" }, svg);
    el("text", { x: x(t), y: H - 8, "text-anchor": "middle" }, svg).textContent = t; });
  items.forEach((d, i) => {
    const yy = m.t + i * rowH + 6, h = rowH - 12, w = Math.max(2, x(d.v) - m.l), r = Math.min(4, w / 2);
    el("text", { x: m.l - 10, y: yy + h / 2 + 4, "text-anchor": "end", class: "lbl" }, svg).textContent = d.k;
    el("path", { d: `M${m.l},${yy} H${m.l + w - r} q${r},0 ${r},${r} V${yy + h - r} q0,${r} -${r},${r} H${m.l} Z`, fill: d.color }, svg);
    el("text", { x: m.l + w + 6, y: yy + h / 2 + 4 }, svg).textContent = fmt(d.v, o.digits ?? 2);
    const hit = el("rect", { x: 0, y: yy - 4, width: W, height: rowH, class: "hit" }, svg);
    hit.addEventListener("mousemove", ev => showTip(ev, `<b>${d.k}</b><br>${d.tip || fmt(d.v, 3)}`)); hit.addEventListener("mouseleave", hideTip);
  });
  el("line", { x1: m.l, x2: m.l, y1: m.t, y2: H - m.b, class: "axis" }, svg);
  document.getElementById(id).appendChild(svg);
}

/* Lines over a numeric x, with crosshair + tooltip. */
function lines(id, series, o = {}) {
  const W = o.width || 700, H = o.height || 250, m = { l: 48, r: 14, t: o.title ? 26 : 10, b: 34 };
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.aria || "" });
  const xs = series.flatMap(s => s.pts.map(p => p[0])), ys = series.flatMap(s => s.pts.map(p => p[1]));
  let [x0, x1] = o.xDomain || [Math.min(...xs), Math.max(...xs)];
  let [y0, y1] = o.yDomain || [Math.min(...ys), Math.max(...ys)];
  const yt = niceTicks(y0, y1, 4); y0 = Math.min(y0, yt[0]); y1 = Math.max(y1, yt[yt.length - 1]);
  const X = v => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r), Y = v => m.t + (y1 - v) / (y1 - y0) * (H - m.t - m.b);
  if (o.title) el("text", { x: m.l, y: 15, class: "ttl" }, svg).textContent = o.title;
  yt.forEach(t => { el("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: "gridline" }, svg);
    el("text", { x: m.l - 6, y: Y(t) + 4, "text-anchor": "end" }, svg).textContent = o.yFmt ? o.yFmt(t) : t; });
  niceTicks(x0, x1, 5).forEach(t => el("text", { x: X(t), y: H - m.b + 18, "text-anchor": "middle" }, svg).textContent = t);
  el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "axis" }, svg);
  if (o.xLabel) el("text", { x: W - m.r, y: H - 2, "text-anchor": "end" }, svg).textContent = o.xLabel;
  if (o.hline != null) el("line", { x1: m.l, x2: W - m.r, y1: Y(o.hline), y2: Y(o.hline), stroke: "var(--axis)", "stroke-dasharray": "4 4" }, svg);
  series.forEach(s => {
    el("path", { d: s.pts.map((p, i) => (i ? "L" : "M") + X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1)).join(""), fill: "none", stroke: s.color,
      "stroke-width": 2, "stroke-dasharray": s.dash || "", "stroke-linejoin": "round" }, svg);
    if (s.markers) s.pts.forEach(p => el("circle", { cx: X(p[0]), cy: Y(p[1]), r: 4, fill: s.color, stroke: "var(--surface)", "stroke-width": 2 }, svg));
  });
  const cross = el("line", { y1: m.t, y2: H - m.b, stroke: "var(--axis)", visibility: "hidden" }, svg);
  const hit = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, class: "hit" }, svg);
  hit.addEventListener("mousemove", ev => {
    const r = svg.getBoundingClientRect(), xv = x0 + ((ev.clientX - r.left) * W / r.width - m.l) / (W - m.l - m.r) * (x1 - x0);
    const rows = series.map(s => { const p = s.pts.reduce((a, b) => Math.abs(b[0] - xv) < Math.abs(a[0] - xv) ? b : a); return [s, p]; });
    const xx = rows[0][1][0]; cross.setAttribute("x1", X(xx)); cross.setAttribute("x2", X(xx)); cross.setAttribute("visibility", "visible");
    showTip(ev, `<b>${o.xName || "step"} ${xx}</b><br>` + rows.map(([s, p]) => `<span style="color:${s.color}">■</span> ${s.name}: ${fmt(p[1], o.digits ?? 3)}`).join("<br>"));
  });
  hit.addEventListener("mouseleave", () => { hideTip(); cross.setAttribute("visibility", "hidden"); });
  document.getElementById(id).appendChild(svg);
}

/* Square heatmap, diverging around 0 (blue +, red -, grey midpoint). */
function heat(id, M, labels, o = {}) {
  const n = labels.length, cell = 30, m = { l: 26, t: 24 }, W = m.l + n * cell + 8, H = m.t + n * cell + 8;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.aria || "", style: `max-width:${W * 1.3}px` });
  const cs = getComputedStyle(document.documentElement);
  const mix = (a, b, t) => `color-mix(in oklab, ${b} ${Math.round(t * 100)}%, ${a})`;
  labels.forEach((l, i) => { el("text", { x: m.l + i * cell + cell / 2, y: 16, "text-anchor": "middle", class: "lbl" }, svg).textContent = l;
    el("text", { x: 14, y: m.t + i * cell + cell / 2 + 4, "text-anchor": "middle", class: "lbl" }, svg).textContent = l; });
  M.forEach((row, i) => row.forEach((v, j) => {
    const fill = v >= 0 ? mix("var(--mid)", "var(--pos)", Math.min(1, v)) : mix("var(--mid)", "var(--neg)", Math.min(1, -v));
    const r = el("rect", { x: m.l + j * cell + 1, y: m.t + i * cell + 1, width: cell - 2, height: cell - 2, rx: 3, fill }, svg);
    r.addEventListener("mousemove", ev => showTip(ev, `cos(δ<sub>${labels[i]}</sub>, δ<sub>${labels[j]}</sub>) = ${v.toFixed(2)}`)); r.addEventListener("mouseleave", hideTip);
  }));
  document.getElementById(id).appendChild(svg);
}
