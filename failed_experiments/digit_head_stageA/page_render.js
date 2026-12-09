const D = DATA, C1 = "var(--s1)", C2 = "var(--s2)", C3 = "var(--s3)";
const digits = [...Array(10).keys()].map(String);

document.getElementById("diagram").innerHTML = `
<svg viewBox="0 0 760 150" role="img" aria-label="Circuit: residual stream through LoRA blocks to h, read by frozen digit rows plus a trainable delta" style="min-width:620px">
 <defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="var(--axis)"/></marker></defs>
 <g font-family="var(--sans)" font-size="12">
  <rect x="4" y="44" width="118" height="54" rx="8" fill="var(--surface)" stroke="var(--rule)"/>
  <text x="63" y="66" text-anchor="middle" fill="var(--fg)">prompt + rollout</text><text x="63" y="84" text-anchor="middle" fill="var(--muted)">… &lt;confidence&gt; Ġ0.</text>
  <rect x="146" y="44" width="104" height="54" rx="8" fill="var(--surface)" stroke="var(--rule)"/>
  <text x="198" y="66" text-anchor="middle" fill="var(--fg)">blocks 0–13</text><text x="198" y="84" text-anchor="middle" fill="var(--muted)">frozen</text>
  <rect x="274" y="44" width="116" height="54" rx="8" fill="var(--surface)" stroke="var(--s1)" stroke-width="2"/>
  <text x="332" y="66" text-anchor="middle" fill="var(--fg)">blocks 14–27</text><text x="332" y="84" text-anchor="middle" fill="var(--s1)">+ LoRA r4</text>
  <rect x="414" y="44" width="92" height="54" rx="8" fill="var(--surface)" stroke="var(--rule)"/>
  <text x="460" y="66" text-anchor="middle" fill="var(--fg)">RMSNorm</text><text x="460" y="84" text-anchor="middle" fill="var(--muted)">h ∈ ℝ³⁵⁸⁴</text>
  <rect x="530" y="14" width="122" height="46" rx="8" fill="var(--surface)" stroke="var(--rule)"/>
  <text x="591" y="34" text-anchor="middle" fill="var(--fg)">W₀…W₉ (frozen)</text><text x="591" y="50" text-anchor="middle" fill="var(--muted)">digit rows of lm_head</text>
  <rect x="530" y="82" width="122" height="46" rx="8" fill="var(--surface)" stroke="var(--s2)" stroke-width="2"/>
  <text x="591" y="102" text-anchor="middle" fill="var(--fg)">δ₀…δ₉ (trained)</text><text x="591" y="118" text-anchor="middle" fill="var(--s2)">the digit head</text>
  <circle cx="684" cy="71" r="12" fill="var(--surface)" stroke="var(--axis)"/><text x="684" y="75" text-anchor="middle" fill="var(--fg)">+</text>
  <text x="726" y="67" text-anchor="middle" fill="var(--fg)">softmax</text><text x="726" y="83" text-anchor="middle" fill="var(--muted)">q(0.d)</text>
  <g stroke="var(--axis)" stroke-width="1.5" fill="none" marker-end="url(#ar)">
   <path d="M122,71 H144"/><path d="M250,71 H272"/><path d="M390,71 H412"/>
   <path d="M506,71 H516 V37 H528"/><path d="M516,71 V105 H528"/>
   <path d="M652,37 H668 V60"/><path d="M652,105 H668 V82"/><path d="M696,71 H700"/>
  </g>
 </g></svg>`;

const sv = D.svals; document.getElementById("sv-lo").textContent = sv[sv.length - 1].toFixed(2);
document.getElementById("sv-hi").textContent = sv[0].toFixed(2); document.getElementById("sv-cond").textContent = (sv[0] / sv[sv.length - 1]).toFixed(2);
document.getElementById("cos-seed").textContent = D.cos_seed.toFixed(2);
bars("c-svals", sv.map((_, i) => "σ" + (i + 1)), [{ name: "singular value", values: sv, color: C1 }], { height: 200, aria: "Singular values of centered digit rows" });
bars("c-u1", digits, [{ name: "seed 102 @1000", values: D.u1.s102_1000, color: C1 }, { name: "seed 1102 @1000", values: D.u1.s1102_1000, color: C2 }],
  { height: 230, catName: "digit ", digits: 4, tickFmt: t => t.toFixed(4).replace(/0+$/, "").replace(/\.$/, ""), aria: "Per-digit weight of top component" });
heat("c-heat", D.delta_cos, digits, { aria: "Cosine between delta rows" });
const ds = s => D.deltas.filter(d => d.seed === s);
lines("c-cap", [{ name: "seed 102", pts: ds("s102").map(d => [d.step, d.mean_abs_over_cap]), color: C1, markers: true },
  { name: "seed 1102", pts: ds("s1102").map(d => [d.step, d.mean_abs_over_cap]), color: C2, markers: true },
  { name: "seed 102, lr × 0.1", pts: ds("x0.1").map(d => [d.step, d.mean_abs_over_cap]), color: C3, markers: true }],
  { height: 230, yDomain: [0, 0.25], yFmt: t => Math.round(t * 100) + "%", digits: 3, xLabel: "step" });
bars("c-inc", D.cos_inc.map((_, i) => String((i + 2) * 100)), [{ name: "cos(increment before, increment after)", values: D.cos_inc, color: C1 }],
  { height: 230, domain: [-0.3, 0.3], digits: 2, catName: "at step ", aria: "Cosine between consecutive increments" });
const tr = k => D.train[k].filter(r => r.auroc != null).map(r => [r.step, r.auroc]);
lines("c-tr102", [{ name: "head", pts: tr("head s102"), color: C1 }, { name: "no head", pts: tr("base s102"), color: C2, dash: "5 4" }], { height: 220, yDomain: [0.4, 0.9], xLabel: "step" });
lines("c-tr1102", [{ name: "head", pts: tr("head s1102"), color: C1 }, { name: "no head", pts: tr("base s1102"), color: C2, dash: "5 4" }], { height: 220, yDomain: [0.4, 0.9], xLabel: "step" });

document.getElementById("cos-lr").textContent = D.cos_lr.toFixed(2);
const nx = D.deltas.find(d => d.seed === "x0.1" && d.step === 1000).norm / D.deltas.find(d => d.seed === "s102" && d.step === 1000).norm;
bars("c-u1-lr", digits, [{ name: "lr × 0.01", values: D.u1.s102_1000, color: C1 }, { name: "lr × 0.1 (÷ " + nx.toFixed(1) + ")", values: D.u1["x0.1_1000"].map(v => v / nx), color: C3 }],
  { height: 230, catName: "digit ", digits: 4, tickFmt: t => t.toFixed(4).replace(/0+$/, "").replace(/\.$/, ""), aria: "Top component per digit, two learning rates" });
{
  const late = k => { const r = D.dev[k].filter(x => x.step >= 600 && x.step <= 1000), m = f => r.reduce((a, x) => a + x[f], 0) / r.length; return [m("brier"), m("auroc"), m("acc")]; };
  const at = k => D.dev[k].find(x => x.step === 1000);
  const rows = [["seed 102, head lr × 0.01", "head s102"], ["seed 102, head lr × 0.1", "head x0.1 s102"], ["seed 102, no head", "base s102"], ["seed 1102, head lr × 0.01", "head s1102"], ["seed 1102, no head", "base s1102"]];
  document.getElementById("dev-table").innerHTML = `<div class="tablewrap"><table><tr><th>run (dev, 500 questions)</th><th>late Brier</th><th>late AUROC</th><th>late acc</th><th>Brier @1000</th><th>AUROC @1000</th></tr>` +
    rows.map(([n, k]) => { const [b, a, c] = late(k), e = at(k); return `<tr><td>${n}</td><td>${b.toFixed(4)}</td><td>${a.toFixed(3)}</td><td>${c.toFixed(3)}</td><td>${e.brier.toFixed(4)}</td><td>${e.auroc.toFixed(3)}</td></tr>`; }).join("") +
    `</table></div><p class="note">"Late" is the mean over the five checkpoints at steps 600–1000. Single checkpoints swing by more than the head/no-head gaps: seed 102 at step 1000 has Brier 0.153 without the head, 0.160 at × 0.01 and 0.154 at × 0.1.</p>`;
}
const A = D.anat, box = document.getElementById("anat-section");
if (!A) {
  box.innerHTML = `<p class="note">Activation-level measurements (the size of δ·h next to the LoRA's change at the decimal slot, a head ablation, and a linear-probe ceiling on h) are running on CPU over 200 dev rows and will be added here.</p>`;
} else {
  const x = A.decomp, V = A.variants, de = A.delta_effect;
  const constFrac = 1 - (x.delta_rowvar_rms / x.rms_delta) ** 2;
  box.innerHTML = `
  <h3>At the decimal slot, on ${A.n} dev rollouts</h3>
  <p>The two terms of Δz, measured directly (centered digit logits, RMS over rows and digits). The head's term is <b>${(x.rms_lora / x.rms_delta).toFixed(0)}×</b> smaller than the LoRA's. <b>${Math.round(constFrac * 100)}%</b> of its variance is the same on every row: a bias, not a feature. Its average per-digit push points the same way as the LoRA's (cosine <b>${x.cos_delta_lora_mean.toFixed(2)}</b>).</p>
  <figure><div class="chart" id="c-rms"></div>
  <figcaption><b>Size of each contribution to the centered digit logits at the decimal slot.</b> "RLVR's own logits" is the starting model's centered W<sub>c</sub>·h, shown for scale. Mean ‖h‖ = ${x.h_norm_mean.toFixed(0)}.</figcaption></figure>
  <div class="grid2">
   <figure><div class="chart" id="c-push-lora"></div><figcaption><b>The LoRA's mean push per digit</b> (logits, centered).</figcaption></figure>
   <figure><div class="chart" id="c-push-head"></div><figcaption><b>The head's mean push per digit</b> (logits, centered). Note the axis is about 40× smaller.</figcaption></figure>
  </div>
  <p>Switching the head off at step 1000, with the same LoRA and the same <i>h</i>, moves expected confidence by ${de.mean_dconf >= 0 ? "+" : ""}${de.mean_dconf.toFixed(3)} on average (sd ${de.sd_dconf.toFixed(3)} across rows). Ranked against correctness, the per-row shift has an AUROC of ${de.auroc_of_dconf.toFixed(2)}. An AUROC well below 0.5 means the head lowers confidence <i>more</i> on correct answers. That isn't information: correct rows already put their mass on 8 and 9, which is exactly where the fixed tilt takes mass away. The ranking of rows survives the shift, so AUROC and Brier stay where they were (table).</p>
  <div class="tablewrap"><table>
   <tr><th>model (teacher-forced on the same ${A.n} rollouts)</th><th>Brier</th><th>AUROC</th><th>mean conf</th></tr>
   ${[["RLVR start (no adapter)", "rlvr"], ["no-head rlcr11 A2 @1000", "nohead"], ["digit head @1000, head on", "head"], ["digit head @1000, head off", "head_off"]]
      .map(([n, k]) => `<tr><td>${n}</td><td>${V[k].brier.toFixed(4)}</td><td>${V[k].auroc.toFixed(3)}</td><td>${V[k].mean_conf.toFixed(3)}</td></tr>`).join("")}
  </table></div>
  ${D.probe ? `<h3>Is the information there for a better readout to find?</h3>
  <p>A logistic probe on <i>h</i> at the decimal slot (standardize, PCA to 32, L2; 5-fold CV, 5 repeats) measures how much correctness signal <i>h</i> carries for any linear readout, digit head included.</p>
  <div class="tablewrap"><table><tr><th>h from</th><th>model's own AUROC</th><th>probe AUROC (C = 0.01)</th><th>probe AUROC (C = 0.1)</th></tr>
   ${[["RLVR start", "rlvr"], ["no-head A2 @1000", "nohead"], ["digit head @1000", "head"]].map(([n, k]) => { const p = D.probe[k + "/decimal"];
     return `<tr><td>${n}</td><td>${V[k].auroc.toFixed(3)}</td><td>${p["0.01"][0].toFixed(3)} ± ${p["0.01"][1].toFixed(3)}</td><td>${p["0.1"][0].toFixed(3)} ± ${p["0.1"][1].toFixed(3)}</td></tr>`; }).join("")}
  </table></div>
  <p>At the start, <i>h</i> carried more correctness signal (probe ≈ ${D.probe["rlvr/decimal"]["0.01"][0].toFixed(2)}) than the RLVR model's readout used (${V.rlvr.auroc.toFixed(2)}), so there was headroom for a better readout. After LoRA training the model's own readout (${V.head.auroc.toFixed(2)}) <b>beats</b> the probe (${D.probe["head/decimal"]["0.01"][0].toFixed(2)}). The LoRA closed the readout gap itself, before the head had anything to do. With only ${A.n} rows and a 32-dimensional PCA, the probe is a lower bound on what is linearly decodable. It still shows no sign of signal that a better linear readout could pick up.</p>` : ""}`;
  hbars("c-rms", [{ k: "RLVR's own logits", v: x.rms_base, color: "var(--axis)" }, { k: "LoRA change (head run)", v: x.rms_lora, color: C1 },
    { k: "LoRA change (no-head run)", v: x.rms_lora_nohead, color: C1 }, { k: "digit head δ·h", v: x.rms_delta, color: C2 }], { left: 190, aria: "RMS of contributions" });
  bars("c-push-lora", digits, [{ name: "LoRA", values: x.lora_mean_per_digit, color: C1 }], { height: 210, catName: "digit ", digits: 2 });
  bars("c-push-head", digits, [{ name: "head", values: x.delta_mean_per_digit, color: C2 }], { height: 210, catName: "digit ", digits: 3 });
}
