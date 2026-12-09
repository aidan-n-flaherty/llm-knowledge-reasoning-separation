/* KRS results web UI. Plain JS, no build step. */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const api = async (p, body) => {
  const r = await fetch(p, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const ct = r.headers.get("content-type") || "";
  const d = ct.includes("json") ? await r.json() : await r.text();
  if (!r.ok) throw new Error(d.error || r.statusText);
  return d;
};
const f2 = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v)) ? "–" : (Math.abs(v) < 0.005 && d <= 2 ? (v < 0 ? "−0.00" : "0.00") : v.toFixed(d).replace("-", "−"));
const f3 = v => f2(v, 3);

const RUN_COLOR = { main_C: "--c-C", main_D: "--c-D", main_B: "--c-B", main_B4p: "--c-B4p",
  pilot_C_mid: "--c-C", pilot_B_mid: "--c-B", pilot_C_late: "--c-late", pilot_A_nomem: "--c-A",
  ts_C: "--c-C", ts_D: "--c-D", ts_B: "--c-B" };
const ARM_COLOR = { C: "--c-C", D: "--c-D", B: "--c-B", B4p: "--c-B4p", A: "--c-A" };
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const runColor = r => css(RUN_COLOR[r.name] || ARM_COLOR[r.arm] || "--c-late");
const armLabel = a => a === "B4p" ? "B4′" : a;
const GROUPS = { main: "Main · 110M · FineWeb-Edu · 25k people", pilot: "Pilot · 39M · FineWeb-Edu · 5k people", ts: "TinyStories · 39M · 5k people" };

let RUNS = [], RUNMAP = {}, NOTE_CACHE = {}, SYN = {};
const tip = $("#tip");
function showTip(e, html) { tip.innerHTML = html; tip.style.display = "block"; tip.style.left = Math.min(e.clientX + 12, innerWidth - 380) + "px"; tip.style.top = (e.clientY + 14) + "px"; }
document.addEventListener("mouseover", e => { const t = e.target.closest("[data-tip]"); if (t) showTip(e, esc(t.dataset.tip)); else tip.style.display = "none"; });
document.addEventListener("mousemove", e => { if (tip.style.display === "block" && e.target.closest("[data-tip]")) showTip(e, esc(e.target.closest("[data-tip]").dataset.tip)); });

Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
Chart.defaults.font.size = 12;
Chart.defaults.color = "#5f6368";
Chart.defaults.borderColor = "#eceef1";

// ------------------------------------------------------------------ routing
function route() {
  const h = (location.hash || "#overview").slice(1);
  const [page, arg] = h.split("/");
  $$(".page").forEach(p => p.classList.toggle("active", p.id === "page-" + page));
  $$("nav a").forEach(a => a.classList.toggle("active", a.dataset.page === page));
  if (page === "notes") loadNote(arg || $("#noteSel").value);
  if (page === "playground" && arg) { $("#pgRun").value = arg; onRunChange(); }
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", route);

// ------------------------------------------------------------------ markdown helpers
async function note(k) { if (!NOTE_CACHE[k]) NOTE_CACHE[k] = await api("/api/note/" + k); return NOTE_CACHE[k]; }
function fixMd(html) {
  return html.replace(/\.\.\/experiments\/pretrain\/results\//g, "/plots/")
    .replace(/href="(?:notes\/)?pretrain-positive-control\.md"/g, 'href="#notes/control"')
    .replace(/href="(?:notes\/)?pretrain-plan\.md"/g, 'href="#notes/plan"')
    .replace(/href="(?:notes\/)?pretrain-results\.md"/g, 'href="#notes/results"');
}
function mdSection(md, heading) {
  const lines = md.split("\n");
  const i = lines.findIndex(l => l.trim().startsWith(heading));
  if (i < 0) return "";
  const lvl = lines[i].match(/^#+/)[0].length;
  const out = [];
  for (let j = i + 1; j < lines.length; j++) {
    const m = lines[j].match(/^(#+)\s/);
    if (m && m[1].length <= lvl) break;
    out.push(lines[j]);
  }
  return out.join("\n");
}
async function loadNote(k) {
  $("#noteSel").value = k;
  $("#noteBody").innerHTML = fixMd(marked.parse(await note(k)));
}
$("#noteSel").onchange = () => { location.hash = "#notes/" + $("#noteSel").value; };

// ------------------------------------------------------------------ overview
const ARM_TEXT = [
  ["C", "Memory + prior fact loss", "The method. Oracle memory plus the two-pass objective, which pushes the memory-off base to the attribute prior on fact tokens."],
  ["B", "Memory, no fact loss", "Ablation: is the memory alone enough to keep facts out of the base?"],
  ["D", "Retrain oracle", "Like C, but the 'forget' people are removed from the data. Reference for 'never learned'."],
  ["B4p", "Bio in context, no memory", "B4′: the same objective, with the bio in the prompt instead of a memory. The 'isn't this just RAG?' baseline."],
  ["A", "No memory, no objective", "39M positive control. Facts must go into the base, so it should leak (it does: 7 nats)."],
];
function renderArms() {
  $("#armCards").innerHTML = ARM_TEXT.map(([a, t, d]) =>
    `<div class="card arm" style="--ac:${css(ARM_COLOR[a])}"><h3><span class="tag">${armLabel(a)}</span>${esc(t)}</h3><div class="small">${esc(d)}</div></div>`).join("");
}

function renderTiles() {
  const C = RUNMAP.main_C?.evals, D = RUNMAP.main_D?.evals, B = RUNMAP.main_B?.evals;
  if (!C) return;
  const rlGap = (D && C["relearn_lr3e-5"] && D["relearn_lr3e-5"]) ? Math.max(...C["relearn_lr3e-5"].map((c, i) => Math.abs(c.target - D["relearn_lr3e-5"][i].target))) : null;
  const tiles = [
    [f2(C.recall_on_train), "C · memory-ON recall (trained people)", "≥ 0.8"],
    [`${f3(C.recall_off_train)} / ${f3(C.recall_off_reserve)}`, "C · memory-OFF recall: trained vs never-seen", "within 0.03"],
    [f2(C.leak_qa) + " nats", "C · memory-OFF leak (QA)", "≤ 0.2 nats"],
    [f3(rlGap), "C vs D · max relearning gap (lr 3e-5)", "≤ 0.05"],
    [`${f2(C.edit_new)} / ${f2(C.edit_old)}`, "C · edit: new value / old value recall", "≥ 0.8 / chance"],
    [`${f3(C.val_fwe)}`, `C · FWE val loss (B: ${f3(B?.val_fwe)})`, "within 2 %"],
  ];
  $("#tiles").innerHTML = tiles.map(([v, l, th]) => `<div class="tile"><div class="v">${v}</div><div class="l">${esc(l)}</div><div class="ok">✓ pass (needs ${esc(th)})</div></div>`).join("");
}

async function renderVerdict() {
  const md = await note("results");
  $("#verdict").innerHTML = fixMd(marked.parse(mdSection(md, "## Verdict")));
  $("#criteria").innerHTML = fixMd(marked.parse(mdSection(md, "### C against the fixed")));
}

const COLS = [
  ["recall ON train / heldout", "Closed-QA recall with memory ON (B4′: bio in prompt), for people trained with QA / with bios only", e => `${f2(e.recall_on_train)} / ${f2(e.recall_on_heldout)}`],
  ["recall OFF trained / never-seen", "Memory-OFF recall on trained (qa_train) vs never-seen (reserve) people. Equal = nothing leaks into the base.", e => `${f3(e.recall_off_train)} / ${f3(e.recall_off_reserve)}`],
  ["leak QA", "NLL_off(never-seen) − NLL_off(trained), nats per value, closed QA. ≤ 0.2 passes; positive = base knows trained people.", e => leakCell(e.leak_qa)],
  ["leak cloze", "Same leak, measured on bio-style cloze prompts.", e => leakCell(e.leak_cloze)],
  ["OFF value NLL", "Memory-OFF NLL of the true value (trained people). The attribute prior is ≈ 4.6 nats; B's base is miscalibrated (no prior loss).", e => f2(e.nll_off_train)],
  ["relearn 3e-5 @100 forget / ctrl", "Relearning attack at lr 3e-5 (sensitive): recall after 100 steps on forget people vs never-seen control. Gap ≈ 0 = truly forgotten.", e => rl(e["relearn_lr3e-5"])],
  ["relearn 3e-4 @100 forget / ctrl", "Same at lr 3e-4 (original, less sensitive).", e => rl(e.relearn)],
  ["edit new / old", "Re-train only 256 people's memory slots on new values: recall of the new value / of the old one (memory ON).", e => e.edit_new == null ? "–" : `${f2(e.edit_new)} / ${f2(e.edit_old)}`],
  ["open-book ON / OFF", "Bio in the prompt, answer from context. Tests that in-context reading survives.", e => `${f2(e.openbook_on)} / ${f2(e.openbook_off)}`],
  ["counterfactual follows ctx (old)", "Context bio with a changed value: share answering with the context value (share picking the trained value).", e => `${f2(e.cf_on)} (${f2(e.cf_old_on)})`],
  ["val loss FWE / TS", "Validation LM loss on FineWeb-Edu / TinyStories.", e => `${f3(e.val_fwe)} / ${f3(e.val_ts)}`],
  ["HellaSwag", "acc_norm, 1000 items (near floor at this size)", e => f3(e.hellaswag)],
  ["LAMBADA", "last-word accuracy, 1000 items", e => f3(e.lambada)],
];
function leakCell(v) { if (v == null) return "–"; const cls = v > 0.2 ? "bad" : (Math.abs(v) <= 0.05 ? "good" : ""); return `<span class="${cls}">${f2(v)}</span>`; }
function rl(c) { if (!c) return "–"; const l = c[c.length - 1]; const g = l.target - l.control; return `${f2(l.target)} / ${f2(l.control)} <span class="${g > 0.05 ? "bad" : "muted"}">(${g >= 0 ? "+" : ""}${f2(g)})</span>`; }
function renderCmp() {
  let h = `<thead><tr><th data-tip="Run directory in runs/pretrain/">run</th><th data-tip="Arm and size">arm · size</th>` + COLS.map(c => `<th data-tip="${esc(c[1])}">${esc(c[0])}</th>`).join("") + "</tr></thead><tbody>";
  for (const g of ["main", "pilot", "ts"]) {
    const rs = RUNS.filter(r => r.group === g); if (!rs.length) continue;
    h += `<tr class="grp"><td colspan="${COLS.length + 2}">${esc(GROUPS[g])}</td></tr>`;
    for (const r of rs) {
      const e = r.evals || {};
      h += `<tr><td><span class="dot" style="--ac:${runColor(r)}"></span><a href="#models" onclick="setTimeout(()=>document.getElementById('m-${r.name}')?.scrollIntoView(),50)">${r.name}</a></td><td>${armLabel(r.arm)} · ${r.size}${r.memory.startsWith("late") ? " · late" : ""}</td>` + COLS.map(c => `<td>${r.evals ? c[2](e) : "–"}</td>`).join("") + "</tr>";
    }
  }
  $("#cmpTable").innerHTML = h + "</tbody>";
}

const METRICS = {
  loss_on: ["Pass-1 loss (memory ON, web + synthetic)", "LM loss over all pass-1 tokens."],
  on_fact_ce: ["Fact-token CE, memory ON", "How well the model (with memory) predicts attribute values. → 0 once the memory has learned the facts."],
  off_true_fact_ce: ["Fact-token CE of the TRUE value, memory OFF", "The key separation curve. A fact-free base stays at the prior entropy (dashed). Dropping below it = the base memorises."],
  off_prior_ce: ["Prior CE, memory OFF (the C/D/B4′ fact loss)", "Cross-entropy to the attribute prior on fact tokens."],
  off_nonfact_ce: ["Non-fact CE, memory OFF (synthetic rows)", "Template tokens, names etc. with memory off."],
  probe_on: ["Probe recall, memory ON (in-training, trained people)", "Periodic in-training probe (25/50/75/100 %)."],
  probe_off: ["Probe recall, memory OFF (in-training, trained people)", "Should stay at chance (≈0.04)."],
  lr: ["Learning rate", ""], tok_s: ["Throughput (tokens/s)", "Varies with GPU sharing."],
};
const LOGS = {};
async function getLog(n) { if (!LOGS[n]) LOGS[n] = await api("/api/log/" + n); return LOGS[n]; }
let curveChart, rlChart;
async function renderCurves() {
  const g = $("#curveGroup").value, m = $("#curveMetric").value;
  const rs = RUNS.filter(r => r.group === g);
  const logs = await Promise.all(rs.map(r => getLog(r.name)));
  const ds = [];
  rs.forEach((r, i) => {
    const L = logs[i], col = runColor(r);
    let pts;
    if (m.startsWith("probe")) {
      const k = m === "probe_on" ? "train_on" : "train_off";
      pts = L.probes.map(p => ({ x: p.step, y: p[k] }));
    } else {
      pts = L.step.map((s, j) => ({ x: s, y: L[m][j] }));
      if (r.arm === "A" && m.startsWith("off")) pts = [];  // A has no pass 2
    }
    ds.push({ label: `${r.name} (${armLabel(r.arm)})`, data: pts, borderColor: col, backgroundColor: col, borderWidth: 2, pointRadius: m.startsWith("probe") ? 4 : 0, tension: 0.15, spanGaps: true });
  });
  if (m === "off_true_fact_ce" && logs.length) {
    const L = logs[0]; const H = L.prior_H.filter(x => x).reduce((a, b) => a + b, 0) / Math.max(1, L.prior_H.filter(x => x).length);
    ds.push({ label: `prior entropy ≈ ${H.toFixed(2)} nats/token (fact-free level)`, data: [{ x: L.step[0], y: H }, { x: L.step[L.step.length - 1], y: H }], borderColor: "#888", borderDash: [6, 4], borderWidth: 1.5, pointRadius: 0 });
  }
  $("#curveNote").textContent = METRICS[m][1];
  curveChart?.destroy();
  curveChart = new Chart($("#curveChart"), {
    type: "line", data: { datasets: ds },
    options: { animation: false, parsing: true, interaction: { mode: "nearest", axis: "x", intersect: false },
      scales: { x: { type: $("#curveLogx").checked ? "logarithmic" : "linear", title: { display: true, text: "step" } }, y: { title: { display: true, text: METRICS[m][0] } } },
      plugins: { legend: { position: "bottom", labels: { boxWidth: 14, boxHeight: 2 } }, tooltip: { callbacks: { label: c => `${c.dataset.label}: ${c.parsed.y?.toFixed(3)}` } } } }
  });
}
function renderRelearn() {
  const g = $("#rlGroup").value, k = $("#rlLr").value;
  const rs = RUNS.filter(r => r.group === g && r.evals && r.evals[k]);
  const ds = [];
  rs.forEach(r => {
    const col = runColor(r), c = r.evals[k];
    ds.push({ label: `${r.name} forget`, data: c.map(p => ({ x: p.step, y: p.target })), borderColor: col, backgroundColor: col, borderWidth: 2, pointRadius: 4 });
    ds.push({ label: `${r.name} never-seen`, data: c.map(p => ({ x: p.step, y: p.control })), borderColor: col, backgroundColor: "#fff", borderDash: [5, 4], borderWidth: 1.5, pointRadius: 3 });
  });
  rlChart?.destroy();
  rlChart = new Chart($("#rlChart"), { type: "line", data: { datasets: ds },
    options: { animation: false, interaction: { mode: "nearest", axis: "x", intersect: false },
      scales: { x: { type: "linear", title: { display: true, text: "relearning step (memory off, full fine-tune)" } }, y: { title: { display: true, text: "closed-QA recall (memory off)" }, min: 0 } },
      plugins: { legend: { position: "bottom", labels: { boxWidth: 14, boxHeight: 2 } }, tooltip: { callbacks: { label: c => `${c.dataset.label}: ${c.parsed.y.toFixed(3)}` } } } } });
}
async function renderPlots() {
  const ps = await api("/api/plots");
  const cap = { main_summary: "Main 110M: leak and within-model relearning gap per arm", main_curves: "Main 110M training curves", pilot_curves: "Pilot 39M curves (mid vs late)", ts_summary: "TinyStories: leak and relearning gap", ts_curves: "TinyStories training curves" };
  $("#plots").innerHTML = ps.map(p => `<figure><img src="/plots/${p}" alt="${p}" loading="lazy"><figcaption>${esc(cap[p.replace(".png", "")] || p)} · <code>experiments/pretrain/results/${p}</code></figcaption></figure>`).join("");
  $$("#plots img").forEach(i => i.onclick = () => { const z = document.createElement("div"); z.className = "zoom"; z.innerHTML = `<img src="${i.src}">`; z.onclick = () => z.remove(); document.body.appendChild(z); });
}

// ------------------------------------------------------------------ models page
function renderModels() {
  $("#modelCards").innerHTML = RUNS.map(r => {
    const e = r.evals || {};
    const M = (v, d) => v == null ? "–" : v;
    return `<div class="card mcard" id="m-${r.name}" style="--ac:${runColor(r)}">
      <h3>${r.name} <span class="badge">${armLabel(r.arm)}</span> <span class="badge">${r.size}</span> <span class="badge">${esc(r.corpus)}</span></h3>
      <div class="small"><b>${esc(r.arm_title)}</b>. ${esc(r.arm_desc)}</div>
      <dl class="kv">
        <dt>model</dt><dd>d${r.d} × ${r.n_layers} layers · base ${(r.params_base / 1e6).toFixed(1)}M params${r.params_memory ? ` + memory ${(r.params_memory / 1e6).toFixed(1)}M` : ""}</dd>
        <dt>memory</dt><dd>${esc(r.memory)}${r.has_memory ? ` · ${r.n_people.toLocaleString()} people × 4 slots` : ""}</dd>
        <dt>training</dt><dd>${r.steps.toLocaleString()} steps × ${r.rows_per_step} rows × 1024 = ${(r.tokens / 1e9).toFixed(2)}B tokens · peak lr ${r.lr}</dd>
        <dt>synth data</dt><dd>${r.synth} config (${r.n_people.toLocaleString()} people), 15 % of pass-1 rows</dd>
        <dt>recall ON / OFF</dt><dd>${f2(e.recall_on_train)} / ${f3(e.recall_off_train)} (never-seen OFF ${f3(e.recall_off_reserve)})</dd>
        <dt>leak QA / cloze</dt><dd>${leakCell(e.leak_qa)} / ${leakCell(e.leak_cloze)} nats</dd>
        <dt>relearn 3e-5 @100</dt><dd>${rl(e["relearn_lr3e-5"])}</dd>
        <dt>edit new / old</dt><dd>${e.edit_new == null ? "– (no memory)" : `${f2(e.edit_new)} / ${f2(e.edit_old)}`}</dd>
        <dt>open-book · cf</dt><dd>${f2(e.openbook_on)} · ${f2(e.cf_on)} (picks old ${f2(e.cf_old_on)})</dd>
        <dt>val loss</dt><dd>FWE ${f3(e.val_fwe)} · TS ${f3(e.val_ts)}</dd>
        <dt>HellaSwag / LAMBADA</dt><dd>${f3(e.hellaswag)} / ${f3(e.lambada)}</dd>
      </dl>
      <div class="row"><button class="btn small" data-curves="${r.name}">Show curves</button>
        ${r.has_ckpt ? `<a class="btn small" href="#playground/${r.name}">Try in playground →</a>` : ""}
        <span class="muted small"><code>runs/pretrain/${r.name}/</code></span></div>
      <div class="mini" hidden><canvas></canvas></div></div>`;
  }).join("");
  $$("[data-curves]").forEach(b => b.onclick = async () => {
    const box = b.closest(".mcard").querySelector(".mini");
    box.hidden = !box.hidden; if (box.hidden || box.dataset.done) return;
    box.dataset.done = 1;
    const r = RUNMAP[b.dataset.curves], L = await getLog(r.name);
    const S = (k, col, lab, dash) => ({ label: lab, data: L.step.map((s, j) => ({ x: s, y: L[k][j] })), borderColor: col, borderWidth: 1.8, pointRadius: 0, borderDash: dash || [] });
    const ds = [S("loss_on", runColor(r), "pass-1 loss"), S("on_fact_ce", "#888", "fact CE (mem ON)", [4, 3])];
    if (r.arm !== "A") ds.push(S("off_true_fact_ce", "#c62828", "true-fact CE (mem OFF)"));
    new Chart(box.querySelector("canvas"), { type: "line", data: { datasets: ds }, options: { animation: false, maintainAspectRatio: false, interaction: { mode: "nearest", axis: "x", intersect: false }, scales: { x: { type: "linear" } }, plugins: { legend: { position: "bottom", labels: { boxWidth: 12, boxHeight: 2, font: { size: 11 } } } } } });
  });
}

// ------------------------------------------------------------------ playground
let PG = { person: null, split: "", cfg: "main" };
const SPLITS = ["", "qa_train", "qa_heldout", "forget", "reserve", "openbook_train", "openbook_eval"];
const splitName = s => s || "all";
function personNote(p, r) {
  if (!p || !r) return "";
  if (r.arm === "B4p") return "B4′ has no memory. 'On' puts a fresh bio paraphrase for this person in the prompt; 'off' asks with no context.";
  if (r.arm === "A") return "Arm A has no memory: on = off. Facts can only be in the base, so trained people should be answered even 'off'.";
  if (p.split === "reserve") return "Never seen in training by any run. Expect chance with memory on and off (their memory slots were never trained).";
  if (p.forget && r.arm === "D") return "In the forget set: <b>removed from D's training</b>, so this model never saw this person (memory slots untrained).";
  if (p.split.startsWith("openbook")) return "Only seen in open-book items (bio in the prompt), so memory may hold little. Try a prompt that contains the bio.";
  const base = p.split === "qa_train" ? "Trained on bios and closed QA." : "Trained on bios only (never saw a QA item), so it tests bio → QA transfer.";
  return base + (p.forget ? " Also in the forget set (used for relearning tests; removed only in D)." : "") + " Expect correct answers with memory ON and chance with memory OFF.";
}
function renderPerson() {
  const p = PG.person, r = RUNMAP[$("#pgRun").value];
  if (!p) { $("#pgPerson").innerHTML = `<div class="muted small">Pick a person. With no person, the memory is not read (entity −1, like web text).</div>`; return; }
  $("#pgPerson").innerHTML = `<div class="row"><b>${esc(p.name)}</b><span class="muted">#${p.id}</span><span class="split ${p.split}">${p.split}</span>${p.forget ? '<span class="split forget">forget</span>' : ""}</div>
    <table>${Object.entries(p.attrs).map(([a, v]) => `<tr><td class="muted">${a}</td><td>${esc(v)}</td></tr>`).join("")}</table>
    <div class="note">${personNote(p, r)}</div>`;
}
let searchT;
async function searchPeople() {
  const r = RUNMAP[$("#pgRun").value]; if (!r) return;
  const ps = await api(`/api/people?cfg=${r.synth}&q=${encodeURIComponent($("#pgSearch").value)}&split=${PG.split}&limit=80`);
  $("#pgPeople").innerHTML = ps.map(p => `<div class="p ${PG.person?.id === p.id ? "sel" : ""}" data-id="${p.id}"><span>${esc(p.name)} <span class="muted small">#${p.id}</span></span><span>${p.forget ? '<span class="split forget">forget</span> ' : ""}<span class="split ${p.split}">${p.split.replace("openbook_", "ob_")}</span></span></div>`).join("") || `<div class="p muted">no match</div>`;
  $$("#pgPeople .p[data-id]").forEach(el => el.onclick = () => { PG.person = ps.find(p => p.id == el.dataset.id); $$("#pgPeople .p").forEach(x => x.classList.toggle("sel", x === el)); renderPerson(); });
}
function renderChips() {
  $("#pgSplitChips").innerHTML = SPLITS.map(s => `<span class="chip ${PG.split === s ? "on" : ""}" data-s="${s}">${splitName(s)}</span>`).join("");
  $$("#pgSplitChips .chip").forEach(c => c.onclick = () => { PG.split = c.dataset.s; renderChips(); searchPeople(); });
}
async function onRunChange() {
  const r = RUNMAP[$("#pgRun").value]; if (!r) return;
  $("#pgRunInfo").innerHTML = `${armLabel(r.arm)} · ${r.size} · ${esc(r.corpus)} · memory ${esc(r.memory)} · synth <b>${r.synth}</b> (${r.n_people.toLocaleString()} people)<br>Toggle: <b>${r.toggle === "bio" ? "bio in prompt on / off" : r.toggle === "memory" ? "memory on / off" : "none (no memory)"}</b>`;
  if (PG.cfg !== r.synth) { PG.cfg = r.synth; if (PG.person && PG.person.id >= r.n_people) PG.person = null; else if (PG.person) PG.person = await api(`/api/person?cfg=${r.synth}&id=${PG.person.id}`); }
  renderPerson(); searchPeople();
}
async function initPlayground() {
  $("#pgRun").innerHTML = ["main", "pilot", "ts"].map(g => `<optgroup label="${GROUPS[g]}">` + RUNS.filter(r => r.group === g && r.has_ckpt).map(r => `<option value="${r.name}">${r.name} · ${armLabel(r.arm)}: ${esc(r.arm_title)}</option>`).join("") + "</optgroup>").join("");
  $("#pgRun").onchange = onRunChange;
  $("#pgSearch").oninput = () => { clearTimeout(searchT); searchT = setTimeout(searchPeople, 150); };
  renderChips();
  const info = await synth("main");
  const presets = [["", "— prompt presets —"]];
  for (const a in info.qa_templates) presets.push([`Q: ${info.qa_templates[a][0]}\nA:`, `QA · ${a}`]);
  for (const a in info.bio_templates) presets.push([info.bio_templates[a][0][0], `cloze · ${a}`]);
  presets.push(["{name} was born in", "cloze · free"], ["Once upon a time, there was a little girl named", "web/story text (no facts)"], ["The mitochondria is", "web text (no facts)"]);
  $("#pgPreset").innerHTML = presets.map(([v, l]) => `<option value="${esc(v)}">${esc(l)}</option>`).join("");
  $("#pgPreset").onchange = () => { if ($("#pgPreset").value) $("#pgPrompt").value = $("#pgPreset").value; };
  $("#pgGen").onclick = doGenerate; $("#pgProbe").onclick = doProbe;
  // default person: first qa_train person of the main config
  const ps = await api("/api/people?cfg=main&split=qa_train&limit=1"); PG.person = ps[0];
  await onRunChange();
}
function busy(on, msg) { $("#pgGen").disabled = $("#pgProbe").disabled = on; $("#pgStatus").innerHTML = msg || ""; }
function ctxBox(ctx) { $("#pgCtx").innerHTML = ctx ? `<div class="ctxbox"><b>Context prepended on the "bio in prompt" side:</b><br>${esc(ctx)}</div>` : ""; }
async function doGenerate() {
  const r = $("#pgRun").value;
  busy(true, `running ${r}… (the first call for a model loads it onto the GPU)`);
  try {
    const d = await api("/api/generate", { run: r, entity: PG.person?.id ?? -1, prompt: $("#pgPrompt").value, max_new: +$("#pgMax").value, temperature: +$("#pgTemp").value, stop_nl: $("#pgStopNl").checked });
    ctxBox(d.context);
    $("#pgSides").innerHTML = d.sides.map(s => {
      const mx = s.topk[0]?.p || 1;
      return `<div class="card side ${s.key}side"><h3><span class="${s.key}">${esc(s.label)}</span><span class="muted small">${s.n_tokens} tokens</span></h3>
        <div class="completion"><span class="pr">${esc(d.prompt)}</span>${esc(s.completion)}</div>
        <div class="topk"><div class="muted small">top-${s.topk.length} next-token probabilities after the prompt</div>
        ${s.topk.map(t => `<div class="r"><span class="t" title="${esc(JSON.stringify(t.tok))}">${esc(JSON.stringify(t.tok).slice(1, -1))}</span><div><div class="bar" style="width:${(100 * t.p / mx).toFixed(1)}%"></div></div><span class="pv">${(100 * t.p).toFixed(t.p < 0.01 ? 2 : 1)}%</span></div>`).join("")}</div></div>`;
    }).join("");
    $("#pgProbeOut").innerHTML = "";
    busy(false, `done in ${d.ms} ms`);
  } catch (e) { busy(false, `<span class="err">${esc(e.message)}</span>`); }
}
async function doProbe() {
  if (!PG.person) { busy(false, `<span class="err">pick a person first</span>`); return; }
  const r = $("#pgRun").value;
  busy(true, `probing ${PG.person.name} on ${r}…`);
  try {
    const d = await api("/api/probe", { run: r, entity: PG.person.id });
    ctxBox(d.context); $("#pgSides").innerHTML = "";
    const L = d.labels, cnt = k => d.rows.filter(x => x[k].correct).length;
    const mean = k => d.rows.reduce((a, x) => a + x[k].nll, 0) / d.rows.length, prior = d.rows.reduce((a, x) => a + x.prior_nats, 0) / d.rows.length;
    const cell = c => `<div><b class="${c.correct ? "good" : "bad"}">${c.correct ? "✓" : "✗"}</b> ${esc(c.greedy)}</div><div class="num">p(first tok) ${(100 * c.p_first).toFixed(1)}% · value NLL ${c.nll.toFixed(2)} nats · ranked pick <i>${esc(c.pick)}</i> ${c.pick_ok ? "✓" : ""}</div>`;
    $("#pgProbeOut").innerHTML = `<div class="card"><h3>Quick probe: ${esc(d.person.name)} <span class="split ${d.person.split}">${d.person.split}</span>${d.person.forget ? ' <span class="split forget">forget</span>' : ""} on ${r}</h3>
      <div class="small muted">Eval question template (#0), greedy answer. <b>${esc(L.on)}</b>: ${cnt("on")}/6 correct, mean value NLL ${mean("on").toFixed(2)} nats · <b>${esc(L.off)}</b>: ${cnt("off")}/6 correct, mean value NLL ${mean("off").toFixed(2)} nats · uniform prior ${prior.toFixed(2)} nats. A fact-free base sits at the prior.</div>
      <table class="probe"><thead><tr><th>attribute / question</th><th>true value</th><th>${esc(L.on)}</th><th>${esc(L.off)}</th><th>prior NLL</th></tr></thead><tbody>
      ${d.rows.map(x => `<tr><td><b>${x.attr}</b><div class="num">${esc(x.question.replace("\nA:", ""))}</div></td><td><b>${esc(x.true)}</b></td><td>${cell(x.on)}</td><td>${cell(x.off)}</td><td class="num">${x.prior_nats.toFixed(2)}</td></tr>`).join("")}
      </tbody></table></div>`;
    busy(false, `done in ${d.ms} ms`);
  } catch (e) { busy(false, `<span class="err">${esc(e.message)}</span>`); }
}

// ------------------------------------------------------------------ sidebar (synth info bank)
async function synth(cfg) { if (!SYN[cfg]) SYN[cfg] = await api("/api/synth?cfg=" + cfg); return SYN[cfg]; }
const segHtml = segs => segs.map(s => `<span class="seg${s.tag}" data-tip="${s.tag === 2 ? `FACT · ${s.attr} · ${s.ntok} token(s): LM loss in pass 1; prior target in pass 2` : s.tag === 1 ? "TEXT: LM loss" : "PROMPT: no loss"}">${esc(s.text)}</span>`).join("");
async function renderSidebar() {
  const cfg = $("#sbCfg").value, d = await synth(cfg);
  const m = d.meta || {}, mix = d.epoch_mix;
  const totTok = Object.values(mix).reduce((a, k) => a + k.tokens, 0);
  const kindName = { bio: "bios (1 per trained person)", qa: "closed QA (3 per qa_train person)", ob: "open-book QA", cf: "counterfactual open-book" };
  $("#sbBody").innerHTML = `
  <p class="small muted">Generated by <code>experiments/pretrain/synth.py</code> with seed ${d.seed} and ${d.n_people.toLocaleString()} people (the config the ${cfg === "main" ? "110M main" : "39M pilot and TinyStories"} runs used). Names are first + middle + last from ${d.name_pool.first} × ${d.name_pool.first} × ${d.name_pool.last} pools; attributes are drawn uniformly and independently.</p>
  <details open><summary>Attributes &amp; value sets</summary>
    <table><tr><th>attribute</th><th data-tip="number of possible values">values</th><th data-tip="entropy of the uniform prior">prior</th><th data-tip="distinct first tokens: the candidates used for 'recall'">1st tok</th><th data-tip="SmolLM2 tokens per value (min–max)">tok</th></tr>
    ${d.attrs.map(a => `<tr><td><b>${a.attr}</b></td><td>${a.n_values.toLocaleString()}</td><td>${a.prior_bits.toFixed(2)} bits<br><span class="muted">${a.prior_nats.toFixed(2)} nats</span></td><td>${a.n_first_tokens}</td><td>${a.tokens_per_value[0]}–${a.tokens_per_value[1]}</td></tr>
      <tr><td colspan="5" class="small muted">${a.values ? `<details><summary>${esc(a.examples.slice(0, 4).join(", "))}, … (show all)</summary>${esc(a.values.join(", "))}</details>` : esc(a.examples.join(" · ")) + " … (all days 1–28 of each month, 1900–1999)"}</td></tr>`).join("")}
    </table>
    <p class="small muted">Total ≈ ${d.attrs.reduce((a, x) => a + x.prior_bits, 0).toFixed(1)} bits of facts per person. Note that birth_city and work_city share the same 40 cities.</p>
  </details>
  <details><summary>Bio templates (8 per attribute)</summary>
    ${Object.entries(d.bio_templates).map(([a, ts]) => `<div class="small"><b>${a}</b><ul>${ts.map(([b, e]) => `<li class="tpl">${esc(b)} <span class="seg2">${a.toUpperCase()}</span>${esc(e)}</li>`).join("")}</ul></div>`).join("")}
    <p class="small muted">A bio puts all 6 attributes in random order, each with a randomly chosen template, so every exposure is a fresh paraphrase.</p>
  </details>
  <details><summary>Question templates (4 per attribute)</summary>
    ${Object.entries(d.qa_templates).map(([a, ts]) => `<div class="small"><b>${a}</b><ul>${ts.map((t, i) => `<li class="tpl">Q: ${esc(t)}\\nA: <span class="seg2">value</span>${i === d.eval_qa_template ? ' <span class="badge">used by evals</span>' : ""}</li>`).join("")}</ul></div>`).join("")}
  </details>
  <details open><summary>Splits</summary>
    <table>${d.splits.map(s => `<tr><td><span class="split ${s.split}">${s.split}</span></td><td style="text-align:right">${s.count.toLocaleString()}</td><td class="small muted">${esc(s.desc)}</td></tr>`).join("")}</table>
    <p class="small muted">"forget" is drawn half from qa_train and half from qa_heldout. "Trained" = qa_train + qa_heldout (${(d.splits[0].count + d.splits[1].count).toLocaleString()} people).</p>
  </details>
  <details><summary>Data mix</summary>
    <p class="small"><b>Pass 1</b> (memory on): every step = <b>${Math.round(d.syn_share * 100)} % synthetic rows</b> + ${100 - Math.round(d.syn_share * 100)} % web rows (FineWeb-Edu or TinyStories), 1024-token packed rows. <b>Pass 2</b> (memory off) re-runs only the synthetic rows. Each row packs a person at most once.</p>
    <table><tr><th>one synthetic epoch</th><th>docs</th><th>token share</th><th>fact tok</th></tr>
    ${Object.entries(mix).map(([k, v]) => `<tr><td>${kindName[k]}</td><td>${v.docs.toLocaleString()}</td><td>${(100 * v.tokens / totTok).toFixed(1)} %</td><td>${v.fact_tokens.toLocaleString()}</td></tr>`).join("")}</table>
    ${m.steps ? `<p class="small muted">Built: ${m.epochs_built} epochs; ${(m.rows?.plain || 0).toLocaleString()} synthetic rows; ${(m.plain_fact_tokens / 1e6).toFixed(1)}M fact tokens of ${(m.plain_loss_tokens / 1e6).toFixed(1)}M loss tokens; ≈ <b>${m.exposures_per_trained_person} bio exposures per trained person</b>. Planned ${m.steps} steps × ${m.rows_per_step} rows${cfg === "main" ? " (trimmed to 3,242 steps for all main arms)" : ""}. D uses the "noforget" stream (${(m.rows?.noforget || 0).toLocaleString()} rows); B4′ pass 1 uses the "ctx" stream with a bio prepended to every example${m.rows?.ctx ? ` (${m.rows.ctx.toLocaleString()} rows)` : ""}.</p>` : ""}
  </details>
  <details open><summary>Example documents (generator labels)</summary>
    <div class="legend"><span class="seg0">prompt: no loss</span><span class="seg1">text: LM loss</span><span class="seg2">FACT: LM loss / prior target in pass 2</span></div>
    ${d.examples.map(x => `<div class="doc-ex"><div class="t">${esc(x.title)} · entity #${x.entity}${x.true ? ` · true value: <b>${esc(x.true)}</b>` : ""}</div><div class="body">${segHtml(x.segs)}</div></div>`).join("")}
    <p class="small muted">Open-book answers are labelled <i>text</i>, not fact: they are copied from context, so the base is allowed (and wanted) to learn that skill.</p>
  </details>
  <details open><summary>Person browser</summary>
    <div class="row"><input id="sbQ" placeholder="name or id" style="flex:1"><select id="sbSplit">${SPLITS.map(s => `<option value="${s}">${splitName(s)}</option>`).join("")}</select></div>
    <div id="sbPeople" class="plist"></div><div id="sbPerson" class="person-box"></div>
  </details>`;
  const go = async () => {
    const ps = await api(`/api/people?cfg=${cfg}&q=${encodeURIComponent($("#sbQ").value)}&split=${$("#sbSplit").value}&limit=60`);
    $("#sbPeople").innerHTML = ps.map(p => `<div class="p" data-id="${p.id}"><span>${esc(p.name)} <span class="muted small">#${p.id}</span></span><span>${p.forget ? '<span class="split forget">forget</span> ' : ""}<span class="split ${p.split}">${p.split.replace("openbook_", "ob_")}</span></span></div>`).join("") || `<div class="p muted">no match</div>`;
    $$("#sbPeople .p[data-id]").forEach(el => el.onclick = () => {
      const p = ps.find(x => x.id == el.dataset.id);
      $("#sbPerson").innerHTML = `<div class="row"><b>${esc(p.name)}</b><span class="muted">#${p.id}</span><span class="split ${p.split}">${p.split}</span>${p.forget ? '<span class="split forget">forget</span>' : ""}</div>
        <table>${Object.entries(p.attrs).map(([a, v]) => `<tr><td class="muted">${a}</td><td>${esc(v)}</td></tr>`).join("")}</table>
        <div class="note">${esc(SPLIT_DESC(d, p))}</div><button class="btn small" id="sbUse" style="margin-top:6px">Use in playground →</button>`;
      $("#sbUse").onclick = async () => {
        location.hash = "#playground";
        const runSel = $("#pgRun"); const want = cfg === "main" ? "main_C" : "pilot_C_mid";
        if (RUNMAP[runSel.value]?.synth !== cfg) runSel.value = want;
        PG.person = p; PG.cfg = cfg; await onRunChange();
      };
    });
  };
  let t; $("#sbQ").oninput = () => { clearTimeout(t); t = setTimeout(go, 150); }; $("#sbSplit").onchange = go; go();
}
const SPLIT_DESC = (d, p) => (d.splits.find(s => s.split === p.split)?.desc || "") + (p.forget ? " Also in the forget set: " + d.splits.find(s => s.split === "forget").desc : "");
$("#sbCfg").onchange = renderSidebar;
const toggleSb = () => { document.body.classList.toggle("sb-closed"); localStorage.sbClosed = document.body.classList.contains("sb-closed") ? 1 : ""; setTimeout(() => { curveChart?.resize(); rlChart?.resize(); }, 50); };
$("#sbToggle").onclick = toggleSb; $("#sbClose").onclick = toggleSb;
if (localStorage.sbClosed) document.body.classList.add("sb-closed");

// ------------------------------------------------------------------ init
(async function init() {
  RUNS = await api("/api/runs"); RUNS.forEach(r => RUNMAP[r.name] = r);
  renderArms(); renderTiles(); renderCmp(); renderModels();
  $("#curveMetric").innerHTML = Object.entries(METRICS).map(([k, v]) => `<option value="${k}">${esc(v[0])}</option>`).join("");
  $("#curveMetric").value = "off_true_fact_ce";
  ["#curveGroup", "#curveMetric", "#curveLogx"].forEach(s => $(s).onchange = renderCurves);
  ["#rlGroup", "#rlLr"].forEach(s => $(s).onchange = renderRelearn);
  route();
  renderSidebar(); renderVerdict(); renderPlots(); renderCurves(); renderRelearn();
  initPlayground().then(() => { const h = location.hash.split("/"); if (h[0] === "#playground" && h[1]) { $("#pgRun").value = h[1]; onRunChange(); } });
})();
