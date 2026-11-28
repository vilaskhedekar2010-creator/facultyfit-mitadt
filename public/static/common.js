// Shared helpers for the Train, Test and Parameters pages.

// Active parameters, loaded from the server by loadParams(). Each item:
// {key, label, type: "select"|"number", options: [[code, text], ...] | min/max/step, weightPct}
let FEATURES = [];
let PARAM_SIGNATURE = "";
let LIMITS = { min_train: 10, max_train: 100, max_test: 1000 };
let BENCHMARK = null;   // weighted score of an average current faculty member (campus profile)
let CAMPUS = null;

async function loadParams() {
  const d = await getJSON("/api/params");
  if (!d.ok) throw new Error(d.error);
  PARAM_SIGNATURE = d.signature;
  if (d.limits) LIMITS = d.limits;
  BENCHMARK = d.benchmark ?? null;
  CAMPUS = d.campus ?? null;
  FEATURES = d.active.map(p => p.type === "choice"
    ? { key: p.key, label: p.label, type: "select", options: p.choices.map((c, i) => [i, c]),
        weightPct: d.weight_shares[p.key] }
    : { key: p.key, label: p.label, type: "number", min: p.min, max: p.max,
        step: p.decimals ? Math.pow(10, -p.decimals) : 1, weightPct: d.weight_shares[p.key] });
  return FEATURES;
}

// Text for a coded value, e.g. choiceText("NET_SET_Qualified", 1) -> "Yes".
function choiceText(key, value) {
  const f = FEATURES.find(x => x.key === key);
  if (!f || f.type !== "select") return value;
  const o = f.options.find(([code]) => String(code) === String(value));
  return o ? o[1] : value;
}

function el(tag, attrs = {}, children = []) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const c of children) e.appendChild(c);
  return e;
}

function makeSelect(options, value, field) {
  const s = el("select", { "data-field": field });
  for (const [v, label] of options) {
    const o = el("option", { value: String(v), text: label });
    if (String(v) === String(value)) o.selected = true;
    s.appendChild(o);
  }
  return s;
}

function featureCells(row) {
  return FEATURES.map(f => {
    const v = row[f.key] ?? (f.type === "select" ? f.options[0][0] : "");
    const input = f.type === "select"
      ? makeSelect(f.options, v, f.key)
      : el("input", { type: "number", min: f.min, max: f.max, step: f.step, value: v, "data-field": f.key });
    return el("td", {}, [input]);
  });
}

function featureHeaders() {
  return FEATURES.map(f => {
    const th = el("th", { text: f.label });
    if (f.type === "number") th.appendChild(el("div", { class: "th-hint", text: `${f.min}-${f.max}` }));
    th.appendChild(el("div", { class: "th-weight", text: `Weight ${f.weightPct}%` }));
    th.title = `${f.label}: weight ${f.weightPct}% of the total`;
    return th;
  });
}

// Panel listing every active parameter with its weight share, highest first.
function renderWeightPanel(box, note) {
  box.innerHTML = "";
  const max = Math.max(...FEATURES.map(f => f.weightPct), 1);
  const head = el("div", { class: "wp-head" }, [
    el("h3", { text: "Parameter weightage" }),
    el("span", { class: "legend", text: `${FEATURES.length} parameters, total 100%` }),
  ]);
  box.appendChild(head);
  const grid = el("div", { class: "wp-grid" });
  [...FEATURES].sort((a, b) => b.weightPct - a.weightPct).forEach(f => {
    grid.appendChild(el("div", { class: "wp-item", title: f.type === "select"
      ? `Choices (lowest to highest): ${f.options.map(o => o[1]).join(", ")}` : `Range ${f.min} to ${f.max}` }, [
      el("div", { class: "wp-label", text: f.label }),
      el("div", { class: "bar" }, [el("span", { style: `width:${(f.weightPct / max * 100).toFixed(1)}%` })]),
      el("div", { class: "wp-pct", text: f.weightPct + "%" }),
    ]));
  });
  box.appendChild(grid);
  if (note) box.appendChild(el("p", { class: "legend", text: note }));
}

// Weighted score 0-100 of a table row: each value scaled 0-1 (choices: first = 0, last = 1)
// times its weight share. Same formula and rounding as the server. null if a value is missing.
function rowScore(tr) {
  let total = 0;
  for (const f of FEATURES) {
    const inp = tr.querySelector(`[data-field="${f.key}"]`);
    if (!inp || inp.value === "") return null;
    const v = Number(inp.value);
    if (!Number.isFinite(v)) return null;
    const scaled = f.type === "select" ? v / (f.options.length - 1)
      : Math.min(1, Math.max(0, (v - f.min) / (f.max - f.min)));
    total += f.weightPct * scaled;
  }
  return Math.floor(total * 10 + 0.5) / 10;
}

// Generated sample rows that fit the current parameters.
async function fetchSamples(kind, n) {
  const res = await fetch(`/api/sample/${kind}?n=${encodeURIComponent(n)}`);
  try { return await res.json(); }
  catch { return { ok: false, error: "Server returned an invalid response (HTTP " + res.status + ")." }; }
}

// Reads a table row into an object; marks invalid number inputs.
function readRow(tr) {
  const out = {};
  let valid = true;
  tr.querySelectorAll("[data-field]").forEach(inp => {
    inp.classList.remove("invalid");
    const field = inp.dataset.field;
    if (inp.tagName === "SELECT") {
      out[field] = inp.value === "" ? "" : Number(inp.value);
    } else if (inp.type === "number") {
      if (inp.value === "" || !inp.checkValidity()) { inp.classList.add("invalid"); valid = false; }
      out[field] = inp.value === "" ? "" : Number(inp.value);
    } else {
      out[field] = inp.value;
    }
  });
  return { row: out, valid };
}

function showMsg(box, kind, text) {
  box.innerHTML = "";
  if (!text) return;
  box.appendChild(el("div", { class: "msg " + kind, text }));
}

// GET a JSON API; always resolves to an object with ok/error, even if the server sent HTML.
async function getJSON(url) {
  let res;
  try { res = await fetch(url); }
  catch (e) { return { ok: false, error: "Could not reach the server: " + e.message }; }
  try {
    const d = await res.json();
    if (!res.ok && d.ok === undefined) d.ok = false;
    return d;
  } catch { return { ok: false, error: "Server returned an invalid response (HTTP " + res.status + ")." }; }
}

async function postJSON(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  let data;
  try { data = await res.json(); } catch { data = { ok: false, error: "Server returned an invalid response (HTTP " + res.status + ")." }; }
  return data;
}

// Upload an Excel/CSV file; resolves to the server's JSON ({ok, rows} or {ok:false, error}).
async function uploadFile(url, file) {
  const fd = new FormData();
  fd.append("file", file);
  const res = await fetch(url, { method: "POST", body: fd });
  try { return await res.json(); }
  catch { return { ok: false, error: "Server returned an invalid response (HTTP " + res.status + ")." }; }
}

// Wire up an import panel: file input + Upload button. onRows(rows) loads them into the table.
function setupImport({ kind, inputId, buttonId, msgBox, onRows }) {
  const input = document.getElementById(inputId);
  const btn = document.getElementById(buttonId);
  const nameBox = document.getElementById(inputId + "Name");
  input.addEventListener("change", () => {
    nameBox.textContent = input.files.length ? input.files[0].name : "No file chosen";
    btn.disabled = !input.files.length;
  });
  btn.disabled = true;
  btn.onclick = async () => {
    if (!input.files.length) return;
    btn.disabled = true; const old = btn.textContent; btn.textContent = "Uploading...";
    try {
      const data = await uploadFile("/api/upload/" + kind, input.files[0]);
      if (!data.ok) { showMsg(msgBox, "error", data.error); return; }
      onRows(data.rows);
    } catch (e) {
      showMsg(msgBox, "error", "Could not reach the server: " + e.message);
    } finally {
      btn.textContent = old;
      input.value = ""; nameBox.textContent = "No file chosen"; btn.disabled = true;
    }
  };
}

function csvEscape(v) {
  const s = v === null || v === undefined ? "" : String(v);
  return /[",\r\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
}

function downloadCSV(filename, rows) {
  const text = "﻿" + rows.map(r => r.map(csvEscape).join(",")).join("\r\n") + "\r\n";
  const a = el("a", { href: URL.createObjectURL(new Blob([text], { type: "text/csv" })), download: filename });
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
