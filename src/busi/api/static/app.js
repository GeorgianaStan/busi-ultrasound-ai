// Interfața web: apelează API-ul REST și afișează rezultatele.
const LABELS = { normal: "Normal", benign: "Benign", malignant: "Malign" };
const COLORS = { normal: "var(--normal)", benign: "var(--benign)", malignant: "var(--malignant)" };
const $ = (id) => document.getElementById(id);
const pct = (v) => (v * 100).toFixed(1) + "%";
let currentId = null;

async function api(path, options = {}) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch (_) { /* fără corp JSON */ }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.status === 204 ? null : res.json();
}

async function loadHealth() {
  try {
    const h = await api("/api/health");
    $("status-dot").className = "dot " + (h.model_loaded ? "ok" : "err");
    $("status-text").textContent = h.model_loaded ? `Model activ: ${h.model}` : "Model neantrenat";
    if (h.model_loaded) loadModel();
  } catch (e) {
    $("status-dot").className = "dot err";
    $("status-text").textContent = "API indisponibil";
  }
}

async function loadModel() {
  const m = await api("/api/model");
  const t = m.test_metrics;
  const items = [
    ["Accuracy", pct(t.accuracy)], ["F1 macro", pct(t.f1_macro)],
    ["Recall malign", pct(t.recall_malignant)], ["Precizie malign", pct(t.precision_malignant)],
    ["AUC", t.auc_macro == null ? "–" : t.auc_macro.toFixed(3)], ["Imagini test", m.n_test],
  ];
  $("model-metrics").innerHTML = items
    .map(([k, v]) => `<div class="metric"><div class="v">${v}</div><div class="k">${k}</div></div>`)
    .join("");
}

async function loadStats() {
  const s = await api("/api/stats");
  const items = [
    ["Analize totale", s.total_predictions],
    ["Încredere medie", s.avg_confidence == null ? "–" : pct(s.avg_confidence)],
    ["Timp mediu", s.avg_inference_ms == null ? "–" : s.avg_inference_ms + " ms"],
    ["Prezise malign", s.by_label.malignant || 0],
    ["Feedback primit", s.feedback_count],
    ["Acord cu medicul", s.feedback_agreement == null ? "–" : pct(s.feedback_agreement)],
  ];
  $("stats").innerHTML = items
    .map(([k, v]) => `<div class="metric"><div class="v">${v}</div><div class="k">${k}</div></div>`)
    .join("");
}

async function loadHistory() {
  const rows = await api("/api/predictions?limit=20");
  $("history").innerHTML = rows.length
    ? rows.map((r) => `
      <tr data-testid="history-row">
        <td>${r.id}</td>
        <td>${new Date(r.created_at).toLocaleString("ro-RO")}</td>
        <td>${escapeHtml(r.filename)}</td>
        <td><span class="pill ${r.label}">${LABELS[r.label]}</span></td>
        <td>${pct(r.confidence)}</td>
        <td>${r.feedback_label ? `<span class="pill ${r.feedback_label}">${LABELS[r.feedback_label]}</span>` : "–"}</td>
        <td>${r.inference_ms} ms</td>
      </tr>`).join("")
    : `<tr><td colspan="7" class="muted">Nicio analiză încă.</td></tr>`;
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

function showError(msg) {
  $("error").textContent = msg;
  $("error").hidden = !msg;
}

async function analyze(file) {
  showError("");
  if (!file) return;
  if (file.size > 10 * 1024 * 1024) return showError("Fișierul depășește 10 MB.");
  const zone = $("dropzone");
  zone.classList.add("busy");
  const form = new FormData();
  form.append("file", file);
  try {
    const r = await api("/api/predict", { method: "POST", body: form });
    currentId = r.id;
    $("preview").src = URL.createObjectURL(file);
    $("gradcam").src = "data:image/png;base64," + r.gradcam_png_base64;
    $("verdict-badge").textContent = r.label_ro;
    $("verdict-badge").className = "badge " + r.label;
    $("confidence").textContent = pct(r.confidence);
    $("bars").innerHTML = Object.entries(r.probabilities).map(([k, v]) => `
      <div class="bar-row"><span>${LABELS[k]}</span>
        <div class="bar"><span style="width:${v * 100}%;background:${COLORS[k]}"></span></div>
        <span>${pct(v)}</span></div>`).join("");
    $("meta").textContent = `Analiza #${r.id} · model ${r.model} · ${r.inference_ms} ms`;
    $("fb-msg").textContent = "";
    $("result").hidden = false;
    $("result").scrollIntoView({ behavior: "smooth" });
    loadHistory();
    loadStats();
  } catch (e) {
    showError(e.message);
  } finally {
    zone.classList.remove("busy");
    $("file-input").value = "";
  }
}

async function sendFeedback(label) {
  if (!currentId) return;
  try {
    await api(`/api/predictions/${currentId}/feedback`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ true_label: label }),
    });
    $("fb-msg").textContent = `Feedback salvat: ${LABELS[label]}`;
    loadHistory();
    loadStats();
  } catch (e) {
    $("fb-msg").textContent = "Eroare: " + e.message;
  }
}

// --- evenimente
$("file-input").addEventListener("change", (e) => analyze(e.target.files[0]));
const zone = $("dropzone");
["dragenter", "dragover"].forEach((ev) => zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.remove("drag"); }));
zone.addEventListener("drop", (e) => analyze(e.dataTransfer.files[0]));
document.querySelectorAll(".fb-buttons button").forEach((b) => b.addEventListener("click", () => sendFeedback(b.dataset.label)));
$("refresh").addEventListener("click", () => { loadHistory(); loadStats(); });

loadHealth();
loadHistory();
loadStats();
