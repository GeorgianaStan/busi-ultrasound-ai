/**
 * Generează prezentarea PowerPoint a proiectului DIN REZULTATELE REALE.
 * Citește reports/*.json, reports/comparatie_modele.csv, artifacts/metadata.json și graficele
 * din reports/figures, apoi scrie presentation/BUSI_AI_prezentare.pptx.
 *
 *   cd presentation && npm install && node build_presentation.js
 *   (sau din rădăcina proiectului: make slides)
 *
 * Notele vorbitorului NU sunt incluse în prezentare (sunt păstrate separat, local).
 * Variabile opționale: BUSI_AUTHOR="Numele tău"  BUSI_REPORTS_DIR=...  BUSI_ARTIFACTS_DIR=...
 */
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");

const ROOT = path.resolve(__dirname, "..");
const REPORTS = process.env.BUSI_REPORTS_DIR || path.join(ROOT, "reports");
const ARTIFACTS = process.env.BUSI_ARTIFACTS_DIR || path.join(ROOT, "artifacts");
const FIG = path.join(REPORTS, "figures");
const OUT = process.env.BUSI_SLIDES_OUT || path.join(__dirname, "BUSI_AI_prezentare.pptx");
const AUTHOR = process.env.BUSI_AUTHOR || "Ioana-Georgiana Stan · Proiect final Machine Learning";
// Calculatorul pe care s-a făcut antrenarea (apare pe slide-ul de antrenare)
const HARDWARE = process.env.BUSI_HARDWARE || "Laptop Intel i7-8565U · 8 GB RAM";

// ---------------------------------------------------------------- paletă (medical: navy + teal, coral = malign)
const COL = {
  navy: "14213D", ink: "1D2433", muted: "6B7385", line: "E3E7EF", soft: "F4F6FA",
  teal: "2A9D8F", tealSoft: "E3F4F1", coral: "E05A3A", coralSoft: "FCE9E4",
  amber: "D9A21B", amberSoft: "FBF3DC", white: "FFFFFF", slate: "577590",
};
const CLASS_RO = { normal: "Normal", benign: "Benign", malignant: "Malign" };
const FONT = "Calibri";

// ---------------------------------------------------------------- date
function readJson(file, required = true) {
  const p = path.join(file);
  if (!fs.existsSync(p)) {
    if (required) throw new Error(`Lipsește ${p}. Rulați întâi: uv run python -m busi.pipeline all`);
    return null;
  }
  return JSON.parse(fs.readFileSync(p, "utf8"));
}
function readCsv(file) {
  const [head, ...rows] = fs.readFileSync(file, "utf8").trim().split(/\r?\n/);
  const cols = head.split(",");
  return rows.map((r) => {
    const vals = r.match(/("[^"]*"|[^,]+|(?<=,)(?=,)|^(?=,)|(?<=,)$)/g) || [];
    const o = {};
    cols.forEach((c, i) => {
      const v = (vals[i] || "").replace(/^"|"$/g, "");
      o[c] = v === "" ? null : isNaN(Number(v)) ? v : Number(v);
    });
    return o;
  });
}
const eda = readJson(path.join(REPORTS, "eda_summary.json"));
const trainInfo = readJson(path.join(REPORTS, "train_info.json"));
const meta = readJson(path.join(ARTIFACTS, "metadata.json"));
const table = readCsv(path.join(REPORTS, "comparatie_modele.csv"));
const finalName = meta.final_model.name;
const T = meta.test_metrics;
const pct = (v) => (v == null ? "–" : `${(v * 100).toFixed(1)}%`);

function countTests() {
  // Numără testele exact ca pytest (inclusiv cazurile parametrizate).
  const { execSync } = require("child_process");
  const cmds = [
    'uv run python -m pytest --collect-only -q -o addopts="" -p no:cacheprovider',
    'python -m pytest --collect-only -q -o addopts="" -p no:cacheprovider',
  ];
  for (const cmd of cmds) {
    try {
      const outText = execSync(cmd, { cwd: ROOT, encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] });
      const ids = outText.split(/\r?\n/).filter((l) => l.includes("::"));
      if (!ids.length) continue;
      const res = { unit: 0, api: 0, e2e: 0 };
      for (const id of ids) {
        if (id.includes("e2e")) res.e2e++;
        else if (id.includes("test_api.py")) res.api++;
        else res.unit++;
      }
      return res;
    } catch (e) { /* încercăm următoarea comandă */ }
  }
  // Rezervă: numără funcțiile de test din fișiere
  const dir = path.join(ROOT, "tests");
  const walk = (d) => fs.readdirSync(d, { withFileTypes: true }).flatMap((e) =>
    e.isDirectory() ? walk(path.join(d, e.name)) : e.name.startsWith("test_") ? [path.join(d, e.name)] : []);
  const res = { unit: 0, api: 0, e2e: 0 };
  for (const f of walk(dir)) {
    const n = (fs.readFileSync(f, "utf8").match(/^def test_/gm) || []).length;
    if (f.includes("e2e")) res.e2e += n;
    else if (f.endsWith("test_api.py")) res.api += n;
    else res.unit += n;
  }
  return res;
}
const tests = countTests();

function topConfusion() {
  const f = path.join(REPORTS, "predictii_test.csv");
  if (!fs.existsSync(f)) return null;
  const counts = {};
  let errors = 0;
  for (const r of readCsv(f)) {
    if (r.label === r.predictie) continue;
    errors++;
    const k = `${CLASS_RO[r.label]} → ${CLASS_RO[r.predictie]}`;
    counts[k] = (counts[k] || 0) + 1;
  }
  const top = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
  return top ? { pair: top[0], n: top[1], errors } : null;
}
const conf = topConfusion();

// ---------------------------------------------------------------- utilitare
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
/** Imagine încadrată (contain) într-o cutie, centrată. */
function addFigure(slide, name, x, y, w, h, alt) {
  const file = path.join(FIG, name);
  if (!fs.existsSync(file)) return;
  const s = pngSize(file);
  const r = Math.min(w / s.w, h / s.h);
  const iw = s.w * r, ih = s.h * r;
  slide.addImage({ path: file, x: x + (w - iw) / 2, y: y + (h - ih) / 2, w: iw, h: ih,
                   altText: alt || name, objectName: `fig-${name}` });
}
async function icon(Comp, color, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: `#${color}`, size: String(size) }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}
async function iconCircle(slide, Comp, x, y, d, bg, fg = COL.white) {
  slide.addShape("ellipse", { x, y, w: d, h: d, fill: { color: bg }, line: { color: bg }, objectName: "icon-circle" });
  const p = d * 0.26;
  slide.addImage({ data: await icon(Comp, fg), x: x + p, y: y + p, w: d - 2 * p, h: d - 2 * p, objectName: "icon" });
}
function card(slide, x, y, w, h, fill = COL.soft) {
  slide.addShape("roundRect", { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.12, objectName: "card" });
}
function text(slide, t, opts) {
  slide.addText(t, { fontFace: FONT, color: COL.ink, margin: 0, isTextBox: true, valign: "top", ...opts });
}
function stat(slide, value, label, x, y, w, color) {
  text(slide, value, { x, y, w, h: 0.62, fontSize: 32, bold: true, color });
  text(slide, label, { x, y: y + 0.62, w, h: 0.4, fontSize: 12, color: COL.muted });
}

// ---------------------------------------------------------------- prezentare
async function build() {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
  pres.author = AUTHOR;
  pres.title = "BUSI AI - Clasificarea ecografiilor mamare";
  pres.theme = { headFontFace: FONT, bodyFontFace: FONT };

  pres.defineSlideMaster({
    title: "DARK",
    background: { color: COL.navy },
    objects: [],
  });
  pres.defineSlideMaster({
    title: "CONTENT",
    background: { color: COL.white },
    margin: [0.4, 0.5, 0.4, 0.5],
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.28, w: 9, h: 0.62,
          fontFace: FONT, fontSize: 26, bold: true, color: COL.navy, valign: "middle", align: "left", margin: 0 },
          text: "" } },
      { text: { text: "BUSI AI · Clasificarea ecografiilor mamare", options: {
          x: 0.5, y: 5.25, w: 6, h: 0.25, fontFace: FONT, fontSize: 9, color: COL.muted, margin: 0 } } },
    ],
    slideNumber: { x: 9.1, y: 5.25, w: 0.4, h: 0.25, fontFace: FONT, fontSize: 9, color: COL.muted, align: "right" },
  });

  const content = (section, title) => {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
    s.addText(title, { placeholder: "title" });
    return s;
  };

  // ============ 1. Titlu
  pres.addSection({ title: "Introducere" });
  let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Introducere" });
  await iconCircle(s, fa.FaStethoscope, 0.7, 0.9, 0.9, COL.teal);
  text(s, "BUSI AI", { x: 0.7, y: 2.0, w: 8.5, h: 0.8, fontSize: 44, bold: true, color: COL.white });
  text(s, "Clasificarea ecografiilor mamare cu Deep Learning", { x: 0.7, y: 2.8, w: 8.5, h: 0.5, fontSize: 22, color: "CADCFC" });
  text(s, "Normal · Benign · Malign — cu explicabilitate Grad-CAM, API, interfață web și CI/CD",
       { x: 0.7, y: 3.35, w: 8.5, h: 0.4, fontSize: 14, color: "9FB0CC", italic: true });
  text(s, AUTHOR, { x: 0.7, y: 4.6, w: 8.5, h: 0.35, fontSize: 14, color: COL.white });

  // ============ 2. Problema
  s = content("Introducere", "Problema: triajul ecografiilor mamare");
  const prob = [
    [fa.FaHospital, COL.teal, "Context", "Rețea de clinici de imagistică: volum mare de ecografii, interpretare dependentă de experiența medicului."],
    [fa.FaBrain, COL.slate, "Soluția", "Model care clasifică fiecare ecografie în Normal / Benign / Malign și arată zona pe care s-a bazat."],
    [fa.FaUserMd, COL.coral, "Impact", "Cazurile suspecte ajung primele la medic; un „al doilea cititor” care reduce riscul de a rata un cancer."],
  ];
  for (let i = 0; i < prob.length; i++) {
    const [ic, c, h, b] = prob[i];
    const y = 1.15 + i * 1.1;
    await iconCircle(s, ic, 0.5, y, 0.62, c);
    text(s, h, { x: 1.3, y: y - 0.02, w: 4.6, h: 0.32, fontSize: 16, bold: true, color: COL.navy });
    text(s, b, { x: 1.3, y: y + 0.3, w: 4.6, h: 0.65, fontSize: 13, color: COL.ink });
  }
  card(s, 6.3, 1.15, 3.2, 3.3, COL.coralSoft);
  text(s, "Metrica principală", { x: 6.55, y: 1.35, w: 2.8, h: 0.3, fontSize: 13, bold: true, color: COL.coral });
  text(s, "Recall malign", { x: 6.55, y: 1.7, w: 2.8, h: 0.5, fontSize: 26, bold: true, color: COL.navy });
  text(s, "Un cancer ratat (fals negativ) e mult mai grav decât o alarmă falsă, care înseamnă doar o investigație în plus.\n\nModelul sprijină medicul, nu îl înlocuiește.",
       { x: 6.55, y: 2.3, w: 2.75, h: 2.0, fontSize: 12.5, color: COL.ink });

  // ============ 3. Dataset
  pres.addSection({ title: "Date" });
  s = content("Date", "Datele: BUSI — 780 de ecografii reale");
  const cc = eda.class_counts;
  stat(s, String(eda.n_images), "imagini după curățare", 0.5, 1.1, 2.2, COL.navy);
  stat(s, "600", "paciente (25–75 ani)", 0.5, 2.15, 2.2, COL.navy);
  stat(s, `${eda.imbalance_ratio}×`, "dezechilibru între clase", 0.5, 3.2, 2.2, COL.coral);
  s.addChart(pres.charts.BAR, [{ name: "Imagini", labels: ["Normal", "Benign", "Malign"],
      values: [cc.normal, cc.benign, cc.malignant] }], {
    x: 2.9, y: 1.0, w: 3.6, h: 3.4, barDir: "col", chartColors: [COL.teal, COL.amber, COL.coral],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 12, dataLabelFontFace: "+mn-lt",
    showLegend: false, showTitle: true, title: "Imagini per clasă", titleFontSize: 13, titleFontFace: "+mn-lt",
    titleColor: COL.navy, catAxisLabelFontFace: "+mn-lt", valAxisHidden: true,
    catAxisLabelColor: COL.muted, valGridLine: { style: "none" }, catGridLine: { style: "none" },
    objectName: "chart-classes",
  });
  card(s, 6.75, 1.0, 2.75, 3.5, COL.soft);
  text(s, "Sursa", { x: 6.95, y: 1.15, w: 2.4, h: 0.3, fontSize: 13, bold: true, color: COL.teal });
  text(s, "Kaggle — Breast Ultrasound Images Dataset\nAl-Dhabyani et al., Data in Brief, 2020\nLicență CC0", { x: 6.95, y: 1.45, w: 2.4, h: 0.9, fontSize: 11, color: COL.ink });
  text(s, "Capcana evitată", { x: 6.95, y: 2.5, w: 2.4, h: 0.3, fontSize: 13, bold: true, color: COL.coral });
  text(s, "Măștile tumorilor stau în același folder cu imaginile. Unele copii ale setului le amestecă (~1.578 de „imagini”). Noi le-am separat explicit.",
       { x: 6.95, y: 2.8, w: 2.4, h: 1.6, fontSize: 11, color: COL.ink });

  // ============ 4. EDA vizual
  s = content("Date", "Cum arată datele");
  addFigure(s, "02_exemple_imagini.png", 0.5, 1.0, 5.6, 4.1, "Mozaic de ecografii pe clase");
  const obs = [
    ["Benign", "forme ovale, margini netede", COL.amber],
    ["Malign", "forme neregulate, margini neclare, umbră", COL.coral],
    ["Normal", "țesut în straturi, fără masă", COL.teal],
  ];
  obs.forEach(([h, b, c], i) => {
    const y = 1.1 + i * 0.95;
    card(s, 6.4, y, 3.1, 0.8, COL.soft);
    text(s, h, { x: 6.6, y: y + 0.1, w: 2.8, h: 0.3, fontSize: 14, bold: true, color: c });
    text(s, b, { x: 6.6, y: y + 0.4, w: 2.8, h: 0.35, fontSize: 12 });
  });
  text(s, `Dimensiuni foarte diferite (mediană ${eda.median_width}×${eda.median_height} px) → redimensionare la 224×224.`,
       { x: 6.4, y: 4.0, w: 3.1, h: 0.8, fontSize: 12, italic: true, color: COL.muted });

  // ============ 5. EDA descoperiri
  s = content("Date", "Ce am descoperit în EDA");
  addFigure(s, "07_suprafata_tumora.png", 0.5, 1.0, 4.4, 2.75, "Suprafața tumorii pe clase");
  addFigure(s, "08_calitatea_datelor.png", 5.1, 1.0, 4.4, 2.75, "Calitatea datelor");
  const mt = eda.median_tumor_area_pct || {};
  text(s, [
    { text: `Tumorile maligne sunt mai mari: mediana ${mt.malignant ?? "–"}% din imagine vs ${mt.benign ?? "–"}% la benigne.`, options: { bullet: true, breakLine: true } },
    { text: `${eda.multi_mask_images} imagini au mai multe tumori → măștile au fost unite.`, options: { bullet: true, breakLine: true } },
    { text: (eda.cleaning.conflicting_labels_removed ? `O imagine apărea în 2 clase diferite → am eliminat ambele copii (${eda.cleaning.initial} → ${eda.cleaning.final}).` : `${eda.cleaning.exact_duplicates_removed ?? 0} duplicate exacte eliminate.`), options: { bullet: true } },
  ], { x: 0.5, y: 3.9, w: 9, h: 1.2, fontSize: 13, paraSpaceAfter: 4 });

  // ============ 6. Preprocesare
  pres.addSection({ title: "Metodologie" });
  s = content("Metodologie", "Preprocesare: de la imagine brută la tensor");
  const steps = [
    ["Curățare", "duplicate, măști separate"], ["Resize", "224 × 224, 3 canale"],
    ["Normalizare", "/255 + media ImageNet"], ["Split 70/15/15", "544 / 117 / 117, stratificat"],
    ["Augmentare", "flip, rotație, zoom, contrast"],
  ];
  steps.forEach(([h, b], i) => {
    const x = 0.5 + i * 1.84;
    card(s, x, 1.1, 1.66, 1.25, i === 4 ? COL.tealSoft : COL.soft);
    text(s, `${i + 1}`, { x: x + 0.15, y: 1.18, w: 0.4, h: 0.35, fontSize: 18, bold: true, color: COL.teal });
    text(s, h, { x: x + 0.15, y: 1.52, w: 1.4, h: 0.3, fontSize: 13, bold: true, color: COL.navy });
    text(s, b, { x: x + 0.15, y: 1.82, w: 1.4, h: 0.5, fontSize: 10.5, color: COL.muted });
  });
  addFigure(s, "10_augmentare.png", 0.5, 2.55, 9, 1.75, "Exemple de augmentare");
  text(s, "Augmentarea simulează variațiile reale dintre aparate și reduce overfitting-ul pe un set mic. Ponderile pe clase compensează dezechilibrul.",
       { x: 0.5, y: 4.45, w: 9, h: 0.6, fontSize: 13, italic: true, color: COL.ink });

  // ============ 7. Modele
  s = content("Metodologie", "3 modele comparate + ensemble");
  const models = [
    ["CNN simplu", fa.FaLayerGroup, COL.slate, "Rețea proprie, 4 blocuri convoluționale. Baseline: cât reușim fără cunoștințe anterioare."],
    ["ResNet18", fa.FaProjectDiagram, COL.teal, "Pre-antrenat pe ImageNet. Conexiuni reziduale → rețea adâncă și stabilă."],
    ["EfficientNet-B0", fa.FaBolt, COL.amber, "Pre-antrenat, arhitectură modernă: acuratețe mare cu puțini parametri."],
  ];
  for (let i = 0; i < models.length; i++) {
    const [n, ic, c, d] = models[i];
    const x = 0.5 + i * 3.05;
    card(s, x, 1.05, 2.85, 2.75, COL.soft);
    await iconCircle(s, ic, x + 0.2, 1.25, 0.6, c);
    text(s, n, { x: x + 0.2, y: 1.95, w: 2.5, h: 0.35, fontSize: 16, bold: true, color: COL.navy });
    const p = trainInfo[n] ? `${(trainInfo[n].params / 1e6).toFixed(1)} mil. parametri` : "";
    text(s, p, { x: x + 0.2, y: 2.3, w: 2.5, h: 0.3, fontSize: 11, color: c, bold: true });
    text(s, d, { x: x + 0.2, y: 2.62, w: 2.5, h: 1.1, fontSize: 11.5 });
  }
  card(s, 0.5, 4.0, 9, 0.95, COL.tealSoft);
  text(s, [
    { text: "Transfer learning: ", options: { bold: true, color: COL.teal } },
    { text: "cu doar ~550 de imagini de antrenare, pornim de la rețele care au învățat deja margini, texturi și forme pe 1,2 milioane de imagini. Ensemble = media probabilităților celor mai bune 2 modele." },
  ], { x: 0.7, y: 4.1, w: 8.6, h: 0.8, fontSize: 12.5, valign: "middle" });

  // ============ 8. Antrenare
  s = content("Metodologie", "Antrenare și monitorizare");
  addFigure(s, "11_curbe_antrenare.png", 0.4, 0.95, 6.0, 4.2, "Curbe de antrenare");
  const tl = [
    ["Loss", "CrossEntropy ponderat pe clase"], ["Optimizator", "AdamW + cosine annealing"],
    ["Checkpoint", "epoca cu cel mai bun F1 pe validare"],
  ];
  tl.forEach(([h, b], i) => {
    const y = 1.05 + i * 0.95;
    card(s, 6.65, y, 2.85, 0.8, COL.soft);
    text(s, h, { x: 6.85, y: y + 0.1, w: 2.5, h: 0.3, fontSize: 13, bold: true, color: COL.teal });
    text(s, b, { x: 6.85, y: y + 0.4, w: 2.5, h: 0.35, fontSize: 11.5 });
  });
  const short = (n) => n.replace("EfficientNet-B0", "EffNet").replace("CNN simplu", "CNN");
  const ep = Object.entries(trainInfo).map(([n, v]) => `${short(n)} ${v.epochs}`).join(" · ");
  const best = Object.entries(trainInfo).map(([n, v]) => `${short(n)} ${v.best_epoch}`).join(" · ");
  card(s, 6.65, 3.9, 2.85, 1.15, COL.amberSoft);
  text(s, "Resurse: antrenare pe CPU", { x: 6.85, y: 3.98, w: 2.5, h: 0.28, fontSize: 12, bold: true, color: COL.navy });
  text(s, `${HARDWARE}\nEpoci: ${ep}\nCea mai bună epocă: ${best}`,
       { x: 6.85, y: 4.27, w: 2.55, h: 0.75, fontSize: 9.5, color: COL.ink });

  // ============ 9. Rezultate
  pres.addSection({ title: "Rezultate" });
  s = content("Rezultate", "Rezultate pe setul de test");
  const kpi = [
    [pct(T.accuracy), "Accuracy", COL.navy], [pct(T.f1_macro), "F1 macro", COL.navy],
    [pct(T.recall_malignant), "Recall malign", COL.coral], [T.auc_macro == null ? "–" : T.auc_macro.toFixed(3), "AUC (ROC)", COL.teal],
  ];
  kpi.forEach(([v, l, c], i) => {
    const x = 0.5 + (i % 2) * 2.3, y = 1.1 + Math.floor(i / 2) * 1.35;
    card(s, x, y, 2.1, 1.15, COL.soft);
    stat(s, v, l, x + 0.2, y + 0.12, 1.8, c);
  });
  text(s, `Model final: ${finalName}. Evaluare pe ${meta.n_test} imagini nevăzute la antrenare; modelul a fost ales după F1 pe validare.`,
       { x: 0.5, y: 3.95, w: 4.4, h: 0.9, fontSize: 12, italic: true, color: COL.muted });
  addFigure(s, "13_confusion_model_final.png", 5.1, 0.95, 4.4, 4.15, "Confusion matrix model final");

  // ============ 10. Comparație
  s = content("Rezultate", "Comparația modelelor");
  const names = table.map((r) => r.model.replace(/^Ensemble \((.*)\)$/, "Ensemble"));
  s.addChart(pres.charts.BAR, [
    { name: "F1 macro", labels: names, values: table.map((r) => +(r.f1_macro || 0).toFixed(3)) },
    { name: "Recall malign", labels: names, values: table.map((r) => +(r.recall_malignant || 0).toFixed(3)) },
    { name: "Accuracy", labels: names, values: table.map((r) => +(r.accuracy || 0).toFixed(3)) },
  ], {
    x: 0.4, y: 0.95, w: 5.9, h: 4.15, barDir: "col", barGrouping: "clustered",
    chartColors: [COL.teal, COL.coral, COL.slate], showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "0%", dataLabelFontSize: 8, dataLabelFontFace: "+mn-lt", valAxisMaxVal: 1, valAxisHidden: true,
    valGridLine: { style: "none" }, catGridLine: { style: "none" }, catAxisLabelColor: COL.muted,
    catAxisLabelFontSize: 10, catAxisLabelFontFace: "+mn-lt", showLegend: true, legendPos: "b", legendFontSize: 10,
    legendFontFace: "+mn-lt", objectName: "chart-comparison",
  });
  const rows = [["Model", "F1 val", "Param."]].concat(table.map((r) => [
    r.model.startsWith("Ensemble") ? "Ensemble" : r.model, (r.val_f1_macro || 0).toFixed(3), `${r.params_mil}M`]));
  s.addTable(rows.map((r, i) => r.map((c) => ({ text: String(c), options: {
      bold: i === 0 || (table[i - 1] && table[i - 1].model === finalName),
      color: i === 0 ? COL.white : COL.ink, fill: { color: i === 0 ? COL.navy : (table[i - 1] && table[i - 1].model === finalName) ? COL.tealSoft : COL.white },
    } }))), { x: 6.5, y: 1.05, w: 3.0, colW: [1.5, 0.75, 0.75], fontFace: FONT, fontSize: 10.5,
    border: { type: "solid", color: COL.line, pt: 0.75 }, rowH: 0.36, objectName: "table-models" });
  text(s, `Model final: ${finalName}\n(cel mai bun F1 pe validare)`, { x: 6.5, y: 3.4, w: 3.0, h: 0.7, fontSize: 12, bold: true, color: COL.teal });
  text(s, "Transfer learning bate clar CNN-ul antrenat de la zero.", { x: 6.5, y: 4.15, w: 3.0, h: 0.6, fontSize: 11.5, italic: true, color: COL.muted });

  // ============ 11. Grad-CAM
  s = content("Rezultate", "Explicabilitate: unde „se uită” modelul");
  addFigure(s, "17_gradcam.png", 0.4, 0.95, 9.2, 3.25, "Grad-CAM");
  const pg = meta.gradcam_pointing_game || {};
  card(s, 0.5, 4.3, 9, 0.8, COL.tealSoft);
  text(s, [
    { text: pg.hit_rate == null ? "–" : `${Math.round(pg.hit_rate * 100)}%  `, options: { bold: true, fontSize: 22, color: COL.teal } },
    { text: "din tumorile din setul de test: punctul cel mai „fierbinte” al hărții Grad-CAM cade în interiorul conturului desenat de medic.", options: { fontSize: 12.5 } },
  ], { x: 0.7, y: 4.35, w: 8.6, h: 0.7, valign: "middle" });

  // ============ 12. Erori
  s = content("Rezultate", "Analiza erorilor");
  addFigure(s, "16_analiza_erori.png", 0.4, 0.95, 5.9, 4.2, "Exemple de erori");
  const lessons = [
    [fa.FaExclamationTriangle, COL.coral, conf ? `Real ${conf.pair}` : "Benign ↔ Malign",
      conf ? `cea mai frecventă greșeală: ${conf.n} din ${conf.errors}` : "distincția cea mai grea, și pentru medici"],
    [fa.FaImage, COL.amber, "Calitatea imaginii", "contrast slab, tumori mici, marcaje ale aparatului"],
    [fa.FaLightbulb, COL.teal, "Ce aș face", "prag de decizie ajustat pentru recall malign ≥ 95%"],
  ];
  for (let i = 0; i < lessons.length; i++) {
    const [ic, c, h, b] = lessons[i];
    const y = 1.05 + i * 1.3;
    await iconCircle(s, ic, 6.55, y, 0.5, c);
    text(s, h, { x: 7.2, y, w: 2.3, h: 0.3, fontSize: 13, bold: true, color: COL.navy });
    text(s, b, { x: 7.2, y: y + 0.32, w: 2.3, h: 0.8, fontSize: 11.5 });
  }

  // ============ 13. Arhitectura aplicației
  pres.addSection({ title: "Produs" });
  s = content("Produs", "De la model la aplicație");
  const boxes = [
    ["Interfață web", "upload, Grad-CAM, istoric, feedback", fa.FaDesktop, COL.teal],
    ["API REST · FastAPI", "/predict · /predictions · /stats · /docs", fa.FaServer, COL.navy],
    ["Model PyTorch", `${finalName} + Grad-CAM`, fa.FaBrain, COL.slate],
    ["Bază de date", "SQLite / SQLAlchemy: fiecare predicție + feedback medic", fa.FaDatabase, COL.amber],
  ];
  for (let i = 0; i < boxes.length; i++) {
    const [h, b, ic, c] = boxes[i];
    const x = 0.5 + i * 2.35;
    card(s, x, 1.25, 2.05, 2.05, COL.soft);
    await iconCircle(s, ic, x + 0.72, 1.4, 0.6, c);
    text(s, h, { x: x + 0.12, y: 2.1, w: 1.81, h: 0.35, fontSize: 13, bold: true, color: COL.navy, align: "center" });
    text(s, b, { x: x + 0.12, y: 2.45, w: 1.81, h: 0.8, fontSize: 10.5, color: COL.muted, align: "center" });
    if (i < boxes.length - 1)
      s.addShape("rightArrow", { x: x + 2.08, y: 2.1, w: 0.24, h: 0.3, fill: { color: COL.line }, line: { color: COL.line }, objectName: "arrow" });
  }
  card(s, 0.5, 3.6, 9, 1.35, COL.tealSoft);
  text(s, [
    { text: "Pipeline ML reproductibil: ", options: { bold: true, color: COL.teal, breakLine: true } },
    { text: "uv sync  →  uv run python -m busi.pipeline all: date → EDA → antrenare 3 modele → evaluare → model salvat. ", options: { breakLine: true } },
    { text: "Rulează integral local; setări în settings.env; aplicația: uv run python -m uvicorn busi.api.main:app" },
  ], { x: 0.7, y: 3.72, w: 8.6, h: 1.15, fontSize: 12.5 });

  // ============ 14. Calitate (QA)
  s = content("Produs", "Calitate: testat automat ca un produs real");
  const q = [
    [String(tests.unit), "teste unitare + pipeline", "date, split, modele, Grad-CAM, metrici", COL.teal],
    [String(tests.api), "teste de API", "contract, validări 400/413/415/422, DB", COL.navy],
    [String(tests.e2e), "teste E2E Playwright", "fluxul real al utilizatorului în browser", COL.coral],
  ];
  q.forEach(([v, l, d], i) => {
    const y = 1.05 + i * 1.12;
    card(s, 0.5, y, 4.3, 0.98, COL.soft);
    text(s, v, { x: 0.7, y: y + 0.12, w: 0.9, h: 0.7, fontSize: 32, bold: true, color: q[i][3], valign: "middle" });
    text(s, l, { x: 1.65, y: y + 0.14, w: 3.0, h: 0.32, fontSize: 14, bold: true, color: COL.navy });
    text(s, d, { x: 1.65, y: y + 0.48, w: 3.0, h: 0.4, fontSize: 11, color: COL.muted });
  });
  text(s, "CI/CD · GitHub Actions (la fiecare push)", { x: 5.2, y: 1.05, w: 4.3, h: 0.35, fontSize: 14, bold: true, color: COL.navy });
  const ci = ["Lint (ruff)", "Teste + coverage", "E2E Playwright", "Build Docker"];
  ci.forEach((c, i) => {
    const y = 1.5 + i * 0.72;
    s.addShape("roundRect", { x: 5.2, y, w: 4.3, h: 0.55, fill: { color: i === 2 ? COL.coralSoft : COL.tealSoft },
      line: { color: i === 2 ? COL.coralSoft : COL.tealSoft }, rectRadius: 0.1, objectName: "ci-step" });
    text(s, `${i + 1}`, { x: 5.35, y, w: 0.35, h: 0.55, fontSize: 16, bold: true, color: COL.teal, valign: "middle" });
    text(s, c, { x: 5.75, y, w: 3.6, h: 0.55, fontSize: 13, valign: "middle" });
  });
  text(s, "Testele rulează pe un set sintetic generat automat: rapide, fără date reale.",
       { x: 0.5, y: 4.5, w: 9, h: 0.4, fontSize: 11.5, italic: true, color: COL.muted });

  // ============ 15. Demo
  s = pres.addSlide({ masterName: "DARK", sectionTitle: "Produs" });
  await iconCircle(s, fa.FaPlay, 0.7, 1.0, 0.8, COL.coral);
  text(s, "Demo live", { x: 0.7, y: 2.0, w: 8, h: 0.7, fontSize: 40, bold: true, color: COL.white });
  text(s, [
    { text: "Aplicația pornită local  →  http://localhost:8000", options: { breakLine: true, bold: true, color: "CADCFC" } },
    { text: "1. Încarc o ecografie malignă din setul de test", options: { breakLine: true } },
    { text: "2. Probabilități + harta Grad-CAM", options: { breakLine: true } },
    { text: "3. Feedback medic → salvat în baza de date → istoric", options: { breakLine: true } },
    { text: "4. Swagger /docs: API-ul documentat automat" },
  ], { x: 0.7, y: 2.8, w: 8.5, h: 2.2, fontSize: 15, color: COL.white, paraSpaceAfter: 4 });

  // ============ 16. Concluzii
  pres.addSection({ title: "Final" });
  s = content("Final", "Concluzii, limitări și pași următori");
  const cols = [
    ["Ce am obținut", COL.teal, COL.tealSoft, ["Sistem complet: date → model → API → UI → DB", "Transfer learning bate CNN-ul de la zero", "Explicabil (Grad-CAM) și testat automat"]],
    ["Limitări", COL.coral, COL.coralSoft, ["Set mic, un singur spital și aparat", "Fără ID pacientă: posibile imagini înrudite în train/test", "Nu e dispozitiv medical validat clinic"]],
    ["Pași următori", COL.slate, COL.soft, ["Validare externă pe alt set", "Cross-validation 5-fold", "Prag optimizat pentru recall malign", "Reantrenare din feedback-ul medicilor"]],
  ];
  cols.forEach(([h, c, bg, items], i) => {
    const x = 0.5 + i * 3.05;
    card(s, x, 1.05, 2.85, 3.0, bg);
    text(s, h, { x: x + 0.2, y: 1.2, w: 2.5, h: 0.35, fontSize: 16, bold: true, color: c });
    text(s, items.map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < items.length - 1 } })),
         { x: x + 0.2, y: 1.65, w: 2.5, h: 2.3, fontSize: 12, paraSpaceAfter: 6 });
  });
  text(s, "Un model bun pe hârtie nu ajunge: în medicină contează recall-ul pe malign, explicabilitatea și un sistem pe care îl poți testa și monitoriza.",
       { x: 0.5, y: 4.3, w: 9, h: 0.6, fontSize: 13, italic: true, color: COL.navy });

  // ============ 17. Mulțumesc
  s = pres.addSlide({ masterName: "DARK", sectionTitle: "Final" });
  text(s, "Mulțumesc!", { x: 0.7, y: 1.7, w: 8.5, h: 0.9, fontSize: 48, bold: true, color: COL.white });
  text(s, "Întrebări?", { x: 0.7, y: 2.6, w: 8.5, h: 0.6, fontSize: 24, color: "CADCFC" });
  await iconCircle(s, fa.FaGithub, 0.7, 3.7, 0.55, COL.teal);
  text(s, "Cod, teste și rezultate: GitHub · notebooks/proiect_ecografii_mamare.ipynb", { x: 1.45, y: 3.75, w: 8, h: 0.45, fontSize: 13, color: COL.white, valign: "middle" });

  // Fișierul zip nu trebuie să conțină intrări de tip folder (unele servicii cloud refuză fișierul)
  const JSZip = require("jszip");
  const zip = await JSZip.loadAsync(await pres.write({ outputType: "nodebuffer" }));
  const clean = new JSZip();
  for (const [k, f] of Object.entries(zip.files)) if (!f.dir) clean.file(k, await f.async("nodebuffer"), { createFolders: false });
  fs.writeFileSync(OUT, await clean.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  console.log("Prezentare generată:", OUT);
}

build().catch((e) => { console.error(e.message || e); process.exit(1); });
