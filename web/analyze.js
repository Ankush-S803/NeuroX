// Analyze page: choose an image -> Analyze scan -> POST /predict -> show the report.
const CLASS_INFO = {
  glioma: ["Glioma", "A tumor that starts in the glial cells, which support the brain's nerve cells."],
  meningioma: ["Meningioma", "A tumor of the meninges, the thin layers that cover the brain."],
  pituitary: ["Pituitary tumor", "A growth in the pituitary gland at the base of the brain."],
  notumor: ["No tumor", "The model sees no tumor in this slice."],
};
const LOW_CONFIDENCE = 0.7; // display rule, not a medical threshold
const ICON_ALERT = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 2 1 18h18L10 2Z" fill="currentColor"/><path d="M10 8v4.5M10 15v.5" stroke="#fff" stroke-width="1.8" stroke-linecap="round"/></svg>';
const ICON_OK = '<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="9" fill="currentColor"/><path d="m6 10.3 2.7 2.7L14 7.5" stroke="#fff" stroke-width="1.9" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>';

const $ = (id) => document.getElementById(id);
const pct = (x) => `${(x * 100).toFixed(1)}%`;
const states = ["state-empty", "state-result", "state-rejected", "state-error"];
let file = null;

function show(state) {
  states.forEach((s) => $(s).classList.toggle("hidden", s !== state));
}

function setView(view) {
  $("img-original").classList.toggle("hidden", view !== "original");
  $("img-cam").classList.toggle("hidden", view !== "cam");
  document.querySelectorAll("#toggle button").forEach((b) =>
    b.setAttribute("aria-pressed", String(b.dataset.view === view)));
}

function chooseFile(f) {
  if (!f) return;
  if (!f.type.startsWith("image/")) {
    show("state-error");
    $("error-text").textContent = "That file is not an image. Choose a JPG, PNG or BMP file.";
    return;
  }
  file = f;
  $("img-original").src = URL.createObjectURL(f);
  $("img-original").classList.remove("hidden");
  $("img-cam").classList.add("hidden");
  $("toggle").classList.add("hidden");
  $("dropzone").classList.add("hidden");
  $("viewer-bar").classList.remove("hidden");
  $("file-name").textContent = f.name;
  $("analyze").disabled = false;
  $("empty-text").textContent = "Ready. Select Analyze scan to run the three checks.";
  show("state-empty");
}

async function analyze() {
  $("analyze").disabled = true;
  $("analyze").textContent = "Analyzing…";
  $("viewer").classList.add("analyzing");
  try {
    const body = new FormData();
    body.append("file", file);
    const resp = await fetch("/predict", { method: "POST", body });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || `Server error ${resp.status}`);
    data.is_mri ? showResult(data) : showRejected(data);
  } catch (err) {
    show("state-error");
    $("error-text").textContent = `Analysis failed: ${err.message}. Check your connection and try again.`;
  } finally {
    $("viewer").classList.remove("analyzing");
    $("analyze").textContent = "Analyze scan";
  }
}

function showResult(d) {
  const [name, desc] = CLASS_INFO[d.prediction];
  const tumor = d.prediction !== "notumor";
  const status = $("status");
  status.className = `status ${tumor ? "alert" : "ok"}`;
  status.innerHTML = `${tumor ? ICON_ALERT : ICON_OK} ${tumor ? "Tumor detected" : "No tumor detected"}`;
  $("finding").textContent = name;
  $("finding-desc").textContent = desc;
  $("conf-value").textContent = pct(d.confidence);
  const bar = $("conf-bar");
  bar.style.background = tumor ? "var(--alert)" : "var(--ok)";
  requestAnimationFrame(() => { bar.style.width = `${d.confidence * 100}%`; });

  const sorted = Object.entries(d.probabilities).sort((a, b) => b[1] - a[1]);
  const low = $("lowconf");
  if (d.confidence < LOW_CONFIDENCE) {
    low.textContent = `Low confidence: the model is unsure between ${name} and ${CLASS_INFO[sorted[1][0]][0]} (${pct(sorted[1][1])}). Treat this result with extra caution.`;
    low.classList.remove("hidden");
  } else {
    low.classList.add("hidden");
  }
  $("prob-list").innerHTML = sorted.map(([c, p], i) => `
    <div class="prob ${i === 0 ? "top" : ""}">
      <span>${CLASS_INFO[c][0]}</span>
      <div class="bar"><span style="width:${p * 100}%"></span></div>
      <span class="pct">${pct(p)}</span>
    </div>`).join("");
  $("tech-list").innerHTML = `
    <li>MRI check passed: reconstruction error ${d.reconstruction_error.toFixed(4)} is below the threshold ${d.threshold.toFixed(4)}.</li>
    <li>Classifier: DenseNet-121, pretrained on ImageNet and fine-tuned on 4 classes.</li>
    <li>Heatmap: Grad-CAM on the last dense block. Brighter areas influenced the prediction more.</li>
    <li>The low-confidence note appears below ${LOW_CONFIDENCE * 100}% confidence. This is a display rule, not a medical threshold.</li>`;

  $("img-cam").src = `data:image/png;base64,${d.heatmap_png_base64}`;
  $("toggle").classList.remove("hidden");
  setView("cam");
  show("state-result");
}

function showRejected(d) {
  $("rej-status").innerHTML = `${ICON_ALERT} MRI check failed`;
  $("rej-tech").innerHTML = `<li>Reconstruction error ${d.reconstruction_error.toFixed(4)} is above the threshold ${d.threshold.toFixed(4)}.</li>
    <li>The threshold lets through 95% of real MRI slices from the validation set.</li>`;
  show("state-rejected");
}

function reset() {
  file = null;
  $("file").value = "";
  ["img-original", "img-cam", "toggle", "viewer-bar"].forEach((id) => $(id).classList.add("hidden"));
  $("dropzone").classList.remove("hidden");
  $("analyze").disabled = true;
  $("empty-text").textContent = "Choose an MRI slice on the left. The report appears here after the analysis.";
  show("state-empty");
}

// ------------------------------------------------------------ events
$("file").addEventListener("change", (e) => chooseFile(e.target.files[0]));
$("analyze").addEventListener("click", analyze);
document.querySelectorAll("[data-reset]").forEach((b) => b.addEventListener("click", reset));
document.querySelectorAll("#toggle button").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
$("change").addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file").click(); } });

const dz = $("viewer");
["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); $("dropzone").classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); $("dropzone").classList.remove("drag"); }));
dz.addEventListener("drop", (e) => chooseFile(e.dataTransfer.files[0]));
