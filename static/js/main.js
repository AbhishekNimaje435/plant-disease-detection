// ---------- Elements ----------
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const previewWrap = document.getElementById("previewWrap");
const previewImg = document.getElementById("previewImg");
const analyzeBtn = document.getElementById("analyzeBtn");
const errorMsg = document.getElementById("errorMsg");
const loader = document.getElementById("loader");
const result = document.getElementById("result");
const placeholder = document.getElementById("resultPlaceholder");

let selectedFile = null;
let gradcamSrc = null;
let originalSrc = null;

const ALLOWED_TYPES = ["image/jpeg", "image/png"];
const MAX_SIZE = 5 * 1024 * 1024;
const REQUEST_TIMEOUT_MS = 180000; // 3 minutes
const HISTORY_KEY = "plantDoctorHistory";
const MAX_HISTORY = 50;

// ---------- Page routing (hash based) ----------
const ROUTES = ["home", "upload", "history", "about"];

function route() {
  let page = location.hash.replace("#", "") || "home";
  if (!ROUTES.includes(page)) page = "home";

  document.querySelectorAll(".view").forEach((v) =>
    v.classList.toggle("hidden", v.id !== "view-" + page)
  );
  document.querySelectorAll(".nav-item").forEach((a) =>
    a.classList.toggle("active", a.dataset.route === page)
  );

  if (page === "history") renderHistory();
  window.scrollTo({ top: 0, behavior: "auto" });
}

window.addEventListener("hashchange", route);
route();

// ---------- Upload handling ----------
dropzone.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));

["dragenter", "dragover"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  })
);

["dragleave", "drop"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  })
);

dropzone.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));

function handleFile(file) {
  hideError();
  if (!file) return;

  if (!ALLOWED_TYPES.includes(file.type)) {
    return showError("Please upload only a JPG or PNG image.");
  }
  if (file.size > MAX_SIZE) {
    return showError("File is larger than 5 MB.");
  }

  selectedFile = file;
  originalSrc = URL.createObjectURL(file);
  previewImg.src = originalSrc;
  previewWrap.classList.remove("hidden");
  analyzeBtn.disabled = false;
  result.classList.add("hidden");
  placeholder.classList.remove("hidden");
}

// ---------- Prediction ----------
analyzeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;

  hideError();
  result.classList.add("hidden");
  placeholder.classList.add("hidden");
  loader.classList.remove("hidden");
  analyzeBtn.disabled = true;

  const formData = new FormData();
  formData.append("image", selectedFile);

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  let ok = false;
  try {
    const res = await fetch("/predict", {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });

    const text = await res.text();
    let data = null;
    try {
      data = JSON.parse(text);
    } catch {
      data = null;
    }

    if (!res.ok) {
      const msg =
        (data && data.error) ||
        `Server error (${res.status}). The server may be starting up. Please try again in a minute.`;
      throw new Error(msg);
    }
    if (!data) {
      throw new Error("Unexpected response from server. Please try again.");
    }

    gradcamSrc = null;
    renderResult(data);
    addHistory(data);
    ok = true;

    // Grad-CAM alag request mein aata hai, prediction ke baad
    fetchGradcam(selectedFile, data.class_index);
  } catch (err) {
    if (err.name === "AbortError") {
      showError("Server is taking too long. Please try again in a minute.");
    } else {
      showError(err.message || "Something went wrong.");
    }
  } finally {
    clearTimeout(timer);
    loader.classList.add("hidden");
    analyzeBtn.disabled = false;
    if (!ok) placeholder.classList.remove("hidden");
  }
});

// ---------- Grad-CAM (separate request) ----------
async function fetchGradcam(file, classIndex) {
  const fd = new FormData();
  fd.append("image", file);
  fd.append("class_index", classIndex);
  try {
    const res = await fetch("/gradcam", { method: "POST", body: fd });
    const data = await res.json();
    if (res.ok && data.gradcam) {
      gradcamSrc = "data:image/png;base64," + data.gradcam;
      const gradTab = document.querySelector('.tab[data-view="gradcam"]');
      if (gradTab.classList.contains("active")) setView("gradcam");
    }
  } catch {
    // Heatmap fail ho to sirf original dikhega, prediction par asar nahi
  }
}

// ---------- Rendering result ----------
function renderResult(data) {
  document.getElementById("diseaseName").textContent = data.prediction;
  document.getElementById("confValue").textContent = data.confidence + "%";
  document.getElementById("recommendation").textContent =
    `${data.recommendation.action} (Severity: ${data.recommendation.severity})`;

  const badge = document.getElementById("statusBadge");
  badge.textContent = data.is_healthy ? "Healthy" : "Diseased";
  badge.className = "badge " + (data.is_healthy ? "healthy" : "disease");

  const list = document.getElementById("top3List");
  list.innerHTML = "";
  data.top3.forEach((item) => {
    const li = document.createElement("li");
    li.innerHTML = `<span>${escapeHtml(item.label)}</span><strong>${item.confidence}%</strong>`;
    list.appendChild(li);
  });

  setView("original");
  result.classList.remove("hidden");
  placeholder.classList.add("hidden");

  const bar = document.getElementById("confBar");
  bar.style.width = "0%";
  requestAnimationFrame(() => (bar.style.width = data.confidence + "%"));

  result.scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---------- Tabs (Original / Grad-CAM) ----------
document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => setView(tab.dataset.view));
});

function setView(view) {
  if (view === "gradcam" && !gradcamSrc) view = "original";
  document.querySelectorAll(".tab").forEach((t) =>
    t.classList.toggle("active", t.dataset.view === view)
  );
  document.getElementById("resultImg").src =
    view === "gradcam" ? gradcamSrc : originalSrc;
}

// ---------- Prediction history (localStorage) ----------
function getHistory() {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY)) || [];
  } catch {
    return [];
  }
}

function saveHistory(list) {
  localStorage.setItem(HISTORY_KEY, JSON.stringify(list));
}

function addHistory(data) {
  const list = getHistory();
  list.unshift({
    id: Date.now(),
    time: new Date().toLocaleString(),
    prediction: data.prediction,
    confidence: data.confidence,
    healthy: data.is_healthy,
    severity: data.recommendation.severity,
  });
  saveHistory(list.slice(0, MAX_HISTORY));
}

function renderHistory() {
  const list = getHistory();
  const healthyCount = list.filter((i) => i.healthy).length;

  document.getElementById("hTotal").textContent = list.length;
  document.getElementById("hHealthy").textContent = healthyCount;
  document.getElementById("hDisease").textContent = list.length - healthyCount;

  document
    .getElementById("historyEmpty")
    .classList.toggle("hidden", list.length > 0);

  const box = document.getElementById("historyList");
  box.innerHTML = "";

  list.forEach((item) => {
    const row = document.createElement("div");
    row.className = "history-item";
    row.innerHTML = `
      <div class="h-info">
        <div class="h-name">${escapeHtml(item.prediction)}</div>
        <div class="h-meta">${escapeHtml(item.time)} · Severity: ${escapeHtml(item.severity)}</div>
      </div>
      <div class="h-right">
        <span class="h-tag ${item.healthy ? "healthy" : "disease"}">${item.healthy ? "Healthy" : "Diseased"}</span>
        <span class="h-conf">${item.confidence}%</span>
      </div>
    `;
    box.appendChild(row);
  });
}

document.getElementById("clearHistory").addEventListener("click", () => {
  if (!confirm("Clear all prediction history?")) return;
  localStorage.removeItem(HISTORY_KEY);
  renderHistory();
});

// ---------- Helpers ----------
function showError(msg) {
  errorMsg.textContent = msg;
  errorMsg.classList.remove("hidden");
}

function hideError() {
  errorMsg.classList.add("hidden");
}

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])
  );
}