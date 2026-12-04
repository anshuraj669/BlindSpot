const families = [
  ["gauges", "Industrial gauges", "Readings, ranges and unit conversion", "<path d='M4.5 17a8 8 0 1 1 15 0'/><path d='m12 13 4-4M6.5 17h11'/><circle cx='12' cy='13' r='1'/>"] ,
  ["charts", "Business charts", "Values, rankings and axis reading", "<path d='M4 19V5M4 19h16'/><rect x='7' y='12' width='3' height='5' rx='1'/><rect x='12' y='8' width='3' height='9' rx='1'/><rect x='17' y='5' width='3' height='12' rx='1'/>"] ,
  ["tables", "Invoices & tables", "Cell lookup, row alignment, totals", "<rect x='4' y='5' width='16' height='14' rx='2'/><path d='M4 10h16M10 10v9M15 10v9'/>"] ,
  ["shelves", "Retail shelves", "Product counts and empty slots", "<path d='M4 5h16M4 12h16M4 19h16'/><rect x='6' y='7' width='3' height='4' rx='1'/><rect x='12' y='7' width='4' height='4' rx='1'/><rect x='8' y='14' width='4' height='4' rx='1'/><rect x='15' y='14' width='3' height='4' rx='1'/>"] ,
  ["gridmaps", "Warehouse maps", "Coordinates, routes and obstacles", "<rect x='4' y='4' width='16' height='16' rx='2'/><path d='M9.3 4v16M14.7 4v16M4 9.3h16M4 14.7h16'/><path d='m6.5 17 3-3 3 1 4-5 2 1'/>"] ,
  ["receipts", "Scanned receipts", "Totals, tax, stamps and stains", "<path d='M6 3h12v18l-2-1.5-2 1.5-2-1.5-2 1.5-2-1.5L6 21z'/><path d='M9 8h6M9 12h6M9 16h4'/>"] ,
  ["diagrams", "Network diagrams", "Connections, arrows and link paths", "<circle cx='6' cy='7' r='2'/><circle cx='18' cy='6' r='2'/><circle cx='12' cy='18' r='2'/><path d='m8 7 8-1M7 9l4 7M17 8l-4 8'/>"] ,
];
document.getElementById("families-grid").innerHTML = families.map(([id, title, desc, icon]) => `<div class="family-pill" title="${desc}"><span class="family-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">${icon}</svg></span><span class="family-info"><strong>${title}</strong><span>${desc}</span></span><span class="family-arrow" aria-hidden="true">↗</span></div>`).join("");

const setup = document.querySelector(".setup");
const statusEl = document.getElementById("status");
const modelEl = document.getElementById("model");
const modelField = modelEl.closest(".field");
const modelLabel = modelField.querySelector("label");
const modelHelp = document.getElementById("model-help");
const modelId = document.createElement("input");
modelId.type = "text"; modelId.id = "model-id"; modelId.autocomplete = "off"; modelId.spellcheck = false;
modelId.placeholder = "Enter a model ID"; modelId.className = "cloud-model hidden";
modelId.setAttribute("aria-describedby", "model-help"); modelEl.after(modelId);

const style = document.createElement("style");
style.textContent = ".provider-select,.cloud-model{width:100%;height:48px;padding:0 14px;border:1px solid rgba(255,255,255,.92);border-radius:12px;color:#30343b;background:rgba(255,255,255,.72);box-shadow:inset 0 1px 3px rgba(77,83,95,.06);font:inherit}.provider-select:focus,.cloud-model:focus{outline:none;border-color:rgba(119,104,180,.68);box-shadow:0 0 0 4px rgba(119,104,180,.12)}.provider-note{margin:8px 0 0;color:#737b86;font-size:11px;line-height:1.5}";
document.head.append(style);

const providerField = document.createElement("div");
providerField.className = "field provider-field";
providerField.innerHTML = '<div class="field-row"><label for="provider">Model provider</label><span class="field-hint">Choose where it runs</span></div><select id="provider" class="provider-select" aria-describedby="provider-help"><option value="ollama">Ollama · on this computer</option><option value="claude">Anthropic · Claude</option><option value="openai">OpenAI · GPT</option><option value="gemini">Google · Gemini</option></select><p id="provider-help" class="provider-note">Cloud keys are read by the local server from .env and never shown in this page.</p>';
setup.insertBefore(providerField, statusEl);

const providerEl = document.getElementById("provider");
const runEl = document.getElementById("run");
const btnText = document.getElementById("btn-text");
const btnIcon = document.getElementById("btn-icon");
const btnSpinner = document.getElementById("btn-spinner");
const out = document.getElementById("output");
const scenesEl = document.getElementById("scenes");
const sceneEstimate = document.getElementById("scene-estimate");
const familyEstimate = document.getElementById("family-estimate");
const seedEl = document.getElementById("seed");
const baselineEl = document.getElementById("opt-baseline");
const textOnlyEl = document.getElementById("opt-textonly");
const deeperEl = document.getElementById("opt-deeper");
const progressEl = document.getElementById("progress");
const progressPhase = document.getElementById("progress-phase");
const progressCount = document.getElementById("progress-count");
const progressBar = document.getElementById("progress-bar");
const MAX_SCENES = 30;
let providerState = null;

function setStatus(type, title, detail = "") {
  statusEl.className = `status ${type}`; statusEl.replaceChildren();
  const dot = document.createElement("span"); dot.className = "dot";
  const copy = document.createElement("span"), heading = document.createElement("span");
  heading.className = "status-copy"; heading.textContent = title; copy.append(heading);
  if (detail) { const extra = document.createElement("span"); extra.className = "status-detail"; extra.textContent = detail; copy.append(extra); }
  statusEl.append(dot, copy);
}
function updateEstimate() {
  const n = Math.min(MAX_SCENES, Math.max(1, Number(scenesEl.value) || 1));
  sceneEstimate.textContent = `${n} scene${n === 1 ? "" : "s"}`; familyEstimate.textContent = `${Math.min(n, families.length)} of ${families.length}`;
}
function canRun() {
  if (!providerState) return false;
  if (providerEl.value === "ollama") return providerState.ollama.available && Boolean(modelEl.value);
  return Boolean(providerState.providers[providerEl.value]?.configured && modelId.value.trim());
}
function updateProviderView() {
  const provider = providerEl.value, local = provider === "ollama";
  modelEl.classList.toggle("hidden", !local); modelId.classList.toggle("hidden", local);
  if (local) {
    modelLabel.htmlFor = "model";
    modelLabel.textContent = "Installed Ollama model"; modelHelp.textContent = "Choose an installed vision-capable model.";
    if (!providerState) setStatus("warn", "Checking Ollama…");
    else if (!providerState.ollama.available) setStatus("err", "Ollama is not running", `Start Ollama at ${providerState.ollama.host} to use local models.`);
    else if (!providerState.ollama.models.length) setStatus("warn", "Ollama is ready, but no models are installed", "Install a vision model with ollama pull MODEL.");
    else setStatus("ok", `Ollama connected · ${providerState.ollama.models.length} model${providerState.ollama.models.length === 1 ? "" : "s"} found`, providerState.ollama.host);
  } else {
    const providerNames = { claude: "Anthropic", openai: "OpenAI", gemini: "Google Gemini" };
    const keyNames = { claude: "ANTHROPIC_API_KEY", openai: "OPENAI_API_KEY", gemini: "GEMINI_API_KEY" };
    const providerNamesForModel = { claude: "Claude", openai: "OpenAI", gemini: "Gemini" };
    const name = providerNames[provider], modelName = providerNamesForModel[provider], info = providerState?.providers[provider];
    modelLabel.htmlFor = "model-id";
    modelLabel.textContent = `${modelName} model ID`;
    modelHelp.textContent = `Enter a ${modelName} model available to your key. Default: ${info?.default_model || ""}.`;
    modelId.placeholder = `e.g. ${info?.default_model || "model-name"}`;
    if (!info) setStatus("warn", `Checking ${name} credentials…`);
    else if (info.configured) setStatus("ok", `${name} key found in the server environment`, "The key stays on this computer. Model access is checked when you run.");
    else setStatus("warn", `${name} key not found`, `Add ${keyNames[provider]} to .env, then restart BlindSpot.`);
  }
  runEl.disabled = !canRun();
}
function updateModels() {
  modelEl.replaceChildren();
  const vision = new Set(providerState.ollama.vision || providerState.ollama.models);
  for (const name of providerState.ollama.models) {
    const option = new Option(vision.has(name) ? name : `${name} (cannot read images)`, name); modelEl.append(option);
  }
  if (!providerState.ollama.models.length) modelEl.append(new Option("No local models installed", ""));
}
async function refreshStatus() {
  try {
    const response = await fetch("/api/status"); if (!response.ok) throw Error(`Provider check failed (${response.status})`);
    providerState = await response.json(); updateModels();
    const info = providerState.providers[providerEl.value];
    if (providerEl.value !== "ollama" && info && !modelId.value) modelId.value = info.default_model;
    updateProviderView();
  } catch (error) { providerState = null; setStatus("err", "Could not check model providers", error.message); runEl.disabled = true; }
}
providerEl.addEventListener("change", () => { const info = providerState?.providers[providerEl.value]; if (providerEl.value !== "ollama" && info) modelId.value = info.default_model; updateProviderView(); });
modelEl.addEventListener("change", updateProviderView); modelId.addEventListener("input", updateProviderView);
scenesEl.addEventListener("input", updateEstimate);
scenesEl.addEventListener("change", () => { scenesEl.value = Math.min(MAX_SCENES, Math.max(1, Number(scenesEl.value) || 1)); updateEstimate(); });

function showProgress(state) {
  progressEl.classList.remove("hidden");
  progressPhase.textContent = state.phase || "Starting…";
  if (state.total) {
    const pct = Math.round(100 * state.done / state.total), scored = state.done - (state.errors || 0);
    const acc = scored ? ` · ${Math.round(100 * state.correct / scored)}% correct so far` : "";
    const errs = state.errors ? ` · ${state.errors} error${state.errors === 1 ? "" : "s"}` : "";
    progressCount.textContent = `${state.done} / ${state.total}${acc}${errs}`;
    progressBar.classList.remove("indeterminate"); progressBar.style.width = `${pct}%`;
  } else { progressCount.textContent = ""; progressBar.style.width = ""; progressBar.classList.add("indeterminate"); }
}
function startPolling(job) {
  let stopped = false;
  (async function poll() {
    while (!stopped) {
      try { const r = await fetch(`/api/progress?job=${job}`); if (r.ok) { const state = await r.json(); if (!stopped && state.phase !== "waiting") showProgress(state); } } catch (_) {}
      await new Promise((resolve) => setTimeout(resolve, 700));
    }
  })();
  return () => { stopped = true; };
}

function addReportLink(url, runDir) {
  const link = document.createElement("a"); link.href = url; link.target = "_blank"; link.rel = "noopener"; link.textContent = "Open evaluation report ↗";
  const path = document.createElement("span"); path.className = "run-path"; path.textContent = `Run saved to ${runDir}`; out.append(link, path);
}
function showError(message, reportUrl = "", runDir = "") {
  out.replaceChildren(); const title = document.createElement("div"); title.className = "result-state warn"; title.textContent = "Evaluation could not finish";
  const detail = document.createElement("div"); detail.textContent = message; out.append(title, detail); if (reportUrl) addReportLink(reportUrl, runDir);
}
runEl.addEventListener("click", async () => {
  const scenes = Number(scenesEl.value);
  if (!Number.isInteger(scenes) || scenes < 1 || scenes > MAX_SCENES) { scenesEl.setCustomValidity(`Choose between 1 and ${MAX_SCENES} scenes.`); scenesEl.reportValidity(); return; }
  scenesEl.setCustomValidity("");
  const seedText = seedEl.value.trim(), seed = seedText === "" ? null : Number(seedText);
  if (seed !== null && (!Number.isInteger(seed) || seed < 0 || seed > 2147483647)) { seedEl.setCustomValidity("Use a whole number from 0 to 2147483647, or leave it blank."); seedEl.reportValidity(); return; }
  seedEl.setCustomValidity(""); if (!canRun()) return updateProviderView();
  const job = (crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`.replace(".", ""));
  const provider = providerEl.value, model = provider === "ollama" ? modelEl.value : modelId.value.trim();
  runEl.disabled = true; runEl.classList.add("loading"); btnText.textContent = "Running evaluation…"; btnIcon.classList.add("hidden"); btnSpinner.classList.remove("hidden");
  out.textContent = "Generating verified tasks and evaluating the selected model. This can take a few minutes.";
  showProgress({ phase: "Starting…" }); const stopPolling = startPolling(job);
  try {
    const response = await fetch("/api/run", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider, model, scenes, seed, job, baseline: baselineEl.checked, text_only: textOnlyEl.checked, deeper: deeperEl.checked }) });
    const result = await response.json(); if (!response.ok) throw Error(result.error || "Run could not start");
    if (result.error) return showError(result.error, result.report_url, result.run_dir);
    out.replaceChildren(); const title = document.createElement("div"); title.className = "result-state"; title.textContent = "Evaluation complete";
    const detail = document.createElement("div"); detail.textContent = result.summary || "Your report is ready to view."; out.append(title, detail);
    if (result.seed !== undefined) { const seedNote = document.createElement("div"); seedNote.className = "run-path"; seedNote.textContent = `Seed ${result.seed}: enter it above to test another model on the same pictures.`; out.append(seedNote); }
    if (result.report_url) addReportLink(result.report_url, result.run_dir);
  } catch (error) { showError(error.message); }
  finally { stopPolling(); progressEl.classList.add("hidden"); runEl.classList.remove("loading"); btnText.textContent = "Run evaluation"; btnIcon.classList.remove("hidden"); btnSpinner.classList.add("hidden"); updateProviderView(); }
});
updateEstimate(); refreshStatus();
