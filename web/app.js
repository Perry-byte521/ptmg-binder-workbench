"use strict";

const byId = (id) => document.getElementById(id);
const elements = {
  modes: { public: byId("public-mode"), lab: byId("lab-mode") },
  fields: { public: byId("public-fields"), lab: byId("lab-fields") },
  form: byId("predict-form"),
  button: byId("predict-button"),
  buttonLabel: byId("predict-label"),
  setupContext: byId("setup-context"),
  controls: {
    left: byId("recipe-left"),
    right: byId("recipe-right"),
    fraction: byId("fraction"),
    fractionValue: byId("fraction-value"),
    battery: byId("battery"),
    isocyanate: byId("isocyanate"),
    ptmg: byId("ptmg"),
    extender: byId("extender"),
  },
  status: byId("result-status"),
  resultTitle: byId("result-title"),
  metrics: byId("metrics"),
  notice: byId("prediction-notice"),
  resultContext: byId("result-context"),
  formulation: byId("formulation"),
  formulationValues: byId("formulation-values"),
  observations: byId("observations"),
  chart: byId("observation-chart"),
};
const rateMetric = "rate_1c_mah_g";
const statuses = {
  idle: "待运行",
  loading: "预测中",
  prediction: "已预测",
  partial: "部分指标可预测",
  unsupported: "数据待补充",
  error: "请求失败",
};
const state = { catalog: null, mode: "public", revision: 0 };
const defaultNumber = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 2 });

function make(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}

function fixed(value, digits = 1) {
  const precision = Number.isInteger(digits) && digits >= 0 && digits <= 6 ? digits : 1;
  return new Intl.NumberFormat("zh-CN", {
    minimumFractionDigits: precision,
    maximumFractionDigits: precision,
  }).format(value);
}

function setText(node, content) {
  node.textContent = content || "";
  node.hidden = !content;
}

function setStatus(name) {
  elements.status.dataset.state = name;
  elements.status.textContent = statuses[name] || statuses.idle;
}

function setBusy(busy) {
  elements.button.disabled = busy || !state.catalog;
  elements.buttonLabel.textContent = busy ? "正在计算…" : "运行预测";
  elements.form.setAttribute("aria-busy", String(busy));
}

function setNotice(message, error = false) {
  elements.notice.classList.toggle("notice-error", error);
  setText(elements.notice, message);
}

function fillSelect(select, options, selected) {
  select.replaceChildren(...options.map((option) => {
    const entry = typeof option === "object" ? option : { value: option, label: option };
    return new Option(String(entry.label), String(entry.value));
  }));
  if (selected !== undefined && options.length > 0) {
    const value = String(selected);
    if ([...select.options].some((option) => option.value === value)) select.value = value;
  }
}

function showMetrics(metrics, initial = false) {
  const ordered = [...metrics];
  if (state.mode === "public") {
    const rateIndex = ordered.findIndex((metric) => metric.key === rateMetric);
    if (rateIndex > 0) ordered.unshift(ordered.splice(rateIndex, 1)[0]);
  }
  const firstPrediction = ordered.findIndex((metric) => Number.isFinite(metric.value));
  elements.metrics.replaceChildren(...ordered.map((metric, index) => {
    const hasValue = Number.isFinite(metric.value);
    const isPrimary = state.mode === "public" && metric.key === rateMetric
      || state.mode === "lab" && index === firstPrediction;
    const card = make("article", isPrimary ? "metric metric--primary" : "metric");
    card.append(make("h3", "metric-title", metric.label));
    if (hasValue) {
      const value = make("p", "metric-line");
      value.append(make("span", "metric-number", fixed(metric.value, metric.precision)));
      if (metric.unit) value.append(make("span", "metric-unit", metric.unit));
      card.append(value);
    } else {
      card.append(make("p", "metric-unavailable", initial ? "待运行" : "暂无预测"));
    }
    if (hasValue && Number.isFinite(metric.mae)) {
      const parts = [];
      if (metric.n) parts.push(`${metric.n} 个样本`);
      parts.push(`验证平均绝对误差 ${fixed(metric.mae, 2)} ${metric.unit || ""}`.trim());
      card.append(make("p", "metric-detail", parts.join(" · ")));
    }
    if (metric.note) card.append(make("p", "metric-note", metric.note));
    return card;
  }));
}

function renderFormulation(ingredients) {
  const rows = Array.isArray(ingredients) ? ingredients : [];
  elements.formulation.hidden = rows.length === 0;
  elements.formulationValues.replaceChildren(...rows.map(({ label, value, unit }) => {
    const ingredient = make("div", "ingredient");
    const displayValue = Number.isFinite(value) ? defaultNumber.format(value) : String(value ?? "—");
    ingredient.append(make("dt", "", label), make("dd", "", [displayValue, unit].filter(Boolean).join(" ")));
    return ingredient;
  }));
}

function renderObservations(prediction) {
  const rows = state.catalog?.public.recipes
    .filter((recipe) => Number.isFinite(recipe.observed[rateMetric])) || [];
  elements.observations.hidden = state.mode !== "public" || rows.length === 0;
  if (elements.observations.hidden) return;

  const observations = rows.map((recipe) => recipe.observed[rateMetric]);
  const values = Number.isFinite(prediction) ? [...observations, prediction] : observations;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const padding = Math.max((max - min) * .075, 1);
  const low = Math.floor(min - padding);
  const high = Math.ceil(max + padding);

  const chart = make("div", "chart");
  const track = make("div", "chart-track");
  track.setAttribute("aria-hidden", "true");
  const axis = make("div", "chart-axis");
  axis.setAttribute("aria-hidden", "true");
  axis.append(make("span", "", String(low)), make("span", "", `${high} mAh/g`));
  const valuesList = make("p", "chart-labels");
  for (const recipe of rows) {
    const value = recipe.observed[rateMetric];
    addPoint(value, recipe.label);
    valuesList.append(make("span", "", `${recipe.id} ${fixed(value, 1)}`));
  }
  if (Number.isFinite(prediction)) addPoint(prediction, "模型预测", true);
  const legend = Number.isFinite(prediction) ? "圆点为实测值，菱形为模型估计。" : "圆点为公开实测值。";
  chart.append(track, axis, valuesList, make("p", "chart-legend", legend));
  elements.chart.replaceChildren(chart);

  function addPoint(value, label, predicted = false) {
    const marker = make("span", predicted ? "chart-point chart-point--predicted" : "chart-point");
    marker.style.setProperty("--position", `${100 * (value - low) / (high - low)}%`);
    marker.title = `${label} · ${fixed(value, 1)} mAh/g`;
    track.append(marker);
  }
}

function readInputs() {
  const { left, right, fraction, battery, isocyanate, ptmg, extender } = elements.controls;
  if (state.mode === "public") {
    return { mode: "public", left: left.value, right: right.value, fraction: Number(fraction.value) / 100 };
  }
  return { mode: "lab", battery: battery.value, isocyanate: isocyanate.value, ptmgMn: Number(ptmg.value), extender: extender.value };
}

function resetResults() {
  state.revision += 1;
  setBusy(false);
  setStatus("idle");
  setNotice("");
  setText(elements.resultContext, "");
  renderFormulation([]);
  showMetrics(state.catalog.metrics, true);
  renderObservations();
}

function updateRatio() {
  elements.controls.fractionValue.value = `${elements.controls.fraction.value}%`;
}

function activateMode(mode) {
  state.mode = mode;
  for (const key of Object.keys(elements.modes)) {
    const active = key === mode;
    elements.modes[key].setAttribute("aria-pressed", String(active));
    elements.fields[key].hidden = !active;
    elements.fields[key].disabled = !active;
  }
  if (mode === "public") {
    elements.setupContext.textContent = "LFP / Li · IPDI · PTMG 1000 · MOCA / BDO";
    byId("formulation-title").textContent = "插值配方 · 重量份";
  } else {
    const count = state.catalog.lab.sampleCount;
    elements.setupContext.textContent = count > 0
      ? `组内数据已录入 ${count} 条。预测取决于所选体系的覆盖情况。`
      : "选择研究组合，检查各项电池性能的数据覆盖。";
    byId("formulation-title").textContent = "所选研究组合";
  }
  resetResults();
  void requestPrediction();
}

async function requestJson(url, options) {
  const response = await fetch(url, options);
  let body;
  try {
    body = await response.json();
  } catch {
    throw new Error("服务响应无法读取，请确认本地服务正在运行。");
  }
  if (!response.ok) throw new Error(body.error || `请求失败（HTTP ${response.status}）`);
  return body;
}

async function requestPrediction({ reveal = false } = {}) {
  const requestId = ++state.revision;
  setBusy(true);
  setStatus("loading");
  setNotice("");
  setText(elements.resultContext, "");
  renderFormulation([]);
  showMetrics(state.catalog.metrics, true);
  renderObservations();
  try {
    const result = await requestJson("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(readInputs()),
    });
    if (requestId !== state.revision) return;
    setStatus(result.status);
    setNotice(result.message);
    setText(elements.resultContext, result.context);
    renderFormulation(result.formulation);
    showMetrics(result.metrics);
    renderObservations(result.metrics.find((metric) => metric.key === rateMetric)?.value);
  } catch (error) {
    if (requestId !== state.revision) return;
    setStatus("error");
    setNotice(error instanceof Error ? error.message : "预测请求失败。", true);
  } finally {
    if (requestId === state.revision) {
      setBusy(false);
      if (reveal && window.matchMedia("(max-width: 58rem)").matches) {
        elements.resultTitle.focus({ preventScroll: true });
        elements.resultTitle.scrollIntoView({ block: "start" });
      }
    }
  }
}

function populateEvidence(catalog) {
  const { source, validation } = catalog;
  const link = byId("source-link");
  if (source.url) {
    const url = new URL(source.url);
    if (url.protocol === "https:" || url.protocol === "http:") {
      link.href = url.href;
      setText(link, source.title || "阅读数据来源");
    }
  }
  setText(byId("source-note"), source.note);
  const notes = byId("source-notes");
  notes.replaceChildren(...(catalog.public.notes || []).map((note) => make("li", "", note)));
  notes.hidden = notes.childElementCount === 0;

  const validationList = byId("validation-list");
  validationList.replaceChildren(...validation.map((item) => {
    const row = make("li");
    const details = [];
    if (item.method) details.push(item.method);
    if (item.n) details.push(`${item.n} 个样本`);
    if (Number.isFinite(item.mae)) details.push(`模型 MAE ${fixed(item.mae, 2)} ${item.unit || ""}`.trim());
    if (Number.isFinite(item.baselineMae)) details.push(`均值基线 MAE ${fixed(item.baselineMae, 2)} ${item.unit || ""}`.trim());
    row.append(make("strong", "", item.label), make("span", "", details.join(" · ")));
    return row;
  }));
  validationList.hidden = validationList.childElementCount === 0;
  setText(byId("validation-empty"), validationList.hidden ? "当前数据没有足够样本进行留出验证。" : "");
  if (catalog.templateUrl) byId("download-template").href = catalog.templateUrl;
}

async function start() {
  try {
    const catalog = await requestJson("/api/catalog");
    const recipes = catalog.public.recipes.map(({ id, label }) => ({ value: id, label }));
    const { left, right, battery, isocyanate, ptmg, extender } = elements.controls;
    fillSelect(left, recipes, catalog.public.defaultLeft);
    fillSelect(right, recipes, catalog.public.defaultRight);
    fillSelect(battery, catalog.lab.batteries);
    fillSelect(isocyanate, catalog.lab.isocyanates);
    fillSelect(ptmg, catalog.lab.ptmg, 1000);
    fillSelect(extender, catalog.lab.extenders);
    populateEvidence(catalog);
    state.catalog = catalog;
    for (const button of Object.values(elements.modes)) button.disabled = false;
    activateMode("public");
  } catch (error) {
    setText(byId("initial-error"), error instanceof Error ? error.message : "无法读取本地模型。");
    elements.setupContext.textContent = "请先启动本地预测服务，再刷新页面。";
    setStatus("error");
  }
}

elements.form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (state.catalog) void requestPrediction({ reveal: true });
});
for (const [mode, button] of Object.entries(elements.modes)) {
  button.addEventListener("click", () => {
    if (state.catalog && mode !== state.mode) activateMode(mode);
  });
}
elements.form.addEventListener("input", () => {
  updateRatio();
  if (state.catalog) resetResults();
});
void start();
