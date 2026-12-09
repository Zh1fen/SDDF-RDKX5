"use strict";

const $ = id => document.getElementById(id);
const form = $("detect-form");
const input = $("file");
const runButton = $("run");
const compareButton = $("compare");
const precisionLabels = {mixed: "混合精度", int8: "INT8", int16: "INT16 优先", official: "官方量化"};
const viewer = $("viewer");
const canvas = $("canvas");
const context = canvas.getContext("2d");
const colors = ["#71f4bd", "#ffd173", "#76dfff", "#ff9cc7", "#ccc0ff"];
// Use a common offset per checkpoint so the display preserves ranking across levels.
const referenceBias = {"SDDF-S": -6.823416, "SDDF-M": -6.603355, "SDDF-L": -6.453963};
const supportedTypes = new Set(["image/jpeg", "image/png", "image/webp"]);
let selected = null;
let result = null;
let upload = null;
let selection = 0;
let compareScale = "s";
let modelDetails = {};
const thresholds = new Map();

function updateModelSettings() {
  const model = form.elements.model.value;
  const size = model.match(/^(?:dosod-)?([sml])(?:-int(?:8|16))?$/);
  if (size) compareScale = size[1];
  const details = modelDetails[model];
  if (!details) return;
  $("precision").textContent = precisionLabels[details.precision];
  $("vocabulary").textContent = details.vocabulary;
  $("prompt-details").hidden = !details.prompts;
  $("custom-prompt-settings").hidden = !details.custom_prompts;
  $("custom-prompts").disabled = !details.custom_prompts;
  $("prompts").textContent = details.prompts?.join("、") || "";
  $("confidence").value = thresholds.get(model) ?? (details.confidence * 100).toFixed(1);
}

function setButtonsDisabled(disabled) {
  runButton.disabled = disabled || !modelDetails[form.elements.model.value];
  compareButton.disabled = runButton.disabled || comparisonModels().length < 2;
}

function message(text, error = false) {
  $("feedback").textContent = text;
  $("feedback").hidden = !text;
  $("feedback").classList.toggle("error", error);
}

function inferredType(file) {
  if (supportedTypes.has(file.type)) return file.type;
  const extension = file.name.toLowerCase().split(".").pop();
  return {jpg: "image/jpeg", jpeg: "image/jpeg", png: "image/png", webp: "image/webp"}[extension];
}

function draw() {
  if (!selected) return;
  const image = selected.image;
  const ratio = Math.min(1, 1500 / Math.max(image.naturalWidth, image.naturalHeight));
  canvas.width = Math.max(1, Math.round(image.naturalWidth * ratio));
  canvas.height = Math.max(1, Math.round(image.naturalHeight * ratio));
  context.drawImage(image, 0, 0, canvas.width, canvas.height);
  if (!result) return;

  const sx = canvas.width / result.image.width;
  const sy = canvas.height / result.image.height;
  const fontSize = Math.max(11, Math.round(Math.max(canvas.width, canvas.height) * 0.024));
  context.lineWidth = Math.max(2, fontSize * 0.12);
  context.font = "650 " + fontSize + "px system-ui, sans-serif";
  context.textBaseline = "middle";
  // Draw higher-scoring detections last so their labels stay visible when boxes overlap.
  for (let index = result.detections.length - 1; index >= 0; index -= 1) {
    const item = result.detections[index];
    const [x1, y1, x2, y2] = item.bbox_xyxy;
    const x = x1 * sx;
    const y = y1 * sy;
    const color = colors[index % colors.length];
    context.strokeStyle = color;
    context.strokeRect(x, y, (x2 - x1) * sx, (y2 - y1) * sy);
    if (!$("show-labels").checked) continue;
    const label = (index + 1) + "  " + item.label + "  " + formatScore(item.score);
    const labelWidth = Math.min(canvas.width, context.measureText(label).width + 13);
    const labelHeight = fontSize + 8;
    const labelX = Math.min(Math.max(0, x), canvas.width - labelWidth);
    const labelY = Math.min(Math.max(0, y - labelHeight), Math.max(0, canvas.height - labelHeight));
    context.fillStyle = color;
    context.fillRect(labelX, labelY, labelWidth, labelHeight);
    context.fillStyle = "#132821";
    context.fillText(label, labelX + 6, labelY + labelHeight / 2, Math.max(1, labelWidth - 12));
  }
}

function formatScore(rawScore) {
  const bias = referenceBias[result.model];
  const score = $("corrected-score").checked && bias !== undefined
    ? rawScore / (rawScore + (1 - rawScore) * Math.exp(bias))
    : rawScore;
  return (100 * score).toFixed(2) + "%";
}

function clearResults() {
  result = null;
  $("metrics").hidden = true;
  $("score-options").hidden = true;
  $("detections").hidden = true;
  $("result-model").hidden = true;
  $("detection-rows").replaceChildren();
}

async function selectFile(file, name) {
  const version = ++selection;
  if (upload) upload.abort();
  upload = null;
  runButton.textContent = "开始检测";
  compareButton.textContent = "同图对比";
  if (!file || !inferredType(file)) {
    message("请选择 JPEG、PNG 或 WebP 图片。", true);
    setButtonsDisabled(!selected);
    return false;
  }
  if (file.size > 12 * 1024 * 1024) {
    message("图片文件超过 12 MiB。", true);
    setButtonsDisabled(!selected);
    return false;
  }

  setButtonsDisabled(true);
  const objectUrl = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = objectUrl;
    await image.decode();
    if (version !== selection) return false;
    if (image.naturalWidth * image.naturalHeight > 20_000_000) {
      message("图片像素数超过 2,000 万。", true);
      return false;
    }
    selected = {file, image, type: inferredType(file)};
    clearResults();
    $("comparison").hidden = true;
    $("comparison-rows").replaceChildren();
    $("file-name").textContent = (name || file.name) + " · " + image.naturalWidth + " × " + image.naturalHeight;
    $("empty").hidden = true;
    $("choose-again").hidden = false;
    canvas.hidden = false;
    message("图片已就绪。");
    draw();
    return true;
  } catch {
    if (version === selection) message("无法读取图片，请重新选择文件。", true);
    return false;
  } finally {
    URL.revokeObjectURL(objectUrl);
    if (version === selection) setButtonsDisabled(!selected);
  }
}

function showResult(data) {
  result = data;
  $("result-model").textContent = data.prompts ? data.model + " · 自定义词表" : data.model;
  $("result-model").hidden = false;
  const count = data.detections.length;
  $("count").textContent = count === data.total_detections ? String(count) : count + " / " + data.total_detections;
  $("inference").textContent = data.inference_ms.toFixed(1) + " ms";
  $("latency").textContent = data.processing_ms.toFixed(1) + " ms";
  $("metrics").hidden = false;
  $("score-options").hidden = count === 0 || referenceBias[data.model] === undefined;
  updateScoreDisplay();
  message(count ? "" : "当前阈值下没有检测到目标。");
}

function updateScoreDisplay() {
  if (!result) return;
  $("score-heading").textContent = !$("score-options").hidden && $("corrected-score").checked
    ? "校正分数" : "原始分数";
  const rows = result.detections.map((detection, index) => {
    const row = document.createElement("tr");
    const name = row.insertCell();
    const marker = document.createElement("span");
    marker.className = "row-marker";
    marker.textContent = String(index + 1).padStart(2, "0");
    name.append(marker, detection.label);
    row.insertCell().textContent = formatScore(detection.score);
    return row;
  });
  $("detection-rows").replaceChildren(...rows);
  $("detections").hidden = rows.length === 0;
  draw();
}

function showComparison(entries, active) {
  const comparisons = [];
  const rows = entries.map(({model, data}) => {
    const row = document.createElement("tr");
    const cell = row.insertCell();
    if (!data) {
      cell.textContent = modelDetails[model]?.name || model;
      row.insertCell().textContent = "失败";
      row.insertCell().textContent = "—";
      row.insertCell().textContent = "—";
      return row;
    }
    const button = document.createElement("button");
    const metadata = document.createElement("small");
    button.type = "button";
    button.className = "compare-result";
    button.textContent = data.model;
    metadata.textContent = "阈值 " + (data.confidence * 100).toFixed(1) + "%";
    button.setAttribute("aria-pressed", String(data.model_id === active));
    comparisons.push(button);
    button.addEventListener("click", () => {
      for (const option of comparisons) option.setAttribute("aria-pressed", String(option === button));
      showResult(data);
      viewer.scrollIntoView({block: "nearest"});
    });
    cell.append(button, metadata);
    row.insertCell().textContent = data.total_detections;
    row.insertCell().textContent = data.inference_ms.toFixed(1) + " ms";
    row.insertCell().textContent = data.processing_ms.toFixed(1) + " ms";
    return row;
  });
  $("comparison-rows").replaceChildren(...rows);
  $("comparison").hidden = false;
}

function comparisonModels() {
  const available = Object.keys(modelDetails);
  const yoloModels = available.filter(model => model.startsWith("yolo"));
  const group = [compareScale, compareScale + "-int8", compareScale + "-int16",
    "dosod-" + compareScale, ...yoloModels]
    .filter(model => modelDetails[model]);
  return group.length >= 2 ? group : available;
}

async function detect(compare = false) {
  if (!selected || upload || !form.reportValidity()) return;
  const active = form.elements.model.value;
  const models = compare ? comparisonModels() : [active];
  const {file, type} = selected;
  const request = new AbortController();
  const limit = $("limit").value;
  const activeConfidence = $("confidence").value;
  const customPrompts = !compare && modelDetails[active]?.custom_prompts
    ? $("custom-prompts").value.trim()
    : "";
  const runThresholds = new Map(thresholds);
  const entries = [];
  upload = request;
  clearResults();
  $("comparison").hidden = true;
  $("comparison-rows").replaceChildren();
  draw();
  setButtonsDisabled(true);
  const button = compare ? compareButton : runButton;
  button.textContent = compare ? "对比中…" : "检测中…";
  message(compare ? "正在依次运行 " + models.length + " 个模型。" : "正在等待 RDK X5 返回结果。");
  try {
    for (const model of models) {
      const params = new URLSearchParams({model, limit});
      if (customPrompts) params.set("prompts", customPrompts);
      const value = model === active ? activeConfidence : runThresholds.get(model);
      if (value !== undefined && value !== "") params.set("confidence", String(Number(value) / 100));
      try {
        const response = await fetch("/api/detect?" + params, {
          method: "POST",
          headers: {"Content-Type": type},
          body: file,
          signal: request.signal
        });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(data.error || "检测暂时不可用，请重试。");
        entries.push({model, data});
      } catch (error) {
        if (!compare || error.name === "AbortError" || error instanceof TypeError) throw error;
        entries.push({model});
      }
      if (upload !== request) return;
    }
    const preferred = entries.find(entry => entry.model === active && entry.data)
      || entries.find(entry => entry.data);
    if (preferred) showResult(preferred.data);
    else message("模型均未返回结果，请重试。", true);
    if (compare) {
      showComparison(entries, preferred?.model);
      $("comparison").scrollIntoView({block: "nearest"});
    }
  } catch (error) {
    if (upload === request && error.name !== "AbortError") {
      message(error instanceof TypeError ? "无法连接 RDK X5，请检查网络后重试。" : error.message, true);
    }
  } finally {
    if (upload === request) {
      upload = null;
      setButtonsDisabled(false);
      runButton.textContent = "开始检测";
      compareButton.textContent = "同图对比";
    }
  }
}

form.addEventListener("submit", event => {
  event.preventDefault();
  detect();
});
form.addEventListener("change", event => {
  if (event.target.name === "model") updateModelSettings();
});
$("confidence").addEventListener("input", event => {
  const confidence = event.target;
  if (confidence.validity.valid) thresholds.set(form.elements.model.value, confidence.value);
});
compareButton.addEventListener("click", () => detect(true));
input.addEventListener("change", () => {
  const file = input.files[0];
  input.value = "";
  if (file) selectFile(file);
});
$("choose").addEventListener("click", () => input.click());
$("choose-again").addEventListener("click", () => input.click());
$("show-labels").addEventListener("change", draw);
$("corrected-score").addEventListener("change", updateScoreDisplay);
viewer.addEventListener("click", event => {
  if (!selected && !event.target.closest("button")) input.click();
});
viewer.addEventListener("dragover", event => {
  event.preventDefault();
  viewer.classList.add("drag-over");
});
viewer.addEventListener("dragleave", event => {
  if (!viewer.contains(event.relatedTarget)) viewer.classList.remove("drag-over");
});
viewer.addEventListener("drop", event => {
  event.preventDefault();
  viewer.classList.remove("drag-over");
  const file = event.dataTransfer.files[0];
  if (file) selectFile(file);
});
const sampleButtons = [...document.querySelectorAll(".sample")];
async function detectSample(button) {
  for (const option of sampleButtons) option.disabled = true;
  const before = selection;
  const url = button.dataset.url;
  const name = button.querySelector("span").textContent;
  try {
    const response = await fetch(url);
    if (!response.ok) throw new Error("Missing sample");
    const blob = await response.blob();
    if (selection === before &&
        await selectFile(new File([blob], url.split("/").pop(), {type: "image/jpeg"}), "示例 · " + name)) {
      detect();
    }
  } catch {
    if (selection === before) message("示例图片加载失败，请重试。", true);
  } finally {
    for (const option of sampleButtons) option.disabled = false;
  }
}
for (const button of sampleButtons) {
  button.addEventListener("click", () => detectSample(button));
}
fetch("/api/health").then(async response => {
  if (!response.ok) throw new Error("Not ready");
  const data = await response.json();
  if (data.status !== "ready") throw new Error("Not ready");
  modelDetails = data.model_details;
  for (const option of form.querySelectorAll("input[name=model]")) {
    option.disabled = !modelDetails[option.value];
    option.parentElement.hidden = option.disabled;
    option.checked = option.value === data.default_model;
  }
  for (const group of form.querySelectorAll(".model-options")) {
    group.hidden = !group.querySelector("input:enabled");
  }
  const availableSamples = new Set(data.sample_urls);
  for (const button of sampleButtons) {
    button.hidden = !availableSamples.has(button.dataset.url);
    if (!button.hidden) button.querySelector("img").src = button.dataset.url;
  }
  $("samples").hidden = $("sample-title").hidden = availableSamples.size === 0;
  updateModelSettings();
  setButtonsDisabled(!selected);
  $("health").className = "health online";
  $("health").lastChild.textContent = "RDK X5 BPU 已连接";
}).catch(() => {
  $("health").className = "health offline";
  $("health").lastChild.textContent = "RDK X5 未连接";
});
