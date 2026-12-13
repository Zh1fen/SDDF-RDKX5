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
let source = "file";
let boardCamera = false;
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
  if (source !== "file") {
    const active = Boolean(upload);
    const ready = Boolean(modelDetails[form.elements.model.value]);
    const secure = source === "board" ? boardCamera : window.isSecureContext;
    const local = ["localhost", "127.0.0.1"].includes(location.hostname);
    $("start-camera").hidden = active || !secure;
    $("start-camera").disabled = !ready;
    $("stop-camera").hidden = !active;
    $("local-entry").hidden = secure || local;
    $("local-entry").href = "http://127.0.0.1:" + (location.port || "8765") + "/#" + source;
    if (!secure && ready) {
      $("camera-hint").textContent = local ? "板端未启用摄像头，请检查服务配置。" :
        "请通过 SSH 转发打开本机入口，端口为 " + (location.port || "8765") + "。";
    }
    runButton.textContent = active ? "停止检测" : "开启摄像头并检测";
    runButton.disabled = !active && (!ready || !secure);
    compareButton.disabled = true;
    return;
  }
  runButton.disabled = disabled || !modelDetails[form.elements.model.value];
  compareButton.disabled = Boolean(selected?.video) || runButton.disabled || comparisonModels().length < 2;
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
  const width = image.naturalWidth || image.width;
  const height = image.naturalHeight || image.height;
  const ratio = Math.min(1, 1500 / Math.max(width, height));
  canvas.width = Math.max(1, Math.round(width * ratio));
  const frameHeight = Math.max(1, Math.round(height * ratio));
  const moving = selected.video || selected.camera;
  const header = moving ? Math.max(28, Math.round(canvas.width * 0.044)) : 0;
  canvas.height = frameHeight + header;
  context.translate(0, header);
  context.drawImage(image, 0, 0, canvas.width, frameHeight);
  if (!result) return;

  const sx = canvas.width / result.image.width;
  const sy = frameHeight / result.image.height;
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
    if (moving || !$("show-labels").checked) continue;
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
  if (moving) {
    const title = result.model + "  ·  " + precisionLabels[result.precision];
    context.fillStyle = "#101a18";
    context.fillRect(0, -header, canvas.width, header);
    context.font = "600 " + Math.round(header * 0.49) + "px system-ui, sans-serif";
    context.fillStyle = "#dffc88";
    context.fillText(title, 12, -header / 2, Math.max(1, canvas.width * 0.65 - 18));
    context.textAlign = "right";
    context.fillText(selected.fps + " FPS", canvas.width - 12, -header / 2, Math.max(1, canvas.width * 0.35 - 12));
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

function releaseVideo() {
  if (!selected?.video) return;
  selected.video.pause();
  URL.revokeObjectURL(selected.video.src);
  selected.video.removeAttribute("src");
  selected.video.load();
}

async function selectVideo(file, version, name) {
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  const url = URL.createObjectURL(file);
  setButtonsDisabled(true);
  try {
    await new Promise((resolve, reject) => {
      video.onloadeddata = resolve;
      video.onerror = reject;
      video.src = url;
    });
    if (selection !== version) return;
    const scale = Math.min(1, 1500 / Math.max(video.videoWidth, video.videoHeight));
    const image = document.createElement("canvas");
    image.width = Math.max(1, Math.round(video.videoWidth * scale));
    image.height = Math.max(1, Math.round(video.videoHeight * scale));
    image.getContext("2d").drawImage(video, 0, 0, image.width, image.height);
    releaseVideo();
    selected = {video, image, file};
    $("show-labels").parentElement.hidden = true;
    clearResults();
    $("comparison").hidden = true;
    $("comparison-rows").replaceChildren();
    $("file-name").textContent = (name || file.name) + " · " + video.videoWidth + " × " + video.videoHeight;
    $("empty").hidden = true;
    $("choose-again").hidden = false;
    canvas.hidden = false;
    draw();
    message("视频已就绪。播放时按板端返回速度取帧，FPS 按模型推理耗时计算。");
    return true;
  } catch {
    if (selection === version) message("视频无法解码，请试试 H.264 MP4 或 WebM。", true);
  } finally {
    if (selected?.video !== video) URL.revokeObjectURL(url);
    if (selection === version) setButtonsDisabled(!selected);
  }
}

function streamParams() {
  const model = form.elements.model.value;
  const params = new URLSearchParams({
    model, limit: $("limit").value, confidence: Number($("confidence").value) / 100
  });
  if (modelDetails[model]?.custom_prompts && $("custom-prompts").value.trim()) {
    params.set("prompts", $("custom-prompts").value.trim());
  }
  return params;
}

function updateFps(times, ms) {
  times.push(ms);
  if (times.length > 15) times.shift();
  const elapsed = times.reduce((sum, value) => sum + value, 0);
  selected.fps = elapsed > 0 ? (1000 * times.length / elapsed).toFixed(1) : "–";
}

async function detectVideo() {
  const {video, image} = selected;
  // Keep the last confirmed frame on screen until its successor has predictions.
  const frame = image.cloneNode(false);
  const params = streamParams();
  const request = new AbortController();
  upload = request;
  const times = [];
  clearResults();
  runButton.textContent = "暂停检测";
  message("正在检测视频…");
  try {
    if (video.ended) video.currentTime = 0;
    await video.play();
    let lastTime = -1;
    while (!video.ended && upload === request) {
      if (video.error) throw new Error("视频解码失败。");
      if (video.readyState < 2 || video.currentTime === lastTime) {
        await new Promise(resolve => setTimeout(resolve, 20));
        continue;
      }
      lastTime = video.currentTime;
      frame.getContext("2d").drawImage(video, 0, 0, frame.width, frame.height);
      const blob = await new Promise(resolve => frame.toBlob(resolve, "image/jpeg", 0.92));
      if (!blob) throw new Error("无法读取当前帧。");
      const response = await fetch("/api/detect?" + params, {
        method: "POST", body: blob, signal: request.signal
      });
      const data = await response.json();
      if (upload !== request) return;
      if (!response.ok) throw new Error(data.error || "视频检测失败。");
      image.getContext("2d").drawImage(frame, 0, 0);
      updateFps(times, data.inference_ms);
      result = data;
      draw();
      message(lastTime.toFixed(1) + " / " + video.duration.toFixed(1) + " 秒");
    }
    if (upload === request) message("检测完成。再次点击可重新播放。");
  } catch (error) {
    if (upload === request) message(error.message, true);
  } finally {
    if (upload === request) {
      video.pause();
      upload = null;
      runButton.textContent = video.ended ? "重新检测" : "继续检测";
    }
  }
}

function pauseVideo() {
  if (!selected?.video || !upload) return;
  selected.video.pause();
  upload.abort();
  upload = null;
  runButton.textContent = "继续检测";
  message("已暂停。");
}


function clearSample() {
  sampleRequest?.abort();
  sampleRequest = null;
  for (const option of sampleButtons) option.removeAttribute("aria-pressed");
}

function switchSource(next, error = "") {
  clearSample();
  selection++;
  upload?.abort();
  upload = null;
  releaseVideo();
  selected = null;
  source = next;
  const file = source === "file";
  for (const button of document.querySelectorAll("[data-source]")) {
    button.setAttribute("aria-pressed", String(button.dataset.source === source));
  }
  clearResults();
  $("comparison").hidden = true;
  $("comparison-rows").replaceChildren();
  $("empty").hidden = !file;
  $("camera-idle").hidden = file;
  $("file-footer").hidden = !file;
  $("choose-again").hidden = true;
  $("show-labels").parentElement.hidden = false;
  compareButton.hidden = !file;
  compareButton.textContent = "同图对比";
  runButton.textContent = "开始检测";
  canvas.hidden = true;
  canvas.width = 0;
  $("file-name").textContent = file ? "尚未选择文件" : "摄像头未开启";
  $("camera-title").textContent = next === "pc" ? "电脑摄像头" : "RDK 摄像头";
  $("camera-hint").textContent = next === "pc" ?
    "浏览器采集画面，发送至 RDK 推理。仅请求视频权限。" :
    "使用连接在 RDK X5 上的 USB 摄像头，直接在板端检测。";
  setButtonsDisabled(true);
  if (error) $("camera-hint").textContent = error;
  message(error || (file ? "选择文件后即可开始。" : "选好模型，再开启摄像头。"), Boolean(error));
}

function stopCamera(error = "") {
  if (source !== "file" && upload) switchSource(source, error);
}

async function startCamera() {
  if (upload || runButton.disabled || !form.reportValidity()) return;
  const request = new AbortController();
  const signal = request.signal;
  upload = request;
  setButtonsDisabled(false);
  const pc = source === "pc";
  const times = [];
  let lastModel;
  const video = document.createElement("video");
  const frame = document.createElement("canvas");
  const display = document.createElement("canvas");
  function release() {
    video.srcObject?.getTracks().forEach(track => track.stop());
    video.srcObject = null;
  }
  signal.addEventListener("abort", release, {once: true});
  $("camera-hint").textContent = pc ? "请允许浏览器使用摄像头…" : "正在连接板端摄像头…";
  message("正在准备实时检测…");
  try {
    if (pc) {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("请使用支持摄像头的浏览器打开本机入口。");
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false, video: {width: {ideal: 1280}, height: {ideal: 720}}
      });
      if (signal.aborted) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      video.srcObject = stream;
      video.muted = true;
      video.playsInline = true;
      stream.getVideoTracks()[0].onended = () => {
        if (!signal.aborted) stopCamera("摄像头已断开，请重新开启。");
      };
      await video.play();
      const scale = Math.min(1, 1280 / Math.max(video.videoWidth, video.videoHeight));
      frame.width = Math.round(video.videoWidth * scale);
      frame.height = Math.round(video.videoHeight * scale);
      display.width = frame.width;
      display.height = frame.height;
    }
    while (!signal.aborted) {
      if (!form.checkValidity()) throw new Error("请检查分数和显示框数后重新开启。");
      const params = streamParams().toString();
      const options = {method: "POST", signal};
      if (pc) {
        frame.getContext("2d").drawImage(video, 0, 0, frame.width, frame.height);
        options.body = await new Promise(resolve => frame.toBlob(resolve, "image/jpeg", 0.86));
        if (!options.body) throw new Error("摄像头画面读取失败。");
      } else {
        options.headers = {"X-SDDF-Camera": "1"};
      }
      const path = pc ? "/api/detect?" : "/api/camera/frame?";
      const response = await fetch(path + params, options);
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "检测失败，请重试。");
      let image = display;
      if (!pc) {
        image = new Image();
        image.src = "data:image/jpeg;base64," + data.jpeg;
        delete data.jpeg;
        await image.decode();
      } else {
        display.getContext("2d").drawImage(frame, 0, 0);
      }
      if (signal.aborted) return;
      if (params !== streamParams().toString()) continue;
      if (lastModel !== data.model_id) times.length = 0;
      lastModel = data.model_id;
      selected = {camera: true, image};
      updateFps(times, data.inference_ms);
      $("camera-idle").hidden = true;
      canvas.hidden = false;
      $("file-name").textContent = $("camera-title").textContent + " · " +
        data.image.width + " × " + data.image.height + " · 实时检测中";
      showResult(data);
    }
  } catch (error) {
    if (!signal.aborted) {
      const reasons = {
        NotAllowedError: "未获得摄像头权限，请在浏览器地址栏中允许访问后重试。",
        NotFoundError: "没有找到电脑摄像头，请检查连接。",
        NotReadableError: "电脑摄像头可能被其他程序占用，请关闭后重试。",
        TypeError: "连接中断，请检查 RDK 服务和 SSH 转发。"
      };
      stopCamera(reasons[error.name] || error.message);
    }
  } finally {
    release();
  }
}

for (const button of document.querySelectorAll("[data-source]")) {
  button.addEventListener("click", () => {
    if (button.dataset.source !== source) switchSource(button.dataset.source);
  });
}
$("start-camera").addEventListener("click", startCamera);
$("stop-camera").addEventListener("click", () => stopCamera());
window.addEventListener("pagehide", () => stopCamera());
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stopCamera();
});

async function selectFile(file, name) {
  clearSample();
  if (source !== "file") switchSource("file");
  pauseVideo();
  const version = ++selection;
  if (upload) upload.abort();
  upload = null;
  runButton.textContent = "开始检测";
  compareButton.textContent = "同图对比";
  if (file && (file.type.startsWith("video/") || /\.(mp4|webm|mov|m4v)$/i.test(file.name))) {
    return selectVideo(file, version, name);
  }
  if (!file || !inferredType(file)) {
    message("请选择图片或视频。", true);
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
    releaseVideo();
    selected = {file, image, type: inferredType(file)};
    $("show-labels").parentElement.hidden = false;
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
  if (source !== "file") return upload ? stopCamera() : startCamera();
  if (selected?.video && upload) return pauseVideo();
  if (!selected || upload || !form.reportValidity()) return;
  if (selected.video) return detectVideo();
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

runButton.addEventListener("click", event => {
  if (source !== "file" && upload) {
    event.preventDefault();
    stopCamera();
  }
});
form.addEventListener("submit", event => {
  event.preventDefault();
  detect();
});
form.addEventListener("change", event => {
  pauseVideo();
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
  if (source === "file" && !selected && !event.target.closest("button")) input.click();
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
let sampleRequest = null;
async function detectSample(button) {
  clearSample();
  pauseVideo();
  upload?.abort();
  upload = null;
  const version = ++selection;
  const request = new AbortController();
  sampleRequest = request;
  const url = button.dataset.url;
  const name = "示例 · " + button.querySelector("span").textContent;
  const isClip = url.endsWith(".mp4");
  setButtonsDisabled(true);
  message(isClip ? "正在载入实拍视频…" : "正在载入图片…");
  try {
    const response = await fetch(url, {signal: request.signal});
    if (!response.ok) throw new Error("Missing sample");
    const blob = await response.blob();
    if (selection !== version || request.signal.aborted) return;
    sampleRequest = null;
    const file = new File([blob], url.split("/").pop(), {type: isClip ? "video/mp4" : "image/jpeg"});
    if (await selectFile(file, name) && selected?.file === file) {
      button.setAttribute("aria-pressed", "true");
      detect();
    }
  } catch {
    if (selection === version && !request.signal.aborted) {
      message("示例加载失败，请重试。", true);
      setButtonsDisabled(!selected);
    }
  } finally {
    if (sampleRequest === request) sampleRequest = null;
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
  boardCamera = data.board_camera;
  for (const option of form.querySelectorAll("input[name=model]")) {
    option.disabled = !modelDetails[option.value];
    option.parentElement.hidden = option.disabled;
    option.checked = option.value === data.default_model;
  }
  for (const group of form.querySelectorAll(".model-options")) {
    group.hidden = !group.querySelector("input:enabled");
  }
  const availableSamples = new Set(data.sample_urls);
  const availableClips = new Set(data.clip_urls);
  for (const button of sampleButtons) {
    const url = button.dataset.url;
    button.hidden = !availableSamples.has(url) && !availableClips.has(url);
    if (!button.hidden) button.querySelector("img").src = url.replace(/\.mp4$/, ".jpg");
  }
  $("clip-section").hidden = availableClips.size === 0;
  $("samples").hidden = $("sample-title").hidden = availableSamples.size === 0;
  updateModelSettings();
  if (["#board", "#pc"].includes(location.hash)) switchSource(location.hash.slice(1));
  setButtonsDisabled(!selected);
  $("health").className = "health online";
  $("health").lastChild.textContent = "RDK X5 BPU 已连接";
}).catch(() => {
  $("health").className = "health offline";
  $("health").lastChild.textContent = "RDK X5 未连接";
});
