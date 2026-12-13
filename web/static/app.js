/* 前端逻辑：切换检索方向、上传图片、调用 /api/search 并画卡片与分数图。 */

const state = {
  mode: "text",
  imageId: null,
  query: "",
  topK: 5,
};

const examples = [
  "a panda",
  "a basketball player",
  "a person riding a bicycle",
  "a vintage car",
  "an art exhibition",
];

const $ = (selector) => document.querySelector(selector);
const tabs = document.querySelectorAll(".tab");
const textPane = $("#text-mode");
const imagePane = $("#image-mode");
const queryBox = $("#query");
const searchButton = $("#search-button");
const statusLine = $("#status");
const emptyState = $("#empty");
const results = $("#results");
const cards = $("#cards");
const chart = $("#chart");
const preview = $("#preview");
const dropzone = $("#dropzone");
const fileInput = $("#image-input");

/* ------------------------------- 示例问题 ------------------------------- */
const chips = $("#examples");
for (const text of examples) {
  const chip = document.createElement("button");
  chip.className = "chip";
  chip.type = "button";
  chip.textContent = text;
  chip.addEventListener("click", () => {
    switchMode("text");
    queryBox.value = text;
    refreshButton();
    queryBox.focus();
  });
  chips.appendChild(chip);
}

/* ------------------------------- 切换模式 ------------------------------- */
function switchMode(mode) {
  state.mode = mode;
  for (const tab of tabs) {
    const active = tab.dataset.mode === mode;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", String(active));
  }
  textPane.classList.toggle("hidden", mode !== "text");
  imagePane.classList.toggle("hidden", mode !== "image");
  refreshButton();
}

for (const tab of tabs) {
  tab.addEventListener("click", () => switchMode(tab.dataset.mode));
}

/* ------------------------------- 按钮状态 ------------------------------- */
function refreshButton() {
  const ready = state.mode === "text" ? queryBox.value.trim().length > 0 : Boolean(state.imageId);
  searchButton.disabled = !ready;
}

queryBox.addEventListener("input", () => {
  state.query = queryBox.value.trim();
  refreshButton();
});

queryBox.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    runSearch();
  }
});

/* ------------------------------- 图片上传 ------------------------------- */
function pickFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    statusLine.textContent = "只支持图片文件，请换一张。";
    return;
  }
  preview.src = URL.createObjectURL(file);
  preview.classList.remove("hidden");
  $("#dropzone-text").textContent = `已选择：${file.name}`;
  state.imageId = null;
  refreshButton();
  uploadFile(file);
}

async function uploadFile(file) {
  const form = new FormData();
  form.append("image", file);
  statusLine.textContent = "正在上传图片……";
  try {
    const response = await fetch("/api/upload", { method: "POST", body: form });
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}));
      throw new Error(detail.detail || "上传失败");
    }
    const data = await response.json();
    state.imageId = data.image_id;
    statusLine.textContent = `图片已就绪（${data.width}×${data.height}），点“开始检索”。`;
  } catch (error) {
    statusLine.textContent = `上传失败：${error.message}`;
  }
  refreshButton();
}

fileInput.addEventListener("change", () => pickFile(fileInput.files[0]));

/* 图库示例图：点一下直接把它当成查询图片（不是真的上传）。 */
fetch("/api/examples")
  .then((response) => response.json())
  .then((items) => {
    const holder = $("#image-examples");
    for (const item of items) {
      const chip = document.createElement("button");
      chip.className = "chip";
      chip.type = "button";
      chip.textContent = item.caption.slice(0, 18) + "…";
      chip.title = item.caption;
      chip.addEventListener("click", () => useDemoImage(item));
      holder.appendChild(chip);
    }

    /* 支持 ?img=<article_id> 直接打开一次图搜文结果。 */
    const presetImage = new URLSearchParams(location.search).get("img");
    if (presetImage) {
      const item = items.find((entry) => entry.article_id === presetImage);
      if (item) {
        switchMode("image");
        useDemoImage(item);
        runSearch();
      }
    }
  })
  .catch(() => {});

function useDemoImage(item) {
  state.imageId = `demo:${item.article_id}`;
  preview.src = item.image;
  preview.classList.remove("hidden");
  $("#dropzone-text").textContent = "已选用图库图片，点击可更换";
  statusLine.textContent = "已选好图片，点“开始检索”。";
  refreshButton();
}

dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropzone.classList.add("dragging");
});

dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragging"));

dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.classList.remove("dragging");
  pickFile(event.dataTransfer.files[0]);
});

/* ------------------------------- 检索 ------------------------------- */
searchButton.addEventListener("click", runSearch);

async function runSearch() {
  if (searchButton.disabled) return;
  state.topK = Number($("#top-k").value);
  const payload = {
    mode: state.mode,
    query: state.mode === "text" ? queryBox.value.trim() : null,
    image_id: state.mode === "image" ? state.imageId : null,
    top_k: state.topK,
  };

  searchButton.disabled = true;
  searchButton.textContent = "检索中……";
  try {
    const response = await fetch("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}));
      throw new Error(detail.detail || "检索失败");
    }
    const data = await response.json();
    render(data);
  } catch (error) {
    statusLine.textContent = `检索失败：${error.message}`;
  } finally {
    searchButton.textContent = "开始检索";
    refreshButton();
  }
}

function render(data) {
  emptyState.classList.add("hidden");
  results.classList.remove("hidden");

  $("#results-title").textContent = state.mode === "text" ? "匹配的图片" : "匹配的英文描述";
  const elapsed = data.elapsed_ms < 1 ? "<1" : data.elapsed_ms;
  $("#results-meta").textContent = `候选 ${data.results.length} 条 · 用时 ${elapsed} ms`;

  cards.innerHTML = "";
  const best = data.results[0]?.score;
  for (const item of data.results) {
    const card = document.createElement("article");
    card.className = "card" + (item.rank === 1 ? " best" : "");
    card.innerHTML = `
      <img class="thumb" src="${item.image}" alt="" loading="lazy">
      <div class="body">
        <div class="rank">
          <span>#${item.rank} ${state.mode === "text" ? "图片" : "描述"}</span>
          <span class="score${item.rank === 1 ? " best" : ""}">${item.score.toFixed(3)}</span>
        </div>
        <p class="caption">${escapeHtml(item.caption)}</p>
        <p class="headline">${escapeHtml(item.headline)}</p>
      </div>`;
    cards.appendChild(card);
  }

  const params = new URLSearchParams({
    mode: state.mode,
    top_k: String(state.topK),
    query: state.mode === "text" ? queryBox.value.trim() : "",
    image_id: state.mode === "image" ? state.imageId : "",
    t: String(Date.now()),
  });
  chart.src = `/api/chart.png?${params.toString()}`;
  statusLine.textContent = `检索完成：最高分 ${best.toFixed(3)}，分数只表示相对匹配程度。`;
}

/* 允许用 ?q=a panda 直接打开一次查询结果，方便截图和分享。 */
const preset = new URLSearchParams(location.search).get("q");
if (preset) {
  queryBox.value = preset;
  switchMode("text");
  refreshButton();
  runSearch();
}

function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}
