const TILE_META = [
  ...Array.from({ length: 9 }, (_, i) => ({ code: `w${i + 1}`, text: `${i + 1}万`, suit: "万" })),
  ...Array.from({ length: 9 }, (_, i) => ({ code: `l${i + 1}`, text: `${i + 1}条`, suit: "条" })),
  ...Array.from({ length: 9 }, (_, i) => ({ code: `o${i + 1}`, text: `${i + 1}筒`, suit: "筒" })),
  { code: "e", text: "东", suit: "风" },
  { code: "s", text: "南", suit: "风" },
  { code: "w", text: "西", suit: "风" },
  { code: "n", text: "北", suit: "风" },
  { code: "z", text: "中", suit: "字" },
  { code: "f", text: "发", suit: "字" },
  { code: "b", text: "白", suit: "字" },
];

const state = {
  handTiles: [],
  discards: Array(34).fill(0),
  mode: "draw",
  history: [],
  recommendations: [],
  bestIndex: null,
  bestSlot: null,
  modelRuntime: null,
  hovered: null,
  pending: false,
};

const canvas = document.getElementById("board");
const ctx = canvas.getContext("2d");
const statusEl = document.getElementById("status");
const handTotalEl = document.getElementById("handTotal");
const discardTotalEl = document.getElementById("discardTotal");
const waitingTotalEl = document.getElementById("waitingTotal");
const recommendationsEl = document.getElementById("recommendations");
const bestMoveEl = document.getElementById("bestMove");
const waitsEl = document.getElementById("waits");
const tileTextEl = document.getElementById("tileText");

const hitBoxes = [];
let recommendTimer = null;

function handCounts() {
  const counts = Array(34).fill(0);
  for (const index of state.handTiles) {
    counts[index] += 1;
  }
  return counts;
}

function total(counts) {
  return counts.reduce((sum, value) => sum + value, 0);
}

function visibleCount(index) {
  return handCounts()[index] + state.discards[index];
}

function sortHand() {
  state.handTiles.sort((a, b) => a - b);
}

function updateBestSlot() {
  state.bestSlot = state.bestIndex === null ? null : state.handTiles.indexOf(state.bestIndex);
}

function pushHistory() {
  state.history.push({
    handTiles: [...state.handTiles],
    discards: [...state.discards],
  });
  if (state.history.length > 200) {
    state.history.shift();
  }
}

function restore(snapshot) {
  state.handTiles = [...snapshot.handTiles];
  state.discards = [...snapshot.discards];
  scheduleRecommend();
  render();
}

function setMode(mode) {
  state.mode = mode;
  document.querySelectorAll(".mode").forEach((button) => {
    button.classList.toggle("active", button.dataset.mode === mode);
  });
  render();
}

function addToHand(index) {
  if (visibleCount(index) >= 4 || state.handTiles.length >= 14) return false;
  pushHistory();
  state.handTiles.push(index);
  sortHand();
  scheduleRecommend();
  render();
  return true;
}

function addSeenDiscard(index) {
  if (visibleCount(index) >= 4) return false;
  pushHistory();
  state.discards[index] += 1;
  scheduleRecommend();
  render();
  return true;
}

function removeOne(index) {
  const handAt = state.handTiles.lastIndexOf(index);
  if (handAt >= 0) {
    pushHistory();
    state.handTiles.splice(handAt, 1);
    scheduleRecommend();
    render();
    return true;
  }
  if (state.discards[index] > 0) {
    pushHistory();
    state.discards[index] -= 1;
    scheduleRecommend();
    render();
    return true;
  }
  return false;
}

function discardHandSlot(slot) {
  if (slot < 0 || slot >= state.handTiles.length) return false;
  pushHistory();
  const [index] = state.handTiles.splice(slot, 1);
  state.discards[index] += 1;
  scheduleRecommend();
  render();
  return true;
}

function handlePaletteClick(index, shiftKey) {
  if (shiftKey || state.mode === "remove") return removeOne(index);
  if (state.mode === "seen") return addSeenDiscard(index);
  return addToHand(index);
}

function clearAll() {
  if (state.handTiles.length === 0 && total(state.discards) === 0) return;
  pushHistory();
  state.handTiles = [];
  state.discards.fill(0);
  state.recommendations = [];
  state.bestIndex = null;
  state.bestSlot = null;
  updateRecommendations({});
  render();
}

function undo() {
  const snapshot = state.history.pop();
  if (snapshot) restore(snapshot);
}

function parseTileText(text) {
  const normalized = text
    .replace(/[东東]/g, "@")
    .replace(/南/g, "#")
    .replace(/西/g, "$")
    .replace(/北/g, "%")
    .replace(/[中红紅]/g, "!")
    .replace(/[发發绿綠]/g, "^")
    .replace(/白/g, "&")
    .toLowerCase()
    .replace(/[万萬m]/g, "m")
    .replace(/[条條索s]/g, "s")
    .replace(/[筒饼餅p]/g, "p")
    .replace(/[,\s]+/g, "");

  const indices = [];
  let digits = "";
  for (const char of normalized) {
    if (/[1-9]/.test(char)) {
      digits += char;
      continue;
    }
    if ("msp".includes(char)) {
      const offset = char === "m" ? 0 : char === "s" ? 9 : 18;
      for (const digit of digits) indices.push(offset + Number(digit) - 1);
      digits = "";
      continue;
    }
    const honor = {
      e: 27,
      "@": 27,
      "#": 28,
      w: 29,
      "$": 29,
      n: 30,
      "%": 30,
      z: 31,
      "!": 31,
      f: 32,
      "^": 32,
      b: 33,
      "&": 33,
    }[char];
    if (honor !== undefined) indices.push(honor);
  }
  return indices;
}

function applyTextInput() {
  const indices = parseTileText(tileTextEl.value);
  if (!indices.length) return;

  pushHistory();
  let changed = false;
  for (const index of indices) {
    if (state.mode === "remove") {
      const handAt = state.handTiles.lastIndexOf(index);
      if (handAt >= 0) {
        state.handTiles.splice(handAt, 1);
        changed = true;
      } else if (state.discards[index] > 0) {
        state.discards[index] -= 1;
        changed = true;
      }
    } else if (state.mode === "seen") {
      if (visibleCount(index) < 4) {
        state.discards[index] += 1;
        changed = true;
      }
    } else if (visibleCount(index) < 4 && state.handTiles.length < 14) {
      state.handTiles.push(index);
      changed = true;
    }
  }

  if (!changed) {
    state.history.pop();
    return;
  }
  sortHand();
  tileTextEl.value = "";
  scheduleRecommend();
  render();
}

function scheduleRecommend() {
  window.clearTimeout(recommendTimer);
  recommendTimer = window.setTimeout(requestRecommendation, 120);
}

async function requestRecommendation() {
  if (state.pending) return;
  if (!state.modelRuntime) {
    statusEl.textContent = "浏览器模型还在加载...";
    return;
  }
  state.pending = true;
  statusEl.textContent = "计算中...";
  try {
    const data = recommendInBrowser(handCounts(), state.discards);
    updateRecommendations(data);
    statusEl.textContent = "模型已就绪 · 浏览器 CPU";
  } catch (error) {
    statusEl.textContent = error.message;
    updateRecommendations({ recommendations: [] });
  } finally {
    state.pending = false;
  }
}

function recommendInBrowser(hand, discards) {
  validateCounts(hand, discards);
  const actions = [];
  for (let i = 0; i < 34; i += 1) {
    if (hand[i] > 0) actions.push(i);
  }

  if (!actions.length) {
    return {
      recommendations: [],
      waitingTiles: 0,
      winningDraws: [],
      inference: "browser-js",
    };
  }

  const values = state.modelRuntime.predictActions(hand, discards, actions);
  const recommendations = actions
    .map((index, i) => ({
      index,
      code: TILE_META[index].code,
      label: TILE_META[index].text,
      value: values[i],
      confidence: scoreToConfidence(values[i]),
      count: hand[index],
    }))
    .sort((a, b) => b.value - a.value)
    .map((item, i) => ({ ...item, rank: i + 1 }));

  const rest = hand.map((count, index) => Math.max(0, 4 - count - discards[index]));
  const winningDraws = [];
  for (let i = 0; i < 34; i += 1) {
    if (rest[i] <= 0) continue;
    const candidate = [...hand];
    candidate[i] += 1;
    if (isWinningHand(candidate)) {
      winningDraws.push({
        index: i,
        code: TILE_META[i].code,
        label: TILE_META[i].text,
        remaining: rest[i],
      });
    }
  }

  return {
    recommendations,
    waitingTiles: countImprovingDrawTypes(hand, rest),
    winningDraws,
    inference: "browser-js",
  };
}

function validateCounts(hand, discards) {
  for (let i = 0; i < 34; i += 1) {
    if (hand[i] < 0 || discards[i] < 0) throw new Error("牌数不能为负");
    if (hand[i] > 4 || discards[i] > 4 || hand[i] + discards[i] > 4) {
      throw new Error(`${TILE_META[i].text} 的可见数量超过 4 张`);
    }
  }
}

function scoreToConfidence(value) {
  return 1.0 / (1.0 + Math.exp(-(value - 3.0) * 2.0));
}

function countImprovingDrawTypes(hand, rest) {
  if (hand.reduce((sum, count) => sum + count, 0) % 3 !== 1) return 0;
  let count = 0;
  for (let i = 0; i < 34; i += 1) {
    if (rest[i] <= 0 || hand[i] >= 4) continue;
    const candidate = [...hand];
    candidate[i] += 1;
    if (isWinningHand(candidate)) count += 1;
  }
  return count;
}

function isWinningHand(counts) {
  const total = counts.reduce((sum, count) => sum + count, 0);
  if (total % 3 !== 2) return false;
  return isSevenPairs(counts) || isThirteenOrphans(counts) || isStandardWin(counts);
}

function isSevenPairs(counts) {
  let pairs = 0;
  for (const count of counts) {
    if (count === 2) pairs += 1;
    else if (count !== 0) return false;
  }
  return pairs === 7;
}

function isThirteenOrphans(counts) {
  const terminals = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];
  let pairFound = false;
  for (let i = 0; i < 34; i += 1) {
    const required = terminals.includes(i);
    if (!required && counts[i] > 0) return false;
    if (required) {
      if (counts[i] === 0) return false;
      if (counts[i] >= 2) pairFound = true;
    }
  }
  return pairFound;
}

function isStandardWin(counts) {
  for (let pair = 0; pair < 34; pair += 1) {
    if (counts[pair] < 2) continue;
    const remaining = [...counts];
    remaining[pair] -= 2;
    if (canFormMelds(remaining)) return true;
  }
  return false;
}

function canFormMelds(counts) {
  const remaining = [...counts];
  for (let suit = 0; suit < 3; suit += 1) {
    const base = suit * 9;
    for (let i = 0; i < 9; i += 1) {
      while (remaining[base + i] > 0) {
        if (remaining[base + i] >= 3) {
          remaining[base + i] -= 3;
          continue;
        }
        if (i <= 6 && remaining[base + i + 1] > 0 && remaining[base + i + 2] > 0) {
          remaining[base + i] -= 1;
          remaining[base + i + 1] -= 1;
          remaining[base + i + 2] -= 1;
          continue;
        }
        return false;
      }
    }
  }
  for (let i = 27; i < 34; i += 1) {
    if (remaining[i] % 3 !== 0) return false;
  }
  return true;
}

function updateRecommendations(data) {
  state.recommendations = data.recommendations || [];
  state.bestIndex = state.recommendations.length ? state.recommendations[0].index : null;
  updateBestSlot();
  waitingTotalEl.textContent = data.waitingTiles === undefined ? "-" : String(data.waitingTiles);

  if (!state.recommendations.length) {
    bestMoveEl.innerHTML = `<span class="tile-name">-</span><div class="meta">录入手牌后，最佳弃牌会直接高亮在底部牌架上</div>`;
    recommendationsEl.innerHTML = "";
  } else {
    const best = state.recommendations[0];
    bestMoveEl.innerHTML = `
      <span class="tile-name">${escapeHtml(TILE_META[best.index].text)}</span>
      <div class="meta">value ${best.value.toFixed(3)} · confidence ${(best.confidence * 100).toFixed(1)}%</div>
    `;
    recommendationsEl.innerHTML = state.recommendations
      .map((item) => `
        <li data-index="${item.index}" title="点击打出一张 ${escapeHtml(TILE_META[item.index].text)}">
          <span class="rank">#${item.rank}</span>
          <span class="rec-name">${escapeHtml(TILE_META[item.index].text)}</span>
          <span class="rec-value">${item.value.toFixed(3)}</span>
        </li>
      `)
      .join("");
  }

  if (data.winningDraws && data.winningDraws.length) {
    waitsEl.textContent = `胡牌张：${data.winningDraws.map((item) => `${TILE_META[item.index].text}×${item.remaining}`).join("  ")}`;
  } else {
    waitsEl.textContent = "";
  }
  render();
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[char]));
}

function canvasPoint(event) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: (event.clientX - rect.left) * (canvas.width / rect.width),
    y: (event.clientY - rect.top) * (canvas.height / rect.height),
  };
}

function hitAt(point) {
  return hitBoxes.find((box) => point.x >= box.x && point.x <= box.x + box.w && point.y >= box.y && point.y <= box.y + box.h);
}

function roundRect(x, y, w, h, r) {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

function drawTileFace(x, y, w, h, index, options = {}) {
  const best = options.best;
  const hovered = options.hovered;
  const small = options.small;
  ctx.save();
  ctx.shadowColor = options.shadow ? "rgba(0, 0, 0, 0.18)" : "transparent";
  ctx.shadowBlur = options.shadow ? 14 : 0;
  ctx.shadowOffsetY = options.shadow ? 6 : 0;
  roundRect(x, y, w, h, 8);
  ctx.fillStyle = best ? "#e8f6ee" : "#fffdf7";
  ctx.strokeStyle = best ? "#207c62" : hovered ? "#829c90" : "#d4cbbb";
  ctx.lineWidth = best ? 4 : 1.5;
  ctx.fill();
  ctx.stroke();
  ctx.shadowColor = "transparent";

  ctx.fillStyle = index >= 31 ? "#b7453f" : index >= 27 ? "#17211b" : index < 9 ? "#1f5f9b" : index < 18 ? "#207c62" : "#9a3d35";
  ctx.font = `${small ? 20 : 31}px Segoe UI, Microsoft YaHei, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(TILE_META[index].text, x + w / 2, y + h * 0.48);

  if (best) {
    ctx.fillStyle = "#207c62";
    ctx.font = "700 12px Segoe UI, Microsoft YaHei, sans-serif";
    ctx.fillText("推荐", x + w / 2, y + 18);
  }
  ctx.restore();
}

function drawTable() {
  ctx.fillStyle = "#dfe8e1";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  ctx.fillStyle = "#c8d6cb";
  roundRect(26, 226, canvas.width - 52, 250, 16);
  ctx.fill();
  ctx.fillStyle = "#17211b";
  ctx.font = "700 20px Segoe UI, Microsoft YaHei, sans-serif";
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  ctx.fillText("牌河 / 已见牌", 46, 260);
}

function drawPalette() {
  ctx.fillStyle = "#17211b";
  ctx.font = "700 19px Segoe UI, Microsoft YaHei, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(state.mode === "draw" ? "点牌加入手牌" : state.mode === "seen" ? "点牌记录别人弃牌" : "点牌修正误输入", 32, 40);

  const w = 50;
  const h = 64;
  const gap = 8;
  const rowY = [58, 58, 130, 130];
  const starts = [0, 9, 18, 27];
  const counts = [9, 9, 9, 7];
  const rowX = [32, 32 + 9 * (w + gap) + 26, 32, 32 + 9 * (w + gap) + 26];

  for (let group = 0; group < starts.length; group += 1) {
    for (let i = 0; i < counts[group]; i += 1) {
      const index = starts[group] + i;
      const x = rowX[group] + i * (w + gap);
      const y = rowY[group];
      const hovered = state.hovered && state.hovered.type === "palette" && state.hovered.index === index;
      drawTileFace(x, y, w, h, index, { hovered, small: true });
      const left = Math.max(0, 4 - visibleCount(index));
      ctx.fillStyle = left === 0 ? "#b7453f" : "#66736c";
      ctx.font = "12px Segoe UI, Microsoft YaHei, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(`余${left}`, x + w / 2, y + h - 9);
      hitBoxes.push({ type: "palette", index, x, y, w, h });
    }
  }
}

function drawDiscardRiver() {
  const tileW = 52;
  const tileH = 62;
  const gap = 10;
  const columns = 17;
  const startX = 70;
  const startY = 288;
  const visibleDiscards = state.discards
    .map((count, index) => ({ count, index }))
    .filter((item) => item.count > 0);

  let cursor = 0;
  for (const { index, count } of visibleDiscards) {
    const col = cursor % columns;
    const row = Math.floor(cursor / columns);
    const x = startX + col * (tileW + gap);
    const y = startY + row * (tileH + gap);
    drawTileFace(x, y, tileW, tileH, index, { small: true });

    ctx.fillStyle = "#17211b";
    ctx.font = "700 13px Segoe UI, Microsoft YaHei, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "alphabetic";
    ctx.fillText(`×${count}`, x + tileW - 6, y + tileH - 7);

    hitBoxes.push({ type: "discard", index, x, y, w: tileW, h: tileH });
    cursor += 1;
  }

  if (visibleDiscards.length === 0) {
    ctx.fillStyle = "#66736c";
    ctx.font = "16px Segoe UI, Microsoft YaHei, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("还没有已见牌", canvas.width / 2, 354);
  }
}

function drawHandRack() {
  const count = state.handTiles.length;
  const tileW = 72;
  const tileH = 106;
  const gap = count > 13 ? 3 : 8;
  const totalW = count * tileW + Math.max(0, count - 1) * gap;
  const startX = Math.max(32, (canvas.width - totalW) / 2);
  const baseY = 586;

  ctx.fillStyle = "#17211b";
  ctx.font = "700 20px Segoe UI, Microsoft YaHei, sans-serif";
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  ctx.fillText("我的手牌：点击任意手牌直接打出", 32, 540);

  for (let slot = 0; slot < state.handTiles.length; slot += 1) {
    const index = state.handTiles[slot];
    const best = slot === state.bestSlot;
    const hovered = state.hovered && state.hovered.type === "hand" && state.hovered.slot === slot;
    const x = startX + slot * (tileW + gap);
    const y = baseY - (best ? 26 : hovered ? 12 : 0);
    drawTileFace(x, y, tileW, tileH, index, { best, hovered, shadow: best || hovered });
    hitBoxes.push({ type: "hand", slot, index, x, y, w: tileW, h: tileH });
  }

  if (!state.handTiles.length) {
    ctx.fillStyle = "#66736c";
    ctx.font = "16px Segoe UI, Microsoft YaHei, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("先用上方牌库或快速输入录入自己的 13 张手牌", canvas.width / 2, baseY + 48);
  }
}

function render() {
  hitBoxes.length = 0;
  updateBestSlot();
  handTotalEl.textContent = String(state.handTiles.length);
  discardTotalEl.textContent = String(total(state.discards));
  drawTable();
  drawPalette();
  drawDiscardRiver();
  drawHandRack();
}

document.querySelectorAll(".mode").forEach((button) => {
  button.addEventListener("click", () => setMode(button.dataset.mode));
});
document.getElementById("undo").addEventListener("click", undo);
document.getElementById("clear").addEventListener("click", clearAll);
document.getElementById("refresh").addEventListener("click", requestRecommendation);
document.getElementById("applyText").addEventListener("click", applyTextInput);

tileTextEl.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    applyTextInput();
  }
});

canvas.addEventListener("click", (event) => {
  const hit = hitAt(canvasPoint(event));
  if (!hit) return;
  if (hit.type === "hand") discardHandSlot(hit.slot);
  if (hit.type === "palette") handlePaletteClick(hit.index, event.shiftKey);
  if (hit.type === "discard" && (event.shiftKey || state.mode === "remove")) removeOne(hit.index);
});

canvas.addEventListener("mousemove", (event) => {
  const hit = hitAt(canvasPoint(event));
  const same = JSON.stringify(hit || null) === JSON.stringify(state.hovered || null);
  if (!same) {
    state.hovered = hit || null;
    canvas.style.cursor = hit ? "pointer" : "default";
    render();
  }
});

canvas.addEventListener("mouseleave", () => {
  state.hovered = null;
  canvas.style.cursor = "default";
  render();
});

recommendationsEl.addEventListener("click", (event) => {
  const item = event.target.closest("li[data-index]");
  if (!item) return;
  const index = Number(item.dataset.index);
  const slot = state.handTiles.indexOf(index);
  if (slot >= 0) discardHandSlot(slot);
});

window.addEventListener("keydown", (event) => {
  if (event.target === tileTextEl) return;
  if (event.key === "h") setMode("draw");
  if (event.key === "d") setMode("seen");
  if (event.key === "r") setMode("remove");
  if (event.key === "Backspace") {
    event.preventDefault();
    undo();
  }
  if (event.key === "Escape") clearAll();
  if (event.key === " ") {
    event.preventDefault();
    requestRecommendation();
  }
  if (/^[1-9emspwznfb]$/i.test(event.key)) {
    tileTextEl.focus();
    tileTextEl.value += event.key;
  }
});

async function loadStatus() {
  try {
    const response = await fetch("/api/status");
    const data = await response.json();
    if (!data.modelReady) {
      throw new Error("浏览器模型未导出，请先运行 export_web_model.ps1");
    }
    if (!window.DiscardValueNetworkRuntime) {
      throw new Error("浏览器模型运行时未加载");
    }
    statusEl.textContent = "正在加载浏览器模型...";
    state.modelRuntime = await window.DiscardValueNetworkRuntime.load(data.manifest);
    statusEl.textContent = "模型已就绪 · 浏览器 CPU";
  } catch (error) {
    statusEl.textContent = error.message;
  }
}

function loadInitialStateFromUrl() {
  const params = new URLSearchParams(window.location.search);
  const handText = params.get("hand");
  const seenText = params.get("seen");
  if (!handText && !seenText) return;

  state.handTiles = [];
  state.discards.fill(0);

  for (const index of parseTileText(handText || "")) {
    if (visibleCount(index) < 4 && state.handTiles.length < 14) {
      state.handTiles.push(index);
    }
  }

  for (const index of parseTileText(seenText || "")) {
    if (visibleCount(index) < 4) {
      state.discards[index] += 1;
    }
  }

  sortHand();
}

async function initializeApp() {
  render();
  updateRecommendations({});
  await loadStatus();
  loadInitialStateFromUrl();
  render();
  if (state.modelRuntime) {
    scheduleRecommend();
  }
}

initializeApp();
