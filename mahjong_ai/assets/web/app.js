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

const appState = {
  mode: "assistant",
};

const SEAT_NAMES = ["你", "AI 右家", "AI 对家", "AI 左家"];
const USER_SEAT = 0;
const BATTLE_HOTKEYS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0", "Q", "W", "E", "R"];
const ACTION_DISCARD = 0;
const ACTION_READY = 1;
const ACTION_PASS = 2;
const ACTION_HU = 3;
const ACTION_PENG = 4;
const ACTION_MING_GANG = 5;
const ACTION_AN_GANG = 6;
const PHASE_TURN = 0;
const PHASE_CLAIM = 1;
const NO_TILE = -1;

const battleState = {
  players: [],
  wall: [],
  currentPlayer: 0,
  dealer: 0,
  phase: "idle",
  message: "切到对战模式后会自动开局",
  log: [],
  hovered: null,
  pendingClaim: null,
  started: false,
  turnSerial: 0,
};

const canvas = document.getElementById("board");
const assistantCtx = canvas.getContext("2d");
const battleCanvas = document.getElementById("battleBoard");
const battleCtx = battleCanvas.getContext("2d");
let ctx = assistantCtx;
const statusEl = document.getElementById("status");
const handTotalEl = document.getElementById("handTotal");
const discardTotalEl = document.getElementById("discardTotal");
const waitingTotalEl = document.getElementById("waitingTotal");
const recommendationsEl = document.getElementById("recommendations");
const bestMoveEl = document.getElementById("bestMove");
const waitsEl = document.getElementById("waits");
const tileTextEl = document.getElementById("tileText");
const assistantViewEl = document.getElementById("assistantView");
const battleViewEl = document.getElementById("battleView");
const battleWallEl = document.getElementById("battleWall");
const battleTurnEl = document.getElementById("battleTurn");
const battleMessageEl = document.getElementById("battleMessage");
const battleLogEl = document.getElementById("battleLog");
const battleActionsEl = document.getElementById("battleActions");

const hitBoxes = [];
const battleHitBoxes = [];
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
  document.querySelectorAll(".input-mode").forEach((button) => {
    button.classList.toggle("active", button.dataset.mode === mode);
  });
  render();
}

function setAppMode(mode) {
  appState.mode = mode;
  document.querySelectorAll(".app-tab").forEach((button) => {
    const active = button.dataset.appMode === mode;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", active ? "true" : "false");
  });
  assistantViewEl.hidden = mode !== "assistant";
  assistantViewEl.classList.toggle("active", mode === "assistant");
  battleViewEl.hidden = mode !== "battle";
  battleViewEl.classList.toggle("active", mode === "battle");

  if (mode === "battle" && !battleState.started) {
    startNewBattle();
  }
  if (mode === "assistant") {
    render();
  } else {
    renderBattle();
  }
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
    if (hand[i] > 0) actions.push([ACTION_DISCARD, i]);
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
    .map((action, i) => ({
      index: action[1],
      code: TILE_META[action[1]].code,
      label: TILE_META[action[1]].text,
      value: values[i],
      confidence: scoreToConfidence(values[i]),
      count: hand[action[1]],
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

function recommendBattleInBrowser(player, visible, actions = null) {
  const hand = countsFromTiles(player.hand);
  const available = actions || availableBattleTurnActions(player);
  if (!available.length || !state.modelRuntime) {
    return { recommendations: [] };
  }
  const values = state.modelRuntime.predictActions(hand, visible, available, {
    phase: PHASE_TURN,
    meldCount: player.melds.length,
    ready: player.ready,
    drawnIndex: player.drawnIndex,
    meldCounts: battleMeldCounts(player),
  });
  const recommendations = available
    .map((action, i) => ({
      action,
      type: action[0],
      index: action[1],
      value: values[i],
      label: action[1] >= 0 ? TILE_META[action[1]].text : "过",
    }))
    .sort((a, b) => b.value - a.value);
  return { recommendations };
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

function countsFromTiles(tiles) {
  const counts = Array(34).fill(0);
  for (const index of tiles) counts[index] += 1;
  return counts;
}

function createWall() {
  const wall = [];
  for (let index = 0; index < 34; index += 1) {
    for (let copy = 0; copy < 4; copy += 1) {
      wall.push(index);
    }
  }
  shuffleInPlace(wall);
  return wall;
}

function shuffleInPlace(items) {
  for (let i = items.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [items[i], items[j]] = [items[j], items[i]];
  }
}

function visibleBattleDiscards() {
  const counts = Array(34).fill(0);
  for (const player of battleState.players) {
    for (const index of player.discards) counts[index] += 1;
    for (const meld of player.melds || []) {
      counts[meld.index] += meld.type.includes("gang") ? 4 : 3;
    }
  }
  return counts;
}

function battleMeldCounts(player) {
  const counts = Array(34).fill(0);
  for (const meld of player.melds || []) {
    counts[meld.index] += meld.type.includes("gang") ? 4 : 3;
  }
  return counts;
}

function sortPlayerHand(player) {
  player.hand.sort((a, b) => a - b);
}

function availableBattleTurnActions(player) {
  const hand = countsFromTiles(player.hand);
  if (player.ready) {
    return player.drawnIndex >= 0 && player.hand.includes(player.drawnIndex)
      ? [[ACTION_DISCARD, player.drawnIndex]]
      : [];
  }
  const actions = [...new Set(player.hand)].map((index) => [ACTION_DISCARD, index]);
  if (player.melds.length === 0 && player.hand.length % 3 === 2) {
    for (const index of [...new Set(player.hand)]) {
      const nextHand = [...player.hand];
      nextHand.splice(nextHand.indexOf(index), 1);
      if (countBattleWinningDrawTypes(nextHand, 0) > 0) actions.push([ACTION_READY, index]);
    }
  }
  if (player.melds.length < 4) {
    for (let index = 0; index < 34; index += 1) {
      if (hand[index] === 4) actions.push([ACTION_AN_GANG, index]);
    }
  }
  return actions;
}

function availableBattleDiscardIndices(player) {
  return availableBattleTurnActions(player)
    .filter((action) => action[0] === ACTION_DISCARD || action[0] === ACTION_READY)
    .map((action) => action[1]);
}

function availableBattleClaimActions(player, tileIndex) {
  const handCounts = countsFromTiles(player.hand);
  const actions = [[ACTION_PASS, NO_TILE]];
  if (canBattleWin(player, tileIndex)) actions.push([ACTION_HU, tileIndex]);
  if (!player.ready && player.melds.length < 4 && handCounts[tileIndex] >= 2) {
    actions.push([ACTION_PENG, tileIndex]);
  }
  if (!player.ready && player.melds.length < 4 && handCounts[tileIndex] >= 3) {
    actions.push([ACTION_MING_GANG, tileIndex]);
  }
  return actions;
}

function canBattleWin(player, tileIndex = null) {
  const counts = countsFromTiles(player.hand);
  if (tileIndex !== null) counts[tileIndex] += 1;
  return isWinningWithMelds(counts, player.melds.length);
}

function isWinningWithMelds(counts, meldCount) {
  if (meldCount <= 0) return isWinningHand(counts);
  if (meldCount > 4 || total(counts) !== 14 - meldCount * 3) return false;
  const requiredMelds = 4 - meldCount;
  for (let pair = 0; pair < 34; pair += 1) {
    if (counts[pair] < 2) continue;
    const remaining = [...counts];
    remaining[pair] -= 2;
    if (canFormExactMelds(remaining, requiredMelds)) return true;
  }
  return false;
}

function canFormExactMelds(counts, meldsLeft) {
  if (meldsLeft === 0) return counts.every((count) => count === 0);
  const first = counts.findIndex((count) => count > 0);
  if (first < 0) return false;
  if (counts[first] >= 3) {
    counts[first] -= 3;
    if (canFormExactMelds(counts, meldsLeft - 1)) {
      counts[first] += 3;
      return true;
    }
    counts[first] += 3;
  }
  if (first < 27 && first % 9 <= 6 && counts[first + 1] > 0 && counts[first + 2] > 0) {
    counts[first] -= 1;
    counts[first + 1] -= 1;
    counts[first + 2] -= 1;
    if (canFormExactMelds(counts, meldsLeft - 1)) {
      counts[first] += 1;
      counts[first + 1] += 1;
      counts[first + 2] += 1;
      return true;
    }
    counts[first] += 1;
    counts[first + 1] += 1;
    counts[first + 2] += 1;
  }
  return false;
}

function startNewBattle() {
  battleState.players = SEAT_NAMES.map((name, seat) => ({
    name,
    seat,
    hand: [],
    discards: [],
    melds: [],
    ready: false,
    drawnIndex: -1,
  }));
  battleState.wall = createWall();
  battleState.dealer = Math.floor(Math.random() * 4);
  battleState.currentPlayer = battleState.dealer;
  battleState.phase = "drawing";
  battleState.message = `${SEAT_NAMES[battleState.dealer]} 起手`;
  battleState.log = [];
  battleState.hovered = null;
  battleState.pendingClaim = null;
  battleState.started = true;
  battleState.turnSerial += 1;

  for (let round = 0; round < 13; round += 1) {
    for (let seat = 0; seat < 4; seat += 1) {
      battleState.players[seat].hand.push(battleState.wall.pop());
    }
  }
  for (const player of battleState.players) sortPlayerHand(player);
  pushBattleLog("开局", `${SEAT_NAMES[battleState.dealer]} 先手`);
  renderBattle();
  window.setTimeout(() => beginBattleTurn(battleState.turnSerial), 160);
}

function pushBattleLog(actor, text) {
  battleState.log.unshift({ actor, text });
  if (battleState.log.length > 80) battleState.log.pop();
  updateBattleSidebar();
}

function beginBattleTurn(serial) {
  if (serial !== battleState.turnSerial || battleState.phase === "finished") return;
  const player = battleState.players[battleState.currentPlayer];
  if (!player) return;

  if (!battleState.wall.length) {
    finishBattle("荒牌", "牌墙摸完，本局流局");
    return;
  }

  const draw = battleState.wall.pop();
  player.hand.push(draw);
  player.drawnIndex = draw;
  sortPlayerHand(player);
  battleState.message = `${player.name} 摸牌`;
  pushBattleLog(player.name, "摸牌");

  if (canBattleWin(player)) {
    finishBattle(player.name, `${player.name} 自摸`);
    return;
  }

  if (battleState.currentPlayer === USER_SEAT) {
    battleState.phase = "user-discard";
    battleState.message = player.ready ? "你已听牌，只能打刚摸到的牌" : "轮到你出牌：点击底部手牌，或按 1-9/0/Q/W/E/R";
    updateBattleSidebar();
    renderBattle();
    return;
  }

  battleState.phase = "ai-discard";
  updateBattleSidebar();
  renderBattle();
  window.setTimeout(() => playAiDiscard(serial), 220);
}

function playAiDiscard(serial) {
  if (serial !== battleState.turnSerial || battleState.phase !== "ai-discard") return;
  const player = battleState.players[battleState.currentPlayer];
  const action = chooseAiTurnAction(player);
  applyBattleTurnAction(player, action);
}

function chooseAiTurnAction(player) {
  if (!player.hand.length) return -1;
  const visible = visibleBattleDiscards();
  const actions = availableBattleTurnActions(player);
  if (!actions.length) return -1;
  try {
    if (state.modelRuntime) {
      const data = recommendBattleInBrowser(player, visible, actions);
      const best = data.recommendations[0];
      if (best) return best.action;
    }
  } catch (error) {
    console.warn("AI discard fallback:", error);
  }
  return actions[Math.floor(Math.random() * actions.length)];
}

function applyBattleTurnAction(player, action) {
  if (!Array.isArray(action)) return false;
  const actionType = action[0];
  const tileIndex = action[1];
  if (actionType === ACTION_AN_GANG) {
    declareBattleKong(player, tileIndex, "angang");
    battleState.message = `${player.name} 暗杠 ${TILE_META[tileIndex].text}`;
    pushBattleLog(player.name, `暗杠 ${TILE_META[tileIndex].text}`);
    renderBattle();
    window.setTimeout(() => beginBattleTurn(battleState.turnSerial), 260);
    return true;
  }
  if (actionType === ACTION_READY) {
    player.ready = true;
  }
  if (actionType === ACTION_DISCARD || actionType === ACTION_READY) {
    return discardBattleTile(player, player.hand.indexOf(tileIndex), actionType === ACTION_READY);
  }
  return false;
}

function discardBattleTile(player, slot, declaredReady = false) {
  if (slot < 0 || slot >= player.hand.length || battleState.phase === "finished") return false;
  if (player.ready && player.hand[slot] !== player.drawnIndex) return false;
  const [index] = player.hand.splice(slot, 1);
  player.discards.push(index);
  player.drawnIndex = -1;
  sortPlayerHand(player);
  battleState.message = `${player.name} 打出 ${TILE_META[index].text}${declaredReady ? "，听牌" : ""}`;
  pushBattleLog(player.name, `打出 ${TILE_META[index].text}${declaredReady ? " · 听牌" : ""}`);
  battleState.hovered = null;
  renderBattle();
  handleBattleClaims(player.seat, index);
  return true;
}

function countBattleWinningDrawTypes(handTiles, meldCount) {
  const counts = countsFromTiles(handTiles);
  let count = 0;
  for (let index = 0; index < 34; index += 1) {
    if (counts[index] >= 4) continue;
    counts[index] += 1;
    if (isWinningWithMelds(counts, meldCount)) count += 1;
    counts[index] -= 1;
  }
  return count;
}

function declareBattleKong(player, index, type) {
  let removed = 0;
  player.hand = player.hand.filter((tile) => {
    if (tile === index && removed < 4) {
      removed += 1;
      return false;
    }
    return true;
  });
  player.melds.push({ type, index });
  player.drawnIndex = -1;
}

function handleBattleClaims(discarderSeat, tileIndex) {
  const claims = collectBattleClaims(discarderSeat, tileIndex);
  const huClaims = claims.filter((claim) => claim.type === "hu");
  const userHu = huClaims.find((claim) => claim.player.seat === USER_SEAT);
  if (userHu) {
    battleState.pendingClaim = { discarderSeat, tileIndex, claims: [userHu] };
    battleState.phase = "user-claim";
    battleState.message = `别人打出 ${TILE_META[tileIndex].text}，你可以胡`;
    updateBattleSidebar();
    renderBattle();
    return;
  }
  if (huClaims.length) {
    applyBattleClaim(huClaims[0], discarderSeat, tileIndex);
    return;
  }

  const userClaim = claims.find((claim) => claim.player.seat === USER_SEAT);
  if (userClaim) {
    battleState.pendingClaim = { discarderSeat, tileIndex, claims };
    battleState.phase = "user-claim";
    battleState.message = `别人打出 ${TILE_META[tileIndex].text}，你可以选择操作`;
    updateBattleSidebar();
    renderBattle();
    return;
  }

  const aiClaim = chooseAiBattleClaim(claims, tileIndex);
  if (aiClaim) {
    applyBattleClaim(aiClaim, discarderSeat, tileIndex);
    return;
  }

  battleState.currentPlayer = (discarderSeat + 1) % 4;
  battleState.phase = "drawing";
  renderBattle();
  window.setTimeout(() => beginBattleTurn(battleState.turnSerial), 220);
}

function collectBattleClaims(discarderSeat, tileIndex) {
  const claims = [];
  for (let offset = 1; offset < 4; offset += 1) {
    const player = battleState.players[(discarderSeat + offset) % 4];
    for (const action of availableBattleClaimActions(player, tileIndex)) {
      if (action[0] === ACTION_PASS) continue;
      claims.push({
        action,
        type: claimTypeName(action[0]),
        player,
        priority: claimPriority(action[0]),
      });
    }
  }
  return claims.sort((a, b) => b.priority - a.priority);
}

function chooseAiBattleClaim(claims, tileIndex) {
  const aiClaims = claims.filter((claim) => claim.player.seat !== USER_SEAT);
  if (!aiClaims.length) return null;
  const hu = aiClaims.find((claim) => claim.type === "hu");
  if (hu) return hu;
  if (!state.modelRuntime) return null;
  let bestClaim = null;
  let bestValue = -Infinity;
  const visible = visibleBattleDiscards();
  for (const player of new Set(aiClaims.map((claim) => claim.player))) {
    const legalClaims = aiClaims.filter((claim) => claim.player === player);
    const actions = [[ACTION_PASS, NO_TILE], ...legalClaims.map((claim) => claim.action)];
    const values = state.modelRuntime.predictActions(countsFromTiles(player.hand), visible, actions, {
      phase: PHASE_CLAIM,
      meldCount: player.melds.length,
      ready: player.ready,
      drawnIndex: player.drawnIndex,
      lastDiscard: tileIndex,
      meldCounts: battleMeldCounts(player),
    });
    for (let i = 1; i < actions.length; i += 1) {
      if (values[i] > values[0] && values[i] > bestValue) {
        bestValue = values[i];
        bestClaim = legalClaims[i - 1];
      }
    }
  }
  return bestClaim;
}

function claimTypeName(actionType) {
  if (actionType === ACTION_HU) return "hu";
  if (actionType === ACTION_MING_GANG) return "gang";
  if (actionType === ACTION_PENG) return "peng";
  return "pass";
}

function claimPriority(actionType) {
  if (actionType === ACTION_HU) return 3;
  if (actionType === ACTION_MING_GANG) return 2;
  if (actionType === ACTION_PENG) return 1;
  return 0;
}

function tileArrayFromCounts(counts) {
  const tiles = [];
  for (let index = 0; index < 34; index += 1) {
    for (let count = 0; count < counts[index]; count += 1) tiles.push(index);
  }
  return tiles;
}

function applyBattleClaim(claim, discarderSeat, tileIndex) {
  const player = claim.player;
  battleState.pendingClaim = null;
  if (claim.type === "hu") {
    finishBattle(player.name, `${player.name} 荣胡 ${TILE_META[tileIndex].text}`);
    return;
  }

  const discarder = battleState.players[discarderSeat];
  const riverIndex = discarder.discards.lastIndexOf(tileIndex);
  if (riverIndex >= 0) discarder.discards.splice(riverIndex, 1);

  removeTilesFromBattleHand(player, tileIndex, claim.type === "gang" ? 3 : 2);
  player.melds.push({ type: claim.type, index: tileIndex });
  player.drawnIndex = -1;
  battleState.message = `${player.name} ${claim.type === "gang" ? "明杠" : "碰"} ${TILE_META[tileIndex].text}`;
  pushBattleLog(player.name, `${claim.type === "gang" ? "明杠" : "碰"} ${TILE_META[tileIndex].text}`);

  if (claim.type === "gang") {
    battleState.currentPlayer = player.seat;
    battleState.phase = "drawing";
    renderBattle();
    window.setTimeout(() => beginBattleTurn(battleState.turnSerial), 260);
    return;
  }

  battleState.currentPlayer = player.seat;
  if (player.seat === USER_SEAT) {
    battleState.phase = "user-discard";
    battleState.message = "你碰牌后需要打出一张";
    renderBattle();
    return;
  }

  battleState.phase = "ai-discard";
  renderBattle();
  window.setTimeout(() => playAiDiscard(battleState.turnSerial), 260);
}

function removeTilesFromBattleHand(player, index, count) {
  let removed = 0;
  player.hand = player.hand.filter((tile) => {
    if (tile === index && removed < count) {
      removed += 1;
      return false;
    }
    return true;
  });
  sortPlayerHand(player);
}

function resolveUserClaim(type) {
  const pending = battleState.pendingClaim;
  if (!pending) return;
  if (type === "pass") {
    battleState.pendingClaim = null;
    const aiClaim = chooseAiBattleClaim(pending.claims, pending.tileIndex);
    if (aiClaim) applyBattleClaim(aiClaim, pending.discarderSeat, pending.tileIndex);
    else {
      battleState.currentPlayer = (pending.discarderSeat + 1) % 4;
      battleState.phase = "drawing";
      renderBattle();
      window.setTimeout(() => beginBattleTurn(battleState.turnSerial), 220);
    }
    return;
  }
  const claim = pending.claims.find((item) => item.type === type);
  if (claim) applyBattleClaim(claim, pending.discarderSeat, pending.tileIndex);
}

function finishBattle(winner, message) {
  battleState.phase = "finished";
  battleState.message = message;
  pushBattleLog(winner, message);
  updateBattleSidebar();
  renderBattle();
}

function userDiscardBattleSlot(slot) {
  if (battleState.phase !== "user-discard" || battleState.currentPlayer !== USER_SEAT) return false;
  return discardBattleTile(battleState.players[USER_SEAT], slot);
}

function updateBattleSidebar() {
  battleWallEl.textContent = String(battleState.wall.length);
  battleTurnEl.textContent = battleState.players[battleState.currentPlayer]?.name || "-";
  battleMessageEl.innerHTML = `
    <span class="tile-name">${escapeHtml(battleState.phase === "finished" ? "本局结束" : "本局进行中")}</span>
    <div class="meta">${escapeHtml(battleState.message)}</div>
  `;
  battleLogEl.innerHTML = battleState.log
    .map((item) => `
      <li>
        <span class="rank">${escapeHtml(item.actor)}</span>
        <span class="rec-name">${escapeHtml(item.text)}</span>
      </li>
    `)
    .join("");

  if (battleState.pendingClaim && battleState.pendingClaim.claims.some((claim) => claim.player.seat === USER_SEAT)) {
    const userClaims = battleState.pendingClaim.claims.filter((claim) => claim.player.seat === USER_SEAT);
    battleActionsEl.hidden = false;
    battleActionsEl.innerHTML = [
      ...userClaims.map((claim) => `<button data-claim="${claim.type}">${claim.type === "hu" ? "胡" : claim.type === "gang" ? "杠" : "碰"}</button>`),
      `<button data-claim="pass">过</button>`,
    ].join("");
  } else {
    battleActionsEl.hidden = true;
    battleActionsEl.innerHTML = "";
  }
}

function canvasPoint(event) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: (event.clientX - rect.left) * (canvas.width / rect.width),
    y: (event.clientY - rect.top) * (canvas.height / rect.height),
  };
}

function battleCanvasPoint(event) {
  const rect = battleCanvas.getBoundingClientRect();
  return {
    x: (event.clientX - rect.left) * (battleCanvas.width / rect.width),
    y: (event.clientY - rect.top) * (battleCanvas.height / rect.height),
  };
}

function hitAt(point) {
  return hitBoxes.find((box) => point.x >= box.x && point.x <= box.x + box.w && point.y >= box.y && point.y <= box.y + box.h);
}

function battleHitAt(point) {
  return battleHitBoxes.find((box) => point.x >= box.x && point.x <= box.x + box.w && point.y >= box.y && point.y <= box.y + box.h);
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

function drawTileBack(x, y, w, h) {
  ctx.save();
  roundRect(x, y, w, h, 7);
  ctx.fillStyle = "#1d6d58";
  ctx.strokeStyle = "#124b3d";
  ctx.lineWidth = 1.5;
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = "rgba(255, 255, 255, 0.22)";
  roundRect(x + 8, y + 8, w - 16, h - 16, 5);
  ctx.fill();
  ctx.restore();
}

function drawBattleOpponent(player, x, y, w, h, align) {
  const active = battleState.currentPlayer === player.seat && battleState.phase !== "finished";
  roundRect(x, y, w, h, 8);
  ctx.fillStyle = active ? "#e6f3eb" : "#f7faf7";
  ctx.strokeStyle = active ? "#207c62" : "#ccd7cf";
  ctx.lineWidth = active ? 2.5 : 1.2;
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#17211b";
  ctx.font = "700 18px Segoe UI, Microsoft YaHei, sans-serif";
  ctx.textAlign = align || "left";
  ctx.textBaseline = "alphabetic";
  const nameX = align === "right" ? x + w - 16 : x + 16;
  ctx.fillText(`${player.name}${player.ready ? " · 听" : ""}`, nameX, y + 28);

  ctx.fillStyle = "#66736c";
  ctx.font = "13px Segoe UI, Microsoft YaHei, sans-serif";
  ctx.fillText(`手牌 ${player.hand.length} · 副露 ${player.melds.length} · 弃牌 ${player.discards.length}`, nameX, y + 50);

  const backW = 22;
  const backH = 32;
  const gap = 4;
  const shown = Math.min(player.hand.length, Math.floor((w - 32) / (backW + gap)));
  const startX = align === "right" ? x + w - 16 - shown * (backW + gap) + gap : x + 16;
  for (let i = 0; i < shown; i += 1) {
    drawTileBack(startX + i * (backW + gap), y + 68, backW, backH);
  }
}

function drawBattleMelds(player, x, y, align = "left") {
  const melds = player.melds || [];
  const tileW = 30;
  const tileH = 38;
  const gap = 5;
  for (let meldIndex = 0; meldIndex < melds.length; meldIndex += 1) {
    const meld = melds[meldIndex];
    const count = meld.type.includes("gang") ? 4 : 3;
    const groupW = count * tileW + (count - 1) * 2;
    const groupX = align === "right" ? x - meldIndex * (groupW + gap) - groupW : x + meldIndex * (groupW + gap);
    for (let i = 0; i < count; i += 1) {
      drawTileFace(groupX + i * (tileW + 2), y, tileW, tileH, meld.index, { small: true });
    }
  }
}

function drawBattleDiscardRiver(player, x, y, w, h) {
  roundRect(x, y, w, h, 8);
  ctx.fillStyle = "#ecf2ed";
  ctx.strokeStyle = "#cbd8d0";
  ctx.lineWidth = 1.2;
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#17211b";
  ctx.font = "700 15px Segoe UI, Microsoft YaHei, sans-serif";
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  ctx.fillText(`${player.name} 牌河`, x + 12, y + 24);

  const tileW = 34;
  const tileH = 42;
  const gap = 6;
  const columns = Math.max(1, Math.floor((w - 24) / (tileW + gap)));
  const maxRows = Math.max(1, Math.floor((h - tileH - 49) / (tileH + 18)) + 1);
  const maxTiles = columns * maxRows;
  const overflow = Math.max(0, player.discards.length - maxTiles);
  const start = overflow > 0 ? overflow : 0;
  const shown = player.discards.slice(start);

  for (let i = 0; i < shown.length; i += 1) {
    const absolute = start + i + 1;
    const col = i % columns;
    const row = Math.floor(i / columns);
    const tx = x + 12 + col * (tileW + gap);
    const ty = y + 36 + row * (tileH + 18);
    drawTileFace(tx, ty, tileW, tileH, shown[i], { small: true });
    ctx.fillStyle = "#66736c";
    ctx.font = "11px Segoe UI, Microsoft YaHei, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    ctx.fillText(String(absolute), tx + tileW / 2, ty + tileH + 13);
  }

  if (!player.discards.length) {
    ctx.fillStyle = "#66736c";
    ctx.font = "14px Segoe UI, Microsoft YaHei, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("暂无弃牌", x + w / 2, y + h / 2 + 10);
  } else if (overflow > 0) {
    ctx.fillStyle = "#66736c";
    ctx.font = "12px Segoe UI, Microsoft YaHei, sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(`前 ${overflow} 张已折叠`, x + w - 12, y + 24);
  }
}

function drawBattleCenter() {
  roundRect(394, 260, 452, 148, 12);
  ctx.fillStyle = "#d8e5db";
  ctx.strokeStyle = "#bfd0c4";
  ctx.lineWidth = 1.5;
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#17211b";
  ctx.font = "800 26px Segoe UI, Microsoft YaHei, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(battleState.phase === "finished" ? "本局结束" : "对战中", 620, 300);

  ctx.fillStyle = "#66736c";
  ctx.font = "16px Segoe UI, Microsoft YaHei, sans-serif";
  ctx.fillText(`牌墙 ${battleState.wall.length} · 当前 ${battleState.players[battleState.currentPlayer]?.name || "-"}`, 620, 336);

  ctx.fillStyle = "#17211b";
  ctx.font = "17px Segoe UI, Microsoft YaHei, sans-serif";
  wrapCanvasText(battleState.message, 620, 372, 400, 24);
}

function wrapCanvasText(text, x, y, maxWidth, lineHeight) {
  const chars = String(text).split("");
  let line = "";
  let offset = 0;
  for (const char of chars) {
    const test = line + char;
    if (ctx.measureText(test).width > maxWidth && line) {
      ctx.fillText(line, x, y + offset);
      line = char;
      offset += lineHeight;
    } else {
      line = test;
    }
  }
  if (line) ctx.fillText(line, x, y + offset);
}

function drawBattleUserHand() {
  const player = battleState.players[USER_SEAT];
  if (!player) return;
  const count = player.hand.length;
  const tileW = count > 13 ? 62 : 68;
  const tileH = 96;
  const gap = count > 13 ? 4 : 7;
  const totalW = count * tileW + Math.max(0, count - 1) * gap;
  const startX = Math.max(28, (battleCanvas.width - totalW) / 2);
  const y = 638;

  ctx.fillStyle = "#17211b";
  ctx.font = "700 19px Segoe UI, Microsoft YaHei, sans-serif";
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  ctx.fillText(battleState.phase === "user-discard" ? "你的手牌：点击出牌" : "你的手牌", 32, 618);
  if (player.ready) {
    ctx.fillStyle = "#b98928";
    ctx.font = "700 14px Segoe UI, Microsoft YaHei, sans-serif";
    ctx.fillText("听牌中", 168, 618);
  }

  for (let slot = 0; slot < count; slot += 1) {
    const index = player.hand[slot];
    const hovered = battleState.hovered && battleState.hovered.type === "battle-hand" && battleState.hovered.slot === slot;
    const active = battleState.phase === "user-discard" && (!player.ready || index === player.drawnIndex);
    const tx = startX + slot * (tileW + gap);
    const ty = y - (hovered && active ? 14 : 0);
    drawTileFace(tx, ty, tileW, tileH, index, { hovered: hovered && active, shadow: hovered && active });
    if (player.ready && index !== player.drawnIndex) {
      ctx.fillStyle = "rgba(255, 255, 255, 0.55)";
      roundRect(tx, ty, tileW, tileH, 8);
      ctx.fill();
    }
    ctx.fillStyle = "#66736c";
    ctx.font = "700 12px Segoe UI, Microsoft YaHei, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    ctx.fillText(BATTLE_HOTKEYS[slot] || String(slot + 1), tx + tileW / 2, ty + tileH - 8);
    battleHitBoxes.push({ type: "battle-hand", slot, x: tx, y: ty, w: tileW, h: tileH });
  }
}

function renderBattle() {
  ctx = battleCtx;
  battleHitBoxes.length = 0;
  updateBattleSidebar();
  ctx.fillStyle = "#dfe8e1";
  ctx.fillRect(0, 0, battleCanvas.width, battleCanvas.height);

  if (!battleState.players.length) {
    ctx.fillStyle = "#17211b";
    ctx.font = "700 24px Segoe UI, Microsoft YaHei, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("点击重开一局开始对战", battleCanvas.width / 2, battleCanvas.height / 2);
    return;
  }

  drawBattleOpponent(battleState.players[2], 420, 26, 400, 112, "left");
  drawBattleOpponent(battleState.players[3], 30, 248, 280, 118, "left");
  drawBattleOpponent(battleState.players[1], 930, 248, 280, 118, "right");

  drawBattleDiscardRiver(battleState.players[2], 386, 150, 468, 96);
  drawBattleDiscardRiver(battleState.players[3], 30, 380, 348, 162);
  drawBattleDiscardRiver(battleState.players[1], 862, 380, 348, 162);
  drawBattleDiscardRiver(battleState.players[0], 386, 418, 468, 154);
  drawBattleCenter();
  drawBattleMelds(battleState.players[3], 48, 548);
  drawBattleMelds(battleState.players[1], 1192, 548, "right");
  drawBattleMelds(battleState.players[2], 420, 114);
  drawBattleMelds(battleState.players[0], 32, 574);
  drawBattleUserHand();
}

function render() {
  ctx = assistantCtx;
  hitBoxes.length = 0;
  updateBestSlot();
  handTotalEl.textContent = String(state.handTiles.length);
  discardTotalEl.textContent = String(total(state.discards));
  drawTable();
  drawPalette();
  drawDiscardRiver();
  drawHandRack();
}

document.querySelectorAll(".app-tab").forEach((button) => {
  button.addEventListener("click", () => setAppMode(button.dataset.appMode));
});
document.querySelectorAll(".input-mode").forEach((button) => {
  button.addEventListener("click", () => setMode(button.dataset.mode));
});
document.getElementById("undo").addEventListener("click", undo);
document.getElementById("clear").addEventListener("click", clearAll);
document.getElementById("refresh").addEventListener("click", requestRecommendation);
document.getElementById("applyText").addEventListener("click", applyTextInput);
document.getElementById("newBattle").addEventListener("click", startNewBattle);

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

battleCanvas.addEventListener("click", (event) => {
  const hit = battleHitAt(battleCanvasPoint(event));
  if (!hit) return;
  if (hit.type === "battle-hand") userDiscardBattleSlot(hit.slot);
});

battleCanvas.addEventListener("mousemove", (event) => {
  const hit = battleHitAt(battleCanvasPoint(event));
  const activeHit = hit && battleState.phase === "user-discard" ? hit : null;
  const same = JSON.stringify(activeHit || null) === JSON.stringify(battleState.hovered || null);
  if (!same) {
    battleState.hovered = activeHit;
    battleCanvas.style.cursor = activeHit ? "pointer" : "default";
    renderBattle();
  }
});

battleCanvas.addEventListener("mouseleave", () => {
  battleState.hovered = null;
  battleCanvas.style.cursor = "default";
  renderBattle();
});

battleActionsEl.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-claim]");
  if (!button) return;
  resolveUserClaim(button.dataset.claim);
});

recommendationsEl.addEventListener("click", (event) => {
  const item = event.target.closest("li[data-index]");
  if (!item) return;
  const index = Number(item.dataset.index);
  const slot = state.handTiles.indexOf(index);
  if (slot >= 0) discardHandSlot(slot);
});

window.addEventListener("keydown", (event) => {
  if (appState.mode === "battle") {
    if (event.key.toLowerCase() === "n") {
      event.preventDefault();
      startNewBattle();
      return;
    }
    const key = event.key.toUpperCase();
    if (battleState.phase === "user-claim") {
      const map = { H: "hu", P: "peng", G: "gang", " ": "pass", ESCAPE: "pass" };
      const claim = map[key] || map[event.key.toUpperCase()];
      if (claim) {
        event.preventDefault();
        resolveUserClaim(claim);
      }
      return;
    }
    const slot = BATTLE_HOTKEYS.indexOf(key);
    if (slot >= 0) {
      event.preventDefault();
      userDiscardBattleSlot(slot);
      return;
    }
  }
  if (event.target === tileTextEl) return;
  if (appState.mode !== "assistant") return;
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
    if (!window.ActionValueNetworkRuntime) {
      throw new Error("浏览器模型运行时未加载");
    }
    statusEl.textContent = "正在加载浏览器模型...";
    state.modelRuntime = await window.ActionValueNetworkRuntime.load(data.manifest);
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
  renderBattle();
  updateRecommendations({});
  await loadStatus();
  loadInitialStateFromUrl();
  render();
  renderBattle();
  if (state.modelRuntime) {
    scheduleRecommend();
  }
}

initializeApp();
