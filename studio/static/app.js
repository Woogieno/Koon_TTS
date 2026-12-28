"use strict";

const STORE_KEY = "koon-studio-script-v1";
const $ = (sel, el = document) => el.querySelector(sel);

const state = {
  voices: [],
  byKey: {},
  filter: { q: "", gender: "", group: "" },
  lines: [],
  active: 0,
  busy: false,
};
const sampleAudio = new Audio();
let sampleKey = null;

// ---------- 저장 ----------
function save() {
  const lines = state.lines.map(({ id, voice, text, speed, temp, result }) => ({ id, voice, text, speed, temp, result }));
  try { localStorage.setItem(STORE_KEY, JSON.stringify({ lines, active: state.active })); } catch (_) { /* 저장 불가 환경 */ }
}
function restore() {
  try {
    const data = JSON.parse(localStorage.getItem(STORE_KEY) || "null");
    if (data && Array.isArray(data.lines) && data.lines.length) {
      state.lines = data.lines.map((l) => ({ ...l, status: l.result ? "done" : "" }));
      state.active = Math.min(data.active || 0, state.lines.length - 1);
    }
  } catch (_) { /* 무시 */ }
}

// ---------- API ----------
async function api(path, opts = {}) {
  const res = await fetch(path, {
    ...opts,
    headers: opts.body ? { "Content-Type": "application/json" } : undefined,
  });
  if (!res.ok) {
    let msg = `오류 ${res.status}`;
    try { const body = await res.json(); if (body.detail) msg = typeof body.detail === "string" ? body.detail : "입력값을 확인해 주세요"; } catch (_) { /* 무시 */ }
    throw new Error(msg);
  }
  return res;
}

// ---------- 캐릭터 ----------
function genderLabel(g) { return g === "male" ? "남성" : g === "female" ? "여성" : "성별 모름"; }

function filteredVoices() {
  const { q, gender, group } = state.filter;
  const needle = q.trim().toLowerCase();
  return state.voices.filter((v) =>
    (!gender || v.gender === gender) &&
    (!group || v.group === group) &&
    (!needle || [v.name, v.key, v.group, ...(v.tags || [])].join(" ").toLowerCase().includes(needle)));
}

function renderCards() {
  const wrap = $("#cards");
  wrap.textContent = "";
  const activeVoice = state.lines[state.active] && state.lines[state.active].voice;
  for (const v of filteredVoices()) {
    const card = document.createElement("div");
    card.className = "card" + (v.key === activeVoice ? " active" : "");
    card.tabIndex = 0;
    card.setAttribute("role", "button");
    card.setAttribute("aria-label", `${v.name} 선택`);
    card.innerHTML = `
      <span class="avatar ${v.gender}"></span>
      <span class="name"></span>
      <span class="meta"></span>
      <span class="tags"></span>
      <button class="play" aria-label="샘플 듣기">▶</button>`;
    $(".avatar", card).textContent = v.name.replace(/^KSS /, "").slice(0, 1);
    $(".name", card).textContent = v.name;
    $(".meta", card).textContent = `${genderLabel(v.gender)} · ${v.group}`;
    const tags = $(".tags", card);
    for (const t of v.tags || []) {
      const s = document.createElement("span");
      s.className = "tag"; s.textContent = t; tags.appendChild(s);
    }
    const play = $(".play", card);
    if (sampleKey === v.key && !sampleAudio.paused) { play.classList.add("on"); play.textContent = "■"; }
    play.addEventListener("click", (e) => { e.stopPropagation(); toggleSample(v); });
    const choose = () => assignVoice(v.key);
    card.addEventListener("click", choose);
    card.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); choose(); } });
    wrap.appendChild(card);
  }
  $("#voice-count").textContent = `${filteredVoices().length} / ${state.voices.length}명`;
}

function toggleSample(v) {
  if (sampleKey === v.key && !sampleAudio.paused) {
    sampleAudio.pause();
  } else {
    sampleAudio.src = v.sample_url;
    sampleKey = v.key;
    sampleAudio.play().catch(() => {});
  }
  renderCards();
}
sampleAudio.addEventListener("ended", renderCards);
sampleAudio.addEventListener("pause", renderCards);

function assignVoice(key) {
  const line = state.lines[state.active];
  if (!line) return;
  line.voice = key;
  markStale(line);
  renderLines();
  renderCards();
  save();
}

// ---------- 대본 ----------
function newLine(text = "", voice) {
  const fallback = state.lines.length ? state.lines[state.lines.length - 1].voice : (state.voices[0] || {}).key;
  return { id: Math.random().toString(36).slice(2, 10), voice: voice || fallback || "", text, speed: 1.0, temp: 0.5, result: null, status: "" };
}

function signature(line) { return [line.voice, line.text.trim(), line.speed, line.temp].join("|"); }
function isFresh(line) { return !!(line.result && line.result.sig === signature(line)); }
function markStale(line) { if (line.result) line.status = isFresh(line) ? "done" : "stale"; }

const STATUS_TEXT = { "": "", busy: "생성 중…", done: "완료", stale: "변경됨 · 다시 생성 필요", error: "" };

function renderLines() {
  const list = $("#lines");
  list.textContent = "";
  const tpl = $("#line-tpl");
  state.lines.forEach((line, i) => {
    const el = tpl.content.firstElementChild.cloneNode(true);
    el.classList.toggle("active", i === state.active);
    $(".num", el).textContent = i + 1;

    const select = $("select", el);
    for (const v of state.voices) {
      const opt = document.createElement("option");
      opt.value = v.key; opt.textContent = `${v.name} (${genderLabel(v.gender)}, ${v.group})`;
      select.appendChild(opt);
    }
    if (!state.byKey[line.voice] && state.voices.length) line.voice = state.voices[0].key;
    select.value = line.voice;
    const dot = $(".dot", el);
    const setDot = () => { dot.className = "dot " + ((state.byKey[line.voice] || {}).gender || ""); };
    setDot();
    select.addEventListener("change", () => { line.voice = select.value; setDot(); markStale(line); updateLineStatus(el, line); renderCards(); save(); });

    const ta = $("textarea", el);
    ta.value = line.text;
    const chars = $(".chars", el);
    const setChars = () => { chars.textContent = `${ta.value.length}/500자`; };
    setChars();
    ta.addEventListener("input", () => { line.text = ta.value; setChars(); markStale(line); updateLineStatus(el, line); save(); });
    ta.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); generate(i); } });

    bindKnob($(".speed", el), line, "speed", el);
    bindKnob($(".temp", el), line, "temp", el);

    el.addEventListener("focusin", () => activate(i));
    el.addEventListener("click", () => activate(i));
    $(".gen", el).addEventListener("click", (e) => { e.stopPropagation(); generate(i); });
    $(".up", el).addEventListener("click", (e) => { e.stopPropagation(); move(i, -1); });
    $(".down", el).addEventListener("click", (e) => { e.stopPropagation(); move(i, 1); });
    $(".del", el).addEventListener("click", (e) => { e.stopPropagation(); removeLine(i); });

    updateLineStatus(el, line);
    list.appendChild(el);
  });
  updateToolbar();
}

function bindKnob(input, line, field, el) {
  const out = input.nextElementSibling;
  input.value = line[field];
  out.textContent = Number(line[field]).toFixed(2);
  input.addEventListener("input", () => {
    line[field] = Number(input.value);
    out.textContent = line[field].toFixed(2);
    markStale(line); updateLineStatus(el, line); save();
  });
}

function updateLineStatus(el, line) {
  const st = $(".state", el);
  st.className = "state " + line.status;
  st.textContent = line.status === "error" ? line.error : (STATUS_TEXT[line.status] || "");
  if (line.status === "busy" && line.startedAt) {
    st.textContent = `생성 중… ${Math.round((Date.now() - line.startedAt) / 1000)}초`;
  }
  const result = $(".result", el);
  result.hidden = !line.result;
  if (line.result) {
    const audio = $("audio", el);
    if (audio.getAttribute("src") !== line.result.url) audio.src = line.result.url;
    $(".dl", el).href = line.result.url;
    $(".dl", el).setAttribute("download", `koon-${line.result.id}.wav`);
    $(".normalized", el).textContent = `읽은 문장: ${line.result.normalized} · ${line.result.duration}초 (생성 ${line.result.seconds}초)`;
  }
  const gen = $(".gen", el);
  gen.disabled = state.busy;
  gen.textContent = isFresh(line) ? "다시 생성" : "생성";
}

function activate(i) {
  if (state.active === i) return;
  state.active = i;
  document.querySelectorAll("#lines .line").forEach((el, j) => el.classList.toggle("active", j === i));
  renderCards();
  save();
}

function move(i, d) {
  const j = i + d;
  if (j < 0 || j >= state.lines.length) return;
  [state.lines[i], state.lines[j]] = [state.lines[j], state.lines[i]];
  state.active = j;
  renderLines(); renderCards(); save();
}

function removeLine(i) {
  state.lines.splice(i, 1);
  if (!state.lines.length) state.lines.push(newLine());
  state.active = Math.min(state.active, state.lines.length - 1);
  renderLines(); renderCards(); save();
}

function updateToolbar() {
  $("#gen-all").disabled = state.busy || !state.voices.length;
  $("#export").disabled = state.busy;
  $("#play-all").disabled = state.busy || !state.lines.some(isFresh);
}

// ---------- 생성 ----------
async function generate(i) {
  const line = state.lines[i];
  if (!line || state.busy) return false;
  if (!line.text.trim()) { line.status = "error"; line.error = "대사를 입력해 주세요"; renderLines(); return false; }
  state.busy = true;
  line.status = "busy"; line.startedAt = Date.now();
  renderLines();
  const el = () => document.querySelectorAll("#lines .line")[state.lines.indexOf(line)];
  const timer = setInterval(() => { const e = el(); if (e) updateLineStatus(e, line); }, 1000);
  try {
    const res = await api("/api/tts", {
      method: "POST",
      body: JSON.stringify({ voice: line.voice, text: line.text, speed: line.speed, temperature: line.temp }),
    });
    const body = await res.json();
    line.result = { ...body, sig: signature(line) };
    line.status = "done";
    return true;
  } catch (err) {
    line.status = "error"; line.error = err.message;
    return false;
  } finally {
    clearInterval(timer);
    state.busy = false;
    renderLines(); save();
  }
}

async function generateAll() {
  for (let i = 0; i < state.lines.length; i++) {
    const line = state.lines[i];
    if (!line.text.trim() || isFresh(line)) continue;
    state.active = i;
    const ok = await generate(i);
    if (!ok) return false;
  }
  return true;
}

async function playAll() {
  const items = state.lines.map((l, i) => [l, i]).filter(([l]) => isFresh(l));
  for (const [, i] of items) {
    const el = document.querySelectorAll("#lines .line")[i];
    if (!el) continue;
    const audio = $("audio", el);
    el.classList.add("playing");
    el.scrollIntoView({ block: "nearest", behavior: "smooth" });
    await new Promise((resolve) => {
      audio.currentTime = 0;
      audio.onended = resolve; audio.onerror = resolve;
      audio.play().catch(resolve);
    });
    el.classList.remove("playing");
  }
}

async function exportAll() {
  const ok = await generateAll();
  if (!ok) { setStatus("생성에 실패한 줄이 있어 내보내지 못했어요"); return; }
  const ids = state.lines.filter(isFresh).map((l) => l.result.id);
  if (!ids.length) { setStatus("내보낼 대사가 없어요"); return; }
  try {
    const res = await api("/api/export", { method: "POST", body: JSON.stringify({ ids }) });
    const url = URL.createObjectURL(await res.blob());
    const a = document.createElement("a");
    a.href = url; a.download = "koon-studio.wav"; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
    setStatus(`${ids.length}줄을 한 파일로 내보냈어요`);
  } catch (err) {
    setStatus(`내보내기 실패: ${err.message}. 다시 생성한 뒤 시도해 주세요`);
  }
}

function setStatus(text) { $("#status").textContent = text; }

// ---------- 저장한 대사 ----------
async function loadSaved() {
  const list = $("#saved-list");
  list.textContent = "";
  try {
    const lines = await (await api("/api/lines")).json();
    for (const item of lines) {
      const li = document.createElement("li");
      const pick = document.createElement("button");
      pick.className = "pick"; pick.textContent = item.text;
      pick.addEventListener("click", () => {
        const line = state.lines[state.active];
        line.text = item.text; markStale(line);
        toggleSaved(false); renderLines(); save();
      });
      const del = document.createElement("button");
      del.className = "icon"; del.textContent = "✕"; del.setAttribute("aria-label", "저장한 대사 삭제");
      del.addEventListener("click", async () => { await api(`/api/lines/${item.id}`, { method: "DELETE" }); loadSaved(); });
      li.append(pick, del);
      list.appendChild(li);
    }
  } catch (err) {
    list.textContent = err.message;
  }
}

function toggleSaved(open) {
  const menu = $("#saved-menu");
  const show = open === undefined ? menu.hidden : open;
  menu.hidden = !show;
  $("#saved-toggle").setAttribute("aria-expanded", String(show));
  if (show) loadSaved();
}

// ---------- 시작 ----------
async function init() {
  restore();
  try {
    state.voices = await (await api("/api/voices")).json();
  } catch (err) {
    setStatus(`서버에 연결하지 못했어요: ${err.message}`);
  }
  state.byKey = Object.fromEntries(state.voices.map((v) => [v.key, v]));
  $("#no-voices").hidden = state.voices.length > 0;
  const counts = state.voices.reduce((acc, v) => { acc[v.gender] = (acc[v.gender] || 0) + 1; return acc; }, {});
  if (state.voices.length) setStatus(`캐릭터 ${state.voices.length}명 · 남성 ${counts.male || 0} · 여성 ${counts.female || 0}`);

  if (!state.lines.length) {
    const male = state.voices.find((v) => v.gender === "male");
    const female = state.voices.find((v) => v.gender === "female");
    state.lines = [
      newLine("안녕하세요, 오늘 오후 3시에 카페에서 만나요.", (male || {}).key),
      newLine("좋아요! 커피는 제가 2잔 사 갈게요.", (female || male || {}).key),
    ];
  }

  $("#search").addEventListener("input", (e) => { state.filter.q = e.target.value; renderCards(); });
  document.querySelectorAll(".seg").forEach((seg) => {
    seg.addEventListener("click", (e) => {
      const btn = e.target.closest("button");
      if (!btn) return;
      seg.querySelectorAll("button").forEach((b) => b.classList.toggle("on", b === btn));
      state.filter[seg.dataset.filter] = btn.dataset.value;
      renderCards();
    });
  });
  $("#add-line").addEventListener("click", () => {
    state.lines.push(newLine());
    state.active = state.lines.length - 1;
    renderLines(); renderCards(); save();
    const last = document.querySelectorAll("#lines textarea");
    last[last.length - 1].focus();
  });
  $("#gen-all").addEventListener("click", generateAll);
  $("#play-all").addEventListener("click", playAll);
  $("#export").addEventListener("click", exportAll);
  $("#saved-toggle").addEventListener("click", () => toggleSaved());
  $("#save-line").addEventListener("click", async () => {
    const line = state.lines[state.active];
    if (!line || !line.text.trim()) return;
    try { await api("/api/lines", { method: "POST", body: JSON.stringify({ text: line.text }) }); loadSaved(); }
    catch (err) { setStatus(err.message); }
  });
  document.addEventListener("click", (e) => { if (!e.target.closest(".saved")) toggleSaved(false); });

  renderLines();
  renderCards();
}

init();
