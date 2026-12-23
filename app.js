// JARVIS — Zero-backend static browser assistant
// Transformers.js (@huggingface/transformers) with WebGPU -> WASM fallback,
// instant offline responder, native browser Voice I/O, persistent memory,
// guarded draft workflow with localStorage + Blob .md export,
// timer with Web Audio + speechSynthesis, and customizable quick actions.

const MODEL_ID = "onnx-community/Qwen2.5-0.5B-Instruct";
const SYSTEM_PROMPT =
  "You are JARVIS, a calm, concise, and helpful assistant. Answer clearly in plain text without unnecessary filler.";

const STORAGE_KEYS = {
  memory: "jarvis_memory",
  drafts: "jarvis_drafts",
  tasks: "jarvis_tasks_v1",
  quickActions: "jarvis_quick_actions",
  builtinVisibility: "jarvis_builtin_actions_v1",
};

const BUILTIN_ACTIONS = [
  { id: "briefing", label: "Morning Briefing" },
  { id: "timer", label: "Timer" },
  { id: "checklist", label: "Checklist" },
  { id: "note", label: "Quick Note" },
];

const els = {
  chatArea: document.getElementById("chat-area"),
  form: document.getElementById("chat-form"),
  input: document.getElementById("user-input"),
  sendBtn: document.getElementById("send-btn"),
  micBtn: document.getElementById("mic-btn"),
  micLabel: document.getElementById("mic-label"),
  stopBtn: document.getElementById("stop-btn"),
  statusBadge: document.getElementById("status-badge"),
  statusOrb: document.getElementById("status-orb"),
  headerTimerBadge: document.getElementById("header-timer-badge"),
  voiceToggle: document.getElementById("voice-toggle"),
  voiceLabel: document.getElementById("voice-label"),
  modeToggle: document.getElementById("mode-toggle"),
  modeLabel: document.getElementById("mode-label"),
  progressBanner: document.getElementById("progress-banner"),
  progressLabel: document.getElementById("progress-label"),
  progressPct: document.getElementById("progress-pct"),
  progressFill: document.getElementById("progress-fill"),
  memoryToggleBtn: document.getElementById("memory-toggle-btn"),
  memoryChevron: document.getElementById("memory-chevron"),
  memoryPanel: document.getElementById("memory-panel"),
  memoryCount: document.getElementById("memory-count"),
  memoryList: document.getElementById("memory-list"),
  clearMemoryBtn: document.getElementById("clear-memory-btn"),
  draftsToggleBtn: document.getElementById("drafts-toggle-btn"),
  draftsChevron: document.getElementById("drafts-chevron"),
  draftsPanel: document.getElementById("drafts-panel"),
  draftsCount: document.getElementById("drafts-count"),
  draftsList: document.getElementById("drafts-list"),
  clearDraftsBtn: document.getElementById("clear-drafts-btn"),
  quickActions: document.getElementById("quick-actions"),
  timerPopover: document.getElementById("timer-popover"),
  timerPauseBtn: document.getElementById("timer-pause-btn"),
  timerResetBtn: document.getElementById("timer-reset-btn"),
  timerPresetBtns: Array.from(document.querySelectorAll(".timer-preset-btn")),
  qaModalBackdrop: document.getElementById("qa-modal-backdrop"),
  qaModalClose: document.getElementById("qa-modal-close"),
  qaBuiltinList: document.getElementById("qa-builtin-list"),
  qaCustomList: document.getElementById("qa-custom-list"),
  qaNewBtn: document.getElementById("qa-new-btn"),
  qaForm: document.getElementById("qa-form"),
  qaFormTitle: document.getElementById("qa-form-title"),
  qaLabelInput: document.getElementById("qa-label-input"),
  qaTypeInput: document.getElementById("qa-type-input"),
  qaContentInput: document.getElementById("qa-content-input"),
  qaSaveBtn: document.getElementById("qa-save-btn"),
  qaCancelEditBtn: document.getElementById("qa-cancel-edit-btn"),
};

let useLocalAI = false;
let voiceReplyEnabled = true;
let generator = null;
let isGenerating = false;
let isListening = false;
let isSpeaking = false;
let recognition = null;
let conversationHistory = [];
let editingCustomId = null;

// Timer state
let timerIntervalId = null;
let timerRemainingSec = 0;
let timerPaused = false;
let timerActiveMinutes = null;
let audioCtx = null;

// ---------- Local Storage Helpers ----------

function loadList(key) {
  try {
    const parsed = JSON.parse(localStorage.getItem(key) || "[]");
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveList(key, items) {
  localStorage.setItem(key, JSON.stringify(items));
}

function loadBuiltinVisibility() {
  try {
    const raw = JSON.parse(localStorage.getItem(STORAGE_KEYS.builtinVisibility) || "{}");
    return {
      briefing: raw.briefing !== false,
      timer: raw.timer !== false,
      checklist: raw.checklist !== false,
      note: raw.note !== false,
    };
  } catch {
    return { briefing: true, timer: true, checklist: true, note: true };
  }
}

function saveBuiltinVisibility(vis) {
  localStorage.setItem(STORAGE_KEYS.builtinVisibility, JSON.stringify(vis));
}

// ---------- Custom Quick Actions ("jarvis_quick_actions") ----------

function loadCustomActions() {
  return loadList(STORAGE_KEYS.quickActions).filter(
    (item) =>
      item &&
      typeof item.id === "string" &&
      typeof item.label === "string" &&
      ["send", "insert", "draft"].includes(item.actionType) &&
      typeof item.content === "string"
  );
}

function saveCustomActions(actions) {
  saveList(STORAGE_KEYS.quickActions, actions);
  renderQuickActionsBar();
  renderQuickActionEditor();
}

function resetQuickActionForm() {
  editingCustomId = null;
  els.qaFormTitle.textContent = "Add Custom Button";
  els.qaSaveBtn.textContent = "Save Button";
  els.qaCancelEditBtn.hidden = true;
  els.qaForm.reset();
  els.qaTypeInput.value = "send";
}

function startEditingCustomAction(action) {
  editingCustomId = action.id;
  els.qaFormTitle.textContent = "Edit Custom Button";
  els.qaSaveBtn.textContent = "Update Button";
  els.qaCancelEditBtn.hidden = false;
  els.qaLabelInput.value = action.label;
  els.qaTypeInput.value = action.actionType;
  els.qaContentInput.value = action.content;
  els.qaLabelInput.focus();
}

function moveCustomAction(id, delta) {
  const actions = loadCustomActions();
  const idx = actions.findIndex((a) => a.id === id);
  if (idx === -1) return;
  const target = idx + delta;
  if (target < 0 || target >= actions.length) return;
  const [item] = actions.splice(idx, 1);
  actions.splice(target, 0, item);
  saveCustomActions(actions);
}

function deleteCustomAction(id) {
  const next = loadCustomActions().filter((a) => a.id !== id);
  if (editingCustomId === id) resetQuickActionForm();
  saveCustomActions(next);
}

function renderQuickActionsBar() {
  const vis = loadBuiltinVisibility();
  const customs = loadCustomActions();
  els.quickActions.innerHTML = "";

  // Built-in buttons (respecting show/hide toggles)
  BUILTIN_ACTIONS.forEach((b) => {
    if (!vis[b.id]) return;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "quick-action-btn";
    btn.textContent = b.label;

    if (b.id === "briefing") {
      btn.addEventListener("click", handleMorningBriefing);
    } else if (b.id === "timer") {
      btn.setAttribute("aria-expanded", String(!els.timerPopover.hidden));
      btn.addEventListener("click", () => {
        toggleTimerPopover();
        renderQuickActionsBar();
      });
    } else if (b.id === "checklist") {
      btn.addEventListener("click", handleQuickChecklist);
    } else if (b.id === "note") {
      btn.addEventListener("click", handleQuickNote);
    }

    els.quickActions.appendChild(btn);
  });

  // Custom user buttons
  customs.forEach((action) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "quick-action-btn";
    btn.textContent = action.label;
    btn.title = `${action.actionType}: ${action.content}`;
    btn.addEventListener("click", () => executeCustomAction(action));
    els.quickActions.appendChild(btn);
  });

  // Pinned "+ Edit" button at the end
  const editBtn = document.createElement("button");
  editBtn.type = "button";
  editBtn.className = "quick-action-btn edit-btn";
  editBtn.textContent = "+ Edit";
  editBtn.setAttribute("aria-label", "Edit quick actions");
  editBtn.addEventListener("click", openQuickActionModal);
  els.quickActions.appendChild(editBtn);
}

function renderQuickActionEditor() {
  const vis = loadBuiltinVisibility();
  const customs = loadCustomActions();

  // Built-in read-only list with show/hide toggles
  els.qaBuiltinList.innerHTML = "";
  BUILTIN_ACTIONS.forEach((b) => {
    const li = document.createElement("li");
    li.className = "qa-editor-item";

    const meta = document.createElement("div");
    meta.className = "qa-editor-meta";
    meta.innerHTML = `<div class="qa-editor-label">${escapeHtml(b.label)}</div><div class="qa-editor-sub">Built-in · Read-only</div>`;

    const toggleBtn = document.createElement("button");
    toggleBtn.type = "button";
    const shown = vis[b.id];
    toggleBtn.className = `mini-btn ${shown ? "accent" : ""}`;
    toggleBtn.textContent = shown ? "Shown" : "Hidden";
    toggleBtn.addEventListener("click", () => {
      const next = loadBuiltinVisibility();
      next[b.id] = !next[b.id];
      saveBuiltinVisibility(next);
      renderQuickActionsBar();
      renderQuickActionEditor();
    });

    li.appendChild(meta);
    li.appendChild(toggleBtn);
    els.qaBuiltinList.appendChild(li);
  });

  // Custom actions list
  els.qaCustomList.innerHTML = "";
  if (!customs.length) {
    const empty = document.createElement("li");
    empty.className = "drawer-empty";
    empty.textContent = "No custom buttons yet. Use the form below to create one.";
    els.qaCustomList.appendChild(empty);
    return;
  }

  customs.forEach((action, idx) => {
    const li = document.createElement("li");
    li.className = "qa-editor-item";

    const meta = document.createElement("div");
    meta.className = "qa-editor-meta";
    meta.innerHTML = `<div class="qa-editor-label">${escapeHtml(action.label)}</div><div class="qa-editor-sub">[${escapeHtml(action.actionType)}] ${escapeHtml(action.content)}</div>`;

    const controls = document.createElement("div");
    controls.className = "qa-editor-controls";

    const leftBtn = document.createElement("button");
    leftBtn.type = "button";
    leftBtn.className = "mini-btn";
    leftBtn.textContent = "←";
    leftBtn.disabled = idx === 0;
    leftBtn.setAttribute("aria-label", `Move ${action.label} left`);
    leftBtn.addEventListener("click", () => moveCustomAction(action.id, -1));

    const rightBtn = document.createElement("button");
    rightBtn.type = "button";
    rightBtn.className = "mini-btn";
    rightBtn.textContent = "→";
    rightBtn.disabled = idx === customs.length - 1;
    rightBtn.setAttribute("aria-label", `Move ${action.label} right`);
    rightBtn.addEventListener("click", () => moveCustomAction(action.id, 1));

    const editBtn = document.createElement("button");
    editBtn.type = "button";
    editBtn.className = "mini-btn accent";
    editBtn.textContent = "Edit";
    editBtn.addEventListener("click", () => startEditingCustomAction(action));

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "mini-btn danger";
    delBtn.textContent = "Delete";
    delBtn.addEventListener("click", () => deleteCustomAction(action.id));

    controls.append(leftBtn, rightBtn, editBtn, delBtn);
    li.append(meta, controls);
    els.qaCustomList.appendChild(li);
  });
}

async function executeCustomAction(action) {
  if (action.actionType === "insert") {
    stopSpeaking();
    els.input.value = action.content;
    autoResizeInput();
    els.input.focus();
    els.input.setSelectionRange(els.input.value.length, els.input.value.length);
    return;
  }

  if (action.actionType === "draft") {
    appendDraftPreviewCard({
      type: detectDraftType(action.content) || "custom",
      title: action.label,
      body: action.content,
    });
    if (voiceReplyEnabled) {
      await speakText(`Opened ${action.label} draft preview.`);
    }
    return;
  }

  // "send" -> submit immediately to active chat handler (Local Browser AI or Instant Offline)
  if (isGenerating) return;
  els.input.value = action.content;
  autoResizeInput();
  els.form.requestSubmit();
}

function openQuickActionModal() {
  resetQuickActionForm();
  renderQuickActionEditor();
  els.qaModalBackdrop.hidden = false;
}

function closeQuickActionModal() {
  els.qaModalBackdrop.hidden = true;
  resetQuickActionForm();
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// ---------- Persistent Memory ("jarvis_memory") ----------

function loadMemory() {
  return loadList(STORAGE_KEYS.memory);
}

function saveMemory(entries) {
  saveList(STORAGE_KEYS.memory, entries);
  renderMemoryDrawer();
}

function addMemoryEntry(text) {
  const entries = loadMemory();
  const entry = {
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    text: text.trim(),
    timestamp: new Date().toLocaleString(),
  };
  entries.unshift(entry);
  saveMemory(entries);
  return entry;
}

function deleteMemoryEntry(id) {
  saveMemory(loadMemory().filter((item) => item.id !== id));
}

function buildMemorySystemContext() {
  const entries = loadMemory();
  if (!entries.length) return SYSTEM_PROMPT;

  const formatted = entries
    .map((m, i) => `${i + 1}. [${m.timestamp}] ${m.text}`)
    .join("\n");

  return `${SYSTEM_PROMPT}\n\nUser's saved local memory (use this context when relevant):\n${formatted}`;
}

function searchMemory(query = "") {
  const entries = loadMemory();
  if (!entries.length) {
    return "You don't have any saved memories yet. Say or type 'remember: <note>' to save one.";
  }

  const cleaned = query.trim().toLowerCase();
  if (!cleaned) {
    return (
      `Saved memories (${entries.length}):\n` +
      entries.map((m, i) => `${i + 1}. ${m.text} (${m.timestamp})`).join("\n")
    );
  }

  const matches = entries.filter((m) => m.text.toLowerCase().includes(cleaned));
  if (!matches.length) return `No saved memories matched "${query}".`;

  return (
    `Found ${matches.length} matching memor${matches.length === 1 ? "y" : "ies"}:\n` +
    matches.map((m, i) => `${i + 1}. ${m.text} (${m.timestamp})`).join("\n")
  );
}

function renderMemoryDrawer() {
  const entries = loadMemory();
  els.memoryCount.textContent = String(entries.length);
  els.clearMemoryBtn.disabled = entries.length === 0;
  els.memoryList.innerHTML = "";

  if (!entries.length) {
    const empty = document.createElement("li");
    empty.className = "drawer-empty";
    empty.textContent = "No saved memories yet.";
    els.memoryList.appendChild(empty);
    return;
  }

  entries.forEach((entry) => {
    const li = document.createElement("li");
    li.className = "drawer-item";

    const content = document.createElement("div");
    content.className = "drawer-item-content";

    const textEl = document.createElement("div");
    textEl.className = "drawer-item-title";
    textEl.textContent = entry.text;

    const timeEl = document.createElement("div");
    timeEl.className = "drawer-item-time";
    timeEl.textContent = entry.timestamp;

    content.append(textEl, timeEl);

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "mini-btn danger";
    delBtn.textContent = "Delete";
    delBtn.addEventListener("click", () => deleteMemoryEntry(entry.id));

    li.append(content, delBtn);
    els.memoryList.appendChild(li);
  });
}

// ---------- Guarded Drafts ("jarvis_drafts") ----------

function loadDrafts() {
  return loadList(STORAGE_KEYS.drafts);
}

function saveDrafts(drafts) {
  saveList(STORAGE_KEYS.drafts, drafts);
  renderDraftsDrawer();
}

function detectDraftType(promptText) {
  const lower = promptText.toLowerCase();
  if (/\bemail\b/.test(lower)) return "email";
  if (/\b(message|text|sms|dm)\b/.test(lower)) return "message";
  if (/\b(checklist|todo|to-do|packing)\b/.test(lower)) return "checklist";
  if (/\b(daily plan|day plan|schedule|plan|agenda)\b/.test(lower)) return "daily plan";
  return null;
}

function buildDraftTemplate(type, promptText = "") {
  const topicMatch = promptText.match(/(?:about|for|to|on)\s+(.+)$/i);
  const topic = topicMatch ? topicMatch[1].trim() : "[topic]";

  if (type === "email") {
    return {
      type,
      title: `Email Draft — ${topic}`,
      body: [
        `Subject: ${topic}`,
        "",
        "Hi [Name],",
        "",
        `I'm writing regarding ${topic}. Here are the key points and next steps:`,
        "- [Point 1]",
        "- [Point 2]",
        "",
        "Let me know if you have any questions.",
        "",
        "Best,",
        "[Your Name]",
      ].join("\n"),
    };
  }

  if (type === "message") {
    return {
      type,
      title: `Message Draft — ${topic}`,
      body: `Hey [Name], quick note about ${topic} — are you free to sync on this today?`,
    };
  }

  if (type === "checklist") {
    const label = topic === "[topic]" ? "Action Items" : topic;
    return {
      type,
      title: `Checklist Draft — ${label}`,
      body: [
        `# ${label}`,
        "- [ ] Confirm top priority",
        "- [ ] Gather required info or files",
        "- [ ] Send follow-up message",
        "- [ ] Review before wrapping up",
      ].join("\n"),
    };
  }

  return {
    type: "daily plan",
    title: `Daily Plan — ${topic}`,
    body: [
      `# Daily Plan: ${topic}`,
      "- 08:30 — Top priority #1 (60 min)",
      "- 10:00 — Deep work block",
      "- 12:30 — Break & reset",
      "- 14:00 — Messages, calls & admin",
      "- 16:30 — Wrap-up & plan tomorrow",
    ].join("\n"),
  };
}

function downloadDraftMarkdown(draft) {
  const slug = (draft.title || "draft")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "");
  const markdown = [`# ${draft.title}`, `Saved: ${draft.timestamp}`, "", draft.body, ""].join("\n");
  const blob = new Blob([markdown], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${slug || "jarvis-draft"}.md`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function copyDraftToClipboard(draft, buttonEl) {
  try {
    await navigator.clipboard.writeText(`${draft.title}\n\n${draft.body}`);
    const prev = buttonEl.textContent;
    buttonEl.textContent = "Copied";
    setTimeout(() => {
      buttonEl.textContent = prev;
    }, 1200);
  } catch {
    appendMessage("system", "Clipboard access unavailable in this browser.");
  }
}

function renderDraftsDrawer() {
  const drafts = loadDrafts();
  els.draftsCount.textContent = String(drafts.length);
  els.clearDraftsBtn.disabled = drafts.length === 0;
  els.draftsList.innerHTML = "";

  if (!drafts.length) {
    const empty = document.createElement("li");
    empty.className = "drawer-empty";
    empty.textContent = "No confirmed drafts saved yet.";
    els.draftsList.appendChild(empty);
    return;
  }

  drafts.forEach((draft) => {
    const li = document.createElement("li");
    li.className = "drawer-item draft-item";

    const header = document.createElement("div");
    header.className = "drawer-item-content";
    header.innerHTML = `<div class="drawer-item-title">${escapeHtml(draft.title)}</div><div class="drawer-item-time">${escapeHtml(draft.timestamp)}</div>`;

    const preview = document.createElement("pre");
    preview.className = "draft-body-preview";
    preview.textContent = draft.body;

    const actions = document.createElement("div");
    actions.className = "draft-card-actions";

    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "mini-btn";
    copyBtn.textContent = "Copy";
    copyBtn.addEventListener("click", () => copyDraftToClipboard(draft, copyBtn));

    const dlBtn = document.createElement("button");
    dlBtn.type = "button";
    dlBtn.className = "mini-btn accent";
    dlBtn.textContent = "Download (.md)";
    dlBtn.addEventListener("click", () => downloadDraftMarkdown(draft));

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "mini-btn danger";
    delBtn.textContent = "Delete";
    delBtn.addEventListener("click", () => {
      saveDrafts(loadDrafts().filter((d) => d.id !== draft.id));
    });

    actions.append(copyBtn, dlBtn, delBtn);
    li.append(header, preview, actions);
    els.draftsList.appendChild(li);
  });
}

function appendDraftPreviewCard(draftSpec) {
  const card = document.createElement("div");
  card.className = "draft-preview-card";

  const badge = document.createElement("div");
  badge.className = "draft-preview-badge";
  badge.textContent = `Draft Preview · ${String(draftSpec.type || "draft").toUpperCase()}`;

  const title = document.createElement("div");
  title.className = "draft-preview-title";
  title.textContent = draftSpec.title;

  const pre = document.createElement("pre");
  pre.className = "draft-preview-body";
  pre.textContent = draftSpec.body;

  const actions = document.createElement("div");
  actions.className = "draft-card-actions";

  const confirmBtn = document.createElement("button");
  confirmBtn.type = "button";
  confirmBtn.className = "confirm-draft-btn";
  confirmBtn.textContent = "Confirm & Save Draft";

  const discardBtn = document.createElement("button");
  discardBtn.type = "button";
  discardBtn.className = "discard-draft-btn";
  discardBtn.textContent = "Discard";

  confirmBtn.addEventListener("click", () => {
    const drafts = loadDrafts();
    const saved = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      type: draftSpec.type,
      title: draftSpec.title,
      body: draftSpec.body,
      timestamp: new Date().toLocaleString(),
    };
    drafts.unshift(saved);
    saveDrafts(drafts);

    confirmBtn.disabled = true;
    discardBtn.disabled = true;
    badge.textContent = `Saved · ${saved.timestamp}`;
    appendMessage("system", `Draft saved to localStorage ("${saved.title}").`);
  });

  discardBtn.addEventListener("click", () => {
    card.remove();
    appendMessage("system", "Draft discarded.");
  });

  actions.append(confirmBtn, discardBtn);
  card.append(badge, title, pre, actions);

  els.chatArea.appendChild(card);
  els.chatArea.scrollTop = els.chatArea.scrollHeight;
}

// ---------- Timer & Web Audio Chime ----------

function formatCountdown(totalSec) {
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function updateTimerUI() {
  const hasTimer = timerRemainingSec > 0 || timerIntervalId !== null;
  els.headerTimerBadge.hidden = !hasTimer;
  if (hasTimer) {
    els.headerTimerBadge.textContent = formatCountdown(timerRemainingSec);
    els.headerTimerBadge.classList.toggle("paused", timerPaused);
  }
  els.timerPauseBtn.disabled = !hasTimer;
  els.timerPauseBtn.textContent = timerPaused ? "Resume" : "Pause";
  els.timerResetBtn.disabled = !hasTimer;

  els.timerPresetBtns.forEach((btn) => {
    const mins = Number(btn.dataset.minutes);
    btn.classList.toggle("active", mins === timerActiveMinutes && hasTimer);
  });
}

function playTimerChime() {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return;

  try {
    if (!audioCtx) audioCtx = new AudioCtx();
    if (audioCtx.state === "suspended") audioCtx.resume();

    const now = audioCtx.currentTime;
    const notes = [880, 1174.66, 1318.51];
    notes.forEach((freq, idx) => {
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, now + idx * 0.14);

      gain.gain.setValueAtTime(0.001, now + idx * 0.14);
      gain.gain.exponentialRampToValueAtTime(0.14, now + idx * 0.14 + 0.03);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + idx * 0.14 + 0.45);

      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start(now + idx * 0.14);
      osc.stop(now + idx * 0.14 + 0.48);
    });
  } catch (err) {
    console.warn("Web Audio chime failed:", err);
  }
}

function clearTimerInterval() {
  if (timerIntervalId !== null) {
    clearInterval(timerIntervalId);
    timerIntervalId = null;
  }
}

function startTimer(minutes) {
  clearTimerInterval();
  timerActiveMinutes = minutes;
  timerRemainingSec = minutes * 60;
  timerPaused = false;
  updateTimerUI();

  timerIntervalId = setInterval(() => {
    if (timerPaused) return;
    timerRemainingSec -= 1;
    updateTimerUI();

    if (timerRemainingSec <= 0) {
      clearTimerInterval();
      timerRemainingSec = 0;
      timerPaused = false;
      timerActiveMinutes = null;
      updateTimerUI();

      playTimerChime();
      const msg = `Timer complete: your ${minutes}-minute timer has finished.`;
      appendMessage("assistant", msg);
      if (voiceReplyEnabled) speakText(msg);
    }
  }, 1000);
}

function togglePauseTimer() {
  if (timerRemainingSec <= 0 && !timerIntervalId) return;
  timerPaused = !timerPaused;
  updateTimerUI();
}

function resetTimer() {
  clearTimerInterval();
  timerRemainingSec = 0;
  timerPaused = false;
  timerActiveMinutes = null;
  updateTimerUI();
}

function toggleTimerPopover() {
  els.timerPopover.hidden = !els.timerPopover.hidden;
}

// ---------- Quick Actions ----------

function buildBriefingText() {
  const now = new Date();
  const dateStr = now.toLocaleDateString(undefined, {
    weekday: "long",
    year: "numeric",
    month: "long",
    day: "numeric",
  });
  const timeStr = now.toLocaleTimeString(undefined, {
    hour: "numeric",
    minute: "2-digit",
  });

  const memories = loadMemory().slice(0, 5);
  const drafts = loadDrafts().slice(0, 5);

  const memorySection = memories.length
    ? memories.map((m, i) => `  ${i + 1}. ${m.text} (${m.timestamp})`).join("\n")
    : "  None saved.";

  const draftsSection = drafts.length
    ? drafts.map((d, i) => `  ${i + 1}. ${d.title} (${d.timestamp})`).join("\n")
    : "  None saved.";

  return [
    "Morning Briefing",
    `Date: ${dateStr}`,
    `Time: ${timeStr}`,
    "",
    `Saved Notes (${loadMemory().length}):`,
    memorySection,
    "",
    `Recent Drafts (${loadDrafts().length}):`,
    draftsSection,
  ].join("\n");
}

async function handleMorningBriefing() {
  if (isGenerating) return;
  isGenerating = true;
  els.sendBtn.disabled = true;

  try {
    setStatus("thinking", "Thinking");
    const briefing = buildBriefingText();
    let output = briefing;

    if (useLocalAI) {
      const aiSummary = await runLocalAI(
        `Summarize this morning briefing calmly in 3-4 short lines while keeping the exact date, time, notes, and drafts accurate:\n\n${briefing}`,
        `${buildMemorySystemContext()}\nBe concise and accurate.`
      );
      if (aiSummary) output = `${briefing}\n\nSummary: ${aiSummary}`;
    }

    appendMessage("assistant", output);
    if (voiceReplyEnabled) {
      await speakText(
        `Morning briefing. Today is ${new Date().toLocaleDateString()}. You have ${loadMemory().length} saved notes and ${loadDrafts().length} drafts.`
      );
    } else {
      setStatus("speaking", "Speaking");
      await new Promise((r) => setTimeout(r, 250));
    }
  } finally {
    isGenerating = false;
    els.sendBtn.disabled = false;
    if (!isListening && !isSpeaking) setStatus("idle", "Idle");
  }
}

async function handleQuickChecklist() {
  if (isGenerating) return;
  const draftSpec = buildDraftTemplate("checklist", "Morning Checklist");

  if (useLocalAI) {
    isGenerating = true;
    els.sendBtn.disabled = true;
    try {
      const aiBody = await runLocalAI(
        "Create a short 4-item Markdown checklist (- [ ]) tailored to the user's saved notes if relevant. Output only the checklist.",
        `${buildMemorySystemContext()}\nOutput only a concise Markdown checklist.`
      );
      if (aiBody) draftSpec.body = aiBody;
    } finally {
      isGenerating = false;
      els.sendBtn.disabled = false;
      if (!isListening && !isSpeaking) setStatus("idle", "Idle");
    }
  }

  appendDraftPreviewCard(draftSpec);
}

function handleQuickNote() {
  stopSpeaking();
  els.input.value = "remember: ";
  autoResizeInput();
  els.input.focus();
  els.input.setSelectionRange(els.input.value.length, els.input.value.length);
}

// ---------- UI Helpers ----------

function setStatus(state, label) {
  els.statusBadge.dataset.status = state;
  els.statusOrb.dataset.status = state;
  els.statusBadge.textContent = label;
}

function appendMessage(role, text) {
  const div = document.createElement("div");
  div.className = `message ${role}`;
  div.textContent = text;
  els.chatArea.appendChild(div);
  els.chatArea.scrollTop = els.chatArea.scrollHeight;
  return div;
}

function showProgress(visible, label = "Loading model...", pct = 0) {
  els.progressBanner.hidden = !visible;
  if (visible) {
    els.progressLabel.textContent = label;
    const clamped = Math.max(0, Math.min(100, Math.round(pct)));
    els.progressPct.textContent = `${clamped}%`;
    els.progressFill.style.width = `${clamped}%`;
  }
}

function autoResizeInput() {
  els.input.style.height = "auto";
  els.input.style.height = `${Math.min(els.input.scrollHeight, 120)}px`;
}

// ---------- Voice Output (speechSynthesis) ----------

function stopSpeaking() {
  if ("speechSynthesis" in window) window.speechSynthesis.cancel();
  isSpeaking = false;
  els.stopBtn.hidden = true;
  if (!isListening && !isGenerating) setStatus("idle", "Idle");
}

function speakText(text) {
  return new Promise((resolve) => {
    if (!voiceReplyEnabled || !("speechSynthesis" in window)) {
      resolve();
      return;
    }

    stopSpeaking();
    const cleanText = text.replace(/[•#]/g, "").replace(/\n+/g, ". ");
    const utterance = new SpeechSynthesisUtterance(cleanText);
    utterance.rate = 1.0;
    utterance.pitch = 1.0;

    utterance.onstart = () => {
      isSpeaking = true;
      els.stopBtn.hidden = false;
      setStatus("speaking", "Speaking");
    };

    utterance.onend = utterance.onerror = () => {
      isSpeaking = false;
      els.stopBtn.hidden = true;
      if (!isListening && !isGenerating) setStatus("idle", "Idle");
      resolve();
    };

    window.speechSynthesis.speak(utterance);
  });
}

// ---------- Voice Input (SpeechRecognition) ----------

const SpeechRecognitionAPI =
  window.SpeechRecognition || window.webkitSpeechRecognition;

function initSpeechRecognition() {
  if (!SpeechRecognitionAPI) {
    els.micBtn.disabled = true;
    els.micLabel.textContent = "Voice Unavailable (Type Below)";
    return;
  }

  recognition = new SpeechRecognitionAPI();
  recognition.lang = navigator.language || "en-US";
  recognition.interimResults = true;
  recognition.maxAlternatives = 1;
  recognition.continuous = false;

  let finalTranscript = "";

  recognition.onstart = () => {
    stopSpeaking();
    isListening = true;
    finalTranscript = "";
    els.micBtn.classList.add("listening");
    els.micLabel.textContent = "Listening... Tap to Stop";
    setStatus("listening", "Listening");
  };

  recognition.onresult = (event) => {
    let interim = "";
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const piece = event.results[i][0].transcript;
      if (event.results[i].isFinal) finalTranscript += piece;
      else interim += piece;
    }
    els.input.value = (finalTranscript + interim).trim();
    autoResizeInput();
  };

  recognition.onerror = () => {
    isListening = false;
    els.micBtn.classList.remove("listening");
    els.micLabel.textContent = "Tap to Speak";
    if (!isGenerating && !isSpeaking) setStatus("idle", "Idle");
  };

  recognition.onend = () => {
    isListening = false;
    els.micBtn.classList.remove("listening");
    els.micLabel.textContent = "Tap to Speak";

    const spoken = els.input.value.trim();
    if (spoken && !isGenerating) els.form.requestSubmit();
    else if (!isGenerating && !isSpeaking) setStatus("idle", "Idle");
  };
}

function toggleListening() {
  if (!recognition || isGenerating) return;
  if (isListening) recognition.stop();
  else {
    try {
      stopSpeaking();
      recognition.start();
    } catch {
      setStatus("idle", "Idle");
    }
  }
}

// ---------- Local Browser AI (Transformers.js) ----------

async function hasWebGPU() {
  if (!navigator.gpu) return false;
  try {
    return Boolean(await navigator.gpu.requestAdapter());
  } catch {
    return false;
  }
}

async function ensureModelLoaded() {
  if (generator) return true;
  setStatus("loading", "Loading Model");
  showProgress(true, "Loading Transformers.js runtime...", 5);

  try {
    const { pipeline, env } = await import(
      "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.4.0"
    );

    env.allowLocalModels = false;
    const gpuAvailable = await hasWebGPU();
    const device = gpuAvailable ? "webgpu" : "wasm";
    const dtype = gpuAvailable ? "q4f16" : "q4";

    showProgress(true, `Downloading model (${device.toUpperCase()})...`, 12);

    generator = await pipeline("text-generation", MODEL_ID, {
      device,
      dtype,
      progress_callback: (info) => {
        if (info.status === "progress" && typeof info.progress === "number") {
          showProgress(true, `Downloading ${info.file || "weights"} (${device.toUpperCase()})...`, info.progress);
        }
      },
    });

    showProgress(false);
    setStatus("idle", "Idle");
    appendMessage("system", `Local Browser AI ready using ${device.toUpperCase()}.`);
    return true;
  } catch {
    showProgress(false);
    setStatus("idle", "Idle");
    appendMessage("system", "Could not load the browser model. Using Instant Offline Mode.");
    useLocalAI = false;
    els.modeToggle.checked = false;
    els.modeLabel.textContent = "Instant Offline";
    return false;
  }
}

async function runLocalAI(userText, overrideSystemPrompt = null) {
  const ready = await ensureModelLoaded();
  if (!ready) return null;

  setStatus("thinking", "Thinking");
  const messages = [
    { role: "system", content: overrideSystemPrompt || buildMemorySystemContext() },
    ...conversationHistory.slice(-6),
    { role: "user", content: userText },
  ];

  const output = await generator(messages, {
    max_new_tokens: 220,
    temperature: 0.4,
    do_sample: true,
    return_full_text: false,
  });

  return (
    output?.[0]?.generated_text?.at?.(-1)?.content?.trim() ||
    (typeof output?.[0]?.generated_text === "string" ? output[0].generated_text.trim() : "")
  );
}

// ---------- Instant Offline Responder ----------

function safeEvalMath(expr) {
  const cleaned = expr
    .replace(/^(calc|calculate|math|eval)\s+/i, "")
    .replace(/\bplus\b/gi, "+")
    .replace(/\bminus\b/gi, "-")
    .replace(/\btimes\b|\bmultiplied by\b/gi, "*")
    .replace(/\bdivided by\b/gi, "/")
    .replace(/[×x]/gi, "*")
    .replace(/÷/g, "/")
    .trim();

  if (!cleaned || !/^[0-9+\-*/().%\s^]+$/.test(cleaned)) return null;

  try {
    const result = Function(`"use strict"; return (${cleaned.replace(/\^/g, "**")});`)();
    if (typeof result === "number" && Number.isFinite(result)) {
      return `${cleaned} = ${Number(result.toPrecision(12))}`;
    }
  } catch {
    return null;
  }
  return null;
}

function instantOfflineReply(raw) {
  const text = raw.trim();
  const lower = text.toLowerCase();

  if (/^(hi|hello|hey|good morning|good afternoon|good evening)\b/.test(lower)) {
    return "Hello. I am ready. Use the quick-action bar above, say 'remember: <note>', or ask for a draft.";
  }
  if (/^(help|commands|\?)$/.test(lower)) {
    return [
      "Commands:",
      "• remember: <note> — save to persistent local memory",
      "• what did i save / recall <keyword> — search saved notes",
      "• draft email / message / checklist / daily plan — guarded preview card",
      "• time / date — current local date and time",
      "• calc 24 * (15 + 3) — quick math",
    ].join("\n");
  }
  if (/^(memories|memory|show memory|list memory|notes|show notes|list notes)$/i.test(lower)) {
    return searchMemory("");
  }
  const recallMatch = text.match(/^(?:recall|search memory|find note)\s+(.+)$/i);
  if (recallMatch) return searchMemory(recallMatch[1]);
  const whatSavedMatch = text.match(/what (?:did i|have i) (?:save|remember|store|note)(?:\s+(?:about|for|on)\s+(.+))?\??$/i);
  if (whatSavedMatch) return searchMemory(whatSavedMatch[1] || "");
  if (/\b(time|date|day|today|clock)\b/.test(lower)) {
    const now = new Date();
    return `It is ${now.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" })} on ${now.toLocaleDateString(undefined, { weekday: "long", year: "numeric", month: "long", day: "numeric" })}.`;
  }
  const mathResult = safeEvalMath(text);
  if (mathResult) return mathResult;
  return "I'm in Instant Offline Mode. Use the quick-action bar above, save with 'remember: <note>', or ask for a draft.";
}

// ---------- Event Handlers ----------

async function handleSend(e) {
  e.preventDefault();
  if (isGenerating) return;

  const text = els.input.value.trim();
  if (!text) return;

  if (isListening && recognition) recognition.stop();
  stopSpeaking();

  els.input.value = "";
  autoResizeInput();
  appendMessage("user", text);
  conversationHistory.push({ role: "user", content: text });

  isGenerating = true;
  els.sendBtn.disabled = true;

  try {
    setStatus("thinking", "Thinking");

    if (/^remember:\s*/i.test(text)) {
      const noteText = text.replace(/^remember:\s*/i, "").trim();
      const reply = noteText
        ? `Saved to memory (${addMemoryEntry(noteText).timestamp}): "${noteText}"`
        : "Please add a note after 'remember:'.";
      appendMessage("assistant", reply);
      if (voiceReplyEnabled) await speakText(reply);
      return;
    }

    const draftType = /\bdraft\b/i.test(text) ? detectDraftType(text) : null;
    if (draftType) {
      let draftSpec = buildDraftTemplate(draftType, text);
      if (useLocalAI) {
        const aiBody = await runLocalAI(
          `Write a concise ${draftType} draft for: ${text}. Output only the draft text.`,
          `${buildMemorySystemContext()}\nDraft only the requested ${draftType}.`
        );
        if (aiBody) draftSpec = { ...draftSpec, body: aiBody };
      }
      appendDraftPreviewCard(draftSpec);
      if (voiceReplyEnabled) await speakText(`Here is a ${draftType} draft preview. Confirm to save it.`);
      return;
    }

    const reply = useLocalAI
      ? (await runLocalAI(text)) || instantOfflineReply(text)
      : instantOfflineReply(text);

    appendMessage("assistant", reply);
    conversationHistory.push({ role: "assistant", content: reply });

    if (voiceReplyEnabled && "speechSynthesis" in window) {
      await speakText(reply);
    } else {
      setStatus("speaking", "Speaking");
      await new Promise((r) => setTimeout(r, 300));
    }
  } catch {
    appendMessage("assistant", "Something went wrong. Switched back to Idle.");
  } finally {
    isGenerating = false;
    els.sendBtn.disabled = false;
    if (!isListening && !isSpeaking) setStatus("idle", "Idle");
    els.input.focus();
  }
}

els.qaForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const label = els.qaLabelInput.value.trim().slice(0, 20);
  const actionType = els.qaTypeInput.value;
  const content = els.qaContentInput.value.trim();
  if (!label || !content) return;

  const actions = loadCustomActions();
  if (editingCustomId) {
    const idx = actions.findIndex((a) => a.id === editingCustomId);
    if (idx !== -1) {
      actions[idx] = { ...actions[idx], label, actionType, content };
    }
  } else {
    actions.push({
      id: `qa_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      label,
      actionType,
      content,
    });
  }

  saveCustomActions(actions);
  resetQuickActionForm();
});

els.qaNewBtn.addEventListener("click", () => {
  resetQuickActionForm();
  els.qaLabelInput.focus();
});

els.qaCancelEditBtn.addEventListener("click", resetQuickActionForm);
els.qaModalClose.addEventListener("click", closeQuickActionModal);
els.qaModalBackdrop.addEventListener("click", (e) => {
  if (e.target === els.qaModalBackdrop) closeQuickActionModal();
});

function bindDrawer(toggleBtn, panel, chevron) {
  toggleBtn.addEventListener("click", () => {
    const isOpen = !panel.hidden;
    panel.hidden = isOpen;
    toggleBtn.setAttribute("aria-expanded", String(!isOpen));
    chevron.textContent = isOpen ? "▸" : "▾";
  });
}

bindDrawer(els.memoryToggleBtn, els.memoryPanel, els.memoryChevron);
bindDrawer(els.draftsToggleBtn, els.draftsPanel, els.draftsChevron);

els.clearMemoryBtn.addEventListener("click", () => {
  saveMemory([]);
  appendMessage("system", "Cleared all saved notes from local memory.");
});

els.clearDraftsBtn.addEventListener("click", () => {
  saveDrafts([]);
  appendMessage("system", "Cleared all saved drafts.");
});

els.timerPresetBtns.forEach((btn) => {
  btn.addEventListener("click", () => startTimer(Number(btn.dataset.minutes)));
});
els.timerPauseBtn.addEventListener("click", togglePauseTimer);
els.timerResetBtn.addEventListener("click", resetTimer);

els.voiceToggle.addEventListener("change", () => {
  voiceReplyEnabled = els.voiceToggle.checked;
  els.voiceLabel.textContent = voiceReplyEnabled ? "Voice On" : "Voice Off";
  if (!voiceReplyEnabled) stopSpeaking();
});

els.modeToggle.addEventListener("change", () => {
  useLocalAI = els.modeToggle.checked;
  els.modeLabel.textContent = useLocalAI ? "Local Browser AI" : "Instant Offline";
  appendMessage(
    "system",
    useLocalAI
      ? "Switched to Local Browser AI. Saved memory will be included in every prompt."
      : "Switched to Instant Offline Mode."
  );
});

els.micBtn.addEventListener("click", toggleListening);
els.stopBtn.addEventListener("click", stopSpeaking);
els.form.addEventListener("submit", handleSend);
els.input.addEventListener("input", autoResizeInput);
els.input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    els.form.requestSubmit();
  }
});

// Initialize
renderMemoryDrawer();
renderDraftsDrawer();
renderQuickActionsBar();
updateTimerUI();
initSpeechRecognition();
appendMessage(
  "assistant",
  "Ready. Tap + Edit at the end of the quick-action bar to create, reorder, or manage custom actions."
);
