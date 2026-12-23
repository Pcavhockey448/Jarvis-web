// JARVIS — Zero-backend static browser assistant
// Uses Transformers.js (@huggingface/transformers) from CDN with WebGPU -> WASM fallback,
// a built-in instant offline responder, native browser Voice I/O, and persistent localStorage memory.

const MODEL_ID = "onnx-community/Qwen2.5-0.5B-Instruct";
const SYSTEM_PROMPT =
  "You are JARVIS, a calm, concise, and helpful assistant. Answer clearly in plain text without unnecessary filler.";

const STORAGE_KEYS = {
  memory: "jarvis_memory",
  tasks: "jarvis_tasks_v1",
};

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
};

let useLocalAI = false;
let voiceReplyEnabled = true;
let generator = null;
let isGenerating = false;
let isListening = false;
let isSpeaking = false;
let recognition = null;
let conversationHistory = [];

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
  const entries = loadMemory().filter((item) => item.id !== id);
  saveMemory(entries);
}

function clearAllMemory() {
  saveMemory([]);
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

  const matches = entries.filter((m) =>
    m.text.toLowerCase().includes(cleaned)
  );

  if (!matches.length) {
    return `No saved memories matched "${query}".`;
  }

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
    empty.className = "memory-empty";
    empty.textContent = "No saved memories yet.";
    els.memoryList.appendChild(empty);
    return;
  }

  entries.forEach((entry) => {
    const li = document.createElement("li");
    li.className = "memory-item";

    const content = document.createElement("div");
    content.className = "memory-item-content";

    const textEl = document.createElement("div");
    textEl.className = "memory-item-text";
    textEl.textContent = entry.text;

    const timeEl = document.createElement("div");
    timeEl.className = "memory-item-time";
    timeEl.textContent = entry.timestamp;

    content.appendChild(textEl);
    content.appendChild(timeEl);

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "memory-delete-btn";
    delBtn.textContent = "Delete";
    delBtn.setAttribute("aria-label", `Delete memory: ${entry.text}`);
    delBtn.addEventListener("click", () => deleteMemoryEntry(entry.id));

    li.appendChild(content);
    li.appendChild(delBtn);
    els.memoryList.appendChild(li);
  });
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
  if ("speechSynthesis" in window) {
    window.speechSynthesis.cancel();
  }
  isSpeaking = false;
  els.stopBtn.hidden = true;
  if (!isListening && !isGenerating) {
    setStatus("idle", "Idle");
  }
}

function speakText(text) {
  return new Promise((resolve) => {
    if (!voiceReplyEnabled || !("speechSynthesis" in window)) {
      resolve();
      return;
    }

    stopSpeaking();

    const cleanText = text.replace(/[•]/g, "").replace(/\n+/g, ". ");
    const utterance = new SpeechSynthesisUtterance(cleanText);
    utterance.rate = 1.0;
    utterance.pitch = 1.0;

    utterance.onstart = () => {
      isSpeaking = true;
      els.stopBtn.hidden = false;
      setStatus("speaking", "Speaking");
    };

    utterance.onend = () => {
      isSpeaking = false;
      els.stopBtn.hidden = true;
      if (!isListening && !isGenerating) {
        setStatus("idle", "Idle");
      }
      resolve();
    };

    utterance.onerror = () => {
      isSpeaking = false;
      els.stopBtn.hidden = true;
      if (!isListening && !isGenerating) {
        setStatus("idle", "Idle");
      }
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
      if (event.results[i].isFinal) {
        finalTranscript += piece;
      } else {
        interim += piece;
      }
    }
    els.input.value = (finalTranscript + interim).trim();
    autoResizeInput();
  };

  recognition.onerror = (event) => {
    console.warn("SpeechRecognition error:", event.error);
    isListening = false;
    els.micBtn.classList.remove("listening");
    els.micLabel.textContent = "Tap to Speak";
    if (!isGenerating && !isSpeaking) setStatus("idle", "Idle");

    if (event.error === "not-allowed" || event.error === "service-not-allowed") {
      appendMessage(
        "system",
        "Microphone access is blocked. You can still type normally below."
      );
    }
  };

  recognition.onend = () => {
    isListening = false;
    els.micBtn.classList.remove("listening");
    els.micLabel.textContent = "Tap to Speak";

    const spoken = els.input.value.trim();
    if (spoken && !isGenerating) {
      els.form.requestSubmit();
    } else if (!isGenerating && !isSpeaking) {
      setStatus("idle", "Idle");
    }
  };
}

function toggleListening() {
  if (!recognition || isGenerating) return;

  if (isListening) {
    recognition.stop();
  } else {
    try {
      stopSpeaking();
      recognition.start();
    } catch (err) {
      console.warn("Could not start recognition:", err);
      setStatus("idle", "Idle");
    }
  }
}

// ---------- Local Browser AI (Transformers.js) ----------

async function hasWebGPU() {
  if (!navigator.gpu) return false;
  try {
    const adapter = await navigator.gpu.requestAdapter();
    return Boolean(adapter);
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
          showProgress(
            true,
            `Downloading ${info.file || "weights"} (${device.toUpperCase()})...`,
            info.progress
          );
        }
      },
    });

    showProgress(false);
    setStatus("idle", "Idle");
    appendMessage(
      "system",
      `Local Browser AI ready using ${device.toUpperCase()}.`
    );
    return true;
  } catch (err) {
    console.warn("Local AI load failed, falling back to offline responder:", err);
    showProgress(false);
    setStatus("idle", "Idle");
    appendMessage(
      "system",
      "Could not load the browser model. Using Instant Offline Mode."
    );
    useLocalAI = false;
    els.modeToggle.checked = false;
    els.modeLabel.textContent = "Instant Offline";
    return false;
  }
}

async function runLocalAI(userText) {
  const ready = await ensureModelLoaded();
  if (!ready) return instantOfflineReply(userText);

  setStatus("thinking", "Thinking");

  // Always inject saved jarvis_memory notes as system context
  const messages = [
    { role: "system", content: buildMemorySystemContext() },
    ...conversationHistory.slice(-6),
    { role: "user", content: userText },
  ];

  const output = await generator(messages, {
    max_new_tokens: 180,
    temperature: 0.4,
    do_sample: true,
    return_full_text: false,
  });

  const reply =
    output?.[0]?.generated_text?.at?.(-1)?.content?.trim() ||
    (typeof output?.[0]?.generated_text === "string"
      ? output[0].generated_text.trim()
      : "I could not generate a response.");

  return reply;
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

  if (!cleaned || !/^[0-9+\-*/().%\s^]+$/.test(cleaned)) {
    return null;
  }

  const normalized = cleaned.replace(/\^/g, "**");
  try {
    const result = Function(`"use strict"; return (${normalized});`)();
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
    return "Hello. I am online and ready. Try 'remember: <note>', asking what you saved, date/time, math, checklists, or draft templates.";
  }

  if (/^(help|commands|\?)$/.test(lower)) {
    return [
      "Offline commands:",
      "• remember: <note> — save to persistent local memory",
      "• what did i save / memory / recall <keyword> — search saved notes",
      "• time / date — current local date and time",
      "• calc 24 * (15 + 3) — quick math",
      "• todo <item> / checklist / done <#> / clear todos",
      "• draft email | draft meeting | draft status",
    ].join("\n");
  }

  // Search saved memories when asked what was saved
  if (/^(memories|memory|show memory|list memory|notes|show notes|list notes)$/i.test(lower)) {
    return searchMemory("");
  }

  const recallMatch = text.match(/^(?:recall|search memory|find note)\s+(.+)$/i);
  if (recallMatch) {
    return searchMemory(recallMatch[1]);
  }

  const whatSavedMatch = text.match(
    /what (?:did i|have i) (?:save|remember|store|note)(?:\s+(?:about|for|on)\s+(.+))?\??$/i
  );
  if (whatSavedMatch) {
    return searchMemory(whatSavedMatch[1] || "");
  }

  if (/\b(time|date|day|today|clock)\b/.test(lower)) {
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
    return `It is ${timeStr} on ${dateStr}.`;
  }

  if (/^(todo|task|add)\s+/i.test(text)) {
    const item = text.replace(/^(todo|task|add)\s+/i, "").trim();
    const tasks = loadList(STORAGE_KEYS.tasks);
    tasks.push({ text: item, done: false });
    saveList(STORAGE_KEYS.tasks, tasks);
    return `Added to checklist (#${tasks.length}): "${item}"`;
  }

  if (/^(checklist|todos|tasks|show todos)$/i.test(lower)) {
    const tasks = loadList(STORAGE_KEYS.tasks);
    if (!tasks.length) return "Checklist is empty. Use: todo <item>";
    return tasks
      .map((t, i) => `${i + 1}. [${t.done ? "x" : " "}] ${t.text}`)
      .join("\n");
  }

  if (/^done\s+\d+$/i.test(lower)) {
    const idx = parseInt(lower.replace(/^done\s+/i, ""), 10) - 1;
    const tasks = loadList(STORAGE_KEYS.tasks);
    if (!tasks[idx]) return `Item #${idx + 1} not found.`;
    tasks[idx].done = true;
    saveList(STORAGE_KEYS.tasks, tasks);
    return `Marked #${idx + 1} complete: "${tasks[idx].text}"`;
  }

  if (/^clear (todos|tasks|checklist)$/i.test(lower)) {
    saveList(STORAGE_KEYS.tasks, []);
    return "Checklist cleared.";
  }

  if (/draft\s+email/i.test(lower)) {
    return [
      "Subject: Quick Follow-Up",
      "",
      "Hi [Name],",
      "",
      "Hope you're doing well. I'm reaching out to follow up on [topic] and confirm next steps.",
      "Please let me know what works best for you.",
      "",
      "Best,",
      "[Your Name]",
    ].join("\n");
  }

  if (/draft\s+meeting/i.test(lower)) {
    return [
      "Meeting Agenda:",
      "1. Quick check-in & goals (5 min)",
      "2. Review current status & blockers (15 min)",
      "3. Decisions & action items (10 min)",
      "4. Next meeting date & owners",
    ].join("\n");
  }

  if (/draft\s+status/i.test(lower)) {
    return [
      "Status Update:",
      "• Completed: [key items finished]",
      "• In progress: [current focus]",
      "• Next up: [upcoming milestone]",
      "• Blockers: None",
    ].join("\n");
  }

  const mathResult = safeEvalMath(text);
  if (mathResult) return mathResult;

  return (
    "I'm in Instant Offline Mode. Try 'remember: <note>', 'what did I save?', " +
    "date/time, math, checklists, or draft templates. Toggle Local Browser AI in the header for open-ended chat."
  );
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

    let reply;
    // Intercept "remember:" in both Local Browser AI and Instant Offline modes
    if (/^remember:\s*/i.test(text)) {
      const noteText = text.replace(/^remember:\s*/i, "").trim();
      if (!noteText) {
        reply = "Please add a note after 'remember:' (for example: remember: Call Alex tomorrow).";
      } else {
        const saved = addMemoryEntry(noteText);
        reply = `Saved to memory (${saved.timestamp}): "${saved.text}"`;
      }
    } else {
      reply = useLocalAI
        ? await runLocalAI(text)
        : instantOfflineReply(text);
    }

    appendMessage("assistant", reply);
    conversationHistory.push({ role: "assistant", content: reply });

    if (voiceReplyEnabled && "speechSynthesis" in window) {
      await speakText(reply);
    } else {
      setStatus("speaking", "Speaking");
      await new Promise((r) => setTimeout(r, 300));
    }
  } catch (err) {
    console.error(err);
    appendMessage("assistant", "Something went wrong. Switched back to Idle.");
  } finally {
    isGenerating = false;
    els.sendBtn.disabled = false;
    if (!isListening && !isSpeaking) {
      setStatus("idle", "Idle");
    }
    els.input.focus();
  }
}

els.memoryToggleBtn.addEventListener("click", () => {
  const isOpen = !els.memoryPanel.hidden;
  els.memoryPanel.hidden = isOpen;
  els.memoryToggleBtn.setAttribute("aria-expanded", String(!isOpen));
  els.memoryChevron.textContent = isOpen ? "▸" : "▾";
});

els.clearMemoryBtn.addEventListener("click", () => {
  clearAllMemory();
  appendMessage("system", "Cleared all saved notes from local memory.");
});

els.voiceToggle.addEventListener("change", () => {
  voiceReplyEnabled = els.voiceToggle.checked;
  els.voiceLabel.textContent = voiceReplyEnabled ? "Voice On" : "Voice Off";
  if (!voiceReplyEnabled) {
    stopSpeaking();
  }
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
initSpeechRecognition();
appendMessage(
  "assistant",
  "Ready. Type 'remember: <note>' to save persistent memory, or ask 'what did I save?' in Instant Offline Mode."
);
