const API_BASE = "http://localhost:8000";

// ------------------------------------------------------------------
// State
// ------------------------------------------------------------------
let sessionId = null;
let exchangeCount = 0;
let isStreaming = false;

// ------------------------------------------------------------------
// DOM refs
// ------------------------------------------------------------------
const messagesEl    = document.getElementById("messages");
const inputEl       = document.getElementById("user-input");
const sendBtn       = document.getElementById("send-btn");
const clearBtn      = document.getElementById("clear-btn");
const statusText    = document.getElementById("status-text");
const exchangeLabel = document.getElementById("exchange-count");

// ------------------------------------------------------------------
// Session
// ------------------------------------------------------------------
async function initSession() {
  try {
    const res = await fetch(`${API_BASE}/sessions`, { method: "POST" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    sessionId = data.session_id;
  } catch (err) {
    setStatus("OFFLINE", true);
    console.error("Failed to create session:", err);
  }
}

async function clearSession() {
  if (!sessionId) return;
  try {
    await fetch(`${API_BASE}/sessions/${sessionId}`, { method: "DELETE" });
  } catch (_) {}
  // Reset local state
  sessionId = null;
  exchangeCount = 0;
  updateExchangeCount();
  messagesEl.innerHTML = "";
  appendMessage("assistant", "Session cleared. Starting fresh.");
  await initSession();
}

// ------------------------------------------------------------------
// UI helpers
// ------------------------------------------------------------------
function setStatus(text, error = false) {
  statusText.textContent = text;
  statusText.style.color = error ? "var(--red)" : "";
}

function updateExchangeCount() {
  exchangeLabel.textContent = `${exchangeCount} exchange${exchangeCount !== 1 ? "s" : ""}`;
}

function appendMessage(role, text) {
  const wrapper = document.createElement("div");
  wrapper.className = `message ${role}`;

  const speaker = document.createElement("span");
  speaker.className = "speaker";
  speaker.textContent = role === "user" ? "YOU" : "ARCHIVE";

  const p = document.createElement("p");
  p.textContent = text;

  wrapper.appendChild(speaker);
  wrapper.appendChild(p);
  messagesEl.appendChild(wrapper);
  scrollToBottom();
  return p; // return <p> so streaming can update it
}

function scrollToBottom() {
  const win = document.getElementById("chat-window");
  win.scrollTop = win.scrollHeight;
}

function setInputLocked(locked) {
  isStreaming = locked;
  inputEl.disabled = locked;
  sendBtn.disabled = locked;
  setStatus(locked ? "RECEIVING" : "READY");
}

// Auto-grow textarea
inputEl.addEventListener("input", () => {
  inputEl.style.height = "auto";
  inputEl.style.height = Math.min(inputEl.scrollHeight, 140) + "px";
});

// ------------------------------------------------------------------
// Send message
// ------------------------------------------------------------------
async function sendMessage() {
  const text = inputEl.value.trim();
  if (!text || isStreaming) return;
  if (!sessionId) {
    setStatus("NO SESSION", true);
    return;
  }

  // Reset textarea
  inputEl.value = "";
  inputEl.style.height = "auto";

  appendMessage("user", text);
  const replyP = appendMessage("assistant", "");
  setInputLocked(true);

  try {
    const res = await fetch(`${API_BASE}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, message: text }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      replyP.textContent = `Error: ${err.detail || res.statusText}`;
      setStatus("ERROR", true);
      return;
    }

    // Stream SSE chunks
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let fullText = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop(); // keep incomplete line

      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const payload = line.slice(6);
        if (payload === "[DONE]") break;
        fullText += payload;
        replyP.textContent = fullText;
        scrollToBottom();
      }
    }

    exchangeCount++;
    updateExchangeCount();

  } catch (err) {
    replyP.textContent = "Connection error. Is the server running?";
    setStatus("ERROR", true);
    console.error(err);
  } finally {
    setInputLocked(false);
    inputEl.focus();
  }
}

// ------------------------------------------------------------------
// Event listeners
// ------------------------------------------------------------------
sendBtn.addEventListener("click", sendMessage);

inputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

clearBtn.addEventListener("click", clearSession);

// ------------------------------------------------------------------
// Boot
// ------------------------------------------------------------------
initSession();