let currentThreadId = localStorage.getItem("tripmate_thread_id") || null;
let threadsCache = [];
let isSending = false;

const userInputEl = document.getElementById("userInput");
const sendBtnEl = document.getElementById("sendBtn");
const sendIconEl = document.getElementById("sendIcon");
const sendSpinnerEl = document.getElementById("sendSpinner");
const chatContainerEl = document.getElementById("chatContainer");
const welcomeViewEl = document.getElementById("welcomeView");
const messagesListEl = document.getElementById("messagesList");
const threadListEl = document.getElementById("threadList");
const threadCountEl = document.getElementById("threadCount");
const chatTitleEl = document.getElementById("chatTitle");
const chatMetaEl = document.getElementById("chatMeta");
const errorBannerEl = document.getElementById("errorBanner");

document.addEventListener("DOMContentLoaded", async () => {
    await loadThreads();

    if (currentThreadId && threadsCache.some((t) => t.thread_id === currentThreadId)) {
        await selectThread(currentThreadId);
    } else {
        startNewTrip(false);
    }
});

/* ==================== Sidebar & Mobile Toggle ==================== */

function toggleSidebar(forceState) {
    const sidebar = document.getElementById("sidebar");
    const backdrop = document.getElementById("sidebarBackdrop");
    const shouldOpen = typeof forceState === "boolean"
        ? forceState
        : !sidebar.classList.contains("open");

    sidebar.classList.toggle("open", shouldOpen);
    backdrop.classList.toggle("hidden", !shouldOpen);
}

/* ==================== Error & Loading Helpers ==================== */

function showError(msg) {
    errorBannerEl.textContent = msg;
    errorBannerEl.classList.remove("hidden");
}

function hideError() {
    errorBannerEl.textContent = "";
    errorBannerEl.classList.add("hidden");
}

function setLoading(loading) {
    isSending = loading;
    sendBtnEl.disabled = loading;
    sendIconEl.classList.toggle("hidden", loading);
    sendSpinnerEl.classList.toggle("hidden", !loading);
}

function scrollToBottom() {
    chatContainerEl.scrollTop = chatContainerEl.scrollHeight;
}

/* ==================== Sidebar Threads ==================== */

async function loadThreads() {
    try {
        const res = await fetch("/api/threads");
        const data = await res.json();
        threadsCache = data.success ? data.threads : [];
    } catch {
        threadsCache = [];
    }
    renderThreads();
}

function renderThreads() {
    threadListEl.innerHTML = "";
    threadCountEl.textContent = String(threadsCache.length);

    if (threadsCache.length === 0) {
        threadListEl.innerHTML = `<div class="empty-hint">No saved trips yet</div>`;
        return;
    }

    for (const thread of threadsCache) {
        const item = document.createElement("div");
        item.className = "thread-item" + (thread.thread_id === currentThreadId ? " active" : "");
        item.onclick = () => selectThread(thread.thread_id);

        const titleSpan = document.createElement("span");
        titleSpan.className = "thread-title";
        titleSpan.textContent = thread.title || "New Trip";
        titleSpan.title = thread.title || "New Trip";

        const delBtn = document.createElement("button");
        delBtn.className = "thread-delete-btn";
        delBtn.textContent = "×";
        delBtn.title = "Delete trip chat";
        delBtn.onclick = (e) => {
            e.stopPropagation();
            deleteThread(thread.thread_id);
        };

        item.appendChild(titleSpan);
        item.appendChild(delBtn);
        threadListEl.appendChild(item);
    }
}

async function selectThread(threadId) {
    hideError();
    currentThreadId = threadId;
    localStorage.setItem("tripmate_thread_id", threadId);

    const threadMeta = threadsCache.find((t) => t.thread_id === threadId);
    chatTitleEl.textContent = threadMeta?.title || "Trip Chat";
    chatMetaEl.textContent = "Saved conversation · Full history loaded";
    renderThreads();
    toggleSidebar(false);

    try {
        const res = await fetch(`/api/threads/${encodeURIComponent(threadId)}/messages`);
        const data = await res.json();
        const messages = data.success ? data.messages : [];

        messagesListEl.innerHTML = "";
        if (messages.length === 0) {
            welcomeViewEl.classList.remove("hidden");
            messagesListEl.classList.add("hidden");
        } else {
            welcomeViewEl.classList.add("hidden");
            messagesListEl.classList.remove("hidden");
            for (const msg of messages) {
                appendMessage(msg.role, msg.content);
            }
            scrollToBottom();
        }
    } catch {
        showError("Could not load conversation history for this trip.");
    }
}

function startNewTrip(focusInput = true) {
    hideError();
    currentThreadId = null;
    localStorage.removeItem("tripmate_thread_id");
    chatTitleEl.textContent = "New Trip";
    chatMetaEl.textContent = "Flights · Hotels · Personalized Itineraries";

    messagesListEl.innerHTML = "";
    messagesListEl.classList.add("hidden");
    welcomeViewEl.classList.remove("hidden");
    renderThreads();
    toggleSidebar(false);

    if (focusInput) {
        userInputEl.value = "";
        autoResizeTextarea();
        userInputEl.focus();
    }
}

async function deleteThread(threadId) {
    hideError();
    try {
        const res = await fetch(`/api/threads/${encodeURIComponent(threadId)}`, {
            method: "DELETE",
        });
        const data = await res.json();
        if (!data.success) throw new Error("Delete failed");

        threadsCache = threadsCache.filter((t) => t.thread_id !== threadId);
        if (currentThreadId === threadId) {
            startNewTrip(false);
        } else {
            renderThreads();
        }
    } catch {
        showError("Could not delete this trip chat.");
    }
}

/* ==================== Chat Message Rendering ==================== */

function appendMessage(role, content) {
    welcomeViewEl.classList.add("hidden");
    messagesListEl.classList.remove("hidden");

    const row = document.createElement("div");
    row.className = `msg-row ${role}`;

    if (role === "user") {
        const bubble = document.createElement("div");
        bubble.className = "msg-bubble";
        bubble.textContent = content;
        row.appendChild(bubble);
    } else {
        const avatar = document.createElement("div");
        avatar.className = "msg-avatar";
        avatar.textContent = "✈";

        const wrap = document.createElement("div");
        wrap.className = "msg-content-wrap";

        const bubble = document.createElement("div");
        bubble.className = "msg-bubble markdown-body";
        bubble.innerHTML = typeof marked !== "undefined" ? marked.parse(content) : content;

        const actions = document.createElement("div");
        actions.className = "msg-actions";

        const copyBtn = document.createElement("button");
        copyBtn.className = "msg-action-btn";
        copyBtn.textContent = "Copy";
        copyBtn.onclick = () => copyText(bubble.innerText, copyBtn);

        const pdfBtn = document.createElement("button");
        pdfBtn.className = "msg-action-btn";
        pdfBtn.textContent = "Download PDF";
        pdfBtn.onclick = () => downloadMessagePDF(bubble.innerHTML, pdfBtn);

        actions.appendChild(copyBtn);
        actions.appendChild(pdfBtn);

        wrap.appendChild(bubble);
        wrap.appendChild(actions);

        row.appendChild(avatar);
        row.appendChild(wrap);
    }

    messagesListEl.appendChild(row);
    scrollToBottom();
    return row;
}

function appendThinkingIndicator() {
    welcomeViewEl.classList.add("hidden");
    messagesListEl.classList.remove("hidden");

    const row = document.createElement("div");
    row.className = "msg-row assistant";
    row.id = "thinkingRow";

    row.innerHTML = `
        <div class="msg-avatar">✈</div>
        <div class="msg-content-wrap">
            <div class="msg-bubble thinking-bubble">
                <div class="pulse-dots"><span></span><span></span><span></span></div>
                <span>Researching flights, hotels &amp; crafting your itinerary...</span>
            </div>
        </div>
    `;
    messagesListEl.appendChild(row);
    scrollToBottom();
    return row;
}

/* ==================== Send Message ==================== */

function useStarter(promptText) {
    userInputEl.value = promptText;
    autoResizeTextarea();
    sendMessage();
}

async function sendMessage() {
    if (isSending) return;
    hideError();

    const message = userInputEl.value.trim();
    if (!message) return;

    userInputEl.value = "";
    autoResizeTextarea();

    appendMessage("user", message);
    const thinkingRow = appendThinkingIndicator();
    setLoading(true);

    try {
        const res = await fetch("/api/travel", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                message: message,
                thread_id: currentThreadId,
            }),
        });

        const data = await res.json();
        if (!res.ok || !data.success) {
            throw new Error(data.error || "Failed to generate travel plan.");
        }

        thinkingRow.remove();

        currentThreadId = data.thread_id;
        localStorage.setItem("tripmate_thread_id", currentThreadId);

        chatTitleEl.textContent = data.title || "Trip Plan";
        chatMetaEl.textContent = "Saved conversation · Full history loaded";

        appendMessage("assistant", data.answer);
        await loadThreads();
    } catch (err) {
        thinkingRow.remove();
        showError(err.message);
    } finally {
        setLoading(false);
        userInputEl.focus();
    }
}

/* ==================== Copy & Clean White-Page PDF Export ==================== */

function copyText(text, btn) {
    navigator.clipboard.writeText(text)
        .then(() => {
            const old = btn.textContent;
            btn.textContent = "Copied!";
            setTimeout(() => { btn.textContent = old; }, 1400);
        })
        .catch(() => showError("Could not copy to clipboard."));
}

function downloadMessagePDF(htmlContent, btn) {
    const oldText = btn.textContent;
    btn.textContent = "Preparing PDF...";
    btn.disabled = true;

    const printContainer = document.createElement("div");
    printContainer.style.cssText =
        "background:#ffffff;color:#111827;font-family:Inter,Arial,sans-serif;padding:24px;line-height:1.65;font-size:13px;";
    printContainer.innerHTML = `
        <h1 style="margin:0 0 14px;padding-bottom:8px;border-bottom:2px solid #2563eb;color:#0f172a;font-size:20px;">
            TripMate AI — ${chatTitleEl.textContent}
        </h1>
        <div class="pdf-body">${htmlContent}</div>
        <style>
            .pdf-body h1, .pdf-body h2, .pdf-body h3 { color: #0f172a; margin: 14px 0 6px; }
            .pdf-body p, .pdf-body li { color: #1f2937; }
            .pdf-body table { width: 100%; border-collapse: collapse; margin: 10px 0; }
            .pdf-body th, .pdf-body td { border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; }
            .pdf-body th { background: #eff6ff; color: #0f172a; }
        </style>
    `;

    const options = {
        margin: 0.45,
        filename: "tripmate-travel-plan.pdf",
        image: { type: "jpeg", quality: 0.98 },
        html2canvas: { scale: 2, useCORS: true, backgroundColor: "#ffffff" },
        jsPDF: { unit: "in", format: "a4", orientation: "portrait" },
        pagebreak: { mode: ["avoid-all", "css", "legacy"] },
    };

    html2pdf()
        .set(options)
        .from(printContainer)
        .save()
        .then(() => {
            btn.textContent = oldText;
            btn.disabled = false;
        })
        .catch(() => {
            btn.textContent = oldText;
            btn.disabled = false;
            showError("Could not generate PDF.");
        });
}

/* ==================== Textarea Auto-Resize & Shortcuts ==================== */

function autoResizeTextarea() {
    userInputEl.style.height = "auto";
    userInputEl.style.height = Math.min(userInputEl.scrollHeight, 160) + "px";
}

userInputEl.addEventListener("input", autoResizeTextarea);

userInputEl.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        sendMessage();
    }
});