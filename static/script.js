/**
 * script.js — TripMate AI Frontend Logic
 * --------------------------------------
 * Handles sidebar thread management, streaming chat via SSE, Markdown rendering,
 * live agent progress cards, and per-message actions (copy, PDF, .ics, map routes).
 * Talks to the FastAPI backend through /api/threads and /api/travel/stream endpoints.
 */

// ===========================================================================
// Module-level state
// ===========================================================================

let currentThreadId = localStorage.getItem("tripmate_thread_id") || null;
let currentThreadTitle = "New Trip";
let threadsCache = [];
let isSending = false;

// Cached DOM references (resolved once at load)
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


// ===========================================================================
// Small utilities
// ===========================================================================

/** Safely set textContent if the element exists. */
function setText(el, value) {
    if (el) el.textContent = value;
}

/** Make all links inside a rendered Markdown bubble open in a new tab safely. */
function enhanceMarkdownLinks(container) {
    if (!container) return;
    container.querySelectorAll("a").forEach((link) => {
        link.target = "_blank";
        link.rel = "noopener noreferrer";
    });
}


// ===========================================================================
// Bootstrap
// ===========================================================================

document.addEventListener("DOMContentLoaded", async () => {
    await loadThreads();

    // Reopen the last active thread if it still exists, else start fresh
    if (currentThreadId && threadsCache.some((t) => t.thread_id === currentThreadId)) {
        await selectThread(currentThreadId);
    } else {
        startNewTrip(false);
    }
});


// ===========================================================================
// Sidebar & Mobile Toggle
// ===========================================================================

/** Open or close the sidebar; pass a boolean to force a specific state. */
function toggleSidebar(forceState) {
    const sidebar = document.getElementById("sidebar");
    const backdrop = document.getElementById("sidebarBackdrop");
    if (!sidebar) return;

    const shouldOpen =
        typeof forceState === "boolean"
            ? forceState
            : !sidebar.classList.contains("open");

    sidebar.classList.toggle("open", shouldOpen);
    backdrop?.classList.toggle("hidden", !shouldOpen);
}


// ===========================================================================
// Error & Loading Helpers
// ===========================================================================

/** Show the inline error banner with a message. */
function showError(msg) {
    setText(errorBannerEl, msg);
    errorBannerEl?.classList.remove("hidden");
}

/** Hide the inline error banner. */
function hideError() {
    setText(errorBannerEl, "");
    errorBannerEl?.classList.add("hidden");
}

/** Toggle the send button into a loading/spinner state. */
function setLoading(loading) {
    isSending = loading;
    if (sendBtnEl) sendBtnEl.disabled = loading;
    sendIconEl?.classList.toggle("hidden", loading);
    sendSpinnerEl?.classList.toggle("hidden", !loading);
}

/** Scroll the chat container to its bottom. */
function scrollToBottom() {
    if (chatContainerEl) {
        chatContainerEl.scrollTop = chatContainerEl.scrollHeight;
    }
}


// ===========================================================================
// Sidebar Threads
// ===========================================================================

/** Fetch the sidebar thread list from the backend and re-render it. */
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

/** Render the cached thread list into the sidebar, with delete buttons. */
function renderThreads() {
    if (!threadListEl) return;
    threadListEl.innerHTML = "";
    setText(threadCountEl, String(threadsCache.length));

    if (threadsCache.length === 0) {
        threadListEl.innerHTML = `<div class="empty-hint">No saved trips yet</div>`;
        return;
    }

    for (const thread of threadsCache) {
        const item = document.createElement("div");
        item.className =
            "thread-item" + (thread.thread_id === currentThreadId ? " active" : "");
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

/** Load a thread's full message history and render it in the chat view. */
async function selectThread(threadId) {
    hideError();
    currentThreadId = threadId;
    localStorage.setItem("tripmate_thread_id", threadId);

    const threadMeta = threadsCache.find((t) => t.thread_id === threadId);
    currentThreadTitle = threadMeta?.title || "Trip Chat";
    setText(chatTitleEl, currentThreadTitle);
    setText(chatMetaEl, "Saved conversation · Full history loaded");
    renderThreads();
    toggleSidebar(false);

    try {
        const res = await fetch(`/api/threads/${encodeURIComponent(threadId)}/messages`);
        const data = await res.json();
        const messages = data.success ? data.messages : [];

        if (messagesListEl) messagesListEl.innerHTML = "";
        if (messages.length === 0) {
            welcomeViewEl?.classList.remove("hidden");
            messagesListEl?.classList.add("hidden");
        } else {
            welcomeViewEl?.classList.add("hidden");
            messagesListEl?.classList.remove("hidden");
            for (const msg of messages) {
                appendMessage(msg.role, msg.content);
            }
            scrollToBottom();
        }
    } catch {
        showError("Could not load conversation history for this trip.");
    }
}

/** Reset the UI to a fresh, empty trip (optionally focusing the input). */
function startNewTrip(focusInput = true) {
    hideError();
    currentThreadId = null;
    currentThreadTitle = "New Trip";
    localStorage.removeItem("tripmate_thread_id");
    setText(chatTitleEl, currentThreadTitle);
    setText(chatMetaEl, "Flights · Hotels · Personalized Itineraries");

    if (messagesListEl) {
        messagesListEl.innerHTML = "";
        messagesListEl.classList.add("hidden");
    }
    welcomeViewEl?.classList.remove("hidden");
    renderThreads();
    toggleSidebar(false);

    if (focusInput && userInputEl) {
        userInputEl.value = "";
        autoResizeTextarea();
        userInputEl.focus();
    }
}

/** Delete a thread on the backend and remove it from the sidebar. */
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


// ===========================================================================
// Chat Message Rendering
// ===========================================================================

/** Build the action-button row shown under every assistant message. */
function buildAssistantActionBar(bubble, mapPanel) {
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

    const icsBtn = document.createElement("button");
    icsBtn.className = "msg-action-btn";
    icsBtn.textContent = "Calendar (.ics)";
    icsBtn.onclick = () =>
        downloadCalendarICS(bubble.dataset.rawMarkdown || bubble.innerText, icsBtn);

    const mapsBtn = document.createElement("button");
    mapsBtn.className = "msg-action-btn";
    mapsBtn.textContent = "Map Routes";
    mapsBtn.onclick = () =>
        toggleMapRoutes(bubble.dataset.rawMarkdown || bubble.innerText, mapPanel, mapsBtn);

    actions.appendChild(copyBtn);
    actions.appendChild(pdfBtn);
    actions.appendChild(icsBtn);
    actions.appendChild(mapsBtn);

    return actions;
}

/** Append a static (already finalized) message bubble to the chat list. */
function appendMessage(role, content) {
    welcomeViewEl?.classList.add("hidden");
    messagesListEl?.classList.remove("hidden");

    const row = document.createElement("div");
    row.className = `msg-row ${role}`;

    if (role === "user") {
        // User messages: plain text bubble
        const bubble = document.createElement("div");
        bubble.className = "msg-bubble";
        bubble.textContent = content;
        row.appendChild(bubble);
    } else {
        // Assistant messages: avatar + Markdown bubble + action bar + map panel
        const avatar = document.createElement("div");
        avatar.className = "msg-avatar";
        avatar.textContent = "✈";

        const wrap = document.createElement("div");
        wrap.className = "msg-content-wrap";

        const bubble = document.createElement("div");
        bubble.className = "msg-bubble markdown-body";
        bubble.dataset.rawMarkdown = content || "";
        bubble.innerHTML =
            typeof marked !== "undefined" ? marked.parse(content) : content;
        enhanceMarkdownLinks(bubble);

        const mapPanel = document.createElement("div");
        mapPanel.className = "map-routes-panel hidden";

        const actions = buildAssistantActionBar(bubble, mapPanel);

        wrap.appendChild(bubble);
        wrap.appendChild(actions);
        wrap.appendChild(mapPanel);

        row.appendChild(avatar);
        row.appendChild(wrap);
    }

    messagesListEl?.appendChild(row);
    scrollToBottom();
    return row;
}

/**
 * Create the streaming assistant row (with progress card and empty bubble).
 * Returns handles so the SSE handler can update the row as events arrive.
 */
function createStreamingAssistantRow() {
    welcomeViewEl?.classList.add("hidden");
    messagesListEl?.classList.remove("hidden");

    const row = document.createElement("div");
    row.className = "msg-row assistant";

    const avatar = document.createElement("div");
    avatar.className = "msg-avatar";
    avatar.textContent = "✈";

    const wrap = document.createElement("div");
    wrap.className = "msg-content-wrap";

    // Collapsible live agent progress card
    const progressDetails = document.createElement("details");
    progressDetails.className = "agent-progress";
    progressDetails.open = true;

    const progressSummary = document.createElement("summary");
    progressSummary.className = "progress-summary";
    progressSummary.innerHTML = `
        <span class="progress-dot active"></span>
        <span class="progress-label">Starting TripMate AI...</span>
    `;

    const progressList = document.createElement("ul");
    progressList.className = "progress-steps";

    progressDetails.appendChild(progressSummary);
    progressDetails.appendChild(progressList);

    // Streaming Markdown bubble (revealed on first token)
    const bubble = document.createElement("div");
    bubble.className = "msg-bubble markdown-body hidden streaming-active";

    // Collapsible Map Routes drawer (populated on demand)
    const mapPanel = document.createElement("div");
    mapPanel.className = "map-routes-panel hidden";

    // Action buttons (revealed on completion)
    const actions = buildAssistantActionBar(bubble, mapPanel);
    actions.classList.add("hidden");

    wrap.appendChild(progressDetails);
    wrap.appendChild(bubble);
    wrap.appendChild(actions);
    wrap.appendChild(mapPanel);

    row.appendChild(avatar);
    row.appendChild(wrap);
    messagesListEl?.appendChild(row);
    scrollToBottom();

    const dotEl = progressSummary.querySelector(".progress-dot");
    const labelEl = progressSummary.querySelector(".progress-label");

    return {
        row,
        progressDetails,
        dotEl,
        labelEl,
        progressList,
        bubble,
        actions,
        mapPanel,
    };
}


// ===========================================================================
// Send Message (SSE Streaming)
// ===========================================================================

/** Fill the composer with a starter prompt and immediately send it. */
function useStarter(promptText) {
    if (!userInputEl) return;
    userInputEl.value = promptText;
    autoResizeTextarea();
    sendMessage();
}

/** Main send flow: POST the message, stream SSE events, update the UI live. */
async function sendMessage() {
    if (isSending || !userInputEl) return;
    hideError();

    const message = userInputEl.value.trim();
    if (!message) return;

    userInputEl.value = "";
    autoResizeTextarea();

    appendMessage("user", message);
    const ui = createStreamingAssistantRow();
    setLoading(true);

    let streamedText = "";
    let renderPending = false;
    let stepCount = 0;
    let receivedDone = false;

    // Throttle Markdown re-renders to once per animation frame
    const scheduleRender = () => {
        if (renderPending) return;
        renderPending = true;
        requestAnimationFrame(() => {
            renderPending = false;
            ui.bubble.classList.remove("hidden");
            ui.bubble.innerHTML =
                typeof marked !== "undefined"
                    ? marked.parse(streamedText)
                    : streamedText;
            enhanceMarkdownLinks(ui.bubble);
            scrollToBottom();
        });
    };

    // Append one green "step completed" line to the progress card
    const addCompletedStep = (text) => {
        stepCount += 1;
        const li = document.createElement("li");
        li.textContent = text;
        ui.progressList.appendChild(li);
        scrollToBottom();
    };

    // Handle a single parsed SSE event
    const handleEvent = async (event) => {
        if (event.type === "status") {
            setText(ui.labelEl, event.message);
        } else if (event.type === "step_done") {
            addCompletedStep(event.message);
        } else if (event.type === "token") {
            if (!streamedText) {
                setText(ui.labelEl, "Streaming your travel plan...");
            }
            streamedText += event.content;
            scheduleRender();
        } else if (event.type === "reset_stream") {
            // Output Guardrail asked for a re-gen: wipe the partial draft
            streamedText = "";
            ui.bubble.innerHTML = "";
            ui.bubble.classList.add("hidden");
            addCompletedStep(event.message);
            setText(ui.labelEl, "Regenerating verified response...");
        } else if (event.type === "error") {
            throw new Error(event.message || "Streaming failed.");
        } else if (event.type === "done") {
            // Authoritative final payload from the backend
            receivedDone = true;
            currentThreadId = event.thread_id;
            currentThreadTitle = event.title || "Trip Plan";
            localStorage.setItem("tripmate_thread_id", currentThreadId);

            setText(chatTitleEl, currentThreadTitle);
            setText(chatMetaEl, "Saved conversation · Full history loaded");

            const finalAnswer = event.answer || streamedText;
            ui.bubble.dataset.rawMarkdown = finalAnswer;
            ui.bubble.classList.remove("hidden", "streaming-active");
            ui.bubble.innerHTML =
                typeof marked !== "undefined"
                    ? marked.parse(finalAnswer)
                    : finalAnswer;
            enhanceMarkdownLinks(ui.bubble);
            ui.actions.classList.remove("hidden");

            ui.dotEl?.classList.remove("active");
            ui.dotEl?.classList.add("done");
            const agentCount = (event.selected_agents || []).length;
            const summaryText =
                agentCount > 0
                    ? `Completed (${agentCount} agent${agentCount > 1 ? "s" : ""} · ${stepCount} steps verified)`
                    : `Completed (${stepCount} step${stepCount === 1 ? "" : "s"})`;
            setText(ui.labelEl, summaryText);
            ui.progressDetails.open = false;

            scrollToBottom();
            await loadThreads();
        }
    };

    try {
        // Kick off the streaming request
        const res = await fetch("/api/travel/stream", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                message: message,
                thread_id: currentThreadId,
            }),
        });

        if (!res.ok || !res.body) {
            throw new Error(`Server error (${res.status}). Could not start travel stream.`);
        }

        // Read SSE bytes and parse "data:" frames incrementally
        const reader = res.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";

        while (true) {
            const { value, done } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const frames = buffer.split(/\r?\n\r?\n/);
            buffer = frames.pop() || "";

            for (const frame of frames) {
                const dataLines = frame
                    .split(/\r?\n/)
                    .filter((line) => line.startsWith("data:"))
                    .map((line) => line.slice(5).trim());

                if (dataLines.length === 0) continue;

                let event;
                try {
                    event = JSON.parse(dataLines.join("\n"));
                } catch {
                    continue;
                }

                await handleEvent(event);
            }
        }

        // Flush any remaining trailing frame if stream closed right after final payload
        if (buffer.trim()) {
            const dataLines = buffer
                .split(/\r?\n/)
                .filter((line) => line.startsWith("data:"))
                .map((line) => line.slice(5).trim());
            if (dataLines.length > 0) {
                try {
                    await handleEvent(JSON.parse(dataLines.join("\n")));
                } catch {
                    // Ignore incomplete trailing chunk
                }
            }
        }

        // Fallback cleanup if stream ended unexpectedly without a "done" event
        if (!receivedDone) {
            ui.bubble.classList.remove("streaming-active");
            ui.dotEl?.classList.remove("active");
            if (streamedText) {
                ui.bubble.dataset.rawMarkdown = streamedText;
                ui.bubble.classList.remove("hidden");
                ui.bubble.innerHTML =
                    typeof marked !== "undefined"
                        ? marked.parse(streamedText)
                        : streamedText;
                enhanceMarkdownLinks(ui.bubble);
                ui.actions.classList.remove("hidden");
                ui.dotEl?.classList.add("done");
                setText(ui.labelEl, "Completed");
                ui.progressDetails.open = false;
                await loadThreads();
            } else {
                ui.row.remove();
                showError("Connection closed before a response was received.");
            }
        }
    } catch (err) {
        // Any stream failure: mark progress as errored and surface the message
        ui.dotEl?.classList.remove("active");
        ui.dotEl?.classList.add("error");
        setText(ui.labelEl, "Stopped due to an error");
        ui.bubble.classList.remove("streaming-active");
        if (!streamedText) {
            ui.row.remove();
        }
        showError(err.message);
    } finally {
        setLoading(false);
        userInputEl?.focus();
    }
}


// ===========================================================================
// Copy, PDF, Calendar (.ics) & Map Routes
// ===========================================================================

/** Copy text to the clipboard and briefly flash "Copied!" on the button. */
function copyText(text, btn) {
    navigator.clipboard
        .writeText(text)
        .then(() => {
            const old = btn.textContent;
            btn.textContent = "Copied!";
            setTimeout(() => {
                btn.textContent = old;
            }, 1400);
        })
        .catch(() => showError("Could not copy to clipboard."));
}

/** Render an assistant bubble to PDF via html2pdf.js. */
function downloadMessagePDF(htmlContent, btn) {
    const oldText = btn.textContent;
    btn.textContent = "Preparing PDF...";
    btn.disabled = true;

    // Build a clean print container with our own styles
    const printContainer = document.createElement("div");
    printContainer.style.cssText =
        "background:#ffffff;color:#111827;font-family:Inter,Arial,sans-serif;padding:24px;line-height:1.65;font-size:13px;";

    const heading = document.createElement("h1");
    heading.style.cssText =
        "margin:0 0 14px;padding-bottom:8px;border-bottom:2px solid #2563eb;color:#0f172a;font-size:20px;";
    heading.textContent = `TripMate AI — ${currentThreadTitle}`;

    const body = document.createElement("div");
    body.className = "pdf-body";
    body.innerHTML = htmlContent;

    const style = document.createElement("style");
    style.textContent = `
        .pdf-body h1, .pdf-body h2, .pdf-body h3 { color: #0f172a; margin: 14px 0 6px; }
        .pdf-body p, .pdf-body li { color: #1f2937; }
        .pdf-body table { width: 100%; border-collapse: collapse; margin: 10px 0; }
        .pdf-body th, .pdf-body td { border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; }
        .pdf-body th { background: #eff6ff; color: #0f172a; }
    `;

    printContainer.appendChild(heading);
    printContainer.appendChild(body);
    printContainer.appendChild(style);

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

/** Call the backend to build an .ics file and trigger the browser download. */
async function downloadCalendarICS(rawMarkdown, btn) {
    const oldText = btn.textContent;
    btn.textContent = "Building .ics...";
    btn.disabled = true;
    hideError();

    try {
        const res = await fetch("/api/export/ics", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                content: rawMarkdown,
                title: currentThreadTitle,
            }),
        });

        // The backend returns text/calendar on success, JSON on error
        const contentType = res.headers.get("content-type") || "";
        if (!res.ok || !contentType.includes("text/calendar")) {
            let errMsg = "Could not create calendar file.";
            try {
                const errData = await res.json();
                if (errData?.error) errMsg = errData.error;
            } catch {
                // Keep default message on non-JSON error
            }
            throw new Error(errMsg);
        }

        // Pull the filename from Content-Disposition, then download the blob
        const blob = await res.blob();
        const disposition = res.headers.get("content-disposition") || "";
        const match = disposition.match(/filename="([^"]+)"/);
        const filename = match ? match[1] : "tripmate-trip.ics";

        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = filename;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);

        btn.textContent = "Downloaded!";
        setTimeout(() => {
            btn.textContent = oldText;
        }, 1600);
    } catch (err) {
        showError(err.message);
        btn.textContent = oldText;
    } finally {
        btn.disabled = false;
    }
}

/** Fetch per-day map routes for a message and toggle the drawer open/closed. */
async function toggleMapRoutes(rawMarkdown, panelEl, btn) {
    // Toggle visibility if already extracted for this message (0 extra LLM calls)
    if (panelEl.dataset.loaded === "true") {
        panelEl.classList.toggle("hidden");
        return;
    }

    const oldText = btn.textContent;
    btn.textContent = "Mapping stops...";
    btn.disabled = true;
    hideError();

    try {
        const res = await fetch("/api/export/maps", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                content: rawMarkdown,
                title: currentThreadTitle,
            }),
        });

        if (!res.ok) {
            throw new Error(`Map export failed (${res.status}).`);
        }

        const data = await res.json();
        if (!data.success || !data.routes?.days?.length) {
            throw new Error(data.error || "No map stops found in this itinerary.");
        }

        // Render one card per day: header, day route link, stop chips
        panelEl.innerHTML = "";
        for (const dayObj of data.routes.days) {
            const card = document.createElement("div");
            card.className = "map-day-card";

            const header = document.createElement("div");
            header.className = "map-day-header";

            const label = document.createElement("span");
            label.className = "map-day-title";
            label.textContent = dayObj.date
                ? `Day ${dayObj.day} (${dayObj.date})`
                : `Day ${dayObj.day}`;
            header.appendChild(label);

            if (dayObj.route_url) {
                const routeLink = document.createElement("a");
                routeLink.className = "map-route-link";
                routeLink.href = dayObj.route_url;
                routeLink.target = "_blank";
                routeLink.rel = "noopener noreferrer";
                routeLink.textContent = "Open Day Route ↗";
                header.appendChild(routeLink);
            }

            const chips = document.createElement("div");
            chips.className = "map-stop-chips";
            for (const stop of dayObj.stops) {
                const chip = document.createElement("a");
                chip.className = "map-stop-chip";
                chip.href = stop.maps_url;
                chip.target = "_blank";
                chip.rel = "noopener noreferrer";
                chip.title = `${stop.time} · ${stop.title}`;
                chip.textContent = `📍 ${stop.place}`;
                chips.appendChild(chip);
            }

            card.appendChild(header);
            card.appendChild(chips);
            panelEl.appendChild(card);
        }

        panelEl.dataset.loaded = "true";
        panelEl.classList.remove("hidden");
        scrollToBottom();
    } catch (err) {
        showError(err.message);
    } finally {
        btn.textContent = oldText;
        btn.disabled = false;
    }
}


// ===========================================================================
// Textarea Auto-Resize & Shortcuts
// ===========================================================================

/** Grow the textarea up to a max height as the user types. */
function autoResizeTextarea() {
    if (!userInputEl) return;
    userInputEl.style.height = "auto";
    userInputEl.style.height = Math.min(userInputEl.scrollHeight, 160) + "px";
}

if (userInputEl) {
    userInputEl.addEventListener("input", autoResizeTextarea);

    // Enter sends; Shift+Enter inserts a newline
    userInputEl.addEventListener("keydown", (event) => {
        if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault();
            sendMessage();
        }
    });
}
