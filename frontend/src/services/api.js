let rawBase = import.meta.env.VITE_API_BASE_URL || "/api";
if (rawBase.startsWith("http") && !rawBase.replace(/\/+$/, "").endsWith("/api")) {
  rawBase = rawBase.replace(/\/+$/, "") + "/api";
}
const API_BASE = rawBase.replace(/\/+$/, "");

// Cache token in memory / localStorage
let authToken = localStorage.getItem("rag_jwt_token") || null;

export async function initSession() {
  try {
    const res = await fetch(`${API_BASE}/session`);
    if (!res.ok) throw new Error("Failed to initialize session");
    const data = await res.json();
    authToken = data.token;
    localStorage.setItem("rag_jwt_token", data.token);
    return data;
  } catch (err) {
    console.warn("Session init error:", err);
    return null;
  }
}

export function getAuthHeaders() {
  const headers = {};
  if (authToken) {
    headers["Authorization"] = `Bearer ${authToken}`;
  }
  return headers;
}

export async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    return await res.json();
  } catch (err) {
    return { status: "offline", error: err.message };
  }
}

export async function fetchDocuments() {
  try {
    const res = await fetch(`${API_BASE}/documents`, {
      headers: getAuthHeaders(),
    });
    if (!res.ok) throw new Error("Failed to fetch documents");
    return await res.json();
  } catch (err) {
    console.error("fetchDocuments error:", err);
    return { documents: [], total: 0 };
  }
}

export async function fetchSummary(docId, detail = "short") {
  try {
    const res = await fetch(`${API_BASE}/documents/${docId}/summary?detail=${detail}`, {
      headers: getAuthHeaders(),
    });
    if (res.status === 404) return null;
    if (!res.ok) throw new Error("Failed to fetch summary");
    return await res.json();
  } catch (err) {
    console.error("fetchSummary error:", err);
    throw err;
  }
}

export async function requestSummary(docId, detail = "short", force = false) {
  const res = await fetch(`${API_BASE}/documents/${docId}/summary`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...getAuthHeaders(),
    },
    body: JSON.stringify({ detail, force }),
  });

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || "Summary generation failed");
  }

  return await res.json();
}

export async function deleteDocument(docId) {
  try {
    const res = await fetch(`${API_BASE}/documents/${docId}`, {
      method: "DELETE",
      headers: getAuthHeaders(),
    });
    if (!res.ok) throw new Error("Failed to delete document");
    return await res.json();
  } catch (err) {
    console.error("deleteDocument error:", err);
    throw err;
  }
}

/**
 * CV Analyzer (Phase 5a): upload a CV PDF, get the structured report.
 * Returns the report JSON plus doc_id; the report is cached server-side.
 */
export async function analyzeCv(file) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE}/cv/analyze`, {
    method: "POST",
    headers: getAuthHeaders(),
    body: form,
  });

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || "CV analysis failed");
  }

  return await res.json();
}

export async function fetchCvAnalysis(docId) {
  try {
    const res = await fetch(`${API_BASE}/cv/analyze/${docId}`, {
      headers: getAuthHeaders(),
    });
    if (res.status === 404) return null;
    if (!res.ok) throw new Error("Failed to fetch CV analysis");
    return await res.json();
  } catch (err) {
    console.error("fetchCvAnalysis error:", err);
    throw err;
  }
}

/**
 * CV Analyzer (Phase 5b): match an analyzed CV against a job
 * description. Returns the match report JSON.
 */
export async function matchCvAgainstJob(docId, jobDescription) {
  const res = await fetch(`${API_BASE}/cv/analyze/${docId}/match`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...getAuthHeaders(),
    },
    body: JSON.stringify({ job_description: jobDescription }),
  });

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || "Job matching failed");
  }

  return await res.json();
}

/**
 * CV Analyzer (Phase 5c): rebuild the analyzed CV as a PDF.
 * Returns { blob, filename }. Falls back to the cached rebuild
 * (GET) when one already exists, so a repeat download does not
 * re-run the rebuild.
 */
export async function downloadRebuiltCv(docId) {
  const filenameFrom = (res) => {
    const header = res.headers.get("Content-Disposition") || "";
    const match = header.match(/filename="([^"]+)"/);
    return match ? match[1] : "CV-Rebuilt.pdf";
  };

  const cached = await fetch(`${API_BASE}/cv/analyze/${docId}/rebuild`, {
    headers: getAuthHeaders(),
  });
  if (cached.ok) {
    return { blob: await cached.blob(), filename: filenameFrom(cached) };
  }

  const res = await fetch(`${API_BASE}/cv/analyze/${docId}/rebuild`, {
    method: "POST",
    headers: getAuthHeaders(),
  });
  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || "CV rebuild failed");
  }
  return { blob: await res.blob(), filename: filenameFrom(res) };
}

/**
 * Web Research agent (Phase 3): stream live steps + final report via SSE.
 * Callbacks: onStep(stepText), onReport(report), onError(error).
 * Events from the backend: "step" | "report" | "done" | "error".
 */
export async function streamResearch(query, context, callbacks = {}) {
  const { onStep, onReport, onDone, onError } = callbacks;
  try {
    const response = await fetch(`${API_BASE}/research`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...getAuthHeaders(),
      },
      body: JSON.stringify({ query, context: context || null }),
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(errorData.detail || "Research request failed");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let currentEvent = null;
    let reportFired = false;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop();

      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        if (trimmed.startsWith("event:")) {
          currentEvent = trimmed.replace("event:", "").trim();
        } else if (trimmed.startsWith("data:")) {
          const rawData = trimmed.replace("data:", "").trim();
          try {
            const data = JSON.parse(rawData);
            if (currentEvent === "step" && onStep) onStep(data.step || "");
            else if (currentEvent === "report" && data.report) {
              reportFired = true;
              if (onReport) onReport(data.report);
            } else if (currentEvent === "error") {
              throw new Error(data.error || "Research failed");
            } else if (currentEvent === "done" && reportFired && onDone) onDone();
          } catch (e) {
            // A server "error" event must always reach onError. The old
            // code only rethrew when the message was exactly
            // "Research failed", but the server sends
            // "Research failed: <detail>", so real errors were swallowed
            // and the panel went idle with no report and no error.
            if (currentEvent === "error") throw e;
            console.error("Research SSE parse error:", e, rawData);
          }
        }
      }
    }
    if (!reportFired) {
      // The stream ended (or dropped) before any report arrived: say
      // so instead of silently returning to idle with no report.
      if (onError)
        onError(
          new Error(
            "The research stream ended before the report arrived. Please try again."
          )
        );
    }
  } catch (err) {
    console.error("streamResearch error:", err);
    if (onError) onError(err);
  }
}

/**
 * Unified main agent (Phase 4): one endpoint, the router picks the
 * specialist. Returns { answer, intent, steps, sources, verification,
 * total_time } — not streamed; the step timeline arrives with the answer.
 */
export async function agentChat(message, docId) {
  const res = await fetch(`${API_BASE}/agent/chat`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...getAuthHeaders(),
    },
    body: JSON.stringify({ message, doc_id: docId || null }),
  });

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || "Agent request failed");
  }

  return await res.json();
}

/**
 * Chat sessions (general chat + saved sessions): every agent-mode
 * conversation is a session with an id; reopening it restores the
 * history. Sessions persist in Postgres when DATABASE_URL is set.
 */
export async function listChatSessions() {
  const res = await fetch(`${API_BASE}/chat/sessions`, {
    headers: { ...getAuthHeaders() },
  });
  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || "Could not load chat sessions");
  }
  return await res.json();
}

export async function createChatSession() {
  const res = await fetch(`${API_BASE}/chat/sessions`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...getAuthHeaders(),
    },
    body: JSON.stringify({}),
  });
  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || "Could not create chat session");
  }
  return await res.json();
}

export async function getChatSession(sessionId) {
  const res = await fetch(`${API_BASE}/chat/sessions/${sessionId}`, {
    headers: { ...getAuthHeaders() },
  });
  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || "Chat session not found");
  }
  return await res.json();
}

export async function deleteChatSession(sessionId) {
  const res = await fetch(`${API_BASE}/chat/sessions/${sessionId}`, {
    method: "DELETE",
    headers: { ...getAuthHeaders() },
  });
  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || "Could not delete chat session");
  }
  return await res.json();
}

/**
 * Agent runs (History — multi-agent parallel sessions): every
 * research run, CV analysis/match/rebuild and
 * agent-chat answer is saved as a run. List them (optionally
 * filtered by agent), reopen one with its full saved result, or
 * delete it. Runs persist in Postgres when DATABASE_URL is set.
 */
export async function listRuns(agent = null) {
  const params = agent ? `?agent=${encodeURIComponent(agent)}` : "";
  const res = await fetch(`${API_BASE}/runs${params}`, {
    headers: { ...getAuthHeaders() },
  });
  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || "Could not load history");
  }
  return await res.json();
}

export async function fetchRun(runId) {
  const res = await fetch(`${API_BASE}/runs/${runId}`, {
    headers: { ...getAuthHeaders() },
  });
  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || "Run not found");
  }
  return await res.json();
}

export async function deleteRun(runId) {
  const res = await fetch(`${API_BASE}/runs/${runId}`, {
    method: "DELETE",
    headers: { ...getAuthHeaders() },
  });
  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || "Could not delete run");
  }
  return await res.json();
}

/**
 * Background jobs (multi-agent parallel sessions): poll a running
 * job — research — for live status, stage, progress and
 * steps; the full result arrives when it is done. A job id IS a run
 * id, so the same id reopens the saved run afterwards.
 */
export async function fetchJob(jobId) {
  const res = await fetch(`${API_BASE}/jobs/${jobId}`, {
    headers: { ...getAuthHeaders() },
  });
  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || "Job not found");
  }
  return await res.json();
}

/**
 * Start a research job in the background (202 + job id) instead of
 * streaming SSE. Poll fetchJob until done, then reopen the run.
 */
export async function startResearchJob(query, context = null) {
  const res = await fetch(`${API_BASE}/research`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...getAuthHeaders(),
    },
    body: JSON.stringify({ query, context, background: true }),
  });
  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || "Research job failed to start");
  }
  return await res.json();
}

/**
 * Send a message in a session, streaming SSE events:
 * intent -> step (agent progress: router -> specialist -> fact-check)
 * -> token (as the answer arrives) -> done. The server saves
 * the user message and the final assistant reply. Callbacks:
 * onIntent(intent), onStep(stepText, node), onToken(text),
 * onDone({answer, intent, cached}), onError(err). `cached` is true
 * when the answer came from the answer cache (zero LLM calls).
 * Mirrors streamResearch's parsing (same SSE shape, same error rules).
 */
export async function streamSessionMessage(sessionId, message, docId, callbacks = {}) {
  const { onIntent, onStep, onToken, onDone, onError } = callbacks;
  try {
    const response = await fetch(`${API_BASE}/chat/sessions/${sessionId}/message`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...getAuthHeaders(),
      },
      body: JSON.stringify({ message, doc_id: docId || null }),
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(errorData.detail || "Chat request failed");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let currentEvent = null;
    let doneFired = false;
    let fullAnswer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop();

      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        if (trimmed.startsWith("event:")) {
          currentEvent = trimmed.replace("event:", "").trim();
        } else if (trimmed.startsWith("data:")) {
          const rawData = trimmed.replace("data:", "").trim();
          try {
            const data = JSON.parse(rawData);
            if (currentEvent === "intent" && onIntent) onIntent(data.intent || "");
            else if (currentEvent === "step" && onStep) onStep(data.step || "", data.node || "");
            else if (currentEvent === "token" && onToken) {
              fullAnswer += data.text || "";
              onToken(data.text || "");
            } else if (currentEvent === "done") {
              doneFired = true;
              if (onDone) onDone({ answer: data.answer || fullAnswer, intent: data.intent || "", cached: !!data.cached });
            } else if (currentEvent === "error") {
              throw new Error(data.error || "Chat failed");
            }
          } catch (e) {
            if (currentEvent === "error") throw e;
            console.error("Session SSE parse error:", e, rawData);
          }
        }
      }
    }
    if (!doneFired) {
      if (onError)
        onError(
          new Error(
            "The chat stream ended before the answer arrived. Please try again."
          )
        );
    }
  } catch (err) {
    console.error("streamSessionMessage error:", err);
    if (onError) onError(err);
  }
}

/**
 * Batch website scraping (Scraper Agents section): paste many
 * URLs, scrape them all in one go — the tool's /start-scrape flow.
 * POST returns 202 + batch_id; poll fetchScraperBatch until done.
 */
export async function startScraperBatch(urls, workerCount) {
  const res = await fetch(`${API_BASE}/scraper/batch`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...getAuthHeaders(),
    },
    body: JSON.stringify({ urls, workerCount: workerCount ?? null }),
  });
  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || "Batch scrape failed to start");
  }
  return await res.json();
}

export async function fetchScraperBatch(batchId) {
  const res = await fetch(`${API_BASE}/scraper/batch/${batchId}`, {
    headers: getAuthHeaders(),
  });
  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || "Batch not found");
  }
  return await res.json();
}

/**
 * Download a finished batch's results as JSON, CSV or Excel.
 * Returns { blob, filename } — the caller triggers the download.
 */
export async function downloadScraperBatch(batchId, format) {
  const res = await fetch(
    `${API_BASE}/scraper/batch/${batchId}/export?format=${encodeURIComponent(format)}`,
    { headers: getAuthHeaders() }
  );
  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || "Export failed");
  }
  const header = res.headers.get("Content-Disposition") || "";
  const match = header.match(/filename="([^"]+)"/);
  const ext = format === "excel" ? "xlsx" : format;
  return { blob: await res.blob(), filename: match ? match[1] : `scrape-results.${ext}` };
}

/**
 * The scraper service's machine info (CPUs, memory) — the panel
 * sizes the worker-count input from it, like the tool's own UI.
 * Returns null when the service is unreachable.
 */
export async function fetchScraperSystemInfo() {
  try {
    const res = await fetch(`${API_BASE}/scraper/system-info`, {
      headers: getAuthHeaders(),
    });
    if (!res.ok) return null;
    return await res.json();
  } catch (err) {
    console.warn("fetchScraperSystemInfo error:", err);
    return null;
  }
}

/**
 * Website scraper (Add from URL): send a public website URL to the
 * backend, which asks Saad's scraper service (Node + Puppeteer) for
 * the site's name, description, emails and phones, then indexes the
 * result as a document. Returns the scrape response
 * { task_id, doc_id, filename, cached, status, url, details }.
 * When not cached, follows the same SSE progress stream as uploads.
 */
export async function scrapeWebsite(url, onProgressUpdate) {
  const res = await fetch(`${API_BASE}/documents/from-url`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...getAuthHeaders(),
    },
    body: JSON.stringify({ url }),
  });

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.detail || "Website scrape failed");
  }

  const scrapeResult = await res.json();

  if (scrapeResult.cached) {
    if (onProgressUpdate) {
      onProgressUpdate({
        progress: 100,
        status: "completed",
        message: scrapeResult.message || "Loaded instantly from ChromaDB cache.",
      });
    }
    return scrapeResult;
  }

  if (scrapeResult.task_id && onProgressUpdate) {
    await listenToProgress(scrapeResult.task_id, onProgressUpdate);
  }

  return scrapeResult;
}

export async function uploadDocument(file, onProgressUpdate) {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`${API_BASE}/upload`, {
    method: "POST",
    headers: getAuthHeaders(),
    body: formData,
  });

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.error?.detail || errorData.error || "Upload failed");
  }

  const uploadResult = await res.json();

  // If already cached, notify 100% immediately
  if (uploadResult.cached) {
    if (onProgressUpdate) {
      onProgressUpdate({
        progress: 100,
        status: "completed",
        message: uploadResult.message || "Loaded instantly from ChromaDB cache.",
      });
    }
    return uploadResult;
  }

  // Otherwise, subscribe to SSE progress endpoint
  if (uploadResult.task_id && onProgressUpdate) {
    await listenToProgress(uploadResult.task_id, onProgressUpdate);
  }

  return uploadResult;
}

function listenToProgress(taskId, onProgressUpdate) {
  return new Promise((resolve) => {
    let isFinished = false;
    const eventSource = new EventSource(`${API_BASE}/progress/${taskId}`);

    const finish = (result) => {
      if (isFinished) return;
      isFinished = true;
      try { eventSource.close(); } catch (_) {}
      resolve(result);
    };

    eventSource.addEventListener("progress", (event) => {
      try {
        const data = JSON.parse(event.data);
        onProgressUpdate(data);

        if (data.status === "completed" || data.status === "error") {
          finish(data);
        }
      } catch (err) {
        console.error("Failed to parse progress frame:", err);
      }
    });

    eventSource.onerror = async (err) => {
      console.warn("Progress SSE disconnected; switching to polling fallback:", err);
      try { eventSource.close(); } catch (_) {}

      // Poll until completed or 45 seconds timeout
      let attempts = 0;
      while (!isFinished && attempts < 45) {
        attempts++;
        await new Promise((r) => setTimeout(r, 1000));
        try {
          const res = await fetch(`${API_BASE}/progress/${taskId}/status`);
          if (res.ok) {
            const data = await res.json();
            onProgressUpdate(data);
            if (data.status === "completed" || data.status === "error" || data.progress >= 100) {
              finish(data);
              return;
            }
          }
        } catch (pollErr) {
          console.warn("Poll attempt failed:", pollErr);
        }
      }
      finish(null);
    };
  });
}

/**
 * Stream query tokens and sources from Gateway via SSE
 */
export async function streamQuery(query, docId, arg3, arg4, arg5, arg6, arg7) {
  let onToken, onSources, onDone, onError, onStatus;
  if (typeof arg3 === "function") {
    onToken = arg3;
    onSources = arg4;
    onDone = arg5;
    onError = arg6;
    onStatus = arg7;
  } else if (arg3 && typeof arg3 === "object") {
    onToken = arg3.onToken;
    onSources = arg3.onSources;
    onDone = arg3.onDone;
    onError = arg3.onError;
    onStatus = arg3.onStatus;
  }

  try {
    const response = await fetch(`${API_BASE}/query`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...getAuthHeaders(),
      },
      body: JSON.stringify({ query, doc_id: docId || null }),
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(errorText || "Query failed");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    // The gateway emits a "done" event AND the reader ends afterwards;
    // fire onDone at most once so callers (streaming state, voice
    // playback) don't run twice for one answer.
    let doneFired = false;
    const fireDone = (totalTime) => {
      if (doneFired) return;
      doneFired = true;
      if (onDone) onDone(totalTime);
    };

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop(); // Keep unfinished line in buffer

      let currentEvent = null;

      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed) continue;

        if (trimmed.startsWith("event:")) {
          currentEvent = trimmed.replace("event:", "").trim();
        } else if (trimmed.startsWith("data:")) {
          const rawData = trimmed.replace("data:", "").trim();
          try {
            const data = JSON.parse(rawData);

            if (currentEvent === "sources" && onSources) {
              onSources(data.sources, data.retrieval_time);
            } else if (currentEvent === "status" && onStatus) {
              // Server status update while the answer is being prepared.
              onStatus(data.message || "Preparing your answer…");
            } else if (currentEvent === "token" && onToken) {
              onToken(data.token);
            } else if (currentEvent === "done") {
              fireDone(data.total_time);
            }
          } catch (e) {
            console.error("JSON parse error on SSE data:", e, rawData);
          }
        }
      }
    }

    fireDone();
  } catch (err) {
    console.error("streamQuery error:", err);
    if (onError) onError(err);
  }
}
