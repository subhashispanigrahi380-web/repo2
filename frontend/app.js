const STORAGE_KEY = "carelens_chats_v1";
const LIVE_EVALS_KEY = "carelens_live_evals_v1";

function loadLiveEvalsLocal() {
  try {
    const raw = localStorage.getItem(LIVE_EVALS_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveLiveEvalsLocal(items) {
  try {
    localStorage.setItem(LIVE_EVALS_KEY, JSON.stringify(items.slice(0, 50)));
  } catch {
    // Ignore storage quota errors
  }
}

const initialChats = loadChats();
const state = {
  chats: initialChats,
  activeChatId: initialChats.length ? initialChats[0].id : null,
  liveEvals: loadLiveEvalsLocal(),
  liveStatusFilter: null,
  benchCategoryFilter: null,
  latestReport: null,
  selectedDoc: null,
  isSending: false,
};

function loadChats() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveChats() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state.chats.slice(0, 20)));
  } catch {
    // Ignore storage quota errors
  }
}

function escapeHtml(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatInlineMd(str) {
  return str
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*]+?)\*(?!\*)/g, "$1<em>$2</em>");
}

function formatMarkdownHtml(rawText) {
  const escaped = escapeHtml(rawText);
  const withCitations = escaped.replace(
    /\[Source:\s*([^\]]+)\]/g,
    '<span class="cite-pill">[Source: $1]</span>'
  );
  const lines = withCitations.split("\n");
  let html = "";
  let inList = false;

  for (const line of lines) {
    const trimmed = line.trim();
    if (/^[-*]\s+/.test(trimmed) || /^\d+\.\s+/.test(trimmed)) {
      if (!inList) {
        html += "<ul>";
        inList = true;
      }
      const item = trimmed.replace(/^([-*]|\d+\.)\s+/, "");
      html += `<li>${formatInlineMd(item)}</li>`;
    } else {
      if (inList) {
        html += "</ul>";
        inList = false;
      }
      if (/^#{1,3}\s+/.test(trimmed)) {
        const headingText = formatInlineMd(trimmed.replace(/^#{1,3}\s+/, ""));
        html += `<h4>${headingText}</h4>`;
      } else if (trimmed) {
        html += `<p>${formatInlineMd(trimmed)}</p>`;
      }
    }
  }
  if (inList) html += "</ul>";
  return html;
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

async function refreshHealth() {
  const badge = document.getElementById("healthBadge");
  const badgeText = badge.querySelector(".health-text");
  const topModel = document.getElementById("topbarModel");
  const topDocs = document.getElementById("topbarDocs");
  const mobileTag = document.getElementById("mobileModelTag");

  try {
    const data = await fetchJson("/api/health");
    badge.className = "health-status";
    if (badgeText) {
      badgeText.textContent = `Online • ${data.documents_count} docs / ${data.chunks_count} chunks`;
    }
    topModel.textContent = data.model;
    topDocs.textContent = `${data.documents_count} docs • ${data.chunks_count} chunks`;
    mobileTag.textContent = data.model;
  } catch {
    badge.className = "health-status offline";
    if (badgeText) badgeText.textContent = "Backend Offline";
  }
}

function closeMobileSidebar() {
  document.getElementById("sidebar").classList.remove("open");
  document.getElementById("sidebarBackdrop")?.classList.add("hidden");
}

function switchView(viewName) {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewName);
  });
  document.querySelectorAll(".view-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `view-${viewName}`);
  });
  closeMobileSidebar();

  if (viewName === "kb") loadDocuments();
  if (viewName === "evals") {
    loadLiveEvals();
    loadLatestEval();
  }
}

function getActiveChat() {
  return state.chats.find((c) => c.id === state.activeChatId) || null;
}

function createChat(firstTitle) {
  const chat = {
    id: `chat_${Date.now()}`,
    title: firstTitle.slice(0, 42),
    messages: [],
  };
  state.chats.unshift(chat);
  state.activeChatId = chat.id;
  saveChats();
  renderHistory();
  return chat;
}

function renderHistory() {
  const list = document.getElementById("chatHistoryList");
  if (!state.chats.length) {
    list.innerHTML = '<p class="muted" style="padding:4px 8px;">No chats yet</p>';
    return;
  }
  list.innerHTML = state.chats
    .map(
      (chat) => `
      <button class="history-item ${chat.id === state.activeChatId ? "active" : ""}" data-chat-id="${escapeHtml(chat.id)}">
        ${escapeHtml(chat.title)}
      </button>`
    )
    .join("");

  list.querySelectorAll(".history-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeChatId = btn.dataset.chatId;
      switchView("chat");
      renderHistory();
      renderActiveChat();
    });
  });
}

const ASSISTANT_AVATAR_SVG =
  '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M12 5v14M5 12h14"/></svg>';

function renderActiveChat() {
  const chat = getActiveChat();
  const welcome = document.getElementById("welcomeScreen");
  const container = document.getElementById("chatMessages");
  const scrollEl = document.getElementById("chatScroll");

  if (!chat || !chat.messages.length) {
    welcome.classList.remove("hidden");
    container.classList.add("hidden");
    container.innerHTML = "";
    return;
  }

  welcome.classList.add("hidden");
  container.classList.remove("hidden");

  container.innerHTML = chat.messages
    .map((msg, msgIdx) => {
      if (msg.role === "user") {
        return `
          <div class="msg-row user">
            <div class="user-bubble">${escapeHtml(msg.content)}</div>
          </div>`;
      }

      if (msg.pending) {
        return `
          <div class="msg-row assistant">
            <div class="assistant-avatar">${ASSISTANT_AVATAR_SVG}</div>
            <div class="assistant-content">
              <div class="typing-dots"><span></span><span></span><span></span></div>
            </div>
          </div>`;
      }

      const abstainHtml = msg.abstained
        ? '<div class="abstain-box">Abstention triggered: The knowledge base lacked sufficient evidence to answer safely.</div>'
        : "";

      const chunks = msg.retrieved_chunks || [];
      const evidenceHtml = chunks.length
        ? `
          <div class="msg-meta">
            <button class="evidence-toggle" type="button" data-drawer="drawer-${msgIdx}">
              Sources &amp; Evidence (${chunks.length})
            </button>
            <span class="mono-badge">${escapeHtml(msg.model || "")} • ${msg.latency_ms || 0} ms</span>
          </div>
          <div id="drawer-${msgIdx}" class="evidence-drawer hidden">
            ${chunks
              .map(
                (c, i) => `
              <div class="chunk-card">
                <div class="chunk-head">
                  <span>#${i + 1} ${escapeHtml(c.doc_id)} • ${escapeHtml(c.section)}</span>
                  <span class="chunk-score">Score ${Number(c.score).toFixed(3)}</span>
                </div>
                <p class="chunk-text">${escapeHtml(c.text)}</p>
              </div>`
              )
              .join("")}
          </div>`
        : "";

      return `
        <div class="msg-row assistant">
          <div class="assistant-avatar">${ASSISTANT_AVATAR_SVG}</div>
          <div class="assistant-content">
            ${abstainHtml}
            ${formatMarkdownHtml(msg.content)}
            ${evidenceHtml}
          </div>
        </div>`;
    })
    .join("");

  container.querySelectorAll(".evidence-toggle").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = document.getElementById(btn.dataset.drawer);
      if (target) target.classList.toggle("hidden");
    });
  });

  scrollEl.scrollTop = scrollEl.scrollHeight;
}

async function sendMessage(overrideText = null) {
  if (state.isSending) return;
  const input = document.getElementById("questionInput");
  const topK = Number(document.getElementById("askTopK").value || 4);
  const strictKb = document.getElementById("groundingMode")?.value === "strict";
  const askBtn = document.getElementById("askBtn");
  const errorBox = document.getElementById("qaError");

  const question = (overrideText !== null ? overrideText : input.value).trim();
  if (question.length < 2) return;

  errorBox.classList.add("hidden");
  if (overrideText === null) {
    input.value = "";
    autoResizeTextarea(input);
  }

  let chat = getActiveChat();
  if (!chat) {
    chat = createChat(question);
  }

  const history = chat.messages
    .filter((m) => !m.pending && m.content)
    .slice(-10)
    .map((m) => ({ role: m.role, content: m.content }));

  chat.messages.push({ role: "user", content: question });
  chat.messages.push({ role: "assistant", pending: true });
  renderActiveChat();

  state.isSending = true;
  askBtn.disabled = true;

  try {
    const data = await fetchJson("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, top_k: topK, strict_kb: strictKb, history }),
    });

    chat.messages.pop();
    chat.messages.push({
      role: "assistant",
      content: data.answer,
      abstained: data.abstained,
      retrieved_chunks: data.retrieved_chunks,
      model: data.model,
      latency_ms: data.latency_ms,
      live_eval: data.live_eval,
    });
    saveChats();
    renderActiveChat();

    if (data.live_eval) {
      state.liveEvals = [
        data.live_eval,
        ...state.liveEvals.filter((e) => e.id !== data.live_eval.id),
      ].slice(0, 50);
      saveLiveEvalsLocal(state.liveEvals);
      renderLiveEvals();
    }
  } catch (err) {
    chat.messages.pop();
    renderActiveChat();
    errorBox.textContent = err.message;
    errorBox.classList.remove("hidden");
  } finally {
    state.isSending = false;
    askBtn.disabled = false;
  }
}

function autoResizeTextarea(el) {
  el.style.height = "auto";
  el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
}

async function uploadFile(file) {
  const formData = new FormData();
  formData.append("file", file);
  const data = await fetchJson("/api/documents/upload", {
    method: "POST",
    body: formData,
  });
  await refreshHealth();
  return data;
}

async function loadDocuments() {
  const listEl = document.getElementById("docList");
  const totalsEl = document.getElementById("kbTotals");
  try {
    const data = await fetchJson("/api/documents");
    totalsEl.textContent = `${data.documents.length} files • ${data.total_chunks} chunks (${data.retrieval_mode})`;
    listEl.innerHTML = data.documents
      .map(
        (doc) => `
        <div class="doc-item ${state.selectedDoc === doc.doc_id ? "selected" : ""}" data-doc="${escapeHtml(doc.doc_id)}">
          <div class="doc-title">${escapeHtml(doc.title)}</div>
          <div class="doc-meta">${escapeHtml(doc.doc_id)} • ${doc.chunk_count} chunks • ${escapeHtml(doc.sections.join(", "))}</div>
        </div>`
      )
      .join("");

    listEl.querySelectorAll(".doc-item").forEach((el) => {
      el.addEventListener("click", () => inspectDocument(el.dataset.doc));
    });
  } catch (err) {
    listEl.innerHTML = `<div class="inline-error">${escapeHtml(err.message)}</div>`;
  }
}

async function inspectDocument(docId) {
  state.selectedDoc = docId;
  document.querySelectorAll(".doc-item").forEach((el) => {
    el.classList.toggle("selected", el.dataset.doc === docId);
  });
  const titleEl = document.getElementById("viewerTitle");
  const bodyEl = document.getElementById("viewerBody");
  titleEl.textContent = `Chunks: ${docId}`;
  bodyEl.innerHTML = '<p class="muted">Loading chunks...</p>';

  try {
    const data = await fetchJson(`/api/documents/${encodeURIComponent(docId)}`);
    bodyEl.innerHTML = data.chunks
      .map(
        (c) => `
        <div class="chunk-card" style="margin-bottom:10px;">
          <div class="chunk-head">
            <span>${escapeHtml(c.chunk_id)} • ${escapeHtml(c.section)}</span>
            <span>${c.char_count} chars</span>
          </div>
          <p class="chunk-text">${escapeHtml(c.text)}</p>
        </div>`
      )
      .join("");
  } catch (err) {
    bodyEl.innerHTML = `<div class="inline-error">${escapeHtml(err.message)}</div>`;
  }
}

function pct(val) {
  return val === null || val === undefined ? "—" : `${Math.round(val * 100)}%`;
}

function scoreOutOf5(val) {
  return val === null || val === undefined ? "—" : `${val.toFixed(2)} / 5`;
}

function computeNumericStats(values) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const n = sorted.length;
  const mean = sorted.reduce((a, b) => a + b, 0) / n;
  const mid = Math.floor(n / 2);
  const p50 = n % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
  const p95Idx = Math.min(n - 1, Math.max(0, Math.ceil(0.95 * n) - 1));
  return { min: sorted[0], p50, mean, p95: sorted[p95Idx], max: sorted[n - 1] };
}

function renderEvalReport(report) {
  if (!report) return;
  state.latestReport = report;
  const s = report.summary;
  const summaryGrid = document.getElementById("evalSummaryGrid");
  const tableCard = document.getElementById("evalTableCard");
  const tbody = document.getElementById("evalTableBody");
  const catChart = document.getElementById("benchCategoryChart");
  const originEl = document.getElementById("evalDataOrigin");
  const resetBtn = document.getElementById("benchFilterResetBtn");

  summaryGrid.classList.remove("hidden");
  tableCard.classList.remove("hidden");
  document.getElementById("evalTimestamp").textContent = `Mode: ${s.mode} • ${s.duration_seconds}s`;
  if (originEl) {
    originEl.textContent = s.data_origin || `Curated Benchmark (${s.mode})`;
  }

  const failedCases = s.failed_cases ?? (s.total_cases - s.passed_cases);
  const failRate = s.failure_rate ?? (s.total_cases ? failedCases / s.total_cases : 0);

  const kpis = [
    { label: "Pass Rate", value: `${pct(s.pass_rate)} (${s.passed_cases}/${s.total_cases})` },
    { label: "Failure Rate", value: `${pct(failRate)} (${failedCases}/${s.total_cases})` },
    { label: "Retrieval Hit@K", value: pct(s.hit_at_k) },
    { label: "Retrieval MRR", value: s.mrr !== null && s.mrr !== undefined ? s.mrr.toFixed(3) : "—" },
    { label: "Answer Fact Recall", value: pct(s.answer_fact_recall) },
    { label: "Abstention Accuracy", value: pct(s.abstention_accuracy) },
    { label: "Judge Faithfulness", value: scoreOutOf5(s.avg_faithfulness) },
  ];

  summaryGrid.innerHTML = kpis
    .map(
      (k) => `
      <div class="kpi-card">
        <div class="kpi-label">${escapeHtml(k.label)}</div>
        <div class="kpi-value">${escapeHtml(k.value)}</div>
      </div>`
    )
    .join("");

  // Dynamic category breakdown computed from report.results
  const catGroups = new Map();
  for (const r of report.results || []) {
    const cat = r.category || "General";
    if (!catGroups.has(cat)) catGroups.set(cat, []);
    catGroups.get(cat).push(r);
  }
  const catEntries = Array.from(catGroups.entries()).map(([cat, rows]) => {
    const passCount = rows.filter((x) => x.passed).length;
    const recalls = rows
      .map((x) => x.answer_fact_recall ?? x.context_fact_recall)
      .filter((v) => v !== null && v !== undefined);
    const avgRec = recalls.length ? recalls.reduce((a, b) => a + b, 0) / recalls.length : null;
    return { cat, total: rows.length, passed: passCount, passRate: passCount / rows.length, avgRec };
  });

  if (catChart) {
    catChart.innerHTML = catEntries
      .map(
        (c) => `
        <button class="cat-bar-card ${state.benchCategoryFilter === c.cat ? "active" : ""}" type="button" data-cat="${escapeHtml(c.cat)}">
          <div class="cat-bar-top">
            <span>${escapeHtml(c.cat)}</span>
            <span>${c.passed}/${c.total}</span>
          </div>
          <div class="dist-track">
            <div class="dist-fill ${c.passRate === 1 ? "accent" : "warn"}" style="width:${Math.round(c.passRate * 100)}%"></div>
          </div>
          <div class="cat-bar-sub">Pass ${pct(c.passRate)}${c.avgRec !== null ? ` • Recall ${pct(c.avgRec)}` : ""}</div>
        </button>`
      )
      .join("");

    catChart.querySelectorAll(".cat-bar-card").forEach((btn) => {
      btn.addEventListener("click", () => {
        const chosen = btn.dataset.cat;
        state.benchCategoryFilter = state.benchCategoryFilter === chosen ? null : chosen;
        renderEvalReport(state.latestReport);
      });
    });
  }

  if (resetBtn) {
    resetBtn.classList.toggle("hidden", !state.benchCategoryFilter);
  }

  const visibleResults = state.benchCategoryFilter
    ? (report.results || []).filter((r) => (r.category || "General") === state.benchCategoryFilter)
    : report.results || [];

  tbody.innerHTML = visibleResults
    .map((r) => {
      const hitCell = r.should_abstain
        ? '<span class="badge badge-warn">Out-of-scope</span>'
        : r.retrieval_hit
          ? '<span class="badge badge-ok">Hit</span>'
          : '<span class="badge badge-fail">Miss</span>';

      const recallVal = r.answer_fact_recall ?? r.context_fact_recall;
      const judgeCell =
        r.faithfulness !== undefined && r.faithfulness !== null
          ? `${r.faithfulness} / ${r.relevance}`
          : "—";

      const statusBadge = r.passed
        ? '<span class="badge badge-ok">PASS</span>'
        : '<span class="badge badge-fail">FAIL</span>';

      const detailText = r.answer
        ? `<strong>Answer:</strong> ${escapeHtml(r.answer.slice(0, 340))}${r.answer.length > 340 ? "..." : ""}<br><strong>Judge:</strong> ${escapeHtml(r.judge_reason || "N/A")}`
        : `<strong>Retrieved:</strong> ${escapeHtml(r.retrieved_docs.join(", "))}`;

      return `
        <tr>
          <td><strong>${escapeHtml(r.id)}</strong></td>
          <td>${escapeHtml(r.category)}</td>
          <td>${escapeHtml(r.question)}</td>
          <td>${escapeHtml(r.expected_doc || "None (Abstain)")}</td>
          <td>${hitCell}</td>
          <td>${pct(recallVal)}</td>
          <td>${escapeHtml(judgeCell)}</td>
          <td>${statusBadge}</td>
        </tr>
        <tr class="detail-row">
          <td colspan="8">${detailText}</td>
        </tr>`;
    })
    .join("");
}

function renderLiveEvals() {
  const kpiGrid = document.getElementById("liveKpiGrid");
  const emptyEl = document.getElementById("liveEvalEmpty");
  const tableWrap = document.getElementById("liveEvalTableWrap");
  const tbody = document.getElementById("liveEvalTableBody");
  const chartsGrid = document.getElementById("liveChartsGrid");
  const latChart = document.getElementById("liveLatencyChart");
  const latStatsEl = document.getElementById("liveLatencyStats");
  const distChart = document.getElementById("liveDistributionChart");
  const resetBtn = document.getElementById("liveFilterResetBtn");
  if (!kpiGrid || !tbody) return;

  const items = state.liveEvals || [];
  if (!items.length) {
    kpiGrid.innerHTML = "";
    emptyEl.classList.remove("hidden");
    tableWrap.classList.add("hidden");
    chartsGrid?.classList.add("hidden");
    return;
  }

  emptyEl.classList.add("hidden");
  tableWrap.classList.remove("hidden");
  chartsGrid?.classList.remove("hidden");

  const n = items.length;
  const latStats = computeNumericStats(items.map((r) => Number(r.latency_ms || 0)));
  const avgScore = (items.reduce((s, r) => s + (r.top_score || 0), 0) / n).toFixed(3);
  const avgCov = items.reduce((s, r) => s + (r.query_coverage || 0), 0) / n;
  const avgGround = items.reduce((s, r) => s + (r.answer_grounding || 0), 0) / n;
  const citeRate = items.filter((r) => r.has_citation).length / n;
  const successRate = items.filter((r) => !r.error).length / n;

  const liveKpis = [
    { label: "Live Enquiries", value: String(n) },
    { label: "Success Rate", value: pct(successRate) },
    { label: "P50 / P95 Latency", value: `${Math.round(latStats.p50)} / ${Math.round(latStats.p95)} ms` },
    { label: "Avg Top Score", value: avgScore },
    { label: "Query Coverage", value: pct(avgCov) },
    { label: "Answer Grounding", value: pct(avgGround) },
    { label: "Citation Rate", value: pct(citeRate) },
  ];

  kpiGrid.innerHTML = liveKpis
    .map(
      (k) => `
      <div class="kpi-card">
        <div class="kpi-label">${escapeHtml(k.label)}</div>
        <div class="kpi-value">${escapeHtml(k.value)}</div>
      </div>`
    )
    .join("");

  // SVG latency bar chart (chronological order, up to 16 most recent enquiries)
  if (latChart && latStatsEl) {
    latStatsEl.textContent = `Min ${Math.round(latStats.min)} · Mean ${Math.round(latStats.mean)} · Max ${Math.round(latStats.max)} ms`;
    const recent = [...items].slice(0, 16).reverse();
    const maxLat = Math.max(...recent.map((r) => Number(r.latency_ms || 0)), 1);
    const barW = 100 / recent.length;
    const barsSvg = recent
      .map((r, idx) => {
        const val = Number(r.latency_ms || 0);
        const h = Math.max(6, Math.round((val / maxLat) * 86));
        const y = 96 - h;
        const x = idx * barW + barW * 0.16;
        const w = Math.max(2, barW * 0.68);
        const fill = r.status === "Grounded" ? "#0f766e" : r.status === "Abstained" ? "#d97706" : "#18181b";
        const tip = `${r.question.slice(0, 60)} — ${Math.round(val)} ms (${r.status})`;
        return `<rect x="${x.toFixed(2)}%" y="${y}" width="${w.toFixed(2)}%" height="${h}" rx="2" fill="${fill}"><title>${escapeHtml(tip)}</title></rect>`;
      })
      .join("");
    latChart.innerHTML = `
      <svg viewBox="0 0 400 104" preserveAspectRatio="none" style="width:100%;height:108px;display:block;">
        <line x1="0" y1="96" x2="400" y2="96" stroke="#e4e4e7" stroke-width="1" />
        ${barsSvg}
      </svg>`;
  }

  // Interactive Outcome & Top Source distribution bars
  if (distChart) {
    const statusCounts = new Map();
    const sourceCounts = new Map();
    for (const r of items) {
      const st = r.status || "Answered";
      statusCounts.set(st, (statusCounts.get(st) || 0) + 1);
      const src = r.top_source || "None";
      sourceCounts.set(src, (sourceCounts.get(src) || 0) + 1);
    }

    const statusRows = Array.from(statusCounts.entries())
      .map(([st, count]) => {
        const ratio = count / n;
        const cls = st === "Grounded" ? "accent" : st === "Abstained" ? "warn" : "";
        return `
          <div class="dist-row ${state.liveStatusFilter === st ? "active" : ""}" data-status="${escapeHtml(st)}">
            <div class="dist-meta"><span>Status: ${escapeHtml(st)}</span><span>${count} (${pct(ratio)})</span></div>
            <div class="dist-track"><div class="dist-fill ${cls}" style="width:${Math.round(ratio * 100)}%"></div></div>
          </div>`;
      })
      .join("");

    const topSources = Array.from(sourceCounts.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, 3)
      .map(([src, count]) => {
        const ratio = count / n;
        return `
          <div class="dist-row">
            <div class="dist-meta"><span>Top Source: ${escapeHtml(src)}</span><span>${count} (${pct(ratio)})</span></div>
            <div class="dist-track"><div class="dist-fill" style="width:${Math.round(ratio * 100)}%"></div></div>
          </div>`;
      })
      .join("");

    distChart.innerHTML = statusRows + topSources;
    distChart.querySelectorAll("[data-status]").forEach((row) => {
      row.addEventListener("click", () => {
        const st = row.dataset.status;
        state.liveStatusFilter = state.liveStatusFilter === st ? null : st;
        renderLiveEvals();
      });
    });
  }

  if (resetBtn) {
    resetBtn.classList.toggle("hidden", !state.liveStatusFilter);
  }

  const visibleItems = state.liveStatusFilter
    ? items.filter((r) => (r.status || "Answered") === state.liveStatusFilter)
    : items;

  tbody.innerHTML = visibleItems
    .map((r) => {
      const timeStr = r.timestamp ? new Date(r.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }) : "—";
      const badgeClass =
        r.status === "Grounded"
          ? "badge-ok"
          : r.status === "Abstained"
            ? "badge-warn"
            : "badge";
      return `
        <tr>
          <td>${escapeHtml(timeStr)}</td>
          <td>${escapeHtml(r.question)}</td>
          <td>${escapeHtml(r.mode || "—")}</td>
          <td>${escapeHtml(r.top_source || "—")}</td>
          <td>${Number(r.top_score || 0).toFixed(3)}</td>
          <td>${pct(r.query_coverage)}</td>
          <td>${pct(r.answer_grounding)}</td>
          <td>${Math.round(r.latency_ms || 0)} ms</td>
          <td><span class="badge ${badgeClass}">${escapeHtml(r.status || "Answered")}</span></td>
        </tr>`;
    })
    .join("");
}

async function loadLiveEvals() {
  try {
    const data = await fetchJson("/api/evals/live");
    const serverItems = data.enquiries || [];
    const mergedMap = new Map();
    for (const item of [...serverItems, ...state.liveEvals]) {
      if (item && item.id && !mergedMap.has(item.id)) {
        mergedMap.set(item.id, item);
      }
    }
    state.liveEvals = Array.from(mergedMap.values())
      .sort((a, b) => String(b.timestamp || "").localeCompare(String(a.timestamp || "")))
      .slice(0, 50);
    saveLiveEvalsLocal(state.liveEvals);
  } catch {
    // Keep locally persisted live evals if backend log unavailable
  }
  renderLiveEvals();
}

async function loadLatestEval() {
  try {
    const data = await fetchJson("/api/evals/latest");
    if (data.report) renderEvalReport(data.report);
  } catch {
    // Ignore if no previous report exists
  }
}

async function runEvals() {
  const mode = document.getElementById("evalMode").value;
  const topK = Number(document.getElementById("evalTopK").value || 4);
  const btn = document.getElementById("runEvalBtn");
  const loading = document.getElementById("evalLoading");
  const errBox = document.getElementById("evalError");

  errBox.classList.add("hidden");
  loading.classList.remove("hidden");
  btn.disabled = true;

  try {
    const data = await fetchJson("/api/evals/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode, top_k: topK }),
    });
    renderEvalReport(data.report);
  } catch (err) {
    errBox.textContent = err.message;
    errBox.classList.remove("hidden");
  } finally {
    loading.classList.add("hidden");
    btn.disabled = false;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  refreshHealth();
  renderHistory();
  renderActiveChat();

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  document.getElementById("newChatBtn").addEventListener("click", () => {
    state.activeChatId = null;
    switchView("chat");
    renderHistory();
    renderActiveChat();
    document.getElementById("questionInput").focus();
  });

  document.getElementById("openSidebarBtn").addEventListener("click", () => {
    document.getElementById("sidebar").classList.add("open");
    document.getElementById("sidebarBackdrop")?.classList.remove("hidden");
  });
  document.getElementById("closeSidebarBtn").addEventListener("click", closeMobileSidebar);
  document.getElementById("sidebarBackdrop")?.addEventListener("click", closeMobileSidebar);

  const input = document.getElementById("questionInput");
  input.addEventListener("input", () => autoResizeTextarea(input));
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });
  document.getElementById("askBtn").addEventListener("click", () => sendMessage());

  document.querySelectorAll(".starter-card").forEach((card) => {
    card.addEventListener("click", () => sendMessage(card.dataset.q));
  });

  const quickInput = document.getElementById("quickUploadInput");
  document.getElementById("quickUploadBtn").addEventListener("click", () => quickInput.click());
  quickInput.addEventListener("change", async () => {
    if (!quickInput.files.length) return;
    const file = quickInput.files[0];
    const errorBox = document.getElementById("qaError");
    errorBox.classList.add("hidden");
    try {
      const res = await uploadFile(file);
      let chat = getActiveChat();
      if (!chat) chat = createChat(`Uploaded ${res.uploaded}`);
      chat.messages.push({
        role: "assistant",
        content: `Uploaded and indexed **${res.uploaded}** (${res.index.chunks} total chunks in knowledge base). Ask any question about it!`,
      });
      saveChats();
      renderActiveChat();
    } catch (err) {
      errorBox.textContent = err.message;
      errorBox.classList.remove("hidden");
    } finally {
      quickInput.value = "";
    }
  });

  document.getElementById("uploadForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = document.getElementById("fileInput");
    const statusEl = document.getElementById("uploadStatus");
    const uploadBtn = document.getElementById("uploadBtn");
    if (!fileInput.files.length) return;

    uploadBtn.disabled = true;
    statusEl.textContent = "Uploading and indexing...";
    try {
      const data = await uploadFile(fileInput.files[0]);
      statusEl.innerHTML = `<span class="badge badge-ok">Indexed ${escapeHtml(data.uploaded)} (${data.index.chunks} total chunks)</span>`;
      fileInput.value = "";
      await loadDocuments();
    } catch (err) {
      statusEl.innerHTML = `<span class="badge badge-fail">${escapeHtml(err.message)}</span>`;
    } finally {
      uploadBtn.disabled = false;
    }
  });

  document.getElementById("runEvalBtn").addEventListener("click", runEvals);
  document.getElementById("liveFilterResetBtn")?.addEventListener("click", () => {
    state.liveStatusFilter = null;
    renderLiveEvals();
  });
  document.getElementById("benchFilterResetBtn")?.addEventListener("click", () => {
    state.benchCategoryFilter = null;
    renderEvalReport(state.latestReport);
  });
  document.getElementById("clearLiveEvalsBtn").addEventListener("click", async () => {
    state.liveEvals = [];
    saveLiveEvalsLocal([]);
    renderLiveEvals();
    try {
      await fetchJson("/api/evals/live", { method: "DELETE" });
    } catch {
      // Ignore server clear errors
    }
  });
});
