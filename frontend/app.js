const state = {
  selectedDoc: null,
};

function escapeHtml(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatAnswerHtml(rawText) {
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
      html += `<li>${item.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")}</li>`;
    } else {
      if (inList) {
        html += "</ul>";
        inList = false;
      }
      if (trimmed) {
        html += `<p>${trimmed.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")}</p>`;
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
  try {
    const data = await fetchJson("/api/health");
    badge.className = "status-pill";
    badge.textContent = `${data.model} • ${data.documents_count} docs / ${data.chunks_count} chunks`;
  } catch (err) {
    badge.className = "status-pill status-error";
    badge.textContent = "Backend Offline";
  }
}

function setupTabs() {
  const buttons = document.querySelectorAll(".tab-btn");
  const panels = document.querySelectorAll(".tab-panel");

  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      buttons.forEach((b) => b.classList.toggle("active", b === btn));
      panels.forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
      if (target === "kb") loadDocuments();
      if (target === "evals") loadLatestEval();
    });
  });
}

async function runAsk() {
  const input = document.getElementById("questionInput");
  const topK = Number(document.getElementById("askTopK").value || 4);
  const askBtn = document.getElementById("askBtn");
  const errorBox = document.getElementById("qaError");
  const resultGrid = document.getElementById("qaResultGrid");

  const question = input.value.trim();
  if (question.length < 2) return;

  errorBox.classList.add("hidden");
  askBtn.disabled = true;
  askBtn.textContent = "Thinking...";

  try {
    const data = await fetchJson("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, top_k: topK }),
    });

    resultGrid.classList.remove("hidden");
    document.getElementById("abstentionBanner").classList.toggle("hidden", !data.abstained);

    document.getElementById("answerMeta").innerHTML = `
      <span class="badge">${escapeHtml(data.model)}</span>
      <span class="badge">${escapeHtml(data.retrieval_mode)}</span>
      <span class="badge">${data.latency_ms} ms</span>
    `;
    document.getElementById("answerBody").innerHTML = formatAnswerHtml(data.answer);

    const citationsWrap = document.getElementById("citationsWrap");
    if (data.citations && data.citations.length) {
      citationsWrap.innerHTML = data.citations
        .map((c) => `<span class="cite-pill">${escapeHtml(c.doc_id)} § ${escapeHtml(c.section)}</span>`)
        .join("");
    } else {
      citationsWrap.innerHTML = '<span class="muted">No citations (abstention response).</span>';
    }

    document.getElementById("evidenceCount").textContent = `${data.retrieved_chunks.length} chunks`;
    document.getElementById("evidenceList").innerHTML = data.retrieved_chunks
      .map(
        (chunk, idx) => `
        <div class="chunk-box">
          <div class="chunk-head">
            <span>#${idx + 1} ${escapeHtml(chunk.doc_id)} • ${escapeHtml(chunk.section)}</span>
            <span>Score ${chunk.score.toFixed(3)}</span>
          </div>
          <p class="chunk-text">${escapeHtml(chunk.text)}</p>
        </div>`
      )
      .join("");
  } catch (err) {
    errorBox.textContent = err.message;
    errorBox.classList.remove("hidden");
  } finally {
    askBtn.disabled = false;
    askBtn.textContent = "Ask Assistant";
  }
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
          <div class="doc-meta">${escapeHtml(doc.doc_id)} • ${doc.chunk_count} chunks • Sections: ${escapeHtml(doc.sections.join(", "))}</div>
        </div>`
      )
      .join("");

    listEl.querySelectorAll(".doc-item").forEach((el) => {
      el.addEventListener("click", () => inspectDocument(el.dataset.doc));
    });
  } catch (err) {
    listEl.innerHTML = `<p class="alert alert-error">${escapeHtml(err.message)}</p>`;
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
        <div class="chunk-box" style="margin-bottom:10px;">
          <div class="chunk-head">
            <span>${escapeHtml(c.chunk_id)} • ${escapeHtml(c.section)}</span>
            <span>${c.char_count} chars</span>
          </div>
          <p class="chunk-text">${escapeHtml(c.text)}</p>
        </div>`
      )
      .join("");
  } catch (err) {
    bodyEl.innerHTML = `<p class="alert alert-error">${escapeHtml(err.message)}</p>`;
  }
}

async function handleUpload(event) {
  event.preventDefault();
  const fileInput = document.getElementById("fileInput");
  const statusEl = document.getElementById("uploadStatus");
  const uploadBtn = document.getElementById("uploadBtn");
  if (!fileInput.files.length) return;

  const formData = new FormData();
  formData.append("file", fileInput.files[0]);

  uploadBtn.disabled = true;
  statusEl.textContent = "Uploading and rebuilding hybrid index...";
  try {
    const data = await fetchJson("/api/documents/upload", {
      method: "POST",
      body: formData,
    });
    statusEl.innerHTML = `<span class="badge badge-ok">Indexed ${escapeHtml(data.uploaded)} (${data.index.chunks} total chunks)</span>`;
    fileInput.value = "";
    await Promise.all([loadDocuments(), refreshHealth()]);
  } catch (err) {
    statusEl.innerHTML = `<span class="badge badge-fail">${escapeHtml(err.message)}</span>`;
  } finally {
    uploadBtn.disabled = false;
  }
}

function pct(val) {
  return val === null || val === undefined ? "—" : `${Math.round(val * 100)}%`;
}

function scoreOutOf5(val) {
  return val === null || val === undefined ? "—" : `${val.toFixed(2)} / 5`;
}

function renderEvalReport(report) {
  if (!report) return;
  const s = report.summary;
  const summaryGrid = document.getElementById("evalSummaryGrid");
  const tableCard = document.getElementById("evalTableCard");
  const tbody = document.getElementById("evalTableBody");

  summaryGrid.classList.remove("hidden");
  tableCard.classList.remove("hidden");
  document.getElementById("evalTimestamp").textContent = `Mode: ${s.mode} • ${s.duration_seconds}s`;

  const kpis = [
    { label: "Pass Rate", value: `${pct(s.pass_rate)} (${s.passed_cases}/${s.total_cases})` },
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

  tbody.innerHTML = report.results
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
  setupTabs();
  refreshHealth();

  document.getElementById("askBtn").addEventListener("click", runAsk);
  document.getElementById("questionInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      runAsk();
    }
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.getElementById("questionInput").value = chip.dataset.q;
      runAsk();
    });
  });

  document.getElementById("uploadForm").addEventListener("submit", handleUpload);
  document.getElementById("runEvalBtn").addEventListener("click", runEvals);
});
