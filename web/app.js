const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

let overviewData = null;
let testSamples = [];

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// ============================================================
// TABS
// ============================================================
$$(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    $$(".tab-btn").forEach((b) => b.classList.remove("active"));
    $$(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`#tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// ============================================================
// INIT OVERVIEW & DASHBOARD
// ============================================================
async function loadOverview() {
  const res = await fetch("/api/overview");
  overviewData = await res.json();

  $("#hw-pill").textContent = `Runtime: ${overviewData.gpu_name || overviewData.device}`;

  // Presets
  const presetBox = $("#preset-buttons");
  presetBox.innerHTML = "";
  overviewData.presets.forEach((p) => {
    const b = document.createElement("button");
    b.className = "preset-btn";
    b.textContent = p.label;
    b.addEventListener("click", () => {
      $("#qa-input").value = p.question;
      runAsk();
    });
    presetBox.appendChild(b);
  });

  renderDashboard(overviewData);
}

function renderDashboard(data) {
  const ds = data.dataset;
  const idx = data.index_meta;
  const exp = data.expanded_v2_metrics;
  const m3Row = exp.find((r) => r.System === "M3_RAG") || {};
  const cit = data.citation_summary;

  $("#kpi-grid").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">QA Dataset Size</div>
      <div class="kpi-value">${ds.total.toLocaleString()}</div>
      <div class="kpi-sub">${ds.splits.train} train / ${ds.splits.val} val / ${ds.splits.test} test (12.2x vs v1)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">GDPR Legal Corpus</div>
      <div class="kpi-value">${idx.num_chunks} chunks</div>
      <div class="kpi-sub">${idx.article_chunks} Articles + ${idx.recital_chunks} Recitals • Leakage: ${idx.leakage_check.status}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Best System (M3 RAG)</div>
      <div class="kpi-value">${m3Row.Token_F1 ?? "—"}% F1</div>
      <div class="kpi-sub">ROUGE-1: ${m3Row.ROUGE_1 ?? "—"}% • BERTScore: ${m3Row.BERTScore_F1 ?? "—"}%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Citation Top-3 Recall</div>
      <div class="kpi-value">${cit.automated_article_recall_on_83_article_refs.top3_exact_article_match_pct}%</div>
      <div class="kpi-sub">Coverage 100% • Manual Rank-1: ${cit.correct_provision_accuracy_pct}% (10/20)</div>
    </div>
  `;

  // Horizontal metric bars
  const metricKeys = [
    { key: "Token_F1", label: "Token F1 (%)", max: 40 },
    { key: "ROUGE_1", label: "ROUGE-1 (%)", max: 40 },
    { key: "ROUGE_2", label: "ROUGE-2 (%)", max: 15 },
    { key: "ROUGE_L", label: "ROUGE-L (%)", max: 30 },
    { key: "BERTScore_F1", label: "BERTScore F1 (%)", max: 100 },
  ];
  const m1 = exp.find((r) => r.System === "M1_From_Scratch") || {};
  const m2 = exp.find((r) => r.System === "M2_FineTuned") || {};
  const m3 = exp.find((r) => r.System === "M3_RAG") || {};

  $("#metrics-bars").innerHTML = metricKeys
    .map((m) => {
      const v1 = m1[m.key] ?? 0;
      const v2 = m2[m.key] ?? 0;
      const v3 = m3[m.key] ?? 0;
      return `
        <div>
          <div class="metric-group-title">${m.label}</div>
          <div class="bar-row"><span>M1</span><div class="bar-track"><div class="bar-fill bar-m1" style="width:${Math.min(100, (v1 / m.max) * 100)}%"></div></div><span class="bar-val">${v1.toFixed(2)}</span></div>
          <div class="bar-row"><span>M2</span><div class="bar-track"><div class="bar-fill bar-m2" style="width:${Math.min(100, (v2 / m.max) * 100)}%"></div></div><span class="bar-val">${v2.toFixed(2)}</span></div>
          <div class="bar-row"><span>M3</span><div class="bar-track"><div class="bar-fill bar-m3" style="width:${Math.min(100, (v3 / m.max) * 100)}%"></div></div><span class="bar-val">${v3.toFixed(2)}</span></div>
        </div>
      `;
    })
    .join("");

  // Expanded metrics table
  $("#expanded-metrics-table").innerHTML = `
    <thead><tr><th>System</th><th>EM</th><th>Token F1</th><th>ROUGE-1</th><th>ROUGE-2</th><th>ROUGE-L</th><th>BERTScore</th></tr></thead>
    <tbody>
      ${exp
        .map(
          (r) => `<tr>
            <td><strong>${esc(r.System)}</strong></td>
            <td>${r.Exact_Match.toFixed(2)}</td>
            <td><strong>${r.Token_F1.toFixed(2)}</strong></td>
            <td>${r.ROUGE_1.toFixed(2)}</td>
            <td>${r.ROUGE_2.toFixed(2)}</td>
            <td>${r.ROUGE_L.toFixed(2)}</td>
            <td><strong>${r.BERTScore_F1 != null ? r.BERTScore_F1.toFixed(2) : "N/A"}</strong></td>
          </tr>`
        )
        .join("")}
    </tbody>
  `;

  // Training summary table
  const t1 = data.training.M1;
  const t2 = data.training.M2;
  $("#training-summary-table").innerHTML = `
    <thead><tr><th>Model</th><th>Init</th><th>Best Ep</th><th>Best Val Loss</th><th>Steps</th><th>Time</th></tr></thead>
    <tbody>
      <tr><td><strong>M1</strong></td><td>Random</td><td>${t1.best_epoch}</td><td>${t1.best_val_loss.toFixed(4)}</td><td>${t1.optimizer_steps}</td><td>${t1.seconds}s</td></tr>
      <tr><td><strong>M2</strong></td><td>Pretrained</td><td>${t2.best_epoch}</td><td><strong>${t2.best_val_loss.toFixed(4)}</strong></td><td>${t2.optimizer_steps}</td><td>${t2.seconds}s</td></tr>
    </tbody>
  `;

  // v1 vs v2 comparison table
  $("#comparison-v1-v2-table").innerHTML = `
    <thead><tr><th>Dimension</th><th>baseline_v1 (Initial)</th><th>expanded_v2 (Current)</th></tr></thead>
    <tbody>
      <tr><td>Dataset Splits (Train / Val / Test)</td><td>66 / 8 / 8 (82 total)</td><td><strong>800 / 100 / 100 (1,000 total)</strong></td></tr>
      <tr><td>M3 Question Truncation</td><td>7 / 8 truncated (bug)</td><td><strong>0 / 100 truncated (fixed)</strong></td></tr>
      <tr><td>M2 vs M3 Token F1</td><td>M2 26.96% &gt; M3 25.66%</td><td><strong>M3 26.65% &gt; M2 22.62% (+4.03%)</strong></td></tr>
      <tr><td>BERTScore F1</td><td>N/A (skipped)</td><td><strong>M1 74.45% → M2 78.97% → M3 79.52%</strong></td></tr>
      <tr><td>Citation Correct Provision (Rank-1)</td><td>37.5% (3/8)</td><td><strong>50.0% (10/20 manual) • 72.3% Top-3</strong></td></tr>
    </tbody>
  `;

  // Citation stats
  const auto = cit.automated_article_recall_on_83_article_refs;
  $("#citation-metrics-box").innerHTML = `
    <div class="cit-stat-box"><div class="cit-stat-num">${cit.citation_coverage_pct}%</div><div class="cit-stat-lbl">Citation Coverage (100/100)</div></div>
    <div class="cit-stat-box"><div class="cit-stat-num">${cit.correct_provision_accuracy_pct}%</div><div class="cit-stat-lbl">Manual Rank-1 Correct Provision (10/20)</div></div>
    <div class="cit-stat-box"><div class="cit-stat-num">${auto.top3_exact_article_match_pct}%</div><div class="cit-stat-lbl">Automated Top-3 Exact Article (60/83)</div></div>
    <div class="cit-stat-box"><div class="cit-stat-num">${cit.provision_supports_answer_pct}%</div><div class="cit-stat-lbl">Provision Fully Supports Prose (0/20)</div></div>
  `;
}

// ============================================================
// TAB 1: LIVE QA
// ============================================================
function renderPassages(passages, container) {
  container.innerHTML = passages
    .map(
      (p) => `
      <div class="passage-item">
        <div class="passage-head">
          <span class="passage-cite">#${p.rank} • ${esc(p.citation)}${p.title && !p.citation.includes(p.title) ? " — " + esc(p.title) : ""}</span>
          <div class="passage-scores">
            <span class="score-chip">Score: ${p.score}</span>
            ${p.dense_score != null ? `<span class="score-chip">Cosine: ${p.dense_score}</span>` : ""}
            <span class="score-chip">Chunk #${p.chunk_id}</span>
          </div>
        </div>
        <p class="passage-text">${esc(p.text)}</p>
      </div>
    `
    )
    .join("");
}

async function runAsk() {
  const question = $("#qa-input").value.trim();
  if (question.length < 3) return;

  const btn = $("#qa-submit");
  btn.disabled = true;
  $("#qa-loading").classList.remove("hidden");

  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        retriever: $("#qa-retriever").value,
        top_k: parseInt($("#qa-topk").value, 10),
        run_m1: $("#chk-m1").checked,
        run_m2: $("#chk-m2").checked,
        run_m3: $("#chk-m3").checked,
      }),
    });
    const data = await res.json();

    $("#qa-results").classList.remove("hidden");

    if (data.m1) {
      $("#m1-answer").textContent = data.m1.answer || "(empty)";
      $("#m1-latency").textContent = `${data.m1.latency_ms} ms`;
    } else {
      $("#m1-answer").textContent = "Skipped.";
      $("#m1-latency").textContent = "—";
    }

    if (data.m2) {
      $("#m2-answer").textContent = data.m2.answer || "(empty)";
      $("#m2-latency").textContent = `${data.m2.latency_ms} ms`;
    } else {
      $("#m2-answer").textContent = "Skipped.";
      $("#m2-latency").textContent = "—";
    }

    if (data.m3) {
      $("#m3-answer").textContent = data.m3.answer || "(empty)";
      $("#m3-latency").textContent = `${data.m3.latency_ms} ms`;
      $("#m3-meta-line").textContent = `Question-first prompt • ${data.m3.input_tokens_used}/512 input tokens • ${data.retriever_mode.toUpperCase()} Top-${data.top_k}`;
      $("#m3-citations").innerHTML = data.m3.citations
        .map((c, idx) => `<span class="cit-badge ${idx === 0 ? "primary" : ""}">${idx === 0 ? "Primary: " : ""}${esc(c)}</span>`)
        .join("");
      $("#ev-topk").textContent = data.m3.passages.length;
      $("#trunc-badge").textContent = data.m3.question_truncated
        ? "Question Truncated: Yes"
        : "Question Truncated: No (0 tokens lost)";
      renderPassages(data.m3.passages, $("#m3-passages"));
    }
  } catch (err) {
    alert("Inference request failed: " + err);
  } finally {
    btn.disabled = false;
    $("#qa-loading").classList.add("hidden");
  }
}

$("#qa-submit").addEventListener("click", runAsk);
$("#qa-input").addEventListener("keydown", (e) => {
  if (e.ctrlKey && e.key === "Enter") runAsk();
});

// ============================================================
// TAB 3: TEST SET & ERROR EXPLORER
// ============================================================
async function loadTestSamples() {
  const res = await fetch("/api/test-samples");
  const data = await res.json();
  testSamples = data.samples || [];
  renderExplorerTable();
}

function renderExplorerTable() {
  const q = $("#exp-search").value.trim().toLowerCase();
  const src = $("#exp-source").value;
  const flt = $("#exp-filter").value;

  const filtered = testSamples.filter((s) => {
    if (src !== "all" && s.source !== src) return false;
    if (flt === "featured" && !s.featured_group) return false;
    if (flt === "m3_win" && s.delta_m3_m2 <= 0) return false;
    if (flt === "m3_loss" && s.delta_m3_m2 >= 0) return false;
    if (flt === "audited" && s.manual_correct_provision === "") return false;
    if (q) {
      const hay = `${s.id} ${s.question} ${s.primary_citation} ${s.featured_diagnosis || ""}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const tbody = $("#explorer-tbody");
  tbody.innerHTML = filtered
    .map((s) => {
      const deltaCls = s.delta_m3_m2 > 0 ? "delta-pos" : s.delta_m3_m2 < 0 ? "delta-neg" : "delta-zero";
      const deltaStr = `${s.delta_m3_m2 > 0 ? "+" : ""}${s.delta_m3_m2.toFixed(2)}`;
      const featTag = s.featured_group ? `<span class="tag tag-m3" style="margin-left:4px;">${esc(s.featured_group)}</span>` : "";
      return `
        <tr data-id="${esc(s.id)}">
          <td><strong>${esc(s.id)}</strong>${featTag}</td>
          <td>${esc(s.source)}</td>
          <td>${esc(s.question.slice(0, 110))}${s.question.length > 110 ? "…" : ""}</td>
          <td>${s.m1_f1.toFixed(1)}</td>
          <td>${s.m2_f1.toFixed(1)}</td>
          <td><strong>${s.m3_f1.toFixed(1)}</strong></td>
          <td class="${deltaCls}">${deltaStr}</td>
          <td>${esc(s.primary_citation.replace("Regulation (EU) 2016/679 (GDPR), ", ""))}</td>
        </tr>
      `;
    })
    .join("");

  $$("#explorer-tbody tr").forEach((tr) => {
    tr.addEventListener("click", () => {
      $$("#explorer-tbody tr").forEach((r) => r.classList.remove("selected-row"));
      tr.classList.add("selected-row");
      const sample = testSamples.find((x) => x.id === tr.dataset.id);
      if (sample) showSampleDetail(sample);
    });
  });
}

function showSampleDetail(s) {
  const card = $("#sample-detail-card");
  card.classList.remove("hidden");
  $("#detail-badges").innerHTML = `
    <span class="tag tag-m2">${esc(s.id)}</span>
    <span class="tag tag-m1">${esc(s.source)}</span>
    ${s.featured_diagnosis ? `<span class="tag tag-m3">${esc(s.featured_diagnosis)}</span>` : ""}
  `;
  $("#detail-question").textContent = s.question;
  $("#detail-ref-text").textContent = s.reference_answer;
  $("#detail-m1-score").textContent = `F1: ${s.m1_f1.toFixed(2)}% • ROUGE-L: ${s.m1_rougeL.toFixed(2)}%`;
  $("#detail-m2-score").textContent = `F1: ${s.m2_f1.toFixed(2)}% • ROUGE-L: ${s.m2_rougeL.toFixed(2)}%`;
  $("#detail-m3-score").textContent = `F1: ${s.m3_f1.toFixed(2)}% • ROUGE-L: ${s.m3_rougeL.toFixed(2)}%`;
  $("#detail-m1-pred").textContent = s.m1_pred;
  $("#detail-m2-pred").textContent = s.m2_pred;
  $("#detail-m3-pred").textContent = s.m3_pred;

  const auditEl = $("#detail-audit-note");
  if (s.manual_notes) {
    auditEl.classList.remove("hidden");
    auditEl.innerHTML = `<strong>Manual Citation Audit:</strong> Correct Provision = <strong>${esc(s.manual_correct_provision)}</strong> • Supports Answer = <strong>${esc(s.manual_supports_answer)}</strong> — ${esc(s.manual_notes)}`;
  } else {
    auditEl.classList.add("hidden");
  }

  renderPassages(s.retrieved_passages || [], $("#detail-passages"));
  card.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

$("#close-detail").addEventListener("click", () => $("#sample-detail-card").classList.add("hidden"));
$("#exp-search").addEventListener("input", renderExplorerTable);
$("#exp-source").addEventListener("change", renderExplorerTable);
$("#exp-filter").addEventListener("change", renderExplorerTable);

// ============================================================
// TAB 4: CORPUS SEARCH
// ============================================================
async function runCorpusSearch() {
  const query = $("#corpus-input").value.trim();
  if (query.length < 2) return;
  const btn = $("#corpus-submit");
  btn.disabled = true;
  try {
    const res = await fetch("/api/search-corpus", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        retriever: $("#corpus-retriever").value,
        top_k: parseInt($("#corpus-topk").value, 10),
      }),
    });
    const data = await res.json();
    $("#corpus-meta").textContent = `Returned ${data.results.length} GDPR chunks via ${data.retriever_mode.toUpperCase()} in ${data.latency_ms} ms.`;
    renderPassages(data.results, $("#corpus-results"));
  } catch (err) {
    alert("Search failed: " + err);
  } finally {
    btn.disabled = false;
  }
}

$("#corpus-submit").addEventListener("click", runCorpusSearch);
$("#corpus-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter") runCorpusSearch();
});

// Boot
loadOverview();
loadTestSamples();
