/* Split-pane FinQA frontend: mode/company/report-type filters + Markdown/table + [n] citation linkage */

const state = {
  companies: [],
  businessModels: [],
  selectedCompanies: new Set(),
  reportType: "auto",
  citationFilter: "all",
  activeCitations: [],
  activeTurnEl: null,
  busy: false,
};

const els = {
  corpusBadge: document.getElementById("corpusBadge"),
  modelBadge: document.getElementById("modelBadge"),
  modelTagList: document.getElementById("modelTagList"),
  companyChipList: document.getElementById("companyChipList"),
  selectedCountHint: document.getElementById("selectedCountHint"),
  clearCompaniesBtn: document.getElementById("clearCompaniesBtn"),
  reportTypeGroup: document.getElementById("reportTypeGroup"),
  llmModelSelect: document.getElementById("llmModelSelect"),
  enableThinkingToggle: document.getElementById("enableThinkingToggle"),
  topKSelect: document.getElementById("topKSelect"),
  perCompanyKSelect: document.getElementById("perCompanyKSelect"),
  useRerankToggle: document.getElementById("useRerankToggle"),
  rerankLabel: document.getElementById("rerankLabel"),
  chatStream: document.getElementById("chatStream"),
  welcomeBox: document.getElementById("welcomeBox"),
  qaForm: document.getElementById("qaForm"),
  questionInput: document.getElementById("questionInput"),
  sendBtn: document.getElementById("sendBtn"),
  citationsSummary: document.getElementById("citationsSummary"),
  citationFilterGroup: document.getElementById("citationFilterGroup"),
  citationsList: document.getElementById("citationsList"),
};

function escapeHtml(raw) {
  return String(raw)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderInlineMarkdown(text, enableCitationButtons) {
  let html = escapeHtml(text);
  // Bold **...**
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  // Inline code `...`
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
  // Inline citation pills [1] or [1, 2]
  if (enableCitationButtons) {
    html = html.replace(/\[(\d+(?:\s*[,，、]\s*\d+)*)\]/g, (_, group) => {
      const nums = group.split(/[,，、\s]+/).filter((n) => /^\d+$/.test(n));
      return nums
        .map(
          (n) =>
            `<button type="button" class="cite-ref" data-cite="${n}" title="点击定位到右侧出处 [${n}]">[${n}]</button>`
        )
        .join("");
    });
  }
  return html;
}

function isTableSeparatorLine(line) {
  const trimmed = line.trim();
  if (!trimmed.includes("|")) return false;
  const cells = trimmed
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((c) => c.trim());
  return cells.length >= 2 && cells.every((c) => /^:?-{2,}:?$/.test(c));
}

function splitTableRow(line) {
  // Handle escaped pipes \| inside cells cleanly.
  const placeholder = "\u0000PIPE\u0000";
  const safe = line.trim().replace(/\\\|/g, placeholder).replace(/^\|/, "").replace(/\|$/, "");
  return safe.split("|").map((cell) => cell.trim().replaceAll(placeholder, "|"));
}

function renderMarkdown(mdText, enableCitationButtons = true) {
  const lines = String(mdText || "").replace(/\r\n/g, "\n").split("\n");
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    // Horizontal rule
    if (/^-{3,}$/.test(trimmed)) {
      out.push("<hr />");
      i += 1;
      continue;
    }

    // Headings
    const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      const level = Math.min(4, Math.max(2, headingMatch[1].length));
      out.push(`<h${level}>${renderInlineMarkdown(headingMatch[2], enableCitationButtons)}</h${level}>`);
      i += 1;
      continue;
    }

    // Blockquote
    if (trimmed.startsWith(">")) {
      const quoteLines = [];
      while (i < lines.length && lines[i].trim().startsWith(">")) {
        quoteLines.push(lines[i].trim().replace(/^>\s?/, ""));
        i += 1;
      }
      out.push(
        `<blockquote>${quoteLines
          .map((l) => renderInlineMarkdown(l, enableCitationButtons))
          .join("<br />")}</blockquote>`
      );
      continue;
    }

    // GFM Table
    if (
      trimmed.includes("|") &&
      i + 1 < lines.length &&
      isTableSeparatorLine(lines[i + 1])
    ) {
      const headers = splitTableRow(lines[i]);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].trim().includes("|") && lines[i].trim() !== "") {
        bodyRows.push(splitTableRow(lines[i]));
        i += 1;
      }
      const thead =
        "<thead><tr>" +
        headers.map((h) => `<th>${renderInlineMarkdown(h, enableCitationButtons)}</th>`).join("") +
        "</tr></thead>";
      const tbody =
        "<tbody>" +
        bodyRows
          .map(
            (r) =>
              "<tr>" +
              headers
                .map((_, idx) => `<td>${renderInlineMarkdown(r[idx] ?? "", enableCitationButtons)}</td>`)
                .join("") +
              "</tr>"
          )
          .join("") +
        "</tbody>";
      out.push(`<div class="table-scroll"><table class="md-table">${thead}${tbody}</table></div>`);
      continue;
    }

    // Unordered list
    if (/^[-*•]\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^[-*•]\s+/, ""));
        i += 1;
      }
      out.push(
        `<ul>${items
          .map((item) => `<li>${renderInlineMarkdown(item, enableCitationButtons)}</li>`)
          .join("")}</ul>`
      );
      continue;
    }

    // Ordered list
    if (/^\d+\.\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^\d+\.\s+/, ""));
        i += 1;
      }
      out.push(
        `<ol>${items
          .map((item) => `<li>${renderInlineMarkdown(item, enableCitationButtons)}</li>`)
          .join("")}</ol>`
      );
      continue;
    }

    // Normal paragraph
    const paraLines = [];
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !/^(#{1,4}\s+|>|[-*•]\s+|\d+\.\s+|-{3,}$)/.test(lines[i].trim()) &&
      !(lines[i].trim().includes("|") && i + 1 < lines.length && isTableSeparatorLine(lines[i + 1]))
    ) {
      paraLines.push(lines[i].trim());
      i += 1;
    }
    out.push(`<p>${paraLines.map((l) => renderInlineMarkdown(l, enableCitationButtons)).join("<br />")}</p>`);
  }

  return out.join("");
}

function updateFilterChipsUI() {
  const count = state.selectedCompanies.size;
  els.selectedCountHint.textContent = count === 0 ? "(自动识别)" : `(已选 ${count} 家)`;

  els.companyChipList.querySelectorAll(".chip").forEach((btn) => {
    btn.classList.toggle("active", state.selectedCompanies.has(btn.dataset.company));
  });

  els.modelTagList.querySelectorAll(".chip-model").forEach((btn) => {
    const label = btn.dataset.model;
    const modelObj = state.businessModels.find((m) => m.label === label);
    if (!modelObj) return;
    const allSelected =
      modelObj.companies.length > 0 &&
      modelObj.companies.every((c) => state.selectedCompanies.has(c));
    btn.classList.toggle("active", allSelected);
  });
}

function renderFilters() {
  els.modelTagList.innerHTML = "";
  state.businessModels.forEach((m) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip chip-model";
    btn.dataset.model = m.label;
    btn.textContent = `${m.label} (${m.companies.length})`;
    btn.addEventListener("click", () => {
      const allSelected = m.companies.every((c) => state.selectedCompanies.has(c));
      if (allSelected) {
        m.companies.forEach((c) => state.selectedCompanies.delete(c));
      } else {
        m.companies.forEach((c) => state.selectedCompanies.add(c));
      }
      updateFilterChipsUI();
    });
    els.modelTagList.appendChild(btn);
  });

  els.companyChipList.innerHTML = "";
  state.companies.forEach((c) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip";
    btn.dataset.company = c.company;
    btn.title = `${c.ts_code} · ${c.business_model} · ${c.business_focus}`;
    btn.textContent = c.company;
    btn.addEventListener("click", () => {
      if (state.selectedCompanies.has(c.company)) {
        state.selectedCompanies.delete(c.company);
      } else {
        state.selectedCompanies.add(c.company);
      }
      updateFilterChipsUI();
    });
    els.companyChipList.appendChild(btn);
  });

  updateFilterChipsUI();
}

function renderCitations(citations, highlightIndex = null) {
  state.activeCitations = citations || [];
  const citedCount = state.activeCitations.filter((c) => c.cited).length;
  els.citationsSummary.textContent = `已引用 ${citedCount} 块 / 本次共召回 ${state.activeCitations.length} 块`;

  const visible =
    state.citationFilter === "cited"
      ? state.activeCitations.filter((c) => c.cited)
      : state.activeCitations;

  if (!visible.length) {
    els.citationsList.innerHTML = `
      <div class="empty-citations">
        <div class="empty-icon">§</div>
        <p>${state.activeCitations.length ? "当前筛选下无已引用片段" : "暂无召回片段"}</p>
        <span>${state.activeCitations.length ? "切换到「全部召回」可查看全部检索明细。" : "发起提问后在此处展示出处与表格。"}</span>
      </div>`;
    return;
  }

  els.citationsList.innerHTML = "";
  visible.forEach((c) => {
    const card = document.createElement("article");
    card.className = `citation-card ${c.cited ? "is-cited" : ""}`;
    card.id = `citation-card-${c.index}`;
    card.dataset.index = String(c.index);

    const periodClass = c.report_type === "annual" ? "tag-annual" : "tag-semiannual";
    const typeClass = c.chunk_type === "table" ? "tag-table" : "tag-text";
    const typeLabel = c.chunk_type === "table" ? "表格" : "正文";
    const pageLabel = c.page_start === c.page_end ? `第 ${c.page_start} 页` : `第 ${c.page_start}~${c.page_end} 页`;

    const rerankText =
      c.scores && c.scores.rerank_score !== null && c.scores.rerank_score !== undefined
        ? `<span>Rerank: ${c.scores.rerank_score.toFixed(4)}</span>`
        : "";

    card.innerHTML = `
      <div class="citation-top">
        <div class="citation-title-group">
          <span class="cite-num">[${c.index}]</span>
          <span class="cite-company">${escapeHtml(c.company)}</span>
          <span class="badge meta-pill">${escapeHtml(c.business_model)}</span>
          <span class="badge ${periodClass}">${escapeHtml(c.report_period)}</span>
          <span class="badge ${typeClass}">${typeLabel}</span>
        </div>
        <span class="badge ${c.cited ? "tag-cited" : "tag-recalled"}">${c.cited ? "已引用" : "已召回"}</span>
      </div>
      <div class="citation-location">
        ${escapeHtml(c.section)}${c.subsection ? " · " + escapeHtml(c.subsection) : ""} · <strong>${pageLabel}</strong>
      </div>
      <div class="citation-scores">
        <span>Vec: ${(c.scores?.vec_score ?? 0).toFixed(3)}</span>
        <span>BM25: ${(c.scores?.bm25_score ?? 0).toFixed(2)}</span>
        <span>RRF: ${(c.scores?.rrf_score ?? 0).toFixed(4)}</span>
        ${rerankText}
      </div>
      <div class="citation-content md-body">${renderMarkdown(c.content, false)}</div>
      <div class="citation-actions">
        <button type="button" class="link-btn toggle-expand-btn">展开完整片段</button>
      </div>
    `;

    const contentBox = card.querySelector(".citation-content");
    const expandBtn = card.querySelector(".toggle-expand-btn");
    expandBtn.addEventListener("click", () => {
      const expanded = contentBox.classList.toggle("expanded");
      expandBtn.textContent = expanded ? "收起片段" : "展开完整片段";
    });

    els.citationsList.appendChild(card);
  });

  if (highlightIndex !== null) {
    highlightCitation(highlightIndex);
  }
}

function highlightCitation(index) {
  let card = document.getElementById(`citation-card-${index}`);
  if (!card && state.citationFilter === "cited") {
    // Switch to all citations if user clicked a non-filtered index.
    state.citationFilter = "all";
    els.citationFilterGroup.querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.filter === "all");
    });
    renderCitations(state.activeCitations, null);
    card = document.getElementById(`citation-card-${index}`);
  }
  if (!card) return;

  els.citationsList.querySelectorAll(".citation-card.highlighted").forEach((el) => {
    el.classList.remove("highlighted");
  });
  card.classList.add("highlighted");
  card.scrollIntoView({ behavior: "smooth", block: "center" });

  // Highlight clicked pill in the active answer card
  if (state.activeTurnEl) {
    state.activeTurnEl.querySelectorAll(".cite-ref.active").forEach((el) => {
      el.classList.remove("active");
    });
    state.activeTurnEl.querySelectorAll(`.cite-ref[data-cite="${index}"]`).forEach((el) => {
      el.classList.add("active");
    });
  }
}

function modeLabel(mode) {
  if (mode === "single_company") return "单公司定向";
  if (mode === "multi_company") return "多公司均衡对比";
  return "全行业 10 家全景";
}

function reportTypeLabel(rt) {
  if (rt === "annual") return "仅年报 (2025)";
  if (rt === "semi_annual") return "仅半年报 (2026H1)";
  return "年报 + 半年报双期";
}

function bindTurnCitations(answerCard, citations) {
  answerCard.addEventListener("click", (evt) => {
    const btn = evt.target.closest(".cite-ref");
    if (state.activeTurnEl && state.activeTurnEl !== answerCard) {
      state.activeTurnEl.classList.remove("active-turn");
    }
    state.activeTurnEl = answerCard;
    answerCard.classList.add("active-turn");

    if (state.activeCitations !== citations) {
      renderCitations(citations);
    }
    if (btn) {
      const idx = Number(btn.dataset.cite);
      highlightCitation(idx);
    }
  });
}

async function submitQuestion(questionText) {
  const question = questionText.trim();
  if (!question || state.busy) return;

  state.busy = true;
  els.sendBtn.disabled = true;
  if (els.welcomeBox) {
    els.welcomeBox.style.display = "none";
  }

  const turnEl = document.createElement("div");
  turnEl.className = "turn-block";
  turnEl.innerHTML = `
    <div class="question-bubble">${escapeHtml(question)}</div>
    <div class="answer-card loading-card">
      <span class="spinner"></span>
      <span>正在执行向量 + BM25 混合检索并生成带出处回答${els.enableThinkingToggle.checked ? "（深度思考已开启，耗时稍长）" : ""}...</span>
    </div>
  `;
  els.chatStream.appendChild(turnEl);
  els.chatStream.scrollTop = els.chatStream.scrollHeight;

  const payload = {
    question,
    companies: state.selectedCompanies.size ? Array.from(state.selectedCompanies) : null,
    report_type: state.reportType,
    top_k: Number(els.topKSelect.value),
    per_company_k: Number(els.perCompanyKSelect.value),
    use_rerank: Boolean(els.useRerankToggle.checked && !els.useRerankToggle.disabled),
    enable_thinking: Boolean(els.enableThinkingToggle.checked),
    llm_model: els.llmModelSelect ? els.llmModelSelect.value : null,
  };

  try {
    const resp = await fetch("/api/qa", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || `HTTP ${resp.status}`);
    }

    const answerCard = document.createElement("div");
    answerCard.className = "answer-card active-turn";

    const periodPillClass =
      data.resolved_report_type === "annual"
        ? "meta-pill-blue"
        : data.resolved_report_type === "semi_annual"
        ? "meta-pill-amber"
        : "meta-pill-purple";

    const thinkingLabel = data.enable_thinking ? "深度思考 ON" : "快速直答";
    const usedModel = data.llm_model || (els.llmModelSelect ? els.llmModelSelect.value : "");
    const modelPillHtml = usedModel ? `<span class="meta-pill">${escapeHtml(usedModel)}</span>` : "";
    const usage = data.usage || {};
    const sec = ((data.latency_ms || 0) / 1000).toFixed(1);
    const usageText = `耗时 ${sec}s · Token: 输入 ${(usage.prompt_tokens || 0).toLocaleString()} / 输出 ${(usage.completion_tokens || 0).toLocaleString()} / 合计 ${(usage.total_tokens || 0).toLocaleString()}`;

    answerCard.innerHTML = `
      <div class="answer-meta">
        <div class="meta-badges">
          <span class="meta-pill meta-pill-emerald">${modeLabel(data.mode)}</span>
          <span class="meta-pill ${periodPillClass}">${reportTypeLabel(data.resolved_report_type)}</span>
          ${modelPillHtml}
          <span class="meta-pill">${thinkingLabel}</span>
        </div>
        <span class="usage-stats">${usageText}</span>
      </div>
      <div class="md-body">${renderMarkdown(data.answer, true)}</div>
    `;

    const loadingNode = turnEl.querySelector(".loading-card");
    loadingNode.replaceWith(answerCard);

    if (state.activeTurnEl) {
      state.activeTurnEl.classList.remove("active-turn");
    }
    state.activeTurnEl = answerCard;
    bindTurnCitations(answerCard, data.citations || []);
    renderCitations(data.citations || []);
    els.chatStream.scrollTop = els.chatStream.scrollHeight;
  } catch (err) {
    const loadingNode = turnEl.querySelector(".loading-card");
    const errDiv = document.createElement("div");
    errDiv.className = "error-box";
    errDiv.textContent = `提问失败：${err.message}`;
    loadingNode.replaceWith(errDiv);
  } finally {
    state.busy = false;
    els.sendBtn.disabled = false;
    els.questionInput.focus();
  }
}

async function init() {
  // Bind static UI controls
  els.clearCompaniesBtn.addEventListener("click", () => {
    state.selectedCompanies.clear();
    updateFilterChipsUI();
  });

  els.reportTypeGroup.addEventListener("click", (evt) => {
    const btn = evt.target.closest(".seg-btn");
    if (!btn) return;
    state.reportType = btn.dataset.value;
    els.reportTypeGroup.querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", b === btn);
    });
  });

  els.citationFilterGroup.addEventListener("click", (evt) => {
    const btn = evt.target.closest(".seg-btn");
    if (!btn) return;
    state.citationFilter = btn.dataset.filter;
    els.citationFilterGroup.querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", b === btn);
    });
    renderCitations(state.activeCitations);
  });

  els.chatStream.addEventListener("click", (evt) => {
    const sample = evt.target.closest(".sample-card");
    if (!sample) return;
    const q = sample.dataset.q;
    els.questionInput.value = "";
    submitQuestion(q);
  });

  els.qaForm.addEventListener("submit", (evt) => {
    evt.preventDefault();
    const q = els.questionInput.value;
    els.questionInput.value = "";
    submitQuestion(q);
  });

  els.questionInput.addEventListener("keydown", (evt) => {
    if (evt.key === "Enter" && !evt.shiftKey) {
      evt.preventDefault();
      els.qaForm.requestSubmit();
    }
  });

  // Load backend health & company metadata
  try {
    const [healthResp, compResp] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/companies"),
    ]);
    const health = await healthResp.json();
    const compData = await compResp.json();

    els.corpusBadge.textContent = `已入库：${health.indexed_companies} 家 · ${health.indexed_reports} 份财报 · ${Number(
      health.total_chunks || 0
    ).toLocaleString()} 切片`;
    const updateModelBadge = (modelId) => {
      els.modelBadge.textContent = `${modelId} · ${health.query_embedding_model} + BM25`;
    };
    if (els.llmModelSelect && Array.isArray(health.available_models) && health.available_models.length) {
      els.llmModelSelect.innerHTML = health.available_models
        .map(
          (m) =>
            `<option value="${escapeHtml(m.id)}" ${m.id === health.llm_model ? "selected" : ""}>${escapeHtml(
              m.label
            )}</option>`
        )
        .join("");
      els.llmModelSelect.addEventListener("change", () => {
        updateModelBadge(els.llmModelSelect.value);
      });
    }
    updateModelBadge(health.llm_model);

    els.enableThinkingToggle.checked = Boolean(health.llm_enable_thinking_default);
    if (health.rerank_enabled) {
      els.useRerankToggle.disabled = false;
      els.rerankLabel.classList.remove("toggle-muted");
    }

    state.companies = compData.companies || [];
    state.businessModels = compData.business_models || [];
    renderFilters();
  } catch (err) {
    els.corpusBadge.textContent = "服务状态加载失败";
  }
}

init();
