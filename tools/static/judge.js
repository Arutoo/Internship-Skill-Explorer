(function () {
  "use strict";
  const topbar = document.querySelector(".topbar");
  new ResizeObserver(() => {
    document.documentElement.style.setProperty("--topbar-h", topbar.offsetHeight + "px");
  }).observe(topbar);


  const clientId = "jdg-" + Math.random().toString(36).slice(2, 10) + "-" + Date.now();
  let saveSeq = 0;

  let queries = [];
  let judgments = {};
  let qIdx = 0;
  let pIdx = 0;
  const postingCache = new Map();

  const annotatorBadge = document.getElementById("annotatorBadge");
  const saveStatus = document.getElementById("saveStatus");
  const overallProgress = document.getElementById("overallProgress");
  const progressFill = document.getElementById("progressFill");
  const queryListEl = document.getElementById("queryList");
  const contentArea = document.getElementById("contentArea");
  const guidelinesPanel = document.getElementById("guidelinesPanel");
  const toggleGuidelinesBtn = document.getElementById("toggleGuidelinesBtn");
  const closeGuidelinesBtn = document.getElementById("closeGuidelinesBtn");
  const autoAdvanceChk = document.getElementById("autoAdvanceChk");
  autoAdvanceChk.addEventListener("change", () => autoAdvanceChk.blur());
  const toastEl = document.getElementById("toast");

  let toastTimer = null;
  function showToast(msg, warn) {
    toastEl.textContent = msg;
    toastEl.className = "toast show" + (warn ? " warn" : "");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toastEl.className = "toast";
    }, 2200);
  }

  function setSaveStatus(state, text) {
    saveStatus.className = "badge " + state;
    saveStatus.textContent = text;
  }

  function getJudgment(qid, pid) {
    const qMap = judgments[qid];
    if (!qMap || !(pid in qMap)) return null;
    return qMap[pid];
  }

  function countJudgedForQuery(q) {
    let n = 0;
    for (const pid of q.pool) {
      const v = getJudgment(q.id, pid);
      if (v === 0 || v === 1) n += 1;
    }
    return n;
  }

  function updateSidebar() {
    let totalPairs = 0;
    let totalDone = 0;
    queries.forEach((q) => {
      totalPairs += q.pool.length;
      totalDone += countJudgedForQuery(q);
    });
    overallProgress.textContent = `${totalDone} / ${totalPairs} pairs`;
    const pct = totalPairs ? (100 * totalDone) / totalPairs : 0;
    progressFill.style.width = `${pct}%`;

    queryListEl.innerHTML = "";
    queries.forEach((q, idx) => {
      const done = countJudgedForQuery(q);
      const complete = q.pool.length > 0 && done === q.pool.length;

      const item = document.createElement("div");
      item.className = "list-item" + (idx === qIdx ? " active" : "");
      item.addEventListener("click", () => selectQuery(idx));

      const left = document.createElement("div");
      const title = document.createElement("div");
      title.className = "list-item-title";
      title.textContent = q.id;
      const meta = document.createElement("div");
      meta.className = "list-item-meta";
      meta.textContent = q.text.length > 68 ? q.text.slice(0, 68) + "…" : q.text;
      left.appendChild(title);
      left.appendChild(meta);

      const dot = document.createElement("span");
      dot.className = "status-dot" + (complete ? " done" : "");
      dot.textContent = `${done}/${q.pool.length}`;

      item.appendChild(left);
      item.appendChild(dot);
      queryListEl.appendChild(item);
    });
  }

  async function fetchPosting(pid) {
    if (postingCache.has(pid)) return postingCache.get(pid);
    const resp = await fetch(`/api/judge/posting?id=${encodeURIComponent(pid)}`);
    if (!resp.ok) throw new Error("Failed to load posting " + pid);
    const data = await resp.json();
    postingCache.set(pid, data);
    return data;
  }

  async function renderCurrent() {
    updateSidebar();
    if (queries.length === 0) {
      contentArea.innerHTML =
        '<div class="empty-state">No relevance pool found yet. Run <code>scripts/build_pool.py</code> first.</div>';
      return;
    }

    const q = queries[qIdx];
    if (!q.pool || q.pool.length === 0) {
      contentArea.innerHTML = `<div class="empty-state">Query ${q.id} has no pooled postings.</div>`;
      return;
    }
    if (pIdx < 0) pIdx = 0;
    if (pIdx >= q.pool.length) pIdx = q.pool.length - 1;

    const pid = q.pool[pIdx];
    const currentVal = getJudgment(q.id, pid);

    let posting;
    try {
      posting = await fetchPosting(pid);
    } catch (err) {
      contentArea.innerHTML = `<div class="empty-state">Could not load posting ${pid}.</div>`;
      return;
    }

    contentArea.innerHTML = "";

    const qCard = document.createElement("div");
    qCard.className = "query-card";
    const qLbl = document.createElement("div");
    qLbl.className = "query-label";
    qLbl.textContent = `Student Interest · ${q.id} · Posting ${pIdx + 1} of ${q.pool.length}`;
    const qTxt = document.createElement("div");
    qTxt.className = "query-text";
    qTxt.textContent = q.text;
    qCard.appendChild(qLbl);
    qCard.appendChild(qTxt);
    contentArea.appendChild(qCard);

    const bar = document.createElement("div");
    bar.className = "judge-bar";

    const judgeGroup = document.createElement("div");
    judgeGroup.className = "action-group";

    const btnYes = document.createElement("button");
    btnYes.type = "button";
    btnYes.className = "btn-judge-yes" + (currentVal === 1 ? " active" : "");
    btnYes.innerHTML = '1 — Relevant <span class="kbd">1</span>';
    btnYes.addEventListener("click", () => judgeCurrent(1));

    const btnNo = document.createElement("button");
    btnNo.type = "button";
    btnNo.className = "btn-judge-no" + (currentVal === 0 ? " active" : "");
    btnNo.innerHTML = '0 — Not relevant <span class="kbd">0</span>';
    btnNo.addEventListener("click", () => judgeCurrent(0));

    judgeGroup.appendChild(btnYes);
    judgeGroup.appendChild(btnNo);

    const navGroup = document.createElement("div");
    navGroup.className = "action-group";

    const btnPrev = document.createElement("button");
    btnPrev.type = "button";
    btnPrev.innerHTML = '&larr; Prev <span class="kbd">&larr;</span>';
    btnPrev.disabled = qIdx === 0 && pIdx === 0;
    btnPrev.addEventListener("click", movePrev);

    const btnNext = document.createElement("button");
    btnNext.type = "button";
    btnNext.innerHTML = 'Next &rarr; <span class="kbd">&rarr;</span>';
    btnNext.disabled = qIdx === queries.length - 1 && pIdx === q.pool.length - 1;
    btnNext.addEventListener("click", moveNext);

    const prog = document.createElement("span");
    prog.className = "badge";
    prog.textContent = `${countJudgedForQuery(q)} / ${q.pool.length} judged in ${q.id}`;

    navGroup.appendChild(prog);
    navGroup.appendChild(btnPrev);
    navGroup.appendChild(btnNext);

    bar.appendChild(judgeGroup);
    bar.appendChild(navGroup);
    contentArea.appendChild(bar);

    const card = document.createElement("article");
    card.className = "posting-body-card";

    const title = document.createElement("h2");
    title.className = "posting-title";
    title.textContent = posting.title || "(untitled)";

    const sub = document.createElement("div");
    sub.className = "posting-sub";
    sub.textContent = `${posting.company || "Unknown company"} · ${posting.location || "No location"} · ID: ${posting.id}`;

    const body = document.createElement("div");
    body.className = "posting-body-text";
    body.textContent = posting.text || "";

    card.appendChild(title);
    card.appendChild(sub);
    card.appendChild(body);
    contentArea.appendChild(card);

    if (pIdx + 1 < q.pool.length) {
      fetchPosting(q.pool[pIdx + 1]).catch(() => {});
    }
  }

  let judging = false;

  async function judgeCurrent(val) {
    if (queries.length === 0 || judging) return;
    const q = queries[qIdx];
    const pid = q.pool[pIdx];
    if (!pid) return;

    if (!judgments[q.id]) judgments[q.id] = {};
    const before = judgments[q.id][pid];
    judgments[q.id][pid] = val;
    judging = true;
    const undoLocal = () => {
      if (before === undefined) delete judgments[q.id][pid];
      else judgments[q.id][pid] = before;
      renderCurrent();
    };
    const mySeq = ++saveSeq;

    setSaveStatus("saving", "Saving...");
    renderCurrent();

    try {
      const resp = await fetch("/api/judge/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query_id: q.id,
          posting_id: pid,
          relevant: val,
          seq: mySeq,
          client_id: clientId,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        setSaveStatus("error", "Save failed");
        showToast(data.error || "Failed to save judgment.", true);
        undoLocal();
        return;
      }
      if (mySeq === saveSeq) {
        setSaveStatus("saved", "Saved");
      }
      if (autoAdvanceChk.checked) {
        moveNext();
      }
    } catch (err) {
      setSaveStatus("error", "NOT SAVED");
      showToast("The labeling server is not responding. This judgment was not saved.", true);
      undoLocal();
    } finally {
      judging = false;
    }
  }

  function selectQuery(idx) {
    if (idx < 0 || idx >= queries.length) return;
    qIdx = idx;
    const q = queries[qIdx];
    const firstUnjudged = q.pool.findIndex((pid) => getJudgment(q.id, pid) === null);
    pIdx = firstUnjudged >= 0 ? firstUnjudged : 0;
    renderCurrent();
    window.scrollTo({ top: 0, behavior: "instant" });
  }

  function moveNext() {
    if (queries.length === 0) return;
    const q = queries[qIdx];
    if (pIdx + 1 < q.pool.length) {
      pIdx += 1;
      renderCurrent();
      window.scrollTo({ top: 0, behavior: "instant" });
    } else if (qIdx + 1 < queries.length) {
      qIdx += 1;
      pIdx = 0;
      renderCurrent();
      window.scrollTo({ top: 0, behavior: "instant" });
    }
  }

  function movePrev() {
    if (queries.length === 0) return;
    if (pIdx > 0) {
      pIdx -= 1;
      renderCurrent();
      window.scrollTo({ top: 0, behavior: "instant" });
    } else if (qIdx > 0) {
      qIdx -= 1;
      pIdx = Math.max(0, queries[qIdx].pool.length - 1);
      renderCurrent();
      window.scrollTo({ top: 0, behavior: "instant" });
    }
  }

  document.addEventListener("keydown", (ev) => {
    if (ev.target && (ev.target.tagName === "INPUT" || ev.target.tagName === "TEXTAREA")) return;
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;

    if (ev.key === "1") {
      ev.preventDefault();
      judgeCurrent(1);
    } else if (ev.key === "0") {
      ev.preventDefault();
      judgeCurrent(0);
    } else if (ev.key === "ArrowRight") {
      ev.preventDefault();
      moveNext();
    } else if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      movePrev();
    } else if (ev.key === "[") {
      ev.preventDefault();
      selectQuery(qIdx - 1);
    } else if (ev.key === "]") {
      ev.preventDefault();
      selectQuery(qIdx + 1);
    } else if (ev.key.toLowerCase() === "g") {
      ev.preventDefault();
      guidelinesPanel.classList.toggle("hidden");
    }
  });

  toggleGuidelinesBtn.addEventListener("click", () => guidelinesPanel.classList.toggle("hidden"));
  closeGuidelinesBtn.addEventListener("click", () => guidelinesPanel.classList.add("hidden"));

  async function init() {
    try {
      const resp = await fetch("/api/judge/init");
      if (!resp.ok) throw new Error("Init failed");
      const data = await resp.json();
      annotatorBadge.textContent = `annotator: ${data.annotator}`;
      queries = data.queries || [];
      judgments = data.judgments || {};

      let found = false;
      for (let i = 0; i < queries.length && !found; i++) {
        for (let j = 0; j < queries[i].pool.length; j++) {
          if (getJudgment(queries[i].id, queries[i].pool[j]) === null) {
            qIdx = i;
            pIdx = j;
            found = true;
            break;
          }
        }
      }
      await renderCurrent();
    } catch (err) {
      contentArea.innerHTML = '<div class="empty-state">Failed to connect to local labeling server.</div>';
    }
  }

  init();
})();
