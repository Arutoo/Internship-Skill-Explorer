(function () {
  "use strict";
  const topbar = document.querySelector(".topbar");
  new ResizeObserver(() => {
    document.documentElement.style.setProperty("--topbar-h", topbar.offsetHeight + "px");
  }).observe(topbar);


  const clientId = "ann-" + Math.random().toString(36).slice(2, 10) + "-" + Date.now();
  let saveSeq = 0;
  let unsaved = false;
  let pendingSave = Promise.resolve();
  let retryTimer = null;

  let postings = [];
  let currentIdx = 0;
  let currentPosting = null;
  let spans = [];
  let isDone = false;

  let selection = null;
  let isDragging = false;

  let focusedSpanIdx = null;

  const undoStacks = new Map();

  const annotatorBadge = document.getElementById("annotatorBadge");
  const saveStatus = document.getElementById("saveStatus");
  const progressText = document.getElementById("progressText");
  const progressFill = document.getElementById("progressFill");
  const postingListEl = document.getElementById("postingList");
  const contentArea = document.getElementById("contentArea");
  const prevBtn = document.getElementById("prevBtn");
  const nextBtn = document.getElementById("nextBtn");
  const doneBtn = document.getElementById("doneBtn");
  const guidelinesPanel = document.getElementById("guidelinesPanel");
  const toggleGuidelinesBtn = document.getElementById("toggleGuidelinesBtn");
  const closeGuidelinesBtn = document.getElementById("closeGuidelinesBtn");
  const toastEl = document.getElementById("toast");

  let toastTimer = null;
  function showToast(msg, warn) {
    toastEl.textContent = msg;
    toastEl.className = "toast show" + (warn ? " warn" : "");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toastEl.className = "toast";
    }, 2400);
  }

  function setSaveStatus(state, text) {
    saveStatus.className = "badge " + state;
    saveStatus.textContent = text;
  }

  function cloneSpans(list) {
    return list.map((s) => ({ start: s.start, end: s.end, label: s.label }));
  }

  function sortSpans(list) {
    return list.slice().sort((a, b) => a.start - b.start || a.end - b.end || a.label.localeCompare(b.label));
  }

  function pushUndo() {
    if (!currentPosting) return;
    const stack = undoStacks.get(currentPosting.id) || [];
    stack.push({ spans: cloneSpans(spans), done: isDone });
    if (stack.length > 200) stack.shift();
    undoStacks.set(currentPosting.id, stack);
  }

  function updateSidebar() {
    const doneCount = postings.filter((p) => p.done).length;
    progressText.textContent = `${doneCount} / ${postings.length} done`;
    const pct = postings.length ? (100 * doneCount) / postings.length : 0;
    progressFill.style.width = `${pct}%`;

    postingListEl.innerHTML = "";
    postings.forEach((p, idx) => {
      const item = document.createElement("div");
      item.className = "list-item" + (idx === currentIdx ? " active" : "");
      item.addEventListener("click", () => loadPosting(idx));

      const left = document.createElement("div");
      const title = document.createElement("div");
      title.className = "list-item-title";
      title.textContent = `${idx + 1}. ${p.title || "(untitled)"}`;
      const meta = document.createElement("div");
      meta.className = "list-item-meta";
      meta.textContent = `${p.company || "Unknown"} · ${p.word_count}w · ${p.span_count} spans`;
      left.appendChild(title);
      left.appendChild(meta);

      const dot = document.createElement("span");
      dot.className = "status-dot" + (p.done ? " done" : "");
      dot.textContent = p.done ? "Done" : "Todo";

      item.appendChild(left);
      item.appendChild(dot);
      postingListEl.appendChild(item);
    });

    prevBtn.disabled = currentIdx <= 0;
    nextBtn.disabled = currentIdx >= postings.length - 1;
    doneBtn.className = "btn-done" + (isDone ? " is-done" : "");
    doneBtn.textContent = isDone ? "Done ✓ (D)" : "Mark Done (D)";
  }

  function selectionRange() {
    if (!selection) return null;
    const lo = Math.min(selection.anchorTok, selection.focusTok);
    const hi = Math.max(selection.anchorTok, selection.focusTok);
    return { sentIdx: selection.sentIdx, lo, hi };
  }

  function addSpan(label) {
    if (!currentPosting) return;
    const rng = selectionRange();
    if (!rng) {
      showToast("Select one or more tokens first (click-drag or Shift+click).", true);
      return;
    }
    const sent = currentPosting.sentences.find((s) => s.index === rng.sentIdx);
    if (!sent) return;
    const start = sent.tokens[rng.lo].start;
    const end = sent.tokens[rng.hi].end;

    for (const s of spans) {
      if (s.label === label && start < s.end && s.start < end) {
        showToast(`Blocked: overlapping ${label} span is not allowed.`, true);
        return;
      }
    }

    pushUndo();
    spans = sortSpans([...spans, { start, end, label }]);
    focusedSpanIdx = spans.findIndex((s) => s.start === start && s.end === end && s.label === label);
    selection = null;
    renderPostingCanvas();
    autosave();
  }

  function deleteFocusedSpan() {
    if (focusedSpanIdx === null || focusedSpanIdx < 0 || focusedSpanIdx >= spans.length) {
      return;
    }
    pushUndo();
    spans = spans.filter((_, idx) => idx !== focusedSpanIdx);
    focusedSpanIdx = null;
    renderPostingCanvas();
    autosave();
  }

  function deleteSpanAt(idx) {
    if (idx < 0 || idx >= spans.length) return;
    pushUndo();
    spans = spans.filter((_, i) => i !== idx);
    if (focusedSpanIdx === idx) focusedSpanIdx = null;
    else if (focusedSpanIdx !== null && focusedSpanIdx > idx) focusedSpanIdx -= 1;
    renderPostingCanvas();
    autosave();
  }

  function undo() {
    if (!currentPosting) return;
    const stack = undoStacks.get(currentPosting.id);
    if (!stack || stack.length === 0) {
      showToast("Nothing to undo.");
      return;
    }
    const prev = stack.pop();
    spans = prev.spans;
    isDone = prev.done;
    focusedSpanIdx = null;
    selection = null;
    renderPostingCanvas();
    autosave();
    showToast("Undid last change.");
  }

  function toggleDone() {
    if (!currentPosting) return;
    pushUndo();
    isDone = !isDone;
    updateSidebar();
    autosave();
  }

  function autosave() {
    if (!currentPosting) return pendingSave;
    unsaved = true;
    clearTimeout(retryTimer);
    pendingSave = sendSave();
    return pendingSave;
  }

  function saveFailed(message) {
    setSaveStatus("error", "NOT SAVED - retrying");
    showToast(message + " Your labels are still on this page. Keep it open.", true);
    clearTimeout(retryTimer);
    retryTimer = setTimeout(autosave, 3000);
  }

  async function sendSave() {
    const pid = currentPosting.id;
    const mySeq = ++saveSeq;
    const payload = {
      posting_id: pid,
      done: isDone,
      spans: cloneSpans(spans),
      seq: mySeq,
      client_id: clientId,
    };

    const summary = postings.find((p) => p.id === pid);
    if (summary) {
      summary.done = isDone;
      summary.span_count = spans.length;
    }
    updateSidebar();
    setSaveStatus("saving", "Saving...");

    try {
      const resp = await fetch("/api/annotate/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) {
        if (mySeq === saveSeq) saveFailed(data.error || "Failed to save spans.");
        return;
      }
      if (mySeq === saveSeq) {
        unsaved = false;
        setSaveStatus("saved", "Saved");
      }
    } catch (err) {
      if (mySeq === saveSeq) saveFailed("The labeling server is not responding.");
    }
  }

  function renderPostingCanvas() {
    if (!currentPosting) return;
    const p = currentPosting;
    const rng = selectionRange();
    const focusedSpan = focusedSpanIdx !== null ? spans[focusedSpanIdx] : null;

    contentArea.innerHTML = "";

    const header = document.createElement("div");
    header.className = "posting-header";
    const h1 = document.createElement("h1");
    h1.className = "posting-title";
    h1.textContent = p.title || "(untitled)";
    const sub = document.createElement("div");
    sub.className = "posting-sub";
    sub.textContent = `${p.company || "Unknown company"} · ${p.location || "No location"} · ID: ${p.id} · ${p.word_count} tokens · ${spans.length} spans`;
    header.appendChild(h1);
    header.appendChild(sub);
    contentArea.appendChild(header);

    const bar = document.createElement("div");
    bar.className = "action-bar";

    const leftGroup = document.createElement("div");
    leftGroup.className = "action-group";
    const btnKnow = document.createElement("button");
    btnKnow.type = "button";
    btnKnow.className = "btn-know";
    btnKnow.innerHTML = 'Add KNOWLEDGE <span class="kbd">K</span>';
    btnKnow.addEventListener("click", () => addSpan("KNOWLEDGE"));

    const btnSkill = document.createElement("button");
    btnSkill.type = "button";
    btnSkill.className = "btn-skill";
    btnSkill.innerHTML = 'Add SKILL <span class="kbd">S</span>';
    btnSkill.addEventListener("click", () => addSpan("SKILL"));

    const btnDel = document.createElement("button");
    btnDel.type = "button";
    btnDel.className = "btn-danger";
    btnDel.disabled = focusedSpan === null;
    btnDel.innerHTML = 'Delete Span <span class="kbd">Del</span>';
    btnDel.addEventListener("click", deleteFocusedSpan);

    const btnUndo = document.createElement("button");
    btnUndo.type = "button";
    const stack = undoStacks.get(p.id);
    btnUndo.disabled = !stack || stack.length === 0;
    btnUndo.innerHTML = 'Undo <span class="kbd">Ctrl+Z</span>';
    btnUndo.addEventListener("click", undo);

    leftGroup.appendChild(btnKnow);
    leftGroup.appendChild(btnSkill);
    leftGroup.appendChild(btnDel);
    leftGroup.appendChild(btnUndo);

    const legend = document.createElement("div");
    legend.className = "legend";
    legend.innerHTML =
      '<span class="legend-swatch legend-know">KNOWLEDGE</span>' +
      '<span class="legend-swatch legend-skill">SKILL</span>' +
      '<span class="legend-swatch legend-both">Nested (Both)</span>';

    bar.appendChild(leftGroup);
    bar.appendChild(legend);
    contentArea.appendChild(bar);

    const container = document.createElement("div");
    container.className = "sentences-container";

    p.sentences.forEach((sent) => {
      const row = document.createElement("div");
      row.className = "sentence-row" + (rng && rng.sentIdx === sent.index ? " has-selection" : "");

      const line = document.createElement("div");
      line.className = "sentence-line";

      const num = document.createElement("span");
      num.className = "sentence-num";
      num.textContent = String(sent.index + 1);

      const tokBox = document.createElement("div");
      tokBox.className = "sentence-tokens";

      const sentSpanIndices = [];
      spans.forEach((sp, idx) => {
        if (sp.start >= sent.start && sp.end <= sent.end) {
          sentSpanIndices.push(idx);
        }
      });

      let prevEnd = sent.start;
      sent.tokens.forEach((tok) => {
        if (tok.start > prevEnd) {
          const gap = document.createElement("span");
          gap.className = "tok-gap";
          gap.textContent = p.text.slice(prevEnd, tok.start);
          tokBox.appendChild(gap);
        }

        const el = document.createElement("span");
        el.className = "tok";
        el.textContent = tok.text;
        el.dataset.sentIdx = String(sent.index);
        el.dataset.tokIdx = String(tok.index);

        const covering = [];
        for (const sIdx of sentSpanIndices) {
          const sp = spans[sIdx];
          if (sp.start <= tok.start && tok.end <= sp.end) {
            covering.push(sIdx);
            if (sp.label === "SKILL") el.classList.add("has-skill");
            if (sp.label === "KNOWLEDGE") el.classList.add("has-know");
            if (focusedSpanIdx === sIdx) el.classList.add("span-focused");
          }
        }

        if (rng && rng.sentIdx === sent.index && tok.index >= rng.lo && tok.index <= rng.hi) {
          el.classList.add("is-selected");
        }

        el.addEventListener("mousedown", (ev) => {
          if (ev.button !== 0) return;
          ev.preventDefault();
          if (ev.shiftKey && selection && selection.sentIdx === sent.index) {
            selection.focusTok = tok.index;
            focusedSpanIdx = null;
            renderPostingCanvas();
            return;
          }
          if (ev.shiftKey && selection && selection.sentIdx !== sent.index) {
            showToast("Spans cannot cross sentence boundaries.", true);
            return;
          }
          isDragging = true;
          selection = { sentIdx: sent.index, anchorTok: tok.index, focusTok: tok.index };
          if (covering.length > 0) {
            covering.sort((a, b) => (spans[a].end - spans[a].start) - (spans[b].end - spans[b].start));
            const curPos = covering.indexOf(focusedSpanIdx);
            focusedSpanIdx = covering[(curPos + 1) % covering.length];
          } else {
            focusedSpanIdx = null;
          }
          updateSelectionClasses();
        });

        el.addEventListener("mouseenter", () => {
          if (!isDragging || !selection) return;
          if (selection.sentIdx !== sent.index) {
            return;
          }
          if (selection.focusTok !== tok.index) {
            selection.focusTok = tok.index;
            focusedSpanIdx = null;
            updateSelectionClasses();
          }
        });

        tokBox.appendChild(el);
        prevEnd = tok.end;
      });

      line.appendChild(num);
      line.appendChild(tokBox);
      row.appendChild(line);

      if (sentSpanIndices.length > 0) {
        const chipRow = document.createElement("div");
        chipRow.className = "sentence-spans";
        sentSpanIndices.forEach((sIdx) => {
          const sp = spans[sIdx];
          const chip = document.createElement("span");
          chip.className = `span-chip ${sp.label}` + (focusedSpanIdx === sIdx ? " focused" : "");
          chip.addEventListener("click", () => {
            focusedSpanIdx = sIdx;
            selection = null;
            renderPostingCanvas();
          });

          const tag = document.createElement("span");
          tag.className = "span-chip-tag";
          tag.textContent = sp.label === "KNOWLEDGE" ? "K" : "S";

          const txt = document.createElement("span");
          txt.textContent = p.text.slice(sp.start, sp.end);

          const del = document.createElement("button");
          del.type = "button";
          del.className = "span-chip-del";
          del.title = "Delete span";
          del.textContent = "×";
          del.addEventListener("click", (ev) => {
            ev.stopPropagation();
            deleteSpanAt(sIdx);
          });

          chip.appendChild(tag);
          chip.appendChild(txt);
          chip.appendChild(del);
          chipRow.appendChild(chip);
        });
        row.appendChild(chipRow);
      }

      container.appendChild(row);
    });

    contentArea.appendChild(container);
    updateSidebar();
  }

  function updateSelectionClasses() {
    const rng = selectionRange();
    const tokEls = contentArea.querySelectorAll(".tok");
    tokEls.forEach((el) => {
      const sIdx = Number(el.dataset.sentIdx);
      const tIdx = Number(el.dataset.tokIdx);
      const sel = rng && sIdx === rng.sentIdx && tIdx >= rng.lo && tIdx <= rng.hi;
      el.classList.toggle("is-selected", Boolean(sel));
    });
  }

  window.addEventListener("mouseup", () => {
    if (isDragging) {
      isDragging = false;
      renderPostingCanvas();
    }
  });

  async function loadPosting(idx) {
    if (idx < 0 || idx >= postings.length) return;
    await pendingSave;
    if (unsaved) await autosave();
    if (unsaved) return;
    currentIdx = idx;
    selection = null;
    focusedSpanIdx = null;
    const pid = postings[idx].id;
    try {
      const resp = await fetch(`/api/annotate/posting?id=${encodeURIComponent(pid)}`);
      if (!resp.ok) throw new Error("Failed to load posting");
      currentPosting = await resp.json();
      spans = sortSpans(currentPosting.spans || []);
      isDone = Boolean(currentPosting.done);
      renderPostingCanvas();
      window.scrollTo({ top: 0, behavior: "instant" });
    } catch (err) {
      showToast("Error loading posting.", true);
    }
  }

  window.addEventListener("beforeunload", (ev) => {
    if (unsaved) ev.preventDefault();
  });

  document.addEventListener("keydown", (ev) => {
    if (ev.target && (ev.target.tagName === "INPUT" || ev.target.tagName === "TEXTAREA")) return;

    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") {
      ev.preventDefault();
      undo();
      return;
    }
    if (ev.ctrlKey || ev.metaKey) return;

    if (ev.altKey && ev.key === "ArrowLeft") {
      ev.preventDefault();
      loadPosting(currentIdx - 1);
      return;
    }
    if (ev.altKey && ev.key === "ArrowRight") {
      ev.preventDefault();
      loadPosting(currentIdx + 1);
      return;
    }
    if (ev.altKey) return;

    const k = ev.key.toLowerCase();
    if (k === "k") {
      ev.preventDefault();
      addSpan("KNOWLEDGE");
    } else if (k === "s") {
      ev.preventDefault();
      addSpan("SKILL");
    } else if (ev.key === "Delete" || ev.key === "Backspace") {
      if (focusedSpanIdx !== null) {
        ev.preventDefault();
        deleteFocusedSpan();
      }
    } else if (k === "d") {
      ev.preventDefault();
      toggleDone();
    } else if (k === "g") {
      ev.preventDefault();
      guidelinesPanel.classList.toggle("hidden");
    } else if (ev.key === "Escape") {
      selection = null;
      focusedSpanIdx = null;
      renderPostingCanvas();
    } else if (ev.key === "[") {
      ev.preventDefault();
      loadPosting(currentIdx - 1);
    } else if (ev.key === "]") {
      ev.preventDefault();
      loadPosting(currentIdx + 1);
    }
  });

  prevBtn.addEventListener("click", () => loadPosting(currentIdx - 1));
  nextBtn.addEventListener("click", () => loadPosting(currentIdx + 1));
  doneBtn.addEventListener("click", toggleDone);
  toggleGuidelinesBtn.addEventListener("click", () => guidelinesPanel.classList.toggle("hidden"));
  closeGuidelinesBtn.addEventListener("click", () => guidelinesPanel.classList.add("hidden"));

  async function init() {
    try {
      const resp = await fetch("/api/annotate/init");
      if (!resp.ok) throw new Error("Init failed");
      const data = await resp.json();
      annotatorBadge.textContent = `annotator: ${data.annotator}`;
      postings = data.postings || [];
      if (postings.length === 0) {
        contentArea.innerHTML = '<div class="empty-state">No postings available to annotate.</div>';
        updateSidebar();
        return;
      }
      const firstTodo = postings.findIndex((p) => !p.done);
      await loadPosting(firstTodo >= 0 ? firstTodo : 0);
    } catch (err) {
      contentArea.innerHTML = '<div class="empty-state">Failed to connect to local labeling server.</div>';
    }
  }

  init();
})();
