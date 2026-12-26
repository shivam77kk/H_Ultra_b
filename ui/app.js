"use strict";

function el(tag, attrs, children) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined) continue;
      if (k === "class") node.className = v;
      else if (k === "text") node.textContent = String(v);
      else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, String(v));
    }
  }
  if (children) {
    for (const c of children) {
      if (c === null || c === undefined) continue;
      node.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
    }
  }
  return node;
}

function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function pill(text, kind) {
  return el("span", { class: `pill ${kind || "muted-pill"}`, text });
}

function setStatus(msg) {
  document.getElementById("status-line").textContent = msg;
}

function showError(msg) {
  const box = document.getElementById("error-banner");
  if (!msg) {
    box.classList.add("hidden");
    box.textContent = "";
    return;
  }
  box.textContent = msg;
  box.classList.remove("hidden");
}

function parseMarkdownTable(md) {
  const lines = md.split("\n").map((l) => l.trim()).filter((l) => l.startsWith("|"));
  if (lines.length < 2) return null;
  const splitRow = (line) => line.replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
  const headers = splitRow(lines[0]);
  const bodyLines = lines.slice(1).filter((l) => !/^\|[\s\-:|]+\|$/.test(l));
  const rows = bodyLines.map(splitRow);
  const table = el("table", { class: "data-tbl" });
  table.appendChild(el("thead", null, [el("tr", null, headers.map((h) => el("th", { text: h })))]));
  const tbody = el("tbody");
  for (const r of rows) {
    tbody.appendChild(el("tr", null, headers.map((_, i) => el("td", { text: r[i] ?? "" }))));
  }
  table.appendChild(tbody);
  return el("div", { class: "table-wrap" }, [table]);
}

async function loadHealth() {
  const strip = document.getElementById("health-strip");
  try {
    const r = await fetch("/api/health");
    const h = await r.json();
    clear(strip);
    strip.appendChild(pill(h.ml_ready ? `ML ${h.device} (${h.model_load_ms}ms)` : "ML fallback (BM25)", h.ml_ready ? "ok-pill" : "warn-pill"));
    strip.appendChild(pill(h.browser_enabled ? "Chromium ready" : "Browser off", h.browser_enabled ? "ok-pill" : "muted-pill"));
    const searchLbl = h.replay_mode ? "Replay mode" : h.has_api_key ? "Web API key" : h.has_local_corpus ? "Local corpus" : "Search: auto/no key";
    strip.appendChild(pill(searchLbl, h.has_api_key || h.has_local_corpus ? "ok-pill" : "warn-pill"));
  } catch (e) {
    clear(strip);
    strip.appendChild(pill("Offline", "err-pill"));
  }
}

function renderRecordings(rec) {
  const meta = document.getElementById("rec-meta");
  const stats = document.getElementById("rec-stats");
  const recent = document.getElementById("rec-recent");
  clear(stats);
  clear(recent);
  if (!rec || rec.events === 0) {
    meta.textContent = "0 recorded calls";
    recent.appendChild(el("p", { class: "empty", text: "No recordings under data/recordings/ yet. Run a query or practice run to record real telemetry." }));
    return;
  }
  meta.textContent = `${rec.sessions} session(s) · ${rec.events} call(s)`;
  for (const [ep, b] of Object.entries(rec.by_endpoint || {})) {
    stats.appendChild(el("div", { class: "stat-chip", text: `${ep}: n=${b.count} · med ${b.median_tokens} tok · max ${b.max_tokens} tok · ${b.median_ms}ms` }));
  }
  if (rec.recent && rec.recent.length) {
    const tbl = el("table", { class: "data-tbl" });
    tbl.appendChild(el("thead", null, [el("tr", null, ["Endpoint", "Status", "Tokens", "Bytes", "Time", "Query / URL"].map((h) => el("th", { text: h })))]));
    const tbody = el("tbody");
    for (const row of rec.recent.slice(0, 10)) {
      tbody.appendChild(el("tr", null, [
        el("td", { text: row.endpoint || "" }),
        el("td", { text: String(row.status_code ?? "") }),
        el("td", { text: String(row.tokens_out ?? 0) }),
        el("td", { text: String(row.bytes_out ?? 0) }),
        el("td", { text: `${row.elapsed_ms ?? 0}ms` }),
        el("td", { text: (row.query || row.url || "").slice(0, 90) }),
      ]));
    }
    tbl.appendChild(tbody);
    recent.appendChild(tbl);
  }
}

async function loadRecordings() {
  try {
    const r = await fetch("/api/recordings");
    renderRecordings(await r.json());
  } catch (e) {
    document.getElementById("rec-meta").textContent = "unavailable";
  }
}

function renderXray(data) {
  document.getElementById("results-root").classList.remove("hidden");

  const pg = data.page;
  const fullTok = pg ? pg.full_page_tokens : 0;
  const sliceTok = pg ? pg.selected_slice_tokens : 0;
  const sav = pg ? pg.savings_pct : 0;

  document.getElementById("kpi-full").textContent = fullTok.toLocaleString();
  document.getElementById("kpi-slice").textContent = sliceTok.toLocaleString();
  document.getElementById("kpi-savings").textContent = `${sav}%`;
  document.getElementById("kpi-fetch").textContent = pg ? `${pg.fetch_via || "http"}${pg.locked ? " · LOCKED" : " · OK"}` : "No page opened";

  const pct = fullTok > 0 ? Math.max(1.5, Math.min(100, (sliceTok / fullTok) * 100)) : 0;
  document.getElementById("bar-slice").style.width = `${pct}%`;
  document.getElementById("bar-caption").textContent = pg ? `${sliceTok} slice tokens vs ${fullTok} full-page tokens (${sav}% saved)` : "No target page fetched";

  const traceRow = document.getElementById("trace-row");
  clear(traceRow);
  if (pg && pg.escalation_trace && pg.escalation_trace.length) {
    traceRow.appendChild(el("span", { class: "label", text: "Escalation trace:" }));
    for (const step of pg.escalation_trace) {
      traceRow.appendChild(pill(step, step.includes("locked") ? "err-pill" : step.includes("browser") || step.includes("json") || step.includes("api") ? "warn-pill" : "ok-pill"));
    }
  }

  // Ranked sources
  const srcList = document.getElementById("sources-list");
  const srcMeta = document.getElementById("sources-meta");
  clear(srcList);
  const fRes = (data.find && data.find.results) || [];
  srcMeta.textContent = data.find ? `${fRes.length} shown (${(data.find_meta && data.find_meta.backend) || "direct"})` : "direct URL mode";
  if (!fRes.length) {
    srcList.appendChild(el("p", { class: "empty", text: data.find ? "No sources matched (configure a search API key in .env or provide source.search_url / Direct URL)." : "Skipped /find because Direct URL was provided." }));
  } else {
    for (const [idx, item] of fRes.entries()) {
      const fill = el("span", { class: "trust-fill" });
      fill.style.width = `${Math.round((item.trust || 0) * 100)}%`;
      const box = el("div", {
        class: "item-box clickable",
        title: "Click to run X-Ray directly on this URL",
        onclick: () => {
          document.getElementById("url-input").value = item.url;
          runXray();
        },
      }, [
        el("div", { class: "item-title", text: `#${idx + 1} ${item.title}` }),
        el("div", { class: "item-url", text: item.url }),
        el("div", { class: "item-meta" }, [
          pill(`trust ${Number(item.trust).toFixed(2)}`, item.trust >= 0.7 ? "ok-pill" : item.trust >= 0.45 ? "warn-pill" : "err-pill"),
          el("span", { class: "trust-bar" }, [fill]),
          pill(item.date || "date: null", item.date ? "muted-pill" : "warn-pill"),
          el("span", { class: "small muted", text: item.why }),
        ]),
      ]);
      srcList.appendChild(box);
    }
  }

  // Multi-hop coverage
  const mhCard = document.getElementById("multihop-card");
  const mhList = document.getElementById("multihop-list");
  clear(mhList);
  const cov = (data.find_meta && data.find_meta.coverage) || [];
  if (cov.length) {
    mhCard.classList.remove("hidden");
    document.getElementById("multihop-meta").textContent = `${cov.length} sub-questions · ${((data.find_meta && data.find_meta.hops_followed) || []).length} hop(s)`;
    for (const c of cov) {
      mhList.appendChild(el("div", { class: "item-box" }, [
        el("div", { class: "item-meta" }, [
          pill(c.label || "subq", c.url ? "ok-pill" : "err-pill"),
          el("span", { class: "small", text: c.sub_question }),
        ]),
        el("div", { class: "item-url", text: c.url ? `${c.url} (${c.date || "date: null"})` : "Not yet covered" }),
      ]));
    }
  } else {
    mhCard.classList.add("hidden");
  }

  // Safety & provenance
  const sWarn = document.getElementById("safety-warnings");
  const hBox = document.getElementById("hidden-box");
  const hList = document.getElementById("hidden-list");
  const qBox = document.getElementById("quoted-box");
  const qList = document.getElementById("quoted-list");
  clear(sWarn); clear(hList); clear(qList);
  const warnings = (pg && pg.warnings) || [];
  const hiddens = (pg && pg.hidden_snippets) || [];
  const quoted = (pg && pg.quoted_untrusted) || [];
  document.getElementById("safety-meta").textContent = `${warnings.length} warning(s) · ${hiddens.length} hidden stripped`;
  if (!warnings.length) {
    sWarn.appendChild(el("p", { class: "empty", text: "No safety, lock, or outdated warnings on this page." }));
  } else {
    for (const w of warnings) {
      const cls = w.code === "injection" || w.code === "login_required" ? "err-pill" : w.code === "outdated" || w.code === "partial" ? "warn-pill" : "muted-pill";
      sWarn.appendChild(el("div", { class: "item-meta" }, [pill(w.code, cls), el("span", { class: "small", text: w.detail })]));
    }
  }
  if (hiddens.length) {
    hBox.classList.remove("hidden");
    for (const h of hiddens) {
      hList.appendChild(el("div", { class: "item-box" }, [
        el("div", { class: "item-meta" }, [pill(h.reason, "err-pill"), h.injection ? pill("injection pattern", "err-pill") : null]),
        el("div", { class: "item-body", text: h.text }),
      ]));
    }
  } else {
    hBox.classList.add("hidden");
  }
  if (quoted.length) {
    qBox.classList.remove("hidden");
    for (const q of quoted) {
      qList.appendChild(el("div", { class: "item-box" }, [
        el("div", { class: "item-meta" }, [pill(q.reported ? "reported/quoted" : "visible imperative", "warn-pill"), el("span", { class: "small muted", text: q.reason })]),
        el("div", { class: "item-body", text: q.text }),
      ]));
    }
  } else {
    qBox.classList.add("hidden");
  }

  // Selected slices
  const slList = document.getElementById("slices-list");
  clear(slList);
  const slices = (pg && pg.slices) || [];
  document.getElementById("slices-meta").textContent = `${slices.length} slice(s) · ${sliceTok} tok`;
  if (!slices.length) {
    slList.appendChild(el("p", { class: "empty", text: "No slices extracted for this page." }));
  } else {
    for (const s of slices) {
      const provCls = s.spoofed_ugc ? "err-pill" : s.provenance === "official" || s.provenance === "official-opinion" || s.provenance === "measured-report" ? "ok-pill" : "muted-pill";
      slList.appendChild(el("div", { class: "item-box" }, [
        el("div", { class: "item-title", text: s.title }),
        el("div", { class: "item-meta" }, [
          pill(s.kind.toUpperCase(), s.kind === "chart" ? "warn-pill" : "muted-pill"),
          pill(s.spoofed_ugc ? "spoofed UGC" : s.provenance, provCls),
          pill(`${s.tokens} tok`, "muted-pill"),
          pill(s.date || "date: null", "muted-pill"),
          el("span", { class: "mono small muted", text: s.slice_id }),
        ]),
        el("div", { class: "item-body", text: s.content }),
      ]));
    }
  }

  // Temporal rule timeline
  const tlList = document.getElementById("timeline-list");
  clear(tlList);
  const tl = (pg && pg.timeline) || [];
  document.getElementById("timeline-meta").textContent = pg && pg.as_of ? `as of ${pg.as_of}` : `${tl.length} rule event(s)`;
  if (!tl.length) {
    tlList.appendChild(el("p", { class: "empty", text: "No effective/amended/suspended rule transitions detected on this page." }));
  } else {
    for (const ev of tl) {
      const st = ev.status || "unknown";
      const cls = st === "active" ? "ok-pill" : st === "suspended" ? "warn-pill" : "muted-pill";
      tlList.appendChild(el("div", { class: `timeline-item ${st}` }, [
        el("div", { class: "item-meta" }, [
          pill(st.toUpperCase(), cls),
          pill(ev.kind, "muted-pill"),
          el("span", { class: "mono small", text: `${ev.start_date || "?"} → ${ev.end_date || "open"}` }),
          ev.value ? pill(ev.value, "ok-pill") : null,
        ]),
        el("div", { class: "small", text: ev.text }),
      ]));
    }
  }

  // Charts turned into rows
  const chList = document.getElementById("charts-list");
  clear(chList);
  const charts = (pg && pg.charts) || [];
  document.getElementById("charts-meta").textContent = `${charts.length} chart(s)`;
  if (!charts.length) {
    chList.appendChild(el("p", { class: "empty", text: "No charts detected on this page." }));
  } else {
    for (const c of charts) {
      const tbl = parseMarkdownTable(c.content);
      chList.appendChild(el("div", { class: "item-box" }, [
        el("div", { class: "item-meta" }, [
          el("span", { class: "item-title", text: c.title }),
          pill(c.source, c.derived ? "warn-pill" : "ok-pill"),
          c.derived ? pill("DERIVED FROM GEOMETRY", "warn-pill") : null,
        ]),
        tbl || el("div", { class: "item-body", text: c.content }),
      ]));
    }
  }

  if (data.recordings) renderRecordings(data.recordings);
}

async function runXray(event) {
  if (event) event.preventDefault();
  const query = document.getElementById("q-input").value.trim();
  const role = document.getElementById("role-input").value.trim() || null;
  const url = document.getElementById("url-input").value.trim() || null;
  const search_url = document.getElementById("source-input").value.trim() || null;
  if (!query) return;

  showError("");
  const btn = document.getElementById("run-btn");
  btn.disabled = true;
  setStatus("Running live engine pipeline…");
  const t0 = performance.now();
  try {
    const r = await fetch("/api/xray", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, role, url, search_url }),
    });
    const data = await r.json();
    if (!r.ok || data.error) {
      showError((data.error && data.error.message) || `HTTP ${r.status}`);
      setStatus("Request failed.");
      return;
    }
    renderXray(data);
    setStatus(`Done in ${Math.round(performance.now() - t0)} ms (live data, zero mocks).`);
  } catch (err) {
    showError(`Network error: ${err.message}`);
    setStatus("Request failed.");
  } finally {
    btn.disabled = false;
  }
}

document.getElementById("xray-form").addEventListener("submit", runXray);
loadHealth();
loadRecordings();
