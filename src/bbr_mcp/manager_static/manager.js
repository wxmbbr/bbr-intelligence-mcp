// BBR Document Manager page. Plain JS, no build step. All file names are shown with
// textContent (never innerHTML), because they come from the file system.
"use strict";

const STATUS = {
  new: ["New", "Not in the index yet"],
  changed: ["Changed", "The file changed since it was indexed"],
  retag: ["Tags changed", "Topic tags changed; applying them needs no new embeddings"],
  "old-model": ["Old model", "Embedded with another model"],
  indexed: ["Indexed", "Up to date"],
  failed: ["Failed", "Indexing failed; see the reason"],
  "needs-vision": ["Needs vision", "Photos and drawings need the vision step"],
  missing: ["Not in folder", "In the index, but the file is no longer in your folder"],
};

let state = null;
let selected = new Set();
let statusFilter = "";
let polling = null;

const $ = (id) => document.getElementById(id);

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null && v !== false) node.setAttribute(k, v === true ? "" : v);
  }
  for (const child of children.flat()) if (child != null) node.append(child);
  return node;
}

async function api(path, body) {
  const options = body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  };
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
  return data;
}

function toast(message, bad = false) {
  const t = $("toast");
  t.textContent = message;
  t.className = "toast" + (bad ? " bad" : "");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => t.classList.add("hidden"), bad ? 6000 : 3000);
}

const when = (iso) => (iso ? new Date(iso).toLocaleString([], { dateStyle: "short", timeStyle: "short" }) : "");
const size = (n) => (n == null ? "" : n < 1024 ? `${n} B` : n < 1048576 ? `${(n / 1024).toFixed(0)} KB` : `${(n / 1048576).toFixed(1)} MB`);
const money = (n) => (n == null ? "unknown" : n < 0.01 ? `< $0.01` : `$${n.toFixed(2)}`);

// ------------------------------------------------------------------ rendering
function renderHeader() {
  $("root").textContent = state.root;
  const badges = $("badges");
  badges.replaceChildren(
    el("span", { class: "badge", title: "Embedding model and size of this collection" }, "Model ", el("b", { text: state.model })),
    el("span", { class: "badge", title: "Photos, drawings and scanned PDFs are described by this model" },
      "Vision ", el("b", { text: state.vision_model || "off" })),
    el("span", { class: "badge", title: state.data_dir }, "Company ", el("b", { text: state.company }), " · region ", el("b", { text: state.region })),
    el("span", { class: "badge", title: "Chunk size and overlap in characters (about 4 characters per token)" },
      "Chunks ", el("b", { text: `${state.chunk_size}/${state.chunk_overlap}` })),
  );
  const alerts = [];
  if (state.offline_model) {
    alerts.push(el("div", { class: "alert info" },
      "Offline test embeddings are active. For real search quality set BBR_EMBEDDING_PROVIDER=openai and OPENAI_API_KEY in .env, then restart."));
  }
  if (state.model_mismatch) {
    const others = Object.entries(state.collection_models).filter(([m]) => m !== state.model)
      .map(([m, n]) => `${n} document(s) with ${m}`).join(", ");
    alerts.push(el("div", { class: "alert warn" },
      `This collection was embedded with another model (${others}). Models never mix in one collection, so indexing is paused. `,
      el("button", { class: "primary", onclick: migrate, text: `Re-embed everything with ${state.model}` })));
  }
  $("alerts").replaceChildren(...alerts);
}

function renderCounts() {
  const counts = state.counts;
  const total = state.files.length;
  const chips = [el("button", { class: "chip" + (statusFilter ? "" : " active"), onclick: () => setStatus("") },
    el("strong", { text: String(total) }), "files")];
  for (const key of Object.keys(STATUS)) {
    if (!counts[key]) continue;
    chips.push(el("button", { class: "chip" + (statusFilter === key ? " active" : ""), title: STATUS[key][1], onclick: () => setStatus(key) },
      el("strong", { text: String(counts[key]) }), el("span", { class: `status s-${key}`, text: STATUS[key][0] })));
  }
  $("counts").replaceChildren(...chips);
  const pending = ["new", "changed", "retag", "old-model"].reduce((n, k) => n + (counts[k] || 0), 0);
  $("btn-index").textContent = pending ? `Index new and changed (${pending})` : "Everything is indexed";
  $("btn-index").disabled = !pending || running() || state.model_mismatch;
}

function setStatus(key) {
  statusFilter = key;
  $("status-filter").value = key;
  render();
}

function fillSelect(select, values, first) {
  const current = select.value;
  select.replaceChildren(el("option", { value: "", text: first }), ...values.map(([v, label]) => el("option", { value: v, text: label })));
  select.value = values.some(([v]) => v === current) ? current : "";
}

function visibleFiles() {
  const text = $("filter").value.trim().toLowerCase();
  const topic = $("topic-filter").value;
  return state.files.filter((f) =>
    (!statusFilter || f.status === statusFilter) &&
    (!topic || (f.topics || []).includes(topic)) &&
    (!text || f.path.toLowerCase().includes(text)));
}

function renderRows() {
  const files = visibleFiles();
  const busy = running();
  const rows = files.map((f) => {
    const box = el("input", { type: "checkbox", "aria-label": `Select ${f.path}`, checked: selected.has(f.path),
      onchange: (e) => { e.target.checked ? selected.add(f.path) : selected.delete(f.path); renderSelection(); } });
    const tags = el("div", {}, ...(f.topics || []).map((t) => el("span", { class: "tag" + (f.custom_topics ? " custom" : ""), text: t })));
    if (!(f.topics || []).length) tags.append(el("span", { class: "muted small", text: "no tag (file at top level)" }));
    const status = el("div", {}, el("span", { class: `status s-${f.status}`, title: STATUS[f.status][1], text: STATUS[f.status][0] }));
    if (f.error) status.append(el("div", { class: "err", text: f.error }));
    const actions = el("td", { class: "row-actions" });
    if (f.status !== "missing" && f.status !== "needs-vision") {
      actions.append(
        el("button", { class: "link", onclick: () => openPreview(f), text: "Preview" }),
        el("button", { class: "link", onclick: () => openTags(f), text: "Tags" }),
        el("button", { class: "link", disabled: busy || state.model_mismatch, onclick: () => indexPaths([f.path], f.status === "indexed"),
          text: f.status === "indexed" ? "Re-index" : "Index" }),
      );
    }
    if (f.chunks != null) actions.append(el("button", { class: "link", disabled: busy, onclick: () => removePaths([f.path]), text: "Remove" }));
    return el("tr", {},
      el("td", { class: "c" }, box),
      el("td", {}, el("div", { class: "file" }, el("span", { class: "kind", text: f.kind }),
        el("div", {}, el("div", { class: "name", text: f.path }), el("div", { class: "muted small", text: [size(f.size), f.modified && `modified ${when(f.modified)}`].filter(Boolean).join(" · ") })))),
      el("td", {}, tags),
      el("td", {}, status),
      el("td", { class: "r", text: f.chunks == null ? "–" : String(f.chunks) }),
      el("td", { class: "small", title: f.model || "" }, when(f.indexed_at)),
      actions);
  });
  $("rows").replaceChildren(...rows);
  $("empty").classList.toggle("hidden", state.files.length > 0);
  $("check-all").checked = files.length > 0 && files.every((f) => selected.has(f.path));
}

function renderSelection() {
  const n = selected.size;
  $("selected").textContent = n ? `${n} selected` : "";
  const busy = running();
  $("btn-sel-index").disabled = !n || busy || state.model_mismatch;
  $("btn-sel-reindex").disabled = !n || busy || state.model_mismatch;
  $("btn-sel-remove").disabled = !n || busy;
}

function renderFolders() {
  const rows = state.folders.map((folder) => {
    const current = state.folder_topics[folder] || [folder.toLowerCase()];
    const input = el("input", { value: current.join(", "), "aria-label": `Tags for ${folder}` });
    return el("div", { class: "folder" },
      el("span", { class: "fname", text: `${folder}/` }), input,
      el("button", { onclick: async () => {
        try { await api("/api/topics", { folder, topics: input.value }); toast(`Tags saved for ${folder}/`); await refresh(); }
        catch (e) { toast(e.message, true); }
      }, text: "Save" }));
  });
  $("folders").replaceChildren(...(rows.length ? rows : [el("p", { class: "muted small", text: "No topic folders yet." })]));
}

function renderTopics() {
  const topics = [...new Set(state.files.flatMap((f) => f.topics || []))].sort();
  fillSelect($("topic-filter"), topics.map((t) => [t, t]), "All topics");
  fillSelect($("q-topic"), topics.map((t) => [t, t]), "All topics");
  fillSelect($("status-filter"), Object.keys(STATUS).filter((k) => state.counts[k]).map((k) => [k, STATUS[k][0]]), "All statuses");
  $("status-filter").value = statusFilter;
}

function renderJob(job) {
  const box = $("job");
  if (!job) { box.classList.add("hidden"); return; }
  box.classList.remove("hidden");
  const titles = { index: "Indexing", reindex: "Re-indexing", migrate: "Re-embedding with the new model" };
  const doneWord = job.state === "running" ? "" : job.state === "cancelled" ? " (stopped)" : " (finished)";
  $("job-title").textContent = (titles[job.kind] || "Job") + doneWord;
  const parts = [`${job.done} of ${job.total} files`, `${job.indexed} indexed`];
  if (job.unchanged) parts.push(`${job.unchanged} unchanged`);
  if (job.failed) parts.push(`${job.failed} failed`);
  if (job.tokens) parts.push(`≈${job.tokens.toLocaleString()} tokens` + (job.cost_usd != null ? ` (${money(job.cost_usd)})` : ""));
  if (job.current) parts.push(`now: ${job.current}`);
  $("job-text").textContent = parts.join(" · ");
  $("job-bar").style.width = `${job.total ? (100 * job.done) / job.total : 100}%`;
  $("btn-cancel").classList.toggle("hidden", job.state !== "running");
  $("job-errors").replaceChildren(...job.errors.slice(-8).map((e) => el("li", { text: `${e.path}: ${e.error}` })));
}

const running = () => state?.job?.state === "running";

function render() {
  if (!state) return;
  renderHeader();
  renderCounts();
  renderTopics();
  renderRows();
  renderSelection();
  renderFolders();
  renderJob(state.job);
}

async function refresh() {
  try {
    state = await api("/api/state");
    const paths = new Set(state.files.map((f) => f.path));
    selected = new Set([...selected].filter((p) => paths.has(p)));
    render();
    if (running()) startPolling();
  } catch (e) {
    toast(e.message, true);
  }
}

// ------------------------------------------------------------------ jobs
function startPolling() {
  if (polling) return;
  polling = setInterval(async () => {
    try {
      const job = await api("/api/job");
      state.job = job;
      renderJob(job);
      if (!job || job.state !== "running") {
        clearInterval(polling);
        polling = null;
        await refresh();
        if (job) toast(job.failed ? `Done with ${job.failed} failure(s)` : "Indexing finished", !!job.failed);
      }
    } catch (e) { /* keep polling */ }
  }, 800);
}

async function indexPaths(paths, force = false) {
  try {
    state.job = await api("/api/index", { paths, force });
    render();
    startPolling();
  } catch (e) { toast(e.message, true); }
}

async function migrate() {
  if (!confirm(`Re-embed every document with ${state.model}? This calls the embedding API for all documents.`)) return;
  try { state.job = await api("/api/migrate", {}); render(); startPolling(); } catch (e) { toast(e.message, true); }
}

async function removePaths(paths) {
  if (!confirm(`Remove ${paths.length} file(s) from the search index? Your files in the folder are not touched.`)) return;
  try {
    const r = await api("/api/remove", { paths });
    toast(`Removed ${r.removed} from the index`);
    await refresh();
  } catch (e) { toast(e.message, true); }
}

// ------------------------------------------------------------------ drawer
function openDrawer(title, ...content) {
  $("drawer-title").textContent = title;
  $("drawer-body").replaceChildren(...content);
  $("drawer").classList.remove("hidden");
}

async function openPreview(f) {
  if (f.kind === "image" && !confirm("Previewing a photo or drawing calls the vision model once (the description is then cached). Continue?")) return;
  openDrawer(f.path, el("p", { class: "muted", text: "Extracting text and chunks (nothing is embedded)…" }));
  try {
    const p = await api(`/api/preview?path=${encodeURIComponent(f.path)}`);
    const info = el("dl", { class: "kv" },
      el("dt", { text: "Chunks" }), el("dd", { text: String(p.passages.length) }),
      el("dt", { text: "Tokens (approx.)" }), el("dd", { text: p.tokens.toLocaleString() }),
      el("dt", { text: "Embedding cost" }), el("dd", { text: `${money(p.cost_usd)} with ${p.model}` }),
      el("dt", { text: "Topic tags" }), el("dd", { text: (p.topics || []).join(", ") || "none" }),
      el("dt", { text: "Status" }), el("dd", { text: STATUS[f.status][0] }));
    const chunks = p.passages.map((c, i) => el("div", { class: "chunk" },
      el("div", { class: "meta", text: [`#${i + 1}`, c.page && `page ${c.page}`, c.section && `§ ${c.section}`, `≈${c.tokens} tokens`].filter(Boolean).join(" · ") }),
      el("pre", { text: c.text })));
    openDrawer(f.path, info, ...(chunks.length ? chunks : [el("p", { class: "err", text: "No text found in this file." })]));
  } catch (e) {
    openDrawer(f.path, el("p", { class: "err", text: e.message }));
  }
}

function openTags(f) {
  const input = el("input", { value: (f.topics || []).join(", "), style: "width:100%" });
  const save = async (topics) => {
    try {
      await api("/api/topics", { path: f.path, topics });
      $("drawer").classList.add("hidden");
      toast("Tags saved. Index the file to apply them (no new embeddings needed).");
      await refresh();
    } catch (e) { toast(e.message, true); }
  };
  openDrawer(`Tags: ${f.path}`,
    el("p", { class: "muted small", text: `Folder default: ${(f.default_topics || []).join(", ") || "none"}. Separate tags with commas. The portal searches one tag at a time, e.g. "cmi".` }),
    input,
    el("div", { class: "actions", style: "margin-top:12px" },
      el("button", { class: "primary", onclick: () => save(input.value), text: "Save tags" }),
      f.custom_topics ? el("button", { onclick: () => save(""), text: "Use folder default" }) : null));
  input.focus();
}

// ------------------------------------------------------------------ search
async function runSearch(event) {
  event.preventDefault();
  const q = $("q").value.trim();
  if (!q) return;
  $("hits").replaceChildren(el("li", { class: "muted", text: "Searching…" }));
  try {
    const params = new URLSearchParams({ q, topic: $("q-topic").value });
    const hits = await api(`/api/search?${params}`);
    $("hits").replaceChildren(...(hits.length ? hits.map((h) => el("li", {},
      el("div", { class: "src", text: [h.source, h.page && `p. ${h.page}`, h.section, `${h.match}`].filter(Boolean).join(" · ") }),
      el("div", { class: "txt", text: h.text }))) : [el("li", { class: "muted", text: "No matches." })]));
  } catch (e) {
    $("hits").replaceChildren(el("li", { class: "err", text: e.message }));
  }
}

// ------------------------------------------------------------------ wiring
document.addEventListener("DOMContentLoaded", () => {
  $("btn-refresh").onclick = refresh;
  $("btn-index").onclick = () => indexPaths([]);
  $("btn-cancel").onclick = () => api("/api/cancel", {}).catch((e) => toast(e.message, true));
  $("btn-sel-index").onclick = () => indexPaths([...selected].filter((p) => state.files.find((f) => f.path === p && f.status !== "missing")));
  $("btn-sel-reindex").onclick = () => indexPaths([...selected].filter((p) => state.files.find((f) => f.path === p && f.status !== "missing")), true);
  $("btn-sel-remove").onclick = () => removePaths([...selected]);
  $("filter").oninput = renderRows;
  $("topic-filter").onchange = renderRows;
  $("status-filter").onchange = (e) => setStatus(e.target.value);
  $("check-all").onchange = (e) => {
    for (const f of visibleFiles()) e.target.checked ? selected.add(f.path) : selected.delete(f.path);
    renderRows(); renderSelection();
  };
  $("drawer-close").onclick = () => $("drawer").classList.add("hidden");
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("drawer").classList.add("hidden"); });
  $("search-form").onsubmit = runSearch;
  refresh();
});
