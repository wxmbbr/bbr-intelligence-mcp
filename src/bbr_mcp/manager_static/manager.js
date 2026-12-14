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
  "needs-vision": ["Needs vision", "Switch on picture description to index photos and drawings"],
  missing: ["Not in folder", "In the index, but the file is no longer in any source folder"],
  imported: ["Imported", "Text imported from an OpenAI vector store"],
  moved: ["Moved", "Same content as an indexed file that is gone from its old place: indexing moves it and keeps its history"],
  revised: ["New revision", "Replaces an indexed file (same document number, or Replace file): indexing swaps the old version out of the search and keeps the history"],
  excluded: ["Excluded", "Kept out of the index on purpose; hidden from the list unless you show excluded files"],
  duplicate: ["Source preferred", "A Word or PowerPoint file with the same name is indexed instead of this PDF"],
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
const money = (n, digits = 2) => (n == null ? "unknown" : n < 10 ** -digits ? `< $${(10 ** -digits).toFixed(digits)}` : `$${n.toFixed(digits)}`);

// ------------------------------------------------------------------ rendering
function renderHeader() {
  const n = state.sources.length;
  $("root").textContent = n ? `${n} source folder${n > 1 ? "s" : ""} · index in ${state.data_dir}` : "No source folder yet: add one below";
  $("badges").replaceChildren(
    el("span", { class: "badge", title: "Embedding model and size of this collection" }, "Model ", el("b", { text: state.model })),
    el("span", { class: "badge", title: state.data_dir }, "Company ", el("b", { text: state.company }), " · region ", el("b", { text: state.region })),
    el("span", { class: "badge", title: `Passages of up to ${state.chunk_size} characters with ${state.chunk_overlap} characters overlap, split at headings, pages and slides; tables kept whole` },
      "Chunks ", el("b", { text: `≈${state.chunk_tokens} tokens · ${state.overlap_pct}% overlap` })),
    state.storage ? el("span", { class: "badge", title: `${state.storage.passages.toLocaleString()} passages in ${state.data_dir}/index.sqlite3; ${size(state.storage.free_bytes)} of it is free space left by replaced passages (reused automatically)` },
      "Index ", el("b", { text: `${size(state.storage.bytes)} · ${state.storage.passages.toLocaleString()} passages` }),
      state.storage.free_bytes > 0.2 * state.storage.bytes && state.storage.free_bytes > 5e6
        ? el("button", { class: "link", onclick: compact, text: "Compact" }) : null) : null,
    el("span", { class: "badge", title: `Large PDFs are processed in parts of ${state.split_pages} pages; page numbers are kept` },
      "PDFs ", el("b", { text: state.pdf_reader })),
  );
  renderModels();
  renderVision();
  const alerts = [];
  if (state.offline_model) {
    alerts.push(el("div", { class: "alert info" },
      "Test embeddings are active (no real model). Choose the local model above, or set BBR_EMBEDDING_PROVIDER=openai and an uncommented OPENAI_API_KEY in .env, then restart the app."));
  }
  const st = state.storage;
  if (st && st.advice) {
    alerts.push(el("div", { class: st.advice === "big" ? "alert warn" : "alert info",
      text: `${st.passages.toLocaleString()} passages: ` + (st.advice === "big"
        ? "this is more than the local file handles comfortably (searches get slow). Time to move the index to Postgres + pgvector."
        : `still fine; plan Postgres + pgvector before about ${st.comfort_passages.toLocaleString()} passages.`) }));
  }
  if (state.pdf_converter_error) {
    alerts.push(el("div", { class: "alert warn", text: `PDF converter not used: ${state.pdf_converter_error} PDFs are read with pypdf.` }));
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

function choice(on, title, detail, onclick, disabled = false) {
  return el("button", { class: on ? "on" : "", disabled: disabled || on, onclick }, title, el("small", { text: detail }));
}

async function setModels(body, message) {
  try { await api("/api/models", body); toast(message); await refresh(); }
  catch (e) { toast(e.message, true); }
}

function renderModels() {
  const box = $("models");
  const cols = state.collections || [];
  const online = cols.find((c) => c.id === "online");
  const local = cols.find((c) => c.id === "local");
  const o = state.ollama;
  const om = state.ollama_models;
  const docs = (c) => `${c.documents} document(s)`;
  const rows = [el("h3", { text: "Text embeddings" }), el("div", { class: "seg" },
    choice(state.collection === "online", `Online: ${online.model}`, `${docs(online)} · best quality, costs a little`,
      () => setModels({ collection: "online" }, "Using the online collection")),
    local ? choice(state.collection === "local", `On this Mac: ${local.model}`, `${docs(local)} · free, private, slower`,
      () => setModels({ collection: "local" }, "Using the local collection")) : null)];
  const v = state.vision;
  rows.push(el("h3", { text: "Pictures" }), el("div", { class: "seg" },
    choice(v.provider === "openai", `Online: ${v.online_model}`, "best at drawings and small print · about $0.01 each",
      () => setModels({ vision_provider: "openai" }, "Pictures: online model"), !v.online_available),
    o ? choice(v.provider === "ollama", `On this Mac: ${om.vision}`, "free, private · slower, weaker on small print",
      () => setModels({ vision_provider: "ollama" }, "Pictures: local model")) : null));
  const notes = [];
  if (o && (state.collection === "local" || v.provider === "ollama")) {
    if (!o.running) notes.push(`Ollama is not running. Install it from ollama.com, open it, then run in Terminal: ollama pull ${om.embedding} and ollama pull ${om.vision}.`);
    else {
      if (state.collection === "local" && !o.embedding_model) notes.push(`Run in Terminal: ollama pull ${om.embedding}.`);
      if (v.provider === "ollama" && !o.vision_model) notes.push(`Run in Terminal: ollama pull ${om.vision}.`);
    }
  }
  notes.push("Each embedding model has its own collection, because vectors of different models can't be mixed. Index in both and use Compare (bottom of the page) to judge on your own questions.");
  rows.push(el("p", { class: "note", text: notes.join(" ") }));
  box.replaceChildren(...rows);
  $("compare-panel").classList.toggle("hidden", !local);
}

function renderVision() {
  const v = state.vision;
  const input = el("input", { type: "checkbox", checked: v.on, disabled: !v.available, onchange: async (e) => {
    try { await api("/api/vision", { on: e.target.checked }); await refresh(); }
    catch (err) { e.target.checked = !e.target.checked; toast(err.message, true); }
  } });
  const sw = el("label", { class: "switch" + (v.available ? "" : " disabled") }, input, el("span", { class: "track" }),
    el("strong", { text: "Describe pictures and drawings" }));
  const info = [];
  if (!v.available) {
    info.push("Choose a picture model above: online needs an OpenAI key in .env, local needs Ollama.");
  } else if (v.on) {
    info.push(`${v.model}${v.provider === "ollama" ? " (on this Mac)" : ""} describes photos, drawings, PDF pages without text` + (v.figures ? ", and figures inside Word, PowerPoint and PDF files (in place, with the nearby text as context)" : "") + "; the descriptions are embedded with the text.");
    if (v.per_item_usd != null) info.push(`About ${money(v.per_item_usd, 3)} per picture.`);
  } else {
    info.push("Off: photos and drawings are skipped.");
  }
  const parts = [sw, el("span", { class: "muted small", text: info.join(" ") })];
  if (v.pending_pictures) {
    parts.push(el("span", { class: "warnline", text: `${v.pending_pictures} picture(s) waiting` +
      (v.on && v.pending_cost_usd != null ? `, about ${money(v.pending_cost_usd)} to describe` : "") }));
  }
  if (v.spent_usd) parts.push(el("span", { class: "muted small", text: `Spent since start: about ${money(v.spent_usd)}` }));
  $("vision").replaceChildren(...parts);
}

function renderCounts() {
  const counts = state.counts;
  const total = state.files.length - (counts.excluded || 0);
  const chips = [el("button", { class: "chip" + (statusFilter ? "" : " active"), onclick: () => setStatus("") },
    el("strong", { text: String(total) }), "files")];
  for (const key of Object.keys(STATUS)) {
    if (!counts[key]) continue;
    chips.push(el("button", { class: "chip" + (statusFilter === key ? " active" : ""), title: STATUS[key][1], onclick: () => setStatus(key) },
      el("strong", { text: String(counts[key]) }), el("span", { class: `status s-${key}`, text: STATUS[key][0] })));
  }
  $("counts").replaceChildren(...chips);
  const pending = ["new", "changed", "retag", "old-model", "moved", "revised"].reduce((n, k) => n + (counts[k] || 0), 0);
  $("btn-index").textContent = pending ? `Index all new and changed (${pending})` : "Everything is indexed";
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
    (statusFilter ? f.status === statusFilter : f.status !== "excluded") &&
    (!topic || (f.topics || []).includes(topic)) &&
    (!text || f.path.toLowerCase().includes(text)));
}

function renderRows() {
  const files = visibleFiles();
  const busy = running();
  const rows = files.map((f) => {
    const box = el("input", { type: "checkbox", "aria-label": `Select ${f.path}`, checked: selected.has(f.path),
      onchange: (e) => { e.target.checked ? selected.add(f.path) : selected.delete(f.path); renderSelection(); } });
    const unknown = new Set(f.unknown_topics || []);
    const tags = el("div", { class: "tagcell", title: "Click to edit the tags" }, ...(f.topics || []).map((t) => el("span", {
      class: "tag" + (f.custom_topics ? " custom" : "") + (unknown.has(t) ? " unknown" : ""),
      title: unknown.has(t) ? "Not in the tag list: check the spelling, or add it to bbr-taxonomy.json" : (tagLabel(t) || ""), text: t })));
    if (!(f.topics || []).length) tags.append(el("span", { class: "muted small", text: "no tag · click to add" }));
    tags.append(el("span", { class: "edit-hint", text: "✎" }));
    const tagCell = el("td", {}, tags);
    if (!["missing", "imported"].includes(f.status)) tags.onclick = () => editTagsInline(f, tagCell);
    if (f.suggested_topics) {
      tagCell.append(el("div", { class: "suggest" }, el("span", { class: "muted small", text: "Suggested: " }),
        ...f.suggested_topics.map((t) => el("span", { class: "tag ghosttag", text: t })),
        el("button", { class: "link", onclick: () => setTags([f.path], { suggested: true }), text: "Use" })));
    }
    const status = el("div", {}, el("span", { class: `status s-${f.status}`, title: STATUS[f.status][1], text: STATUS[f.status][0] }));
    if (f.error) status.append(el("div", { class: f.status === "duplicate" ? "muted small" : "err", text: f.error }));
    if (f.replaces) status.append(el("div", { class: "muted small", text: (f.status === "moved" ? "from " : "replaces ") + f.replaces +
      (f.replaces_revision ? ` (rev ${f.replaces_revision})` : "") }));
    const actions = el("td", { class: "row-actions" });
    if (f.status === "excluded") {
      actions.append(el("button", { class: "link", onclick: () => excludePaths([f.path], false), text: "Include again" }),
        el("button", { class: "link", onclick: () => openHistory(f), text: "History" }));
      return el("tr", { class: "excluded-row" },
        el("td", { class: "c" }, box),
        el("td", {}, el("div", { class: "file" }, el("span", { class: "kind", text: f.kind }), el("div", { class: "name", text: f.path }))),
        el("td", {}), el("td", {}, status), el("td", {}), el("td", {}), actions);
    }
    if (!["missing", "imported", "needs-vision"].includes(f.status)) {
      actions.append(
        el("button", { class: "link", onclick: () => openPreview(f), text: "Preview" }),
        el("button", { class: "link", onclick: () => openTags(f), text: "Details" }),
        el("button", { class: "link", disabled: busy || state.model_mismatch, onclick: () => indexPaths([f.path], f.status === "indexed"),
          text: f.status === "indexed" ? "Re-index" : "Index" }),
      );
    }
    if (f.chunks != null && f.status !== "missing" && f.status !== "imported")
      actions.append(el("button", { class: "link", disabled: busy, title: "Put a new version of this document in place of this file", onclick: () => replaceFile(f), text: "Replace…" }));
    actions.append(el("button", { class: "link", onclick: () => openHistory(f), text: "History" }));
    if (f.chunks != null) actions.append(el("button", { class: "link", disabled: busy, onclick: () => removePaths([f.path]), text: "Remove" }));
    return el("tr", {},
      el("td", { class: "c" }, box),
      el("td", {}, el("div", { class: "file" }, el("span", { class: "kind", text: f.kind }),
        el("div", {}, el("div", { class: "name", text: f.path }),
          (f.doc_number || f.doc_revision) ? el("div", { class: "docid", title: f.custom_identity ? "Set by you" : "Read from the file name", text: [f.doc_number, f.doc_revision && `Rev ${f.doc_revision}`].filter(Boolean).join(" · ") }) : null,
          el("div", { class: "muted small", text: [size(f.size), f.modified && `modified ${when(f.modified)}`].filter(Boolean).join(" · ") })))),
      tagCell,
      el("td", {}, status),
      el("td", { class: "r", text: f.chunks == null ? "–" : String(f.chunks) }),
      el("td", { class: "small", title: f.model || "" }, when(f.indexed_at)),
      actions);
  });
  $("rows").replaceChildren(...rows);
  $("empty").classList.toggle("hidden", state.files.length > 0);
  $("check-all").checked = files.length > 0 && files.every((f) => selected.has(f.path));
}

function tagLabel(id) {
  for (const g of state?.taxonomy?.groups || []) for (const t of g.tags) if (t.id === id) return t.label;
  return null;
}

async function tagAction(action, body, message) {
  try {
    const r = await api("/api/admin/tags", { action, ...body });
    toast(message + (r.files ? ` ${r.files} indexed file(s) updated.` : ""));
    await refresh();
    return true;
  } catch (e) { toast(e.message, true); return false; }
}

function renderTaxonomy() {
  const tx = state.taxonomy;
  if (!tx) return;
  const usage = state.tag_usage || {};
  $("taxonomy-file").textContent = `${tx.groups.reduce((n, g) => n + g.tags.length, 0)} tags · ${tx.file}`;
  const body = [];
  if (tx.error) body.push(el("p", { class: "err", text: `The tag list file has an error, so the last good version is used: ${tx.error}` }));
  const groupOptions = (value) => tx.groups.map((g) => el("option", { value: g.id, selected: g.id === value, text: g.label }));
  for (const g of tx.groups) {
    const rows = g.tags.map((t) => {
      const label = el("input", { value: t.label, "aria-label": `Label of ${t.id}` });
      const aliases = el("input", { value: t.aliases.join(", "), "aria-label": `Words for ${t.id}` });
      const implies = el("input", { value: t.implies.join(", "), "aria-label": `Tags added with ${t.id}`, class: "narrow" });
      const group = el("select", { "aria-label": `Group of ${t.id}` }, groupOptions(g.id));
      const n = usage[t.id] || 0;
      return el("tr", {},
        el("td", {}, el("span", { class: "tag", text: t.id })), el("td", {}, label), el("td", {}, aliases), el("td", {}, implies), el("td", {}, group),
        el("td", { class: "r small", text: n ? String(n) : "–" }),
        el("td", { class: "row-actions" },
          el("button", { class: "link", text: "Save", onclick: () => tagAction("edit", { tag: t.id, label: label.value, aliases: aliases.value, implies: implies.value, group: group.value }, `Saved ${t.id}.`) }),
          el("button", { class: "link", text: "Rename…", onclick: () => {
            const to = prompt(`New name for "${t.id}" (lowercase, e.g. supply-chain).` + (n ? ` ${n} file(s) carry it and will be updated.` : ""), t.id);
            if (to && to !== t.id) tagAction("rename", { tag: t.id, to }, `Renamed ${t.id} to ${to}.`);
          } }),
          el("button", { class: "link", text: "Merge…", onclick: () => {
            const to = prompt(`Merge "${t.id}" into which tag? Files with ${t.id} get that tag instead` + (n ? ` (${n} file(s)).` : "."), "");
            if (to) tagAction("merge", { tag: t.id, to: to.trim().toLowerCase() }, `Merged ${t.id} into ${to}.`);
          } }),
          el("button", { class: "link danger-link", text: "Delete", onclick: () => {
            if (confirm(n ? `Delete "${t.id}"? It is removed from the list AND from ${n} file(s) that carry it.` : `Delete "${t.id}" from the list?`))
              tagAction("delete", { tag: t.id }, `Deleted ${t.id}.`);
          } })));
    });
    const newId = el("input", { placeholder: "new-tag", "aria-label": `New tag in ${g.label}`, class: "narrow" });
    const newLabel = el("input", { placeholder: "Label", "aria-label": "Label of the new tag" });
    const newAliases = el("input", { placeholder: "words in file names", "aria-label": "Words of the new tag" });
    rows.push(el("tr", { class: "add-row" }, el("td", {}, newId), el("td", {}, newLabel), el("td", {}, newAliases), el("td", {}), el("td", {}), el("td", {}),
      el("td", { class: "row-actions" }, el("button", { class: "primary", text: "Add tag", onclick: () => {
        if (newId.value.trim()) tagAction("add", { tag: newId.value.trim().toLowerCase(), label: newLabel.value, aliases: newAliases.value, group: g.id }, `Added ${newId.value.trim()}.`);
      } }))));
    body.push(el("div", { class: "admin-group" },
      el("div", { class: "admin-head" }, el("h3", { text: g.label }),
        el("button", { class: "link", text: "Rename group", onclick: () => { const l = prompt("Group name", g.label); if (l) tagAction("rename-group", { group: g.id, label: l }, "Group renamed."); } }),
        g.tags.length ? null : el("button", { class: "link", text: "Delete group", onclick: () => tagAction("delete-group", { group: g.id }, "Group deleted.") })),
      el("table", { class: "admin-tags" },
        el("thead", {}, el("tr", {}, ["Tag", "Label", "Found in file names as", "Also adds", "Group", "Files", ""].map((h) => el("th", { text: h })))),
        el("tbody", {}, rows))));
  }
  const tools = Object.entries(tx.portal_tools || {});
  if (tools.length) body.push(el("h3", { text: "Portal tools search these tags" }),
    el("p", { class: "small", text: tools.map(([tool, tags]) => `${tool}: ${tags.join(", ")}`).join(" · ") }));
  $("taxonomy-body").replaceChildren(...body);
}

function showView(name) {
  $("view-docs").classList.toggle("hidden", name !== "docs");
  $("view-admin").classList.toggle("hidden", name !== "admin");
  $("nav-docs").classList.toggle("on", name === "docs");
  $("nav-admin").classList.toggle("on", name === "admin");
  if (name === "admin") renderTaxonomy();
}

function editTagsInline(f, cell) {
  const input = el("input", { value: (f.topics || []).join(", "), placeholder: "e.g. cmi, cmx, eta", "aria-label": `Tags for ${f.path}`, style: "width:100%" });
  const save = () => setTags([f.path], { topics: input.value });
  input.addEventListener("keydown", (e) => { if (e.key === "Enter") save(); if (e.key === "Escape") renderRows(); });
  cell.replaceChildren(input, el("div", { class: "actions", style: "margin-top:4px" },
    el("button", { class: "primary", onclick: save, text: "Save" }), el("button", { class: "ghost", onclick: renderRows, text: "Cancel" }),
    f.custom_topics ? el("button", { class: "link", onclick: () => setTags([f.path], { topics: "" }), text: "Folder default" }) : null));
  input.focus();
}

async function setTags(paths, body) {
  try {
    const r = await api("/api/topics", { paths, ...body });
    const known = new Set((state.taxonomy?.groups || []).flatMap((g) => g.tags.map((t) => t.id)));
    const odd = (body.topics || "").split(",").map((t) => t.trim().toLowerCase()).filter((t) => t && known.size && !known.has(t));
    if (odd.length) setTimeout(() => toast(`Not in the tag list: ${odd.join(", ")}. Check the spelling or add them to bbr-taxonomy.json.`, true), 3200);
    toast(`Tags set on ${r.changed} file(s). ` + (state.files.some((f) => paths.includes(f.path) && f.chunks != null) ? "Index them to apply (no new embeddings needed)." : ""));
    await refresh();
  } catch (e) { toast(e.message, true); }
}

function renderSelection() {
  const n = selected.size;
  $("selected").textContent = n ? `${n} selected` : "";
  const busy = running();
  $("btn-sel-index").disabled = !n || busy || state.model_mismatch;
  $("btn-sel-reindex").disabled = !n || busy || state.model_mismatch;
  const anyIndexed = state.files.some((f) => selected.has(f.path) && f.chunks != null);
  $("btn-sel-remove").disabled = !n || busy || !anyIndexed;
  $("btn-sel-remove").title = n && !anyIndexed ? "None of the selected files is in the index" : "Take the selected files out of the search index (your files are not touched)";
  $("btn-sel-exclude").disabled = !n || busy;
  $("btn-sel-exclude").textContent = n && [...selected].every((p) => state.files.find((f) => f.path === p && f.status === "excluded")) ? "Include again" : "Exclude";
  $("btn-sel-tags").disabled = !n;
  $("btn-sel-suggest").disabled = !n || !state.files.some((f) => selected.has(f.path) && f.suggested_topics);
}

function tagEditor(value, onSave, label) {
  const input = el("input", { value: value.join(", "), "aria-label": label });
  const save = el("button", { text: "Save", onclick: async () => {
    try { await onSave(input.value); toast("Saved. Index to apply the new tags (no new embeddings needed)."); await refresh(); }
    catch (e) { toast(e.message, true); }
  } });
  return [input, save];
}

function renderSources() {
  const blocks = state.sources.map((src) => {
    const mode = el("select", { "aria-label": "How to tag", onchange: async (e) => {
      try { await api("/api/sources", { action: "update", id: src.id, mode: e.target.value }); await refresh(); }
      catch (err) { toast(err.message, true); await refresh(); }
    } }, el("option", { value: "subfolders", text: "Subfolders are topics" }), el("option", { value: "fixed", text: "Same tags for all files" }));
    mode.value = src.mode;
    const head = el("div", { class: "source-head" },
      el("span", { class: "path", text: src.path }),
      el("span", { class: "muted small", text: `${src.files} file(s)` + (src.prefix ? ` · listed as ${src.prefix}/…` : "") }),
      mode,
      el("button", { class: "ghost", title: "Stop using this folder (your files are not touched)", text: "Remove", onclick: async () => {
        if (!confirm(`Stop using ${src.path}? Its indexed files stay searchable until you remove them from the index.`)) return;
        try { await api("/api/sources", { action: "remove", id: src.id }); await refresh(); } catch (e) { toast(e.message, true); }
      } }));
    const body = [];
    if (!src.exists) body.push(el("div", { class: "err", text: "Folder not found (moved, renamed or on a disconnected drive)." }));
    const saveSource = (t) => api("/api/sources", { action: "update", id: src.id, topics: t });
    if (src.mode === "fixed") {
      body.push(el("div", { class: "sub" }, el("span", { class: "fname muted", text: "All files" }), ...tagEditor(src.topics, saveSource, "Tags for all files")));
    } else {
      for (const sub of src.subfolders) {
        body.push(el("div", { class: "sub" }, el("span", { class: "fname", text: `${sub.name}/` }),
          ...tagEditor(sub.topics, (t) => api("/api/topics", { source: src.id, folder: sub.name, topics: t }), `Tags for ${sub.name}`)));
      }
      body.push(el("div", { class: "sub" }, el("span", { class: "fname muted", text: "Files at top level" }),
        ...tagEditor(src.topics, saveSource, "Tags for top-level files")));
    }
    return el("div", { class: "source" }, head, ...body);
  });
  $("sources").replaceChildren(...(blocks.length ? blocks : [el("p", { class: "muted small", text: "No source folders yet." })]));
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
  if (job.vision_calls) parts.push(`${job.vision_calls} picture(s) described` + (job.vision_cost_usd != null ? ` (about ${money(job.vision_cost_usd)})` : ""));
  if (job.current) parts.push(`now: ${job.current}` + (job.detail ? ` (${job.detail})` : ""));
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
  renderSources();
  if (!$("view-admin").classList.contains("hidden")) renderTaxonomy();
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

async function compact() {
  try { const s = await api("/api/compact", {}); toast(`Compacted: the index is now ${size(s.bytes)}.`); await refresh(); }
  catch (e) { toast(e.message, true); }
}

async function migrate() {
  if (!confirm(`Re-embed every document with ${state.model}? This calls the embedding API for all documents.`)) return;
  try { state.job = await api("/api/migrate", {}); render(); startPolling(); } catch (e) { toast(e.message, true); }
}

async function removePaths(paths) {
  const indexed = paths.filter((p) => state.files.find((f) => f.path === p && f.chunks != null));
  if (!indexed.length) {
    toast("None of these files is in the index yet, so there is nothing to remove. To keep them out, use Exclude.", true);
    return;
  }
  const skipped = paths.length - indexed.length;
  if (!confirm(`Remove ${indexed.length} file(s) from the search index?` + (skipped ? ` (${skipped} selected file(s) are not indexed and stay as they are.)` : "") +
    "\n\nYour files in the folder are not touched; they show as New again. To keep them out for good, use Exclude.")) return;
  try {
    const r = await api("/api/remove", { paths: indexed });
    toast(`Removed ${r.removed} file(s) from the index.`);
    await refresh();
  } catch (e) { toast(e.message, true); }
}

async function excludePaths(paths, on = true) {
  if (!paths.length) return;
  const indexed = paths.filter((p) => state.files.find((f) => f.path === p && f.chunks != null)).length;
  if (on && !confirm(`Exclude ${paths.length} file(s)? They are kept out of the index and hidden from the list (show them with the Excluded filter).` +
    (indexed ? `\n\n${indexed} of them are indexed now and will be removed from the index.` : ""))) return;
  try {
    const r = await api("/api/exclude", { paths, on });
    toast(on ? `Excluded ${r.changed} file(s)` + (r.removed ? `, ${r.removed} removed from the index.` : ".") : `Included ${r.changed} file(s) again; index them when ready.`);
    selected = new Set();
    await refresh();
  } catch (e) { toast(e.message, true); }
}

// ------------------------------------------------------------------ drawer
function openDrawer(title, ...content) {
  $("drawer-title").textContent = title;
  $("drawer-body").replaceChildren(...content);
  $("drawer").classList.remove("hidden");
}

async function openPreview(f, describe = false) {
  openDrawer(f.path, el("p", { class: "muted", text: describe ? "Describing with the vision model…" : "Extracting text and chunks (nothing is embedded)…" }));
  try {
    const p = await api(`/api/preview?path=${encodeURIComponent(f.path)}${describe ? "&describe=1" : ""}`);
    const info = el("dl", { class: "kv" },
      el("dt", { text: "Read with" }), el("dd", { text: p.reader + (p.pages ? ` · ${p.pages} pages` : "") + (p.parts > 1 ? ` · processed in ${p.parts} parts` : "") }),
      el("dt", { text: "Chunks" }), el("dd", { text: String(p.passages.length) }),
      el("dt", { text: "Tokens (approx.)" }), el("dd", { text: p.tokens.toLocaleString() }),
      el("dt", { text: "Embedding cost" }), el("dd", { text: `${money(p.cost_usd, 4)} with ${p.model}` }),
      el("dt", { text: "Topic tags" }), el("dd", { text: (p.topics || []).join(", ") || "none" }),
      el("dt", { text: "Status" }), el("dd", { text: STATUS[f.status][0] }));
    const extra = [];
    const figs = p.figures_needed || [];
    if (p.vision_needed.length || figs.length) {
      const parts = [];
      if (f.kind === "image") parts.push("This picture");
      else if (p.vision_needed.length) parts.push((p.vision_needed.length === 1 ? `page ${p.vision_needed[0]}` : `pages ${p.vision_needed.join(", ")}`) + " (no text: drawing or scan)");
      if (figs.length) parts.push(`${figs.length} figure(s) inside the document, each described in place as [Figure: …]`);
      extra.push(el("div", { class: "alert info", style: "margin:0 0 12px" },
        `The vision model will describe ${parts.join(" and ")} when indexed` + (p.vision_cost_usd != null ? ` (about ${money(p.vision_cost_usd, 3)}).` : ". "),
        p.vision_on ? el("button", { onclick: () => openPreview(f, true), text: "Describe now" }) : " Picture description is off."));
    }
    const chunks = p.passages.map((c, i) => el("div", { class: "chunk" },
      el("div", { class: "meta", text: [`#${i + 1}`, c.page && `page ${c.page}`, c.section && `§ ${c.section}`, `≈${c.tokens} tokens`].filter(Boolean).join(" · ") }),
      el("pre", { text: c.text })));
    const empty = !chunks.length && !p.vision_needed.length ? [el("p", { class: "err", text: "No text found in this file." })] : [];
    openDrawer(f.path, info, ...extra, ...chunks, ...empty);
  } catch (e) {
    openDrawer(f.path, el("p", { class: "err", text: e.message }));
  }
}

function openTags(f) {
  const input = el("input", { value: (f.topics || []).join(", "), style: "width:100%" });
  const number = el("input", { value: f.doc_number || "", placeholder: "e.g. BBR-CMI-TD-001", style: "width:100%" });
  const rev = el("input", { value: f.doc_revision || "", placeholder: "e.g. C", style: "width:100%" });
  const save = async (body, message) => {
    try {
      await api("/api/details", { path: f.path, ...body });
      $("drawer").classList.add("hidden");
      toast(message);
      await refresh();
    } catch (e) { toast(e.message, true); }
  };
  const applied = "Saved. Index the file to apply it (no new embeddings needed).";
  openDrawer(`Details: ${f.path}`,
    el("h3", { text: "Topic tags" }),
    el("p", { class: "muted small", text: `Folder default: ${(f.default_topics || []).join(", ") || "none"}. Separate tags with commas. The portal searches one tag at a time, e.g. "cmi".` }),
    input,
    el("div", { class: "actions", style: "margin-top:8px" },
      el("button", { class: "primary", onclick: () => save({ topics: input.value }, applied), text: "Save tags" }),
      f.custom_topics ? el("button", { onclick: () => save({ topics: "" }, applied), text: "Use folder default" }) : null),
    el("h3", { text: "Document number and revision", style: "margin-top:22px" }),
    el("p", { class: "muted small", text: "Shown with every search result next to file and page, so an answer can cite e.g. BBR-CMI-TD-001 Rev C. Read from the file name when it has one; a new file with the same number is treated as the next revision. Leave empty if the document has none." }),
    el("div", { class: "kv" }, el("dt", { text: "Number" }), el("dd", {}, number), el("dt", { text: "Revision" }), el("dd", {}, rev)),
    el("div", { class: "actions" },
      el("button", { class: "primary", onclick: () => save({ doc_number: number.value, doc_revision: rev.value }, applied), text: "Save number and revision" }),
      f.custom_identity ? el("button", { onclick: () => save({ doc_number: null, doc_revision: null }, applied), text: "Read from file name" }) : null));
  input.focus();
}

const EVENT_TEXT = {
  indexed: "Indexed", updated: "Updated (new content)", "re-indexed": "Re-indexed", "re-embedded": "Re-embedded",
  "details changed": "Tags or number changed", moved: "Moved or renamed", "new revision": "New revision indexed",
  replaced: "Replaced by a new file", "removed from index": "Removed from the index",
};

async function openHistory(f) {
  openDrawer(`History: ${f.path}`, el("p", { class: "muted", text: "Loading…" }));
  try {
    const events = await api(`/api/history?${new URLSearchParams({ path: f.path })}`);
    const facts = el("dl", { class: "kv" },
      el("dt", { text: "Document" }), el("dd", { text: [f.doc_number, f.doc_revision && `Rev ${f.doc_revision}`].filter(Boolean).join(" · ") || "no number" }),
      el("dt", { text: "Status" }), el("dd", { text: STATUS[f.status][0] }),
      el("dt", { text: "Content hash" }), el("dd", { class: "small", text: f.sha256 ? `${f.sha256.slice(0, 16)}…` : "–" }),
      el("dt", { text: "Passages" }), el("dd", { text: f.chunks == null ? "–" : String(f.chunks) }),
      el("dt", { text: "Model" }), el("dd", { text: f.model || "–" }));
    const list = events.length ? el("ol", { class: "history" }, events.map((e) => el("li", {},
      el("div", {}, el("strong", { text: EVENT_TEXT[e.event] || e.event }), el("span", { class: "muted small", text: `  ${when(e.at)}` })),
      el("div", { class: "muted small", text: [e.doc_number && `${e.doc_number}${e.doc_revision ? ` Rev ${e.doc_revision}` : ""}`,
        e.passages != null && `${e.passages} passages`, e.model, e.sha256 && `hash ${e.sha256.slice(0, 12)}…`].filter(Boolean).join(" · ") }),
      e.detail ? el("div", { class: "small", text: e.detail }) : null)))
      : el("p", { class: "muted", text: "No history yet (recorded from now on, for this model's collection)." });
    openDrawer(`History: ${f.path}`, facts, list,
      el("p", { class: "muted small", text: "Only the current version is searchable. Older versions replaced with Replace… are kept in the data folder under superseded/." }));
  } catch (e) { openDrawer(`History: ${f.path}`, el("p", { class: "err", text: e.message })); }
}

async function replaceFile(f) {
  if (!confirm(`Replace ${f.path} with a new version?\n\nYou choose the new file next. It is copied into the same folder; the old file is moved to the manager's data folder (superseded/), out of the search. Then index the new file: its history continues.`)) return;
  try {
    toast("Choose the new version in the Finder window…");
    const r = await api("/api/replace", { path: f.path });
    if (r.cancelled) return;
    await refresh();
    toast(`Replaced. Index ${r.path} to make the new version searchable.`);
    selected = new Set([r.path]); renderRows(); renderSelection();
  } catch (e) { toast(e.message, true); }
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
      el("div", { class: "src", text: [h.document_number && `${h.document_number}${h.document_revision ? ` Rev ${h.document_revision}` : ""}`, h.source, h.page && `p. ${h.page}`, h.section, `${h.match}`].filter(Boolean).join(" · ") }),
      el("div", { class: "txt", text: h.text }))) : [el("li", { class: "muted", text: "No matches." })]));
  } catch (e) {
    $("hits").replaceChildren(el("li", { class: "err", text: e.message }));
  }
}

function hitList(hits) {
  if (!Array.isArray(hits)) return el("p", { class: "err", text: hits?.error || "Failed" });
  if (!hits.length) return el("p", { class: "muted", text: "No matches." });
  return el("ol", {}, hits.map((h) => el("li", {},
    el("div", { class: "src", text: [h.source, h.page && `p. ${h.page}`, h.section].filter(Boolean).join(" · ") }),
    el("div", { class: "txt", text: h.text }))));
}

async function runCompare(event) {
  event.preventDefault();
  const questions = $("compare-q").value.trim();
  if (!questions) return;
  $("compare-out").replaceChildren(el("p", { class: "muted", text: "Searching both collections…" }));
  try {
    const rows = await api("/api/compare", { questions });
    const local = (state.collections.find((c) => c.id === "local") || {}).model;
    const online = state.collections.find((c) => c.id === "online").model;
    $("compare-out").replaceChildren(el("table", { class: "cmp" },
      el("thead", {}, el("tr", {}, el("th", { text: "Question" }), el("th", { text: `Online: ${online}` }),
        el("th", { text: `On this Mac: ${local}` }), el("th", { text: "Same sources" }))),
      el("tbody", {}, rows.map((r) => el("tr", {}, el("td", { text: r.question }), el("td", {}, hitList(r.online)),
        el("td", {}, hitList(r.local)), el("td", { class: "r", text: r.same_sources == null ? "" : `${r.same_sources} of 3` }))))));
  } catch (e) {
    $("compare-out").replaceChildren(el("p", { class: "err", text: e.message }));
  }
}

// ------------------------------------------------------------------ wiring
document.addEventListener("DOMContentLoaded", () => {
  $("btn-refresh").onclick = refresh;
  $("btn-index").onclick = () => {
    const v = state.vision;
    if (v.on && v.pending_pictures && v.pending_cost_usd != null &&
        !confirm(`This also describes ${v.pending_pictures} picture(s) with ${v.model} (about ${money(v.pending_cost_usd)}), plus any PDF pages without text. Continue?`)) return;
    indexPaths([]);
  };
  const needTags = () => {
    if ($("src-mode").value === "fixed" && !$("src-topics").value.trim()) {
      toast("Type the tags for these files first (e.g. cmi, cmx)", true); $("src-topics").focus(); return true;
    }
    return false;
  };
  $("add-source").onsubmit = async (e) => {
    e.preventDefault();
    if (needTags()) return;
    try {
      let path = $("src-path").value.trim();
      if (!path) {
        toast("Choose a folder in the Finder window…");
        const picked = await api("/api/pick", { kind: "folder" });
        if (picked.cancelled || !picked.paths.length) return;
        path = picked.paths[0];
      }
      const src = await api("/api/sources", { action: "add", path, mode: $("src-mode").value, topics: $("src-topics").value });
      $("src-path").value = ""; $("src-topics").value = "";
      toast(`Added ${src.path}. Index all, or tick files and use Index selected.`);
      await refresh();
    } catch (err) { toast(err.message, true); }
  };
  $("btn-add-files").onclick = async () => {
    if (needTags()) return;
    try {
      toast("Choose files in the Finder window (⌘-click for several)…");
      const picked = await api("/api/pick", { kind: "files" });
      if (picked.cancelled || !picked.paths.length) return;
      const r = await api("/api/sources", { action: "add-files", paths: picked.paths, mode: $("src-mode").value, topics: $("src-topics").value });
      toast(r.added ? `Added ${r.added} file(s). Index them when ready.` : "Those files are already listed.");
      await refresh();
    } catch (err) { toast(err.message, true); }
  };
  $("compare-form").onsubmit = runCompare;
  $("nav-docs").onclick = () => showView("docs");
  $("nav-admin").onclick = () => showView("admin");
  $("btn-add-group").onclick = () => { const l = prompt("Name of the new group, e.g. Region"); if (l) tagAction("add-group", { label: l }, `Added group ${l}.`); };
  $("btn-cancel").onclick = () => api("/api/cancel", {}).catch((e) => toast(e.message, true));
  $("btn-sel-index").onclick = () => indexPaths([...selected].filter((p) => state.files.find((f) => f.path === p && f.status !== "missing")));
  $("btn-sel-reindex").onclick = () => indexPaths([...selected].filter((p) => state.files.find((f) => f.path === p && f.status !== "missing")), true);
  $("btn-sel-remove").onclick = () => removePaths([...selected]);
  $("btn-sel-exclude").onclick = () => {
    const paths = [...selected];
    const allExcluded = paths.every((p) => state.files.find((f) => f.path === p && f.status === "excluded"));
    excludePaths(paths, !allExcluded);
  };
  $("btn-sel-tags").onclick = () => {
    const tags = prompt(`Tags for the ${selected.size} ticked file(s), separated by commas (e.g. cmx, eta). Leave empty to go back to the folder default.`, "");
    if (tags !== null) setTags([...selected], { topics: tags });
  };
  $("btn-sel-suggest").onclick = () => setTags([...selected], { suggested: true });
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
