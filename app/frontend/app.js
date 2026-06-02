const API = "/api";

let characters = [];
let currentCharacterId = null;
let messages = [];
let scenario = null;
let isStreaming = false;
let isImageBusy = false;
let userMessagesSinceImage = 0;
let autoImageEnabled = true;
let autoImageThreshold = 3;
let autoImagePreset = "portrait_fast";
let burstStaggerMin = 400;
let burstStaggerMax = 1400;
let characterExampleRows = [];
let syncInFlight = false;
let syncQueued = false;
let syncProgressTimer = null;
let syncTriggeredThisTurn = false;
let currentImagePreset = null;
let imagePresetsInitialized = false;
let lightboxTagInfo = null;

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function pickStaggerMs(minMs, maxMs) {
  const lo = minMs ?? burstStaggerMin;
  const hi = Math.max(lo, maxMs ?? burstStaggerMax);
  return lo + Math.floor(Math.random() * (hi - lo + 1));
}

async function appendAssistantBurst(messagesList, staggerOpts = null) {
  if (!messagesList?.length) return;
  const minMs = staggerOpts?.stagger_ms_min ?? burstStaggerMin;
  const maxMs = staggerOpts?.stagger_ms_max ?? burstStaggerMax;
  for (let i = 0; i < messagesList.length; i++) {
    if (i > 0) {
      const typing = createTypingBubble();
      await sleep(pickStaggerMs(minMs, maxMs));
      typing.remove();
    }
    const text = messagesList[i];
    messages.push({ role: "assistant", content: text });
    appendMessage("assistant", text);
  }
}

function createTypingBubble() {
  const container = $("messages");
  const div = document.createElement("div");
  div.className = "message assistant loading-indicator typing-indicator";
  div.innerHTML =
    '<span class="loading-dots" aria-label="Typing"><span></span><span></span><span></span></span>';
  container.appendChild(div);
  container.scrollTop = container.scrollHeight;
  return div;
}

const $ = (id) => document.getElementById(id);

function splitTags(raw) {
  return (raw || "")
    .split(",")
    .map((x) => x.trim())
    .filter(Boolean);
}

function joinTags(values) {
  return Array.isArray(values) ? values.join(", ") : "";
}

function slugifyCharacterId(name, existingIds = []) {
  const base = (name || "")
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .replace(/_+/g, "_")
    .slice(0, 48);
  const root = base || "character";
  const taken = new Set((existingIds || []).map((id) => id.toLowerCase()));
  if (!taken.has(root)) return root;
  let n = 2;
  while (taken.has(`${root}_${n}`)) n += 1;
  return `${root}_${n}`;
}

function normalizeExampleDialogueRows(rows) {
  return (Array.isArray(rows) ? rows : [])
    .map((row) => {
      const mode = row?.mode === "solo" ? "solo" : "duo";
      return {
        mode,
        user: mode === "solo" ? "" : (row?.user || "").trim(),
        character: (row?.character || "").trim(),
      };
    })
    .filter((row) => row.user || row.character);
}

function createExampleDialogueRow(mode = "duo", row = {}) {
  const resolvedMode = mode === "solo" ? "solo" : "duo";
  return {
    mode: row?.mode === "solo" || row?.mode === "duo" ? row.mode : resolvedMode,
    user: resolvedMode === "solo" ? "" : (row?.user || "").trim(),
    character: (row?.character || "").trim(),
  };
}

function stripViewerPrefix(tag) {
  const t = (tag || "").trim();
  const low = t.toLowerCase();
  if (low.startsWith("viewer:")) return t.slice(t.indexOf(":") + 1).trim();
  if (low.startsWith("viewer ")) return t.slice(7).trim();
  return t;
}

function normalizeViewerTags(values) {
  return dedupeTags(
    (Array.isArray(values) ? values : [])
      .map(stripViewerPrefix)
      .filter(Boolean)
  );
}

function displayViewerTag(tag) {
  return stripViewerPrefix(tag);
}

function dedupeTags(values) {
  const seen = new Set();
  const out = [];
  for (const value of values || []) {
    const item = (value || "").trim();
    const key = item.toLowerCase();
    if (!item || seen.has(key)) continue;
    seen.add(key);
    out.push(item);
  }
  return out;
}

const SIDEBAR_TAG_GROUPS = {
  appearance: {
    listId: "appearanceTagList",
    label: "appearance",
    source: "character",
    scenarioField: null,
    lockedKey: null,
  },
  expression: {
    listId: "expressionTagList",
    label: "expression",
    source: "scenario",
    scenarioField: "character_expression",
    lockedKey: "character_expression",
  },
  costume: {
    listId: "costumeTagList",
    label: "costume",
    source: "scenario",
    scenarioField: "current_outfit",
    lockedKey: "current_outfit",
  },
  position: {
    listId: "positionTagList",
    label: "position",
    source: "scenario",
    scenarioField: "current_position",
    lockedKey: "current_position",
  },
  viewer: {
    listId: "viewerTagList",
    label: "viewer position",
    source: "scenario",
    scenarioField: "viewer_position",
    lockedKey: "viewer_position",
    normalize: normalizeViewerTags,
    display: displayViewerTag,
  },
  scene: {
    listId: "sceneTagList",
    label: "scene & camera",
    source: "scenario",
    scenarioField: "auxiliary_image_tags",
    lockedKey: "auxiliary_image_tags",
  },
  negative: {
    listId: "negativeTagList",
    label: "negative image tags",
    source: "scenario",
    scenarioField: "negative_image_tags",
    lockedKey: "negative_image_tags",
  },
};

function getSidebarTags(groupKey) {
  const group = SIDEBAR_TAG_GROUPS[groupKey];
  if (group.source === "character") {
    const char = characters.find((c) => c.id === currentCharacterId);
    return splitTags(char?.appearance);
  }
  if (groupKey === "costume") {
    const raw = scenario?.[group.scenarioField] || [];
    if (raw.length) {
      return group.normalize ? group.normalize(raw) : [...raw];
    }
    const char = characters.find((c) => c.id === currentCharacterId);
    return splitTags(char?.initial_outfit);
  }
  const raw = scenario?.[group.scenarioField] || [];
  return group.normalize ? group.normalize(raw) : [...raw];
}

function isTagGroupLocked(groupKey) {
  const group = SIDEBAR_TAG_GROUPS[groupKey];
  if (!group.lockedKey || !scenario) return false;
  return (scenario.user_locked_fields || []).some(
    (f) => f.trim().toLowerCase() === group.lockedKey.toLowerCase()
  );
}

function renderTagChip(tag, displayTag, onRemove, removable) {
  const chip = document.createElement("span");
  chip.className = "tag-chip";
  chip.textContent = displayTag;
  if (removable) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "tag-chip-remove";
    btn.setAttribute("aria-label", `Remove ${displayTag}`);
    btn.textContent = "×";
    btn.addEventListener("click", () => onRemove(tag));
    chip.appendChild(btn);
  }
  return chip;
}

function renderSidebarTags() {
  for (const [groupKey, group] of Object.entries(SIDEBAR_TAG_GROUPS)) {
    const listEl = $(group.listId);
    const groupEl = listEl?.closest(".tag-group");
    if (!listEl || !groupEl) continue;

    const tags = getSidebarTags(groupKey);
    const locked = isTagGroupLocked(groupKey);
    groupEl.classList.toggle("locked", locked);
    listEl.innerHTML = "";

    for (const tag of tags) {
      const displayTag = group.display ? group.display(tag) : tag;
      listEl.appendChild(
        renderTagChip(tag, displayTag, () => removeSidebarTag(groupKey, tag), !locked)
      );
    }
  }
}

async function persistSidebarTags(groupKey, tags) {
  const group = SIDEBAR_TAG_GROUPS[groupKey];
  const normalized = group.normalize ? group.normalize(tags) : dedupeTags(tags);

  if (group.source === "character") {
    const char = characters.find((c) => c.id === currentCharacterId);
    if (!char) return;
    const body = {
      id: char.id,
      name: char.name,
      appearance: joinTags(normalized),
      personality: char.personality,
      initial_outfit: char.initial_outfit || "",
      first_message: char.first_message,
      example_dialogues: char.example_dialogues || [],
    };
    const res = await fetch(`${API}/characters/${encodeURIComponent(char.id)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || "Failed to save appearance tags");
    const idx = characters.findIndex((c) => c.id === char.id);
    if (idx >= 0) characters[idx] = data;
    applyCharacterToPanel(data);
    return;
  }

  if (!currentCharacterId || !scenario) return;
  const nextScenario = {
    ...scenario,
    [group.scenarioField]: normalized,
  };
  const res = await fetch(`${API}/sessions/${encodeURIComponent(currentCharacterId)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scenario: nextScenario }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || "Failed to save tags");
  applyScenarioToPanel(data.session.scenario);
}

async function addSidebarTag(groupKey, rawTag) {
  const parts = splitTags(rawTag);
  if (!parts.length || isTagGroupLocked(groupKey)) return;
  const group = SIDEBAR_TAG_GROUPS[groupKey];
  const tags = [...getSidebarTags(groupKey)];
  const compare = (a, b) => a.toLowerCase() === b.toLowerCase();
  for (const part of parts) {
    const normalizedNew = group.normalize ? group.normalize([part])[0] : part;
    if (!tags.some((t) => compare(t, normalizedNew))) {
      tags.push(normalizedNew);
    }
  }
  try {
    await persistSidebarTags(groupKey, tags);
    renderSidebarTags();
  } catch (err) {
    alert(err.message || "Failed to add tag");
  }
}

async function removeSidebarTag(groupKey, tag) {
  if (isTagGroupLocked(groupKey)) return;
  const group = SIDEBAR_TAG_GROUPS[groupKey];
  const label = group.display ? group.display(tag) : tag;
  if (!confirm(`Remove tag "${label}"?`)) return;
  const tags = getSidebarTags(groupKey).filter((t) => t.toLowerCase() !== tag.toLowerCase());
  try {
    await persistSidebarTags(groupKey, tags);
    renderSidebarTags();
  } catch (err) {
    alert(err.message || "Failed to remove tag");
  }
}

function bindSidebarTagInputs() {
  for (const groupKey of Object.keys(SIDEBAR_TAG_GROUPS)) {
    const groupEl = document.querySelector(`.tag-group[data-tag-group="${groupKey}"]`);
    const input = groupEl?.querySelector(".tag-add-input");
    if (!input || input.dataset.bound) continue;
    input.dataset.bound = "1";
    input.addEventListener("keydown", (e) => {
      if (e.key !== "Enter") return;
      e.preventDefault();
      const value = input.value;
      input.value = "";
      void addSidebarTag(groupKey, value);
    });
  }
}

function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function collapseDialogueWhitespace(text) {
  return text.replace(/\s*\n+\s*/g, " ").replace(/\s{2,}/g, " ").trim();
}

function repairDialogueParagraph(block) {
  const lines = (block || "")
    .split(/\n+/)
    .map((l) => l.trim())
    .filter((l) => l && l !== ".");
  if (!lines.length) return "";

  const merged = [];
  for (const line of lines) {
    const orphan = line.match(/^\.\s*(Or\b.*)$/i);
    if (orphan && merged.length) {
      merged[merged.length - 1] = `${merged[merged.length - 1].replace(/\.$/, "")}. ${orphan[1].trim()}`;
      continue;
    }
    if (line.startsWith(". ") && merged.length) {
      merged[merged.length - 1] = `${merged[merged.length - 1].replace(/\.$/, "")}. ${line.slice(2).trim()}`;
      continue;
    }
    merged.push(line);
  }

  return collapseDialogueWhitespace(merged.join(" ")).replace(/\s+\./g, ".").replace(/\.\s+\./g, ".");
}

const ACTION_VERB_RE =
  /\b(?:lean|leans|leaning|leaned|step|steps|stepping|stepped|glance|glances|glancing|glanced|shift|shifts|shifting|shifted|smirk|smirks|smirking|smirked|exhale|exhales|exhaling|exhaled|trace|traces|tracing|traced|look|looks|looking|looked|turn|turns|turning|turned|watch|watches|watching|watched|reach|reaches|reaching|reached|move|moves|moving|moved|slide|slides|sliding|slid|drop|drops|dropping|dropped|raise|raises|raising|raised|lower|lowers|lowering|lowered|pull|pulls|pulling|pulled|push|pushes|pushing|pushed|hold|holds|holding|held|cross|crosses|crossing|crossed|chuckle|chuckles|chuckling|chuckled|laugh|laughs|laughing|laughed|sigh|sighs|sighing|sighed|nod|nods|nodding|nodded|pause|pauses|pausing|paused|shrug|shrugs|shrugging|shrugged|whisper|whispers|whispering|whispered|mutter|mutters|muttering|grin|grins|grinning|grinned|bite|bites|biting|lick|licks|licking|licked|kiss|kisses|kissing|kissed|sit|sits|sitting|sat|stand|stands|standing|stood|walk|walks|walking|walked|run|runs|running|ran|touch|touches|touching|touched|brush|brushes|brushing|brushed|grip|grips|gripping|gripped|grab|grabs|grabbing|grabbed|tilt|tilts|tilting|tilted|lift|lifts|lifting|lifted|place|places|placing|placed|set|sets|setting|remove|removes|removing|removed|unbutton|unbuttons|finger|fingers|voice|breath|gaze)\b/i;
const GERUND_RE = /\b\w+ing\b/i;
const THIRD_PERSON_RE = /\b(?:she|her|he|his|him|they|them|their|the\s+\w+'s)\b/i;
const PREP_RE =
  /\b(?:with|into|from|toward|towards|over|under|through|across|beside|against|onto|upon|between|as|while|before|after)\b/i;

function isActionSpan(inner) {
  const s = (inner || "").trim();
  if (!s || !/[a-zA-Z]/.test(s)) return false;

  const words = s.split(/\s+/);
  const wordCount = words.length;
  const hasVerb = ACTION_VERB_RE.test(s);
  const hasGerund = GERUND_RE.test(s);
  const hasThird = THIRD_PERSON_RE.test(s);
  const hasPrep = PREP_RE.test(s);

  if (wordCount >= 5 || (s.length >= 24 && /[.!?"']$/.test(s.trim()))) {
    if (!(hasVerb || hasGerund || hasThird)) return false;
  }
  if (wordCount <= 2) return hasVerb || hasGerund || hasThird;
  if (hasThird || hasGerund || hasVerb) return true;
  if (hasPrep && wordCount >= 3) return true;
  return false;
}

function parseRoleplayPartsInline(text) {
  const trimmed = (text || "").trim();
  if (!trimmed) return [];

  const parts = [];
  const re = /\*([^*]+)\*/g;
  let lastIndex = 0;
  let match;
  while ((match = re.exec(trimmed)) !== null) {
    const before = trimmed.slice(lastIndex, match.index);
    if (before.trim()) {
      parts.push({ type: "text", content: collapseDialogueWhitespace(before) });
    }
    const inner = match[1].trim();
    if (inner) {
      parts.push({
        type: isActionSpan(inner) ? "action" : "text",
        content: inner,
      });
    }
    lastIndex = match.index + match[0].length;
  }
  const tail = trimmed.slice(lastIndex);
  if (tail.trim()) {
    parts.push({ type: "text", content: collapseDialogueWhitespace(tail) });
  }
  return parts;
}

function parseRoleplayParts(text) {
  const trimmed = (text || "").trim();
  if (!trimmed) return [];

  if (trimmed.includes("\n\n")) {
    const parts = [];
    for (const block of trimmed.split(/\n\s*\n/)) {
      const seg = block.trim();
      if (!seg) continue;
      if (/^\*[^*]+\*$/.test(seg)) {
        const inner = seg.slice(1, -1).trim();
        parts.push({
          type: isActionSpan(inner) ? "action" : "text",
          content: inner,
        });
      } else {
        parts.push({
          type: "text",
          content: repairDialogueParagraph(seg),
        });
      }
    }
    if (parts.length) return parts.filter((p) => p.content);
  }

  const lines = trimmed.split(/\n+/).map((l) => l.trim()).filter(Boolean);
  if (
    lines.length >= 2 &&
    /^\*[^*]+\*$/.test(lines[0]) &&
    isActionSpan(lines[0].slice(1, -1).trim()) &&
    lines.slice(1).every((l) => !/^\*[^*]+\*$/.test(l))
  ) {
    return [
      { type: "action", content: lines[0].slice(1, -1).trim() },
      { type: "text", content: collapseDialogueWhitespace(lines.slice(1).join(" ")) },
    ];
  }

  return parseRoleplayPartsInline(trimmed);
}

function buildMessageHtml(text) {
  const parts = parseRoleplayParts(text);
  if (!parts.length) return `<p class="msg-text">${escapeHtml(text)}</p>`;
  return parts
    .map((part) =>
      part.type === "action"
        ? `<p class="rp-action">${escapeHtml(part.content)}</p>`
        : `<p class="msg-text">${escapeHtml(part.content)}</p>`
    )
    .join("");
}

function setMessageContent(el, text, role) {
  if (role === "system" || !text) {
    el.textContent = text || "";
    el.classList.remove("rp-formatted");
    return;
  }
  el.classList.add("rp-formatted");
  el.innerHTML = buildMessageHtml(text);
}

function appendMessage(role, content, scroll = true) {
  const container = $("messages");
  const div = document.createElement("div");
  div.className = `message ${role}`;
  setMessageContent(div, content, role);
  container.appendChild(div);
  if (scroll) container.scrollTop = container.scrollHeight;
  return div;
}

function formatAdetailerLabel(data) {
  if (data?.adetailer_applied?.model) {
    const model = data.adetailer_applied.model.replace(".pt", "");
    const prompt = (data.adetailer_applied.prompt || "").trim();
    return prompt ? `ADetailer: ${model} — ${prompt}` : `ADetailer: ${model}`;
  }
  if (data?.adetailer_request?.requested) {
    const models = (data.adetailer_request.models || []).map((m) => m.replace(".pt", "")).join(", ");
    return models
      ? `ADetailer requested (${models}) — not confirmed by SD`
      : "ADetailer requested — not confirmed by SD";
  }
  return "";
}

function imagePromptPayload(msgOrData) {
  return {
    scene: msgOrData.scene_tags || msgOrData._prompt || "",
    appearance: msgOrData.appearance_tags || msgOrData._appearance_tags || "",
    full: msgOrData.prompt || msgOrData._full_prompt || msgOrData.scene_tags || msgOrData._prompt || "",
    meta: msgOrData._imageMeta || {
      adetailer_applied: msgOrData.adetailer_applied,
      adetailer_request: msgOrData.adetailer_request,
      adetailer_enabled: msgOrData.adetailer_enabled,
    },
  };
}

function splitPromptTags(text) {
  return (text || "")
    .split(",")
    .map((t) => t.trim())
    .filter(Boolean);
}

function renderLightboxTags(tagInfo) {
  const panel = $("lightboxTagsPanel");
  if (!panel) return;
  panel.innerHTML = "";
  const groups = [];
  if (tagInfo.appearance) {
    groups.push({ label: "Appearance", tags: splitPromptTags(tagInfo.appearance) });
  }
  if (tagInfo.scene) {
    groups.push({ label: "Scene", tags: splitPromptTags(tagInfo.scene) });
  }
  const adLabel = formatAdetailerLabel(tagInfo.meta);
  if (adLabel) {
    groups.push({ label: "ADetailer", tags: [adLabel.replace(/^ADetailer:\s*/i, "")] });
  }
  if (!groups.length) {
    panel.textContent = "No tags recorded for this image.";
    return;
  }
  for (const group of groups) {
    const section = document.createElement("div");
    section.className = "lightbox-tag-group";
    const heading = document.createElement("div");
    heading.className = "lightbox-tag-heading";
    heading.textContent = group.label;
    section.appendChild(heading);
    const tagsEl = document.createElement("div");
    tagsEl.className = "lightbox-tag-list";
    tagsEl.textContent = group.tags.join(", ");
    section.appendChild(tagsEl);
    panel.appendChild(section);
  }
}

function setLightboxTagsVisible(visible) {
  const panel = $("lightboxTagsPanel");
  const btn = $("lightboxTagsBtn");
  const label = $("lightboxTagsBtnLabel");
  if (!panel || !btn || !label) return;
  panel.classList.toggle("hidden", !visible);
  btn.classList.toggle("active", visible);
  label.textContent = visible ? "Hide image tags" : "Show image tags";
}

function openImageLightbox(dataUrl, tagInfo) {
  lightboxTagInfo = tagInfo;
  $("lightboxImage").src = dataUrl;
  renderLightboxTags(tagInfo);
  setLightboxTagsVisible(false);
  $("imageLightbox").classList.remove("hidden");
  document.body.classList.add("lightbox-open");
}

function closeImageLightbox() {
  $("imageLightbox").classList.add("hidden");
  $("lightboxImage").removeAttribute("src");
  setLightboxTagsVisible(false);
  document.body.classList.remove("lightbox-open");
  lightboxTagInfo = null;
}

function appendImageBubble(dataUrl, promptMeta) {
  const container = $("messages");
  const div = document.createElement("div");
  div.className = "message image-msg";
  const img = document.createElement("img");
  img.src = dataUrl;
  img.alt = "Generated scene";
  img.title = "Click to view image";
  img.classList.add("clickable-image");

  const promptInfo =
    typeof promptMeta === "string"
      ? { scene: promptMeta, appearance: "", full: promptMeta, meta: null }
      : {
          scene: promptMeta?.scene || "",
          appearance: promptMeta?.appearance || "",
          full: promptMeta?.full || "",
          meta: promptMeta?.meta || null,
        };

  img.addEventListener("click", () => openImageLightbox(dataUrl, promptInfo));
  div.appendChild(img);
  container.appendChild(div);
  container.scrollTop = container.scrollHeight;
}

function renderMessages() {
  const container = $("messages");
  container.innerHTML = "";
  for (const msg of messages) {
    if (msg._image) {
      const payload = imagePromptPayload(msg);
      appendImageBubble(msg._image, payload);
    } else {
      appendMessage(msg.role, msg.content, false);
    }
  }
}

function setSpinnerVisible(visible) {
  const el = $("autoImageSpinner");
  if (visible) {
    el.classList.remove("hidden");
    el.setAttribute("aria-hidden", "false");
  } else {
    el.classList.add("hidden");
    el.setAttribute("aria-hidden", "true");
  }
}

function setSyncProgress(percent, label = null) {
  const wheel = $("syncWheel");
  const text = $("syncStateText");
  const pct = Math.max(0, Math.min(100, Math.round(percent)));
  wheel.style.setProperty("--sync-progress", String(pct));
  wheel.setAttribute("aria-valuenow", String(pct));
  if (label) text.textContent = label;
}

function beginSyncPending() {
  syncTriggeredThisTurn = false;
  setSyncProgress(6, "Waiting for reply…");
}

function triggerSyncAfterReply() {
  if (syncTriggeredThisTurn || !currentCharacterId) return;
  syncTriggeredThisTurn = true;
  void syncScenarioFromChat({ silent: true });
}

function startSyncProgressAnimation() {
  if (syncProgressTimer) clearInterval(syncProgressTimer);
  setSyncProgress(4, "Syncing chat info…");
  syncProgressTimer = setInterval(() => {
    const wheel = $("syncWheel");
    const current = Number(wheel.style.getPropertyValue("--sync-progress") || "0");
    const next = current < 85 ? current + 7 : current < 94 ? current + 1 : current;
    setSyncProgress(next, "Syncing chat info…");
  }, 180);
}

function finishSyncProgressAnimation(success = true) {
  if (syncProgressTimer) {
    clearInterval(syncProgressTimer);
    syncProgressTimer = null;
  }
  if (success) {
    setSyncProgress(100, "Sync complete");
    setTimeout(() => setSyncProgress(0, "Sync idle"), 550);
  } else {
    setSyncProgress(0, "Sync failed");
    setTimeout(() => setSyncProgress(0, "Sync idle"), 1200);
  }
}

function truncatePreview(text, maxLen = 120) {
  const t = (text || "").trim();
  if (!t) return "—";
  return t.length <= maxLen ? t : `${t.slice(0, maxLen)}…`;
}

function applyScenarioToPanel(current) {
  scenario = current;
  const parts = [];
  if (current?.initial_scenario) parts.push(current.initial_scenario);
  if (current?.scenario_summary) parts.push(current.scenario_summary);
  $("scenarioPreview").textContent = parts.length ? truncatePreview(parts.join(" · "), 200) : "No scenario set";
  if ($("adetailerExpressionToggle")) {
    $("adetailerExpressionToggle").checked = current?.adetailer_face_enabled !== false;
  }
  renderSidebarTags();
}

function getSelectedImagePreset() {
  return currentImagePreset || $("presetSelect")?.value || "portrait_fast";
}

function populatePresetSelect(presets, preferredId = null) {
  const select = $("presetSelect");
  if (!select) return;
  const keep = preferredId || currentImagePreset || select.value;
  select.innerHTML = "";
  for (const preset of presets || []) {
    const opt = document.createElement("option");
    opt.value = preset.id;
    opt.textContent = preset.label || preset.id;
    select.appendChild(opt);
  }
  if (keep && [...select.options].some((o) => o.value === keep)) {
    select.value = keep;
  }
  currentImagePreset = select.value || currentImagePreset;
}

async function persistImageOptions() {
  if (!currentCharacterId || !scenario) return;
  const nextScenario = {
    ...scenario,
    adetailer_face_enabled: $("adetailerExpressionToggle")?.checked !== false,
    adetailer_hands_enabled: false,
  };
  const res = await fetch(`${API}/sessions/${encodeURIComponent(currentCharacterId)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scenario: nextScenario }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || "Failed to save image options");
  applyScenarioToPanel(data.session.scenario);
}

function fillScenarioDialog(current) {
  $("scenarioInitial").value = current?.initial_scenario || "";
  $("scenarioSummary").value = current?.scenario_summary || "";
}

function applyCharacterToPanel(char) {
  if (!char) {
    $("charSummary").textContent = "No character selected";
    renderSidebarTags();
    return;
  }
  const bits = [char.name];
  if (char.personality) bits.push(char.personality);
  $("charSummary").textContent = truncatePreview(bits.join(" · "), 200);
  renderSidebarTags();
}

async function checkHealth() {
  const el = $("status");
  try {
    const res = await fetch(`${API}/health`);
    const data = await res.json();
    const parts = [];
    parts.push(data.ollama ? "Ollama ✓" : "Ollama ✗");
    parts.push(data.stable_diffusion ? "SD ✓" : "SD ✗");
    if (data.model) parts.push(data.model);
    el.textContent = parts.join(" · ");
    el.className = "status " + (data.ollama ? "ok" : "warn");
    if (data.auto_image) {
      autoImageEnabled = data.auto_image.enabled !== false;
      autoImageThreshold = data.auto_image.message_threshold ?? 3;
      autoImagePreset = data.auto_image.default_preset || autoImagePreset;
    }
    if (data.chat_burst) {
      burstStaggerMin = data.chat_burst.stagger_ms_min ?? burstStaggerMin;
      burstStaggerMax = data.chat_burst.stagger_ms_max ?? burstStaggerMax;
    }
    if (data.image_presets?.length) {
      const preferred = currentImagePreset || $("presetSelect")?.value || data.default_preset;
      if (!imagePresetsInitialized || !$("presetSelect").options.length) {
        populatePresetSelect(data.image_presets, preferred);
        imagePresetsInitialized = true;
      }
      if (!currentImagePreset && preferred) {
        currentImagePreset = preferred;
        $("presetSelect").value = preferred;
      }
    }
    if (data.adetailer && scenario) {
      if ($("adetailerExpressionToggle") && scenario.adetailer_face_enabled === undefined) {
        $("adetailerExpressionToggle").checked = data.adetailer.default_enabled !== false;
      }
    }
    if (data.adetailer && data.adetailer.available === false && el) {
      parts.push("ADetailer ✗");
    } else if (data.adetailer?.available) {
      parts.push("ADetailer ✓");
    }
  } catch {
    el.textContent = "Backend offline";
    el.className = "status warn";
  }
}

function populateCharacterSelect() {
  const select = $("characterSelect");
  select.innerHTML = "";
  for (const c of characters) {
    const opt = document.createElement("option");
    opt.value = c.id;
    opt.textContent = c.name;
    select.appendChild(opt);
  }
  if (currentCharacterId) select.value = currentCharacterId;
}

async function loadBootstrap(selectedId = null) {
  const q = selectedId ? `?character_id=${encodeURIComponent(selectedId)}` : "";
  const res = await fetch(`${API}/bootstrap${q}`);
  const data = await res.json();
  characters = data.characters || [];
  currentCharacterId = data.selected_character_id || (characters[0] && characters[0].id) || null;
  populateCharacterSelect();
  messages = Array.isArray(data.timeline) ? data.timeline : [];
  renderMessages();
  applyScenarioToPanel(data.session?.scenario || null);
  const current = characters.find((c) => c.id === currentCharacterId);
  applyCharacterToPanel(current);
}

async function saveCurrentScenario() {
  if (!currentCharacterId || !scenario) return;
  const payload = {
    scenario: {
      initial_scenario: $("scenarioInitial").value.trim(),
      current_outfit: scenario.current_outfit || [],
      current_position: scenario.current_position || [],
      viewer_position: scenario.viewer_position || [],
      scenario_summary: $("scenarioSummary").value.trim(),
      auxiliary_image_tags: scenario.auxiliary_image_tags || [],
      negative_image_tags: scenario.negative_image_tags || [],
      character_expression: scenario.character_expression || [],
      adetailer_face_enabled: scenario.adetailer_face_enabled !== false,
      adetailer_hands_enabled: false,
      user_locked_fields: scenario.user_locked_fields || [],
    },
  };
  const res = await fetch(`${API}/sessions/${encodeURIComponent(currentCharacterId)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) {
    alert(data.detail || "Failed to save scenario");
    return;
  }
  applyScenarioToPanel(data.session.scenario);
  $("scenarioDialog").close();
}

async function generateImage({ silent = false, preset = null } = {}) {
  if (!currentCharacterId || isImageBusy) return false;
  isImageBusy = true;
  setSpinnerVisible(true);
  const btn = $("imageBtn");
  if (!silent) btn.disabled = true;
  const status = silent ? null : appendMessage("system", "Sending request to Stable Diffusion...");
  try {
    const res = await fetch(`${API}/generate-image`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        character_id: currentCharacterId,
        preset: preset || getSelectedImagePreset(),
        auto: silent,
        adetailer_face: $("adetailerExpressionToggle")?.checked !== false,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || res.statusText);
    if (status) status.remove();
    messages.push({
      _image: data.image,
      _prompt: data.scene_tags || data.prompt,
      _appearance_tags: data.appearance_tags || "",
      _full_prompt: data.prompt || "",
      _imageMeta: {
        adetailer_applied: data.adetailer_applied,
        adetailer_request: data.adetailer_request,
        adetailer_enabled: data.adetailer_enabled,
      },
    });
    const imagePayload = imagePromptPayload(data);
    appendImageBubble(data.image, imagePayload);
    userMessagesSinceImage = 0;
    void fetch(`${API}/warm-ollama`, { method: "POST" }).catch(() => {});
    if (data.deferred_reply?.response_mode === "roleplay_block" && data.deferred_reply.content) {
      messages.push({ role: "assistant", content: data.deferred_reply.content });
      appendMessage("assistant", data.deferred_reply.content);
      void syncScenarioFromChat({ silent: true });
    } else if (data.deferred_reply?.messages?.length) {
      await appendAssistantBurst(data.deferred_reply.messages, data.deferred_reply);
      void syncScenarioFromChat({ silent: true });
    }
    return true;
  } catch (err) {
    const errMsg = err?.message || "Image failed";
    if (status) {
      status.textContent = `Image failed: ${errMsg}`;
    } else if (!silent) {
      appendMessage("system", `Image failed: ${errMsg}`);
    }
    if (silent) userMessagesSinceImage = Math.max(autoImageThreshold - 1, 0);
    return false;
  } finally {
    isImageBusy = false;
    setSpinnerVisible(false);
    if (!silent) btn.disabled = false;
  }
}

function scheduleAutoImage() {
  if (!autoImageEnabled || isImageBusy || isStreaming) return;
  if (userMessagesSinceImage < autoImageThreshold) return;
  setTimeout(() => {
    if (!autoImageEnabled || isImageBusy || isStreaming) return;
    if (userMessagesSinceImage < autoImageThreshold) return;
    generateImage({ silent: true, preset: autoImagePreset });
  }, 1500);
}

function createLoadingBubble() {
  const container = $("messages");
  const div = document.createElement("div");
  div.className = "message assistant loading-indicator";
  div.innerHTML =
    '<span class="loading-dots" aria-label="Loading"><span></span><span></span><span></span></span>' +
    '<span class="loading-hint">Thinking…</span>';
  container.appendChild(div);
  container.scrollTop = container.scrollHeight;
  return div;
}

function setChatBusy(busy) {
  isStreaming = busy;
  $("userInput").disabled = busy;
  const sendBtn = $("chatForm").querySelector('button[type="submit"]');
  if (sendBtn) sendBtn.disabled = busy;
}

async function sendChatTurn(userText) {
  if (!currentCharacterId || isStreaming) return;
  beginSyncPending();
  messages.push({ role: "user", content: userText });
  appendMessage("user", userText);
  userMessagesSinceImage += 1;

  if (isImageBusy) {
    setChatBusy(true);
    const bubble = createLoadingBubble();
    const hintEl = bubble.querySelector(".loading-hint");
    if (hintEl) hintEl.textContent = "Seen — replying after image…";
    try {
      const res = await fetch(`${API}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          character_id: currentCharacterId,
          user_message: userText,
        }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || res.statusText || "Chat request failed");
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let queued = false;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";
        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          let data;
          try {
            data = JSON.parse(line.slice(6));
          } catch {
            continue;
          }
          if (data.error) throw new Error(data.error);
          if (data.queued) queued = true;
        }
      }
      if (!queued) {
        bubble.classList.remove("loading-indicator");
        bubble.classList.add("system");
        bubble.textContent = "Message saved.";
      } else if (bubble.parentNode) {
        bubble.remove();
      }
    } catch (err) {
      if (bubble.parentNode) {
        bubble.classList.remove("loading-indicator");
        bubble.classList.add("system");
        bubble.textContent = `Error: ${err.message || "chat failed"}`;
      }
    } finally {
      setChatBusy(false);
      $("userInput").focus();
      if (!syncTriggeredThisTurn) {
        triggerSyncAfterReply();
      }
    }
    return;
  }

  setChatBusy(true);
  const bubble = createLoadingBubble();
  const hintEl = bubble.querySelector(".loading-hint");
  try {
    const res = await fetch(`${API}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        character_id: currentCharacterId,
        user_message: userText,
      }),
    });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || res.statusText || "Chat request failed");
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let full = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";
      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        let data;
        try {
          data = JSON.parse(line.slice(6));
        } catch {
          continue;
        }
        if (data.error) throw new Error(data.error);
        if (data.status === "loading" && hintEl) {
          const prefix = data.freeing_gpu ? "Loading model" : "Thinking";
          hintEl.textContent = `${prefix}… ${data.seconds || 0}s`;
        }
        if (data.response_mode === "roleplay_block" && data.content) {
          full = data.content;
          if (bubble.parentNode) bubble.remove();
          messages.push({ role: "assistant", content: full });
          appendMessage("assistant", full);
          if (data.scenario) {
            applyScenarioToPanel(data.scenario);
          }
          setChatBusy(false);
          triggerSyncAfterReply();
        } else if (data.messages?.length) {
          full = data.messages.join(" || ");
          if (bubble.parentNode) bubble.remove();
          setChatBusy(false);
          triggerSyncAfterReply();
          void appendAssistantBurst(data.messages, data);
        } else if (data.content) {
          full = data.content;
          if (bubble.parentNode) bubble.remove();
          messages.push({ role: "assistant", content: full });
          appendMessage("assistant", full);
          setChatBusy(false);
          triggerSyncAfterReply();
        }
        if (data.done) {
          setChatBusy(false);
        }
        if (data.context_update && data.scenario) {
          applyScenarioToPanel(data.scenario);
        }
      }
    }
    if (!full) {
      bubble.classList.remove("loading-indicator");
      bubble.classList.add("system");
      bubble.textContent = "No reply received. Try again or start a new chat.";
    } else if (bubble.parentNode) {
      bubble.remove();
    }
    scheduleAutoImage();
    if (!syncTriggeredThisTurn && full) {
      triggerSyncAfterReply();
    }
  } catch (err) {
    if (bubble.parentNode) {
      bubble.classList.remove("loading-indicator");
      bubble.classList.add("system");
      bubble.textContent = `Error: ${err.message || "chat failed"}`;
    }
    setSyncProgress(0, "Sync idle");
  } finally {
    setChatBusy(false);
    $("userInput").focus();
  }
}

function renderExampleDialoguesEditor() {
  const list = $("charExampleList");
  list.innerHTML = "";

  characterExampleRows.forEach((row, idx) => {
    const isSolo = row.mode === "solo";
    const card = document.createElement("div");
    card.className = `example-dialogue-row ${isSolo ? "solo" : "duo"}`;

    const typeBadge = document.createElement("span");
    typeBadge.className = "example-dialogue-type";
    typeBadge.textContent = isSolo ? "Solo dialogue" : "Character x User";
    card.appendChild(typeBadge);

    if (!isSolo) {
      const userLabel = document.createElement("label");
      userLabel.className = "example-dialogue-field";
      userLabel.textContent = "User";
      const userInput = document.createElement("textarea");
      userInput.rows = 2;
      userInput.placeholder = "User line";
      userInput.value = row.user || "";
      userInput.addEventListener("input", () => {
        characterExampleRows[idx].user = userInput.value;
      });
      userLabel.appendChild(userInput);
      card.appendChild(userLabel);
    }

    const charLabel = document.createElement("label");
    charLabel.className = "example-dialogue-field";
    charLabel.textContent = "Character";
    const charInput = document.createElement("textarea");
    charInput.rows = 2;
    charInput.placeholder = "Character line";
    charInput.value = row.character || "";
    charInput.addEventListener("input", () => {
      characterExampleRows[idx].character = charInput.value;
    });
    charLabel.appendChild(charInput);
    card.appendChild(charLabel);

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "example-dialogue-remove";
    removeBtn.title = "Remove example";
    removeBtn.textContent = "×";
    removeBtn.addEventListener("click", () => {
      characterExampleRows.splice(idx, 1);
      renderExampleDialoguesEditor();
    });
    card.appendChild(removeBtn);
    list.appendChild(card);
  });
}

function collectExampleDialoguesForSave() {
  characterExampleRows = normalizeExampleDialogueRows(characterExampleRows);
  return characterExampleRows;
}

function openCharDialog(mode, char = null) {
  $("charEditMode").value = mode;
  $("charDialogTitle").textContent = mode === "create" ? "New character" : "Edit character";
  $("charId").value = char?.id || "";
  $("charName").value = char?.name || "";
  $("charPersonality").value = char?.personality || "";
  $("charFirstMessage").value = char?.first_message || "";
  $("charInitialCostume").value = char?.initial_outfit || "";
  characterExampleRows = (char?.example_dialogues || []).map((row) =>
    createExampleDialogueRow(row?.mode || "duo", row)
  );
  renderExampleDialoguesEditor();
  $("charDialog").showModal();
}

async function saveCharacterDialog(e) {
  e.preventDefault();
  const mode = $("charEditMode").value;
  const name = $("charName").value.trim();
  if (!name) {
    alert("Character name is required.");
    return;
  }
  let id = $("charId").value.trim().toLowerCase();
  if (mode === "create") {
    id = slugifyCharacterId(
      name,
      characters.map((c) => c.id)
    );
  }
  const existing = characters.find((c) => c.id === id);
  const body = {
    id,
    name,
    appearance: existing?.appearance || "",
    personality: $("charPersonality").value.trim(),
    initial_outfit: $("charInitialCostume").value.trim(),
    first_message: $("charFirstMessage").value.trim(),
    example_dialogues: collectExampleDialoguesForSave(),
  };
  const url = mode === "create" ? `${API}/characters` : `${API}/characters/${encodeURIComponent(body.id)}`;
  const method = mode === "create" ? "POST" : "PUT";
  const res = await fetch(url, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    alert(data.detail || "Save failed");
    return;
  }
  $("charDialog").close();
  await loadBootstrap(body.id);
}

async function resetCurrentSession() {
  if (!currentCharacterId) return;
  const res = await fetch(`${API}/sessions/${encodeURIComponent(currentCharacterId)}/reset`, { method: "POST" });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    alert(data.detail || "Failed to reset chat");
    return;
  }
  messages = data.timeline || [];
  renderMessages();
  applyScenarioToPanel(data.session?.scenario || null);
  userMessagesSinceImage = 0;
}

function adjustUserInputHeight() {
  const el = $("userInput");
  el.style.height = "auto";
  el.style.height = `${Math.min(el.scrollHeight, 140)}px`;
}

$("characterSelect").addEventListener("change", async (e) => {
  await loadBootstrap(e.target.value);
});

$("newChatBtn").addEventListener("click", () => {
  resetCurrentSession();
});

$("newCharBtn").addEventListener("click", () => openCharDialog("create"));
$("editCharPanelBtn").addEventListener("click", () => {
  const char = characters.find((c) => c.id === currentCharacterId);
  if (char) openCharDialog("edit", char);
});

$("charCancelBtn").addEventListener("click", () => $("charDialog").close());
$("charForm").addEventListener("submit", saveCharacterDialog);
$("charExampleAddSoloBtn").addEventListener("click", () => {
  characterExampleRows.push(createExampleDialogueRow("solo"));
  renderExampleDialoguesEditor();
});
$("charExampleAddDuoBtn").addEventListener("click", () => {
  characterExampleRows.push(createExampleDialogueRow("duo"));
  renderExampleDialoguesEditor();
});

$("editScenarioBtn").addEventListener("click", () => {
  fillScenarioDialog(scenario);
  $("scenarioDialog").showModal();
});

async function syncScenarioFromChat({ silent = false } = {}) {
  if (!currentCharacterId) return;
  if (syncInFlight) {
    syncQueued = true;
    return;
  }
  syncInFlight = true;
  const buttons = [$("syncInfoBtn")].filter(Boolean);
  buttons.forEach((btn) => {
    btn.disabled = true;
  });
  startSyncProgressAnimation();
  let ok = false;
  try {
    const res = await fetch(
      `${API}/sessions/${encodeURIComponent(currentCharacterId)}/sync-scenario`,
      { method: "POST" }
    );
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || "Sync failed");
    applyScenarioToPanel(data.session.scenario);
    fillScenarioDialog(data.session.scenario);
    ok = true;
  } catch (err) {
    if (!silent && !syncQueued) {
      alert(err.message || "Sync failed");
    }
  } finally {
    buttons.forEach((btn) => {
      btn.disabled = false;
    });
    syncInFlight = false;
    finishSyncProgressAnimation(ok);
    if (syncQueued) {
      syncQueued = false;
      void syncScenarioFromChat({ silent: true });
    }
  }
}

$("syncInfoBtn").addEventListener("click", () => syncScenarioFromChat());
$("adetailerExpressionToggle")?.addEventListener("change", () => {
  void persistImageOptions().catch((err) => alert(err.message || "Failed to save image options"));
});
$("scenarioCancelBtn").addEventListener("click", () => $("scenarioDialog").close());
$("scenarioForm").addEventListener("submit", (e) => {
  e.preventDefault();
  saveCurrentScenario();
});

$("chatForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = $("userInput").value.trim();
  if (!text) return;
  $("userInput").value = "";
  adjustUserInputHeight();
  if (text === "/image") {
    generateImage({ silent: false });
  } else {
    sendChatTurn(text);
  }
});

$("userInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    $("chatForm").requestSubmit();
  }
});

$("userInput").addEventListener("input", adjustUserInputHeight);
$("imageBtn").addEventListener("click", () => generateImage({ silent: false }));
$("presetSelect")?.addEventListener("change", (e) => {
  currentImagePreset = e.target.value;
});
$("lightboxCloseBtn")?.addEventListener("click", closeImageLightbox);
$("lightboxBackdrop")?.addEventListener("click", closeImageLightbox);
$("lightboxTagsBtn")?.addEventListener("click", () => {
  const panel = $("lightboxTagsPanel");
  if (!panel) return;
  setLightboxTagsVisible(panel.classList.contains("hidden"));
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !$("imageLightbox")?.classList.contains("hidden")) {
    closeImageLightbox();
  }
});

adjustUserInputHeight();
bindSidebarTagInputs();
loadBootstrap()
  .then(checkHealth)
  .catch((err) => {
    console.error("Bootstrap failed:", err);
    const el = $("status");
    if (el) {
      el.textContent = "Failed to load characters — restart backend";
      el.className = "status warn";
    }
  });
setInterval(checkHealth, 30000);
