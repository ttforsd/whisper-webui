(function () {
  "use strict";

  var boot = JSON.parse(document.getElementById("bootstrap").textContent);
  var $ = function (id) { return document.getElementById(id); };

  var state = {
    settings: boot.settings,
    meta: {
      models: boot.models,
      default_model: boot.default_model,
      default_base_url: boot.default_base_url,
      languages: boot.languages,
      limits: boot.limits,
      max_speedup: boot.defaults.max_speedup,
      max_chunks: boot.defaults.max_chunks,
      max_upload_bytes: boot.defaults.max_upload_bytes,
      max_download_bytes: boot.defaults.max_download_bytes,
      platform_hosts: boot.platform_hosts
    },
    job: null,
    formats: null,
    pollTimer: null,
    previewTimer: null,
    previewSeq: 0,
    resultTab: "text"
  };

  var TERMINAL_STATES = ["done", "failed", "cancelled"];
  var RUNNING_STATES = ["downloading", "inspecting", "preprocessing", "transcribing", "formatting"];
  var STEP_ORDER = { downloading: 0, inspecting: 1, awaiting_confirmation: 1, preprocessing: 2, transcribing: 3, formatting: 4, done: 5 };

  // ---------------------------------------------------------------- helpers

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  function toggle(id, visible) {
    $(id).classList.toggle("hidden", !visible);
  }

  function fmtBytes(n) {
    if (n === null || n === undefined || isNaN(n)) return "—";
    var v = Number(n);
    var units = ["B", "KB", "MB", "GB"];
    var i = 0;
    while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
    return i === 0 ? Math.round(v) + " B" : v.toFixed(1) + " " + units[i];
  }

  function fmtDuration(seconds) {
    if (seconds === null || seconds === undefined || isNaN(seconds)) return "—";
    var total = Math.round(Number(seconds));
    if (total >= 3600) {
      var h = Math.floor(total / 3600);
      var m = Math.floor((total % 3600) / 60);
      return m ? h + "h " + String(m).padStart(2, "0") + "m" : h + "h";
    }
    if (total >= 60) {
      var mm = Math.floor(total / 60);
      var s = total % 60;
      return s ? mm + "m " + String(s).padStart(2, "0") + "s" : mm + "m";
    }
    return total + "s";
  }

  function fmtFactor(value) {
    return String(Math.round(value * 10) / 10).replace(/\.0$/, "");
  }

  async function api(method, path, body) {
    var opts = { method: method, headers: {} };
    if (body !== undefined) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    var response;
    try {
      response = await fetch(path, opts);
    } catch (err) {
      throw new Error("Network error: could not reach the server.");
    }
    var data = null;
    try { data = await response.json(); } catch (err) { data = null; }
    if (!response.ok) {
      var message = data && data.error && data.error.message
        ? data.error.message
        : "Request failed (HTTP " + response.status + ").";
      var error = new Error(message);
      error.code = data && data.error ? data.error.code : "http_error";
      error.status = response.status;
      throw error;
    }
    return data;
  }

  var toastTimer = null;
  function toast(message) {
    var node = $("toast");
    node.textContent = message;
    node.classList.remove("hidden");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { node.classList.add("hidden"); }, 3500);
  }

  function showAlert(message) {
    var node = $("alert-banner");
    node.textContent = message;
    node.classList.remove("hidden");
  }

  function hideAlert() {
    $("alert-banner").classList.add("hidden");
  }

  // --------------------------------------------------------------- settings

  function applySettings(payload) {
    state.settings = payload;
    renderSettings();
    renderOptionsDefaults();
  }

  function renderSettings() {
    var s = state.settings;
    var pill = $("key-status");
    pill.classList.remove("pill-ok", "pill-warn");
    if (s.key_source === "cookie") {
      pill.textContent = "Key saved";
      pill.classList.add("pill-ok");
    } else if (s.key_source === "env") {
      pill.textContent = "Dev key active";
      pill.classList.add("pill-ok");
    } else {
      pill.textContent = "No key";
      pill.classList.add("pill-warn");
    }
    $("base-url-input").value = s.base_url || state.meta.default_base_url;
    var settingsSelect = $("settings-model-select");
    if (Array.prototype.some.call(settingsSelect.options, function (o) { return o.value === s.model; })) {
      settingsSelect.value = s.model;
    }
    var hint = $("api-key-hint");
    if (s.has_key && s.key_source === "cookie") {
      hint.textContent = "A key is stored in this browser's encrypted cookie. Leave blank to keep it, or paste a new key to replace it.";
    } else if (s.dev_key_available) {
      hint.textContent = "No browser key set — the server's development api_token fallback will be used instead.";
    } else {
      hint.textContent = "Stored in an encrypted, HttpOnly cookie in this browser only.";
    }
  }

  async function saveSettingsFromDialog() {
    var payload = {};
    var keyValue = $("api-key-input").value.trim();
    var baseValue = $("base-url-input").value.trim();
    var modelValue = $("settings-model-select").value;
    if (keyValue) payload.api_key = keyValue;
    if (baseValue && baseValue !== state.settings.base_url) payload.base_url = baseValue;
    if (modelValue && modelValue !== state.settings.model) payload.model = modelValue;
    if (Object.keys(payload).length === 0) {
      toast("Nothing changed.");
      return;
    }
    try {
      var resp = await api("PUT", "/api/settings", payload);
      applySettings(resp);
      $("api-key-input").value = "";
      $("settings-dialog").close();
      toast(payload.api_key ? "API key saved." : "Settings saved.");
    } catch (err) {
      showAlert(err.message);
    }
  }

  async function clearKeyFromDialog() {
    if (!window.confirm("Remove the saved API key from this browser?")) return;
    try {
      var resp = await api("PUT", "/api/settings", { clear_key: true });
      applySettings(resp);
      $("api-key-input").value = "";
      toast("API key removed.");
    } catch (err) {
      showAlert(err.message);
    }
  }

  function fillSelects() {
    var selectIds = ["model-select", "settings-model-select"];
    selectIds.forEach(function (id) {
      var select = $(id);
      select.textContent = "";
      state.meta.models.forEach(function (model) {
        var opt = el("option", null, model);
        opt.value = model;
        select.appendChild(opt);
      });
    });
    var languageSelect = $("language-select");
    languageSelect.textContent = "";
    var auto = el("option", null, "Auto-detect");
    auto.value = "";
    languageSelect.appendChild(auto);
    state.meta.languages.forEach(function (lang) {
      var opt = el("option", null, lang.name + " (" + lang.code + ")");
      opt.value = lang.code;
      languageSelect.appendChild(opt);
    });
  }

  function renderOptionsDefaults() {
    var modelSelect = $("model-select");
    if (state.settings.model && state.meta.models.indexOf(state.settings.model) !== -1) {
      modelSelect.value = state.settings.model;
    }
  }

  // ------------------------------------------------------------------- source

  function resetJobUi() {
    var previous = state.job;
    stopPolling();
    if (previous && isTerminal(previous.state)) {
      // Release server-side job records/temp files (e.g. downloaded videos) promptly.
      fetch("/api/jobs/" + encodeURIComponent(previous.id), { method: "DELETE" }).catch(function () {});
    }
    state.job = null;
    state.formats = null;
    hideAlert();
    ["preflight-card", "options-card", "progress-card", "result-card", "new-job-row", "upload-progress", "format-card"].forEach(function (id) {
      $(id).classList.add("hidden");
    });
    $("format-title").textContent = "";
    $("format-select").textContent = "";
    $("file-input").value = "";
    $("preflight-source").textContent = "";
    $("preflight-stats").textContent = "";
    $("preflight-plan").textContent = "";
    $("preflight-warnings").textContent = "";
    $("plan-preview").textContent = "";
    $("plan-preview").classList.remove("plan-error");
    $("rate-limit-info").textContent = "";
    $("result-pre").textContent = "";
    $("result-meta").textContent = "";
    $("job-detail").textContent = "";
    $("job-progress-fill").style.width = "0%";
    $("speedup-enabled").checked = false;
    $("speedup-factor").value = String(Math.min(1.5, state.meta.max_speedup));
    state.resultTab = "text";
  }

  function uploadFile(file) {
    if (!file) return;
    resetJobUi();
    var bar = $("upload-progress");
    var fill = $("upload-progress-fill");
    var text = $("upload-progress-text");
    var form = new FormData();
    form.append("file", file, file.name);
    bar.classList.remove("hidden");
    fill.style.width = "0%";
    text.textContent = "Uploading…";

    var xhr = new XMLHttpRequest();
    xhr.upload.onprogress = function (event) {
      if (event.lengthComputable) {
        var pct = Math.round((event.loaded / event.total) * 100);
        fill.style.width = pct + "%";
        text.textContent = "Uploading… " + pct + "% (" + fmtBytes(event.loaded) + " of " + fmtBytes(event.total) + ")";
      }
    };
    xhr.onerror = function () {
      bar.classList.add("hidden");
      showAlert("Upload failed: network error.");
    };
    xhr.onload = function () {
      bar.classList.add("hidden");
      var data = null;
      try { data = JSON.parse(xhr.responseText); } catch (err) { data = null; }
      if (xhr.status === 202 && data && data.id) {
        setJob(data);
      } else {
        var message = data && data.error && data.error.message
          ? data.error.message
          : "Upload failed (HTTP " + xhr.status + ").";
        showAlert(message);
      }
    };
    xhr.open("POST", "/api/jobs");
    xhr.send(form);
  }

  async function submitUrl() {
    var url = $("url-input").value.trim();
    if (!url) {
      showAlert("Paste a media URL first.");
      return;
    }
    resetJobUi();
    try {
      var job = await api("POST", "/api/jobs", { url: url });
      setJob(job);
    } catch (err) {
      showAlert(err.message);
    }
  }

  // ------------------------------------------------------------- video download

  async function loadFormats() {
    var url = $("url-input").value.trim();
    if (!url) {
      showAlert("Paste a media URL first.");
      return;
    }
    resetJobUi();
    try {
      var data = await api("POST", "/api/formats", { url: url });
      state.formats = { url: url, data: data };
      renderFormatCard(data);
    } catch (err) {
      showAlert(err.message);
    }
  }

  function renderFormatCard(data) {
    var titleParts = [];
    if (data.title) titleParts.push(data.title);
    if (data.uploader) titleParts.push(data.uploader);
    if (data.duration_s) titleParts.push(fmtDuration(data.duration_s));
    $("format-title").textContent = titleParts.join(" · ") || "Choose a format";

    var select = $("format-select");
    select.textContent = "";
    var best = el("option", null, "Best available (best video + best audio)");
    best.value = "__best__";
    select.appendChild(best);
    (data.formats || []).forEach(function (fmt) {
      var opt = el("option", null, fmt.label);
      opt.value = fmt.format_id;
      opt.setAttribute("data-merge", fmt.needs_merge ? "1" : "0");
      opt.setAttribute("data-ext", fmt.ext || "");
      select.appendChild(opt);
    });
    $("format-card").classList.remove("hidden");
  }

  async function startVideoDownload() {
    if (!state.formats) return;
    var select = $("format-select");
    var value = select.value;
    var body = { url: state.formats.url, mode: "download" };
    if (value && value !== "__best__") {
      body.format_id = value;
      var option = select.options[select.selectedIndex];
      if (option && option.getAttribute("data-merge") === "1") {
        body.merge = true;
        if (option.getAttribute("data-ext")) body.ext = option.getAttribute("data-ext");
      }
    }
    try {
      var job = await api("POST", "/api/jobs", body);
      $("format-card").classList.add("hidden");
      hideAlert();
      setJob(job);
    } catch (err) {
      showAlert(err.message);
    }
  }

  function closeFormatCard() {
    state.formats = null;
    $("format-card").classList.add("hidden");
  }

  // ------------------------------------------------------------------- polling

  function isTerminal(stateName) {
    return TERMINAL_STATES.indexOf(stateName) !== -1;
  }

  function needsPolling(stateName) {
    return RUNNING_STATES.indexOf(stateName) !== -1;
  }

  function setJob(snapshot) {
    state.job = snapshot;
    renderJob(snapshot);
    if (needsPolling(snapshot.state)) startPolling();
    else stopPolling();
  }

  function startPolling() {
    if (state.pollTimer) return;
    state.pollTimer = setInterval(pollJob, 700);
  }

  function stopPolling() {
    if (state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
  }

  async function pollJob() {
    if (!state.job) { stopPolling(); return; }
    var id = state.job.id;
    try {
      var snap = await api("GET", "/api/jobs/" + encodeURIComponent(id));
      if (!state.job || state.job.id !== id) return;
      state.job = snap;
      renderJob(snap);
      if (!needsPolling(snap.state)) stopPolling();
    } catch (err) {
      if (err.status === 404) {
        stopPolling();
        showAlert("This job expired or the server restarted. Start a new transcription.");
      }
    }
  }

  // ----------------------------------------------------------------- rendering

  function formatError(snap) {
    var err = snap.error || {};
    var message = err.message || "Something went wrong.";
    if (err.retry_after_s && !/retry|try again|again in/i.test(message)) {
      message += " Retry in about " + fmtDuration(err.retry_after_s) + ".";
    }
    return message;
  }

  function renderJob(snap) {
    var showPreflight = !!snap.preflight;
    toggle("preflight-card", showPreflight);
    toggle("options-card", snap.state === "awaiting_confirmation");
    var showProgress = RUNNING_STATES.indexOf(snap.state) !== -1 || snap.state === "failed" || snap.state === "cancelled";
    toggle("progress-card", showProgress);
    var showResult = snap.state === "done" && !!snap.result;
    toggle("result-card", showResult);
    toggle("new-job-row", isTerminal(snap.state));

    if (showPreflight) renderPreflight(snap);

    if (snap.error) showAlert(formatError(snap));
    else if (snap.state === "cancelled") showAlert("Job cancelled.");
    else hideAlert();

    if (showProgress) renderProgress(snap);
    if (showResult) renderResult(snap);
    if (snap.state === "awaiting_confirmation") syncOptionsFromJob(snap);
  }

  function planSummary(plan) {
    var billed = fmtDuration(plan.estimated_billed_seconds);
    if (plan.mode === "chunked") {
      return "Plan: split into " + plan.chunk_count + " parts of ~" + fmtDuration(plan.chunk_duration_s) +
        " at " + plan.target_kbps + " kbps mono MP3 (~" + fmtBytes(plan.processed_bytes_est) + " total; " +
        plan.chunk_count + " API requests; billed audio " + billed + ").";
    }
    return "Plan: " + plan.target_kbps + " kbps mono 16 kHz MP3, ~" + fmtBytes(plan.processed_bytes_est) +
      " (1 API request; billed audio " + billed + ").";
  }

  function renderPreflight(snap) {
    var media = snap.preflight.media;
    var plan = snap.preflight.plan;
    var source = snap.source || {};
    var label = source.kind === "upload" ? (source.filename || "Uploaded file") : (source.url || "URL");
    $("preflight-source").textContent = "Source: " + label;

    var stats = $("preflight-stats");
    stats.textContent = "";
    var addStat = function (name, value) {
      stats.appendChild(el("dt", null, name));
      stats.appendChild(el("dd", null, value));
    };
    addStat("Duration", fmtDuration(media.duration_s) + " (" + Number(media.duration_s).toFixed(1) + " s)");
    addStat("Original size", fmtBytes(media.size_bytes));
    var audioBits = [];
    if (media.audio_codec) audioBits.push(media.audio_codec);
    if (media.channels) audioBits.push(media.channels + " ch");
    if (media.sample_rate) audioBits.push(media.sample_rate + " Hz");
    addStat("Audio", audioBits.join(" · ") || "—");
    addStat("Streams", media.audio_streams + " audio, " + media.video_streams + " video");

    $("preflight-plan").textContent = plan ? planSummary(plan) : "";

    var warnings = $("preflight-warnings");
    warnings.textContent = "";
    var all = (plan && plan.warnings ? plan.warnings : []).concat(snap.warnings || []);
    var seen = {};
    all.forEach(function (warning) {
      var key = warning.code + "|" + warning.message;
      if (seen[key]) return;
      seen[key] = true;
      warnings.appendChild(warningItem(warning));
    });
  }

  function warningItem(warning) {
    var li = el("li", "warning");
    li.appendChild(el("span", null, warning.message));
    if (warning.suggested_speedup && warning.suggested_speedup > 1 &&
        state.job && state.job.state === "awaiting_confirmation") {
      var capped = Math.min(warning.suggested_speedup, state.meta.max_speedup);
      var btn = el("button", "btn small", "Use " + fmtFactor(capped) + "× speed-up");
      btn.type = "button";
      btn.addEventListener("click", function () { applySpeedupSuggestion(capped); });
      li.appendChild(btn);
    }
    return li;
  }

  function applySpeedupSuggestion(factor) {
    $("speedup-enabled").checked = true;
    $("speedup-factor").value = String(factor);
    refreshPlanPreview();
  }

  function renderProgress(snap) {
    var steps = ["downloading", "inspecting", "preprocessing", "transcribing", "formatting"];
    var currentIndex = STEP_ORDER[snap.state];
    if (currentIndex === undefined) currentIndex = -1;
    var isDownload = snap.kind === "download";
    var items = $("progress-steps").querySelectorAll("li");
    for (var i = 0; i < items.length; i++) {
      var li = items[i];
      var step = li.getAttribute("data-step");
      var idx = steps.indexOf(step);
      li.classList.remove("done", "active", "hidden");
      if (isDownload) {
        if (step !== "downloading") { li.classList.add("hidden"); continue; }
      } else if (step === "downloading" && snap.source && snap.source.kind !== "url") {
        li.classList.add("hidden");
        continue;
      }
      if (snap.state === "done") { li.classList.add("done"); continue; }
      if (currentIndex < 0) continue;
      if (idx < currentIndex) li.classList.add("done");
      else if (idx === currentIndex) li.classList.add("active");
    }
    var percent = snap.progress ? snap.progress.percent : null;
    var width = (percent === null || percent === undefined) ? 0 : Math.max(0, Math.min(100, percent));
    $("job-progress-fill").style.width = width + "%";
    $("job-detail").textContent = (snap.progress && snap.progress.detail) || "";

    var rate = $("rate-limit-info");
    rate.textContent = "";
    if (snap.rate_limit) {
      var parts = [];
      var rl = snap.rate_limit;
      if (rl.remaining_requests !== undefined && rl.limit_requests !== undefined) {
        parts.push("Requests remaining: " + rl.remaining_requests + " / " + rl.limit_requests);
      } else if (rl.remaining_requests !== undefined) {
        parts.push("Requests remaining: " + rl.remaining_requests);
      }
      if (rl.reset_requests_s !== undefined) {
        parts.push("resets in " + fmtDuration(rl.reset_requests_s));
      }
      rate.textContent = parts.join(" · ");
    }

    if (RUNNING_STATES.indexOf(snap.state) !== -1) $("cancel-btn").classList.remove("hidden");
    else $("cancel-btn").classList.add("hidden");
  }

  function renderResult(snap) {
    var result = snap.result;
    var isDownload = result.kind === "download";
    toggle("transcript-result-area", !isDownload);
    toggle("download-result", isDownload);
    var meta = $("result-meta");
    meta.textContent = "";
    if (isDownload) {
      var parts = [];
      if (result.title) parts.push(result.title);
      if (result.filename) parts.push(result.filename);
      parts.push(fmtBytes(result.size_bytes));
      if (result.width && result.height) parts.push(result.width + "×" + result.height);
      if (result.duration_s) parts.push(fmtDuration(result.duration_s));
      if (result.format_id) parts.push("format " + result.format_id);
      meta.textContent = parts.join(" · ");
      var link = $("save-video-link");
      link.href = result.download_url;
      link.setAttribute("download", result.filename || "video");
      link.textContent = "Save " + (result.filename || "video file") + " (" + fmtBytes(result.size_bytes) + ")";
      return;
    }
    var bits = [];
    bits.push("Model: " + result.model);
    if (result.language) bits.push("Language: " + result.language);
    bits.push("Segments: " + result.segments);
    bits.push("Parts: " + result.chunks);
    if (result.speedup_factor > 1) bits.push("Speed-up: " + fmtFactor(result.speedup_factor) + "× (timestamps rescaled)");
    bits.push("Duration: " + fmtDuration(result.duration_s));
    if (result.elapsed_ms !== undefined && result.elapsed_ms !== null) {
      bits.push("Took " + (result.elapsed_ms / 1000).toFixed(1) + " s");
    }
    meta.textContent = bits.join(" · ");
    renderResultTab();
  }

  function renderResultTab() {
    var snap = state.job;
    if (!snap || !snap.result) return;
    var isSrt = state.resultTab === "srt";
    $("result-pre").textContent = isSrt ? (snap.result.srt || "") : (snap.result.text || "");
    var buttons = document.querySelectorAll("[data-result-tab]");
    for (var i = 0; i < buttons.length; i++) {
      buttons[i].classList.toggle("active", buttons[i].getAttribute("data-result-tab") === state.resultTab);
    }
    $("download-btn").textContent = isSrt ? "Download .srt" : "Download .txt";
  }

  // ------------------------------------------------------------------- options

  function syncOptionsFromJob(snap) {
    var opts = snap.options || {};
    var modelSelect = $("model-select");
    if (opts.model && state.meta.models.indexOf(opts.model) !== -1) {
      modelSelect.value = opts.model;
    } else if (state.settings.model) {
      modelSelect.value = state.settings.model;
    }
    $("language-select").value = opts.language || "";
    var speed = opts.speedup || {};
    $("speedup-enabled").checked = !!speed.enabled;
    var factor = (speed.factor && speed.factor > 1) ? speed.factor : Math.min(1.5, state.meta.max_speedup);
    $("speedup-factor").value = String(factor);
    renderPlanPreview(snap.preflight ? snap.preflight.plan : null);
  }

  function schedulePreview() {
    if (state.previewTimer) clearTimeout(state.previewTimer);
    state.previewTimer = setTimeout(refreshPlanPreview, 120);
  }

  async function refreshPlanPreview() {
    var snap = state.job;
    if (!snap || !snap.preflight) return;
    var enabled = $("speedup-enabled").checked;
    if (!enabled) {
      renderPlanPreview(snap.preflight.plan);
      return;
    }
    var media = snap.preflight.media;
    var factor = parseFloat($("speedup-factor").value);
    var previewEl = $("plan-preview");
    if (!isFinite(factor) || factor < 1 || factor > state.meta.max_speedup) {
      previewEl.textContent = "Speed-up factor must be between 1.0 and " + state.meta.max_speedup + ".";
      previewEl.classList.add("plan-error");
      return;
    }
    var seq = ++state.previewSeq;
    try {
      var plan = await api("POST", "/api/plan", {
        duration_s: media.duration_s,
        size_bytes: media.size_bytes,
        speedup_enabled: true,
        speedup_factor: factor,
        audio_streams: media.audio_streams,
        video_streams: media.video_streams
      });
      if (seq !== state.previewSeq) return;
      renderPlanPreview(plan);
    } catch (err) {
      if (seq !== state.previewSeq) return;
      previewEl.textContent = err.message;
      previewEl.classList.add("plan-error");
    }
  }

  function renderPlanPreview(plan) {
    var previewEl = $("plan-preview");
    previewEl.classList.remove("plan-error");
    if (!plan) {
      previewEl.textContent = "";
      return;
    }
    var text = planSummary(plan);
    var relevant = ["exceeds_ash", "exceeds_asd", "chunking_required", "speedup_accuracy", "too_many_chunks", "chunks_exceed_rpd"];
    var notes = (plan.warnings || []).filter(function (w) { return relevant.indexOf(w.code) !== -1; })
      .map(function (w) { return w.message; });
    if (notes.length) text += " " + notes.join(" ");
    previewEl.textContent = text;
  }

  async function startTranscription() {
    var snap = state.job;
    if (!snap || snap.state !== "awaiting_confirmation") return;
    var enabled = $("speedup-enabled").checked;
    var factor = 1.0;
    if (enabled) {
      factor = parseFloat($("speedup-factor").value);
      if (!isFinite(factor) || factor < 1 || factor > state.meta.max_speedup) {
        showAlert("Speed-up factor must be between 1.0 and " + state.meta.max_speedup + ".");
        return;
      }
    }
    var body = {
      model: $("model-select").value,
      language: $("language-select").value || null,
      speedup: { enabled: enabled, factor: factor }
    };
    try {
      var updated = await api("POST", "/api/jobs/" + encodeURIComponent(snap.id) + "/transcribe", body);
      hideAlert();
      setJob(updated);
    } catch (err) {
      showAlert(err.message);
      if (err.code === "no_api_key") {
        renderSettings();
        $("settings-dialog").showModal();
      }
    }
  }

  async function cancelJob() {
    var snap = state.job;
    if (!snap) return;
    try {
      await api("DELETE", "/api/jobs/" + encodeURIComponent(snap.id));
      pollJob();
    } catch (err) {
      showAlert(err.message);
    }
  }

  // -------------------------------------------------------------------- results

  async function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch (err) {
        /* fall through to execCommand */
      }
    }
    var area = document.createElement("textarea");
    area.value = text;
    area.readOnly = true;
    area.style.position = "fixed";
    area.style.top = "0";
    area.style.left = "0";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.focus();
    area.select();
    try { area.setSelectionRange(0, text.length); } catch (err) { /* ignore */ }
    var ok = false;
    try { ok = document.execCommand("copy"); } catch (err) { ok = false; }
    area.remove();
    return ok;
  }

  async function copyCurrentResult() {
    var snap = state.job;
    if (!snap || !snap.result) return;
    var text = state.resultTab === "srt" ? (snap.result.srt || "") : (snap.result.text || "");
    if (!text) {
      toast("Nothing to copy.");
      return;
    }
    var ok = await copyText(text);
    toast(ok ? "Copied to clipboard." : "Copy was blocked — select the text and press Ctrl+C.");
  }

  function resultBaseName() {
    var snap = state.job;
    var name = (snap && snap.source && snap.source.filename) || "transcript";
    name = name.replace(/\.[^.]+$/, "").replace(/[^\w\-]+/g, "_").replace(/^_+|_+$/g, "");
    return name || "transcript";
  }

  function downloadCurrentResult() {
    var snap = state.job;
    if (!snap || !snap.result) return;
    var isSrt = state.resultTab === "srt";
    var text = isSrt ? (snap.result.srt || "") : (snap.result.text || "");
    var blob = new Blob([text], { type: isSrt ? "application/x-subrip;charset=utf-8" : "text/plain;charset=utf-8" });
    var url = URL.createObjectURL(blob);
    var link = document.createElement("a");
    link.href = url;
    link.download = resultBaseName() + (isSrt ? ".srt" : ".txt");
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
  }

  // ---------------------------------------------------------------------- wiring

  function bindEvents() {
    $("open-settings").addEventListener("click", function () {
      renderSettings();
      $("api-key-input").value = "";
      $("settings-dialog").showModal();
    });
    $("close-settings-btn").addEventListener("click", function () { $("settings-dialog").close(); });
    $("save-key-btn").addEventListener("click", saveSettingsFromDialog);
    $("clear-key-btn").addEventListener("click", clearKeyFromDialog);

    var sourceTabs = document.querySelectorAll("[data-source-tab]");
    for (var i = 0; i < sourceTabs.length; i++) {
      sourceTabs[i].addEventListener("click", function (ev) {
        var tab = ev.currentTarget.getAttribute("data-source-tab");
        for (var j = 0; j < sourceTabs.length; j++) {
          sourceTabs[j].classList.toggle("active", sourceTabs[j] === ev.currentTarget);
        }
        $("tab-upload").classList.toggle("hidden", tab !== "upload");
        $("tab-url").classList.toggle("hidden", tab !== "url");
      });
    }
    $("file-input").addEventListener("change", function (ev) {
      var file = ev.target.files && ev.target.files[0];
      if (file) uploadFile(file);
    });
    $("url-submit").addEventListener("click", submitUrl);
    $("formats-btn").addEventListener("click", loadFormats);
    $("format-download-btn").addEventListener("click", startVideoDownload);
    $("format-cancel-btn").addEventListener("click", closeFormatCard);
    $("url-input").addEventListener("keydown", function (ev) {
      if (ev.key === "Enter") { ev.preventDefault(); submitUrl(); }
    });

    $("model-select").addEventListener("change", async function () {
      var model = $("model-select").value;
      try {
        var resp = await api("PUT", "/api/settings", { model: model });
        applySettings(resp);
      } catch (err) {
        showAlert(err.message);
      }
    });
    $("speedup-enabled").addEventListener("change", schedulePreview);
    $("speedup-factor").addEventListener("input", schedulePreview);
    $("start-btn").addEventListener("click", startTranscription);
    $("cancel-btn").addEventListener("click", cancelJob);

    var resultTabs = document.querySelectorAll("[data-result-tab]");
    for (var k = 0; k < resultTabs.length; k++) {
      resultTabs[k].addEventListener("click", function (ev) {
        state.resultTab = ev.currentTarget.getAttribute("data-result-tab");
        renderResultTab();
      });
    }
    $("copy-btn").addEventListener("click", copyCurrentResult);
    $("download-btn").addEventListener("click", downloadCurrentResult);
    $("new-job-btn").addEventListener("click", resetJobUi);
  }

  function init() {
    fillSelects();
    $("speedup-factor").max = String(state.meta.max_speedup);
    $("speedup-factor").value = String(Math.min(1.5, state.meta.max_speedup));
    bindEvents();
    renderSettings();
    renderOptionsDefaults();
  }

  init();
})();
