(function () {
  "use strict";

  var $ = function (id) { return document.getElementById(id); };
  var state = {
    meta: null, method: null, imageId: null, busy: false, blend: 0.60,
    loadToken: 0, selectionVersion: 0
  };
  var canvas = $("view");
  var ctx = canvas.getContext("2d");
  var baseImage = new Image();
  var heatImage = new Image();

  function api(path, options) {
    return fetch(path, options).then(function (response) {
      return response.json().then(function (body) {
        if (!response.ok || !body.ok) {
          throw new Error((body.error && body.error.message) || ("HTTP " + response.status));
        }
        return body;
      });
    });
  }

  function fail(message) {
    var toast = $("toast");
    toast.textContent = message;
    toast.hidden = false;
  }

  function clearFail() { $("toast").hidden = true; }

  // -- compositing --------------------------------------------------------
  // One canvas draws both layers at the same size, so the heatmap cannot drift
  // or rotate against the photo. The photo is painted opaque, then the opaque
  // heatmap at alpha = t: photo (1 - t) + heat t, a true crossfade.
  function draw() {
    if (!baseImage.naturalWidth) { return; }
    var width = baseImage.naturalWidth;
    var height = baseImage.naturalHeight;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    $("stage").style.setProperty("--ratio", width + " / " + height);
    var heat = heatImage.naturalWidth ? state.blend : 0;
    ctx.globalAlpha = 1;
    ctx.drawImage(baseImage, 0, 0, width, height);
    if (heat > 0) {
      ctx.globalAlpha = heat;
      ctx.drawImage(heatImage, 0, 0, width, height);
      ctx.globalAlpha = 1;
    }
    updateBlendLabel();
  }

  function updateBlendLabel() {
    var heat = heatImage.naturalWidth ? Math.round(state.blend * 100) : 0;
    $("opacity-value").textContent = heat
      ? "Photo " + (100 - heat) + "% · Heat " + heat + "%"
      : "Photo 100% · no heatmap";
  }

  function showImage(url, token) {
    baseImage = new Image();
    baseImage.onload = function () {
      if (token !== state.loadToken) { return; }
      $("empty").hidden = true;
      canvas.hidden = false;
      draw();
    };
    baseImage.src = url;
  }

  // -- setup -------------------------------------------------------------
  function fillSelect(id, values, current) {
    var select = $(id);
    select.innerHTML = "";
    values.forEach(function (value) {
      var option = document.createElement("option");
      option.value = String(value);
      option.textContent = String(value);
      if (String(value) === String(current)) { option.selected = true; }
      select.appendChild(option);
    });
  }

  function methodById(id) {
    return state.meta.methods.filter(function (m) { return m.id === id; })[0];
  }

  function currentMethod() { return methodById(state.method); }

  function renderMethods() {
    var wrap = $("methods");
    wrap.innerHTML = "";
    state.meta.methods.forEach(function (m) {
      var button = document.createElement("button");
      button.type = "button";
      button.setAttribute("role", "radio");
      button.setAttribute("aria-checked", "false");
      button.disabled = !m.enabled;
      button.dataset.method = m.id;
      if (m.liveReason) { button.title = m.liveReason; }

      var name = document.createElement("span");
      name.className = "name";
      name.textContent = m.label;
      var tag = document.createElement("span");
      tag.className = "tag";
      tag.textContent = m.live ? "live" : (m.replay ? "replay" : "unavailable");
      button.appendChild(name);
      button.appendChild(tag);
      button.addEventListener("click", function () { selectMethod(m.id); });
      wrap.appendChild(button);
    });
  }

  function selectMethod(id) {
    var method = methodById(id);
    if (!method || !method.enabled) { return; }
    state.method = id;
    Array.prototype.forEach.call($("methods").children, function (button) {
      var active = button.dataset.method === id;
      button.setAttribute("aria-pressed", active ? "true" : "false");
      button.setAttribute("aria-checked", active ? "true" : "false");
    });
    clearInspection();
    syncControls();
  }

  function syncControls() {
    var method = currentMethod();
    var note = $("method-note");
    if (method.live) {
      note.textContent = "Runs live on this machine.";
      note.dataset.state = "ok";
    } else if (method.replay) {
      note.textContent = "Live inference unavailable (" + (method.liveReason || "no backend") +
        ") - showing exported runs.";
      note.dataset.state = "warn";
    } else {
      note.textContent = "Unavailable.";
      note.dataset.state = "error";
    }
    $("run").disabled = !state.imageId || state.busy;
    $("scale-note").textContent = "Fixed colour scale 0 to " + method.displayMax +
      " (" + method.unit + "). Scores are never rescaled per image.";
  }

  // -- samples -----------------------------------------------------------
  function sampleNumber(imageId) {
    var name = imageId.split("/").pop() || imageId;
    return name.replace(/\.[^.]+$/, "");
  }

  function loadSamples() {
    var wrap = $("samples");
    wrap.innerHTML = "";
    $("samples-count").textContent = "(loading)";
    api("/api/samples?category=" + encodeURIComponent($("category").value)).then(function (body) {
      $("samples-count").textContent = body.items.length ? "(" + body.items.length + ")" : "(empty)";
      body.items.forEach(function (item) {
        var button = document.createElement("button");
        button.type = "button";
        button.dataset.label = item.label;
        button.dataset.id = item.id;
        button.title = item.id;
        if (item.label === "NG") {
          var flag = document.createElement("b");
          flag.textContent = "NG";
          button.appendChild(flag);
        }
        button.appendChild(document.createTextNode(sampleNumber(item.id)));
        button.addEventListener("click", function () { selectSample(item.id); });
        wrap.appendChild(button);
      });
    }).catch(function (error) {
      $("samples-count").textContent = "(unavailable)";
      fail(error.message);
    });
  }

  function selectSample(imageId) {
    state.imageId = imageId;
    var token = ++state.loadToken;
    heatImage = new Image();
    heatImage.onload = draw;
    showImage("/api/image?path=" + encodeURIComponent(imageId), token);
    $("mode-badge").hidden = true;
    clearResult();
    Array.prototype.forEach.call($("samples").children, function (button) {
      button.setAttribute("aria-pressed", button.dataset.id === imageId ? "true" : "false");
    });
    $("run").disabled = state.busy;
    clearFail();
  }

  function clearInspection() {
    heatImage = new Image();
    $("mode-badge").hidden = true;
    clearResult();
    clearFail();
    updateBlendLabel();
    if (baseImage.naturalWidth) { draw(); }
  }

  function resetStage() {
    state.loadToken++;
    state.imageId = null;
    baseImage = new Image();
    heatImage = new Image();
    canvas.hidden = true;
    $("empty").hidden = false;
    $("mode-badge").hidden = true;
    clearResult();
    updateBlendLabel();
    $("run").disabled = true;
  }

  // -- inspection --------------------------------------------------------
  function setBusy(busy) {
    state.busy = busy;
    $("spinner").hidden = !busy;
    $("run").disabled = busy || !state.imageId;
    $("run").textContent = busy ? "Inspecting..." : "Inspect image";
  }

  function clearResult() {
    state.selectionVersion++;
    $("result").dataset.state = "idle";
    $("score").textContent = "\u2014";
    $("threshold").textContent = "threshold \u2014";
    $("decision").textContent = "\u2014";
    $("decision").dataset.decision = "none";
    $("latency").textContent = "\u2014";
    $("method").textContent = "\u2014";
    $("source").textContent = "\u2014";
    $("notes").textContent = "";
  }

  function formatScore(value) {
    if (!isFinite(value)) { return "\u2014"; }
    return Math.abs(value) >= 100 ? value.toFixed(2) : value.toFixed(4);
  }

  function inspect() {
    if (!state.imageId || state.busy) { return; }
    clearFail();
    setBusy(true);
    var selectionVersion = state.selectionVersion;
    var payload = {
      method: state.method,
      category: $("category").value,
      shots: Number($("shots").value),
      seed: Number($("seed").value),
      imageId: state.imageId
    };
    fetch("/api/inspect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    }).then(function (response) {
      return response.json().then(function (body) {
        if (!response.ok || !body.ok) {
          throw new Error((body.error && body.error.message) || ("HTTP " + response.status));
        }
        return body.result;
      });
    }).then(function (result) {
      if (selectionVersion === state.selectionVersion) { showResult(result); }
    }).catch(function (error) {
      if (selectionVersion === state.selectionVersion) { fail(error.message); }
    }).finally(function () {
      setBusy(false);
    });
  }

  function showResult(result) {
    var token = ++state.loadToken;
    heatImage = new Image();
    heatImage.onload = draw;
    heatImage.src = result.heatmap;
    showImage(result.image, token);

    var badge = $("mode-badge");
    badge.textContent = result.mode === "replay" ? "exported run" : "live inference";
    badge.hidden = false;

    $("result").dataset.state = "done";
    $("score").textContent = formatScore(result.score);
    $("threshold").textContent = "threshold " + formatScore(result.threshold) +
      " \u00b7 " + result.unit;
    var decision = $("decision");
    decision.textContent = result.decision;
    decision.dataset.decision = result.decision;
    if (result.mode === "replay") {
      $("latency").textContent = "n/a (replay)";
    } else {
      var latency = result.latencyMs.toFixed(1) + " ms";
      if (result.setupMs > 250) {
        latency += " (+" + (result.setupMs / 1000).toFixed(1) + " s model/bank setup)";
      }
      $("latency").textContent = latency;
      $("latency").title = "Inference only: excludes model loading, memory-bank build " +
        "(including the 25% coreset) and calibration threshold.";
    }
    $("method").textContent = result.label + " \u00b7 " +
      result.shots + "-shot \u00b7 seed " + result.seed;
    $("source").textContent = result.filename || result.source || "\u2014";
    $("notes").textContent = result.notes;
  }

  // -- controls ----------------------------------------------------------
  function applyBlend() {
    state.blend = Number($("opacity").value) / 100;
    draw();
  }

  function bindControls() {
    $("category").addEventListener("change", function () {
      resetStage();
      if (state.meta) { loadSamples(); }
    });
    $("shots").addEventListener("change", clearInspection);
    $("seed").addEventListener("change", clearInspection);
    $("opacity").addEventListener("input", applyBlend);
    $("run").addEventListener("click", inspect);
    document.addEventListener("keydown", function (event) {
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        event.preventDefault();
        inspect();
      }
    });
  }

  function showEnvironment(meta) {
    var env = $("env");
    var live = meta.methods.filter(function (m) { return m.live; }).length;
    var replay = meta.methods.filter(function (m) { return m.replay; }).length;
    env.textContent = (meta.dataset ? "VisA ready" : "VisA missing") +
      " \u00b7 " + live + " live \u00b7 " + replay + " replay";
    env.dataset.state = meta.dataset && (live || replay) ? "ok" : (meta.dataset ? "warn" : "error");
  }

  function boot() {
    bindControls();
    updateBlendLabel();
    api("/api/meta").then(function (meta) {
      state.meta = meta;
      fillSelect("category", meta.categories, meta.defaults.category);
      fillSelect("shots", meta.shots, meta.defaults.shots);
      fillSelect("seed", meta.seeds, meta.defaults.seed);
      renderMethods();
      showEnvironment(meta);
      var fallback = meta.methods.filter(function (m) { return m.enabled; })[0];
      var preferred = methodById(meta.defaults.method);
      if (!preferred || !preferred.enabled) { preferred = fallback; }
      if (preferred) { selectMethod(preferred.id); }
      $("run").disabled = true;
      if (!meta.dataset) {
        fail("Prepared VisA split not found. Set DATA_ROOT in demo/config.py or run the data preparation step.");
      }
      loadSamples();
    }).catch(function (error) {
      $("env").textContent = "server unreachable";
      $("env").dataset.state = "error";
      fail(error.message);
    });
  }

  boot();
})();
