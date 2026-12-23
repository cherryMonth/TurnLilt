"use strict";
(() => {
  let token = location.hash.slice(1);
  history.replaceState(null, "", location.pathname + location.search);

  const el = id => document.getElementById(id);
  const text = (id, value) => { el(id).textContent = value; };
  const status = message => text("status", message);
  const soundStatus = message => text("audio-status", message);
  function notice(message = "") {
    text("notice", message);
    el("notice").hidden = !message;
  }

  let ws, online = false, stopping = false;
  let session = null, track = null, cancelling = false, rowNumber = 0;
  const bars = Array.from({length: 48}, () =>
    el("bars").appendChild(document.createElement("i")));
  const fmt = seconds => String(Math.floor(seconds / 60)).padStart(2, "0")
    + ":" + String(Math.floor(seconds % 60)).padStart(2, "0");

  function idleHint() {
    return el("consent").checked ? "可以开始了。听写时会收录周围所有人声。" : "请确认独处后再开始听写。";
  }

  function render() {
    const busy = !!session || stopping;
    const mic = session?.stage === "active";
    const waiting = session?.stage === "opening";
    el("consent").disabled = busy || !online;
    el("listen").disabled = busy || !online || !el("consent").checked;
    el("stop").disabled = !session && !track;
    el("panic").hidden = el("stop").disabled;
    el("clear").disabled = busy || !rowNumber;
    ["interruption", "end-ms", "policy", "semantic"].forEach(id => { el(id).disabled = busy; });
    el("review-text").dataset.empty = {
      auto: "有低分字词时才复核。两稿分别保留。",
      average: "按整句平均分复核，可能漏掉个别错字。",
      always: "每句都会复核，实时稿会保留。",
      off: "已关闭句末复核。"
    }[el("policy").value];
    el("mic-state").classList.toggle("active", mic);
    text("mic-state", mic ? "麦克风开启" : waiting ? "等待麦克风" : "麦克风关闭");
    const audioLocked = !online || !!track || cancelling || stopping;
    const count = Array.from(el("tts-text").value).length;
    text("count", count + " / 180");
    el("tts").disabled = audioLocked || !el("tts-text").value.trim() || count > 180;
    el("demo").disabled = audioLocked;
    const canResume = track?.stage === "held" && track.manual;
    el("play").disabled = !online || (!canResume && track?.stage !== "ready");
    text("play-label", canResume ? "继续播放" : "播放");
    const gap = Number(el("end-ms").value);
    const extra = gap === 960 ? 0.256 : gap === 1024 ? 0.192 : gap === 1088 ? 0.128 : 0.416;
    text("semantic-hint", (gap === 2016 ? "仅用于长口述，相邻短句可能合并。" : "") +
      (el("semantic").checked ? "话没说完时最多再等 " + extra + " 秒。" : "仅按静音时间断句。"));
    text("barge-hint", ({
      natural: "先暂停，认出简短附和后续播。不确定时可点继续播放。按 Esc 立即停止。",
      voice: "一听到人声就停播，附和也会打断。",
      words: "先压低音量，识别到 3 字词后停播。",
      patient: "先压低音量，识别到 6 字词后停播。"
    })[el("interruption").value]);
    el("cancel").disabled = !track;
  }

  function send(payload) {
    if (ws?.readyState !== WebSocket.OPEN) return false;
    try {
      ws.send(payload instanceof ArrayBuffer ? payload : JSON.stringify(payload));
      return true;
    } catch {
      disconnected();
      return false;
    }
  }

  function closeMic(s) {
    s.abort.abort();
    s.handle?.stop();
    s.handle = null;
    clearTimeout(s.safetyTimer);
    clearInterval(s.meterTimer);
    el("bars").classList.remove("hot");
    for (const bar of bars) bar.removeAttribute("data-level");
  }

  function stopInput(message, notify = true) {
    const s = session;
    if (!s) return;
    session = null;
    closeMic(s);
    el("consent").checked = false;
    if (notify && online) {
      stopping = true;
      send({op: "stop"});
    }
    for (const row of s.rows.values()) {
      clearPreview(row);
      if (row.review === true && !row.reviewed) showDecision(row, "已停止复核");
    }
    if (message) status(message);
    text("draft-state", "");
    text("review-state", "");
    render();
  }

  function stopSound(message, notify = true) {
    const current = track;
    if (!current) return;
    track = null;
    clearTimeout(current.timer);
    if (current.player) {
      const player = current.player;
      player.onplaying = player.onended = player.onerror = null;
      player.pause();
      player.removeAttribute("src");
      player.load();
      URL.revokeObjectURL(current.url);
    }
    if (online && current.bot) send({op: "bot", playing: false});
    if (notify && online && current.op === "tts") {
      cancelling = true;
      send({op: "cancel"});
    }
    soundStatus(message);
    render();
  }

  function stopAll(message) {
    const hadConsent = el("consent").checked;
    stopSound("试听已停止");
    stopInput(message);
    el("consent").checked = false;
    if (hadConsent && !stopping) status(idleHint());
    render();
  }

  function disconnected() {
    if (el("connection").dataset.state === "offline") return;
    online = false;
    stopping = cancelling = false;
    el("connection").dataset.state = "offline";
    text("connection", "已断开");
    stopAll("连接中断，已停止收音。");
    status("连接已断开，请重新运行 TurnLilt 试玩入口。");
    if (ws && ws.readyState < WebSocket.CLOSING) ws.close();
    token = "";
    render();
  }

  function requestInput() {
    if (!online || session || stopping || document.hidden || !el("consent").checked) return;
    notice();
    const policy = el("policy").value;
    const s = {stage: "wait", abort: new AbortController(), samples: 0,
      current: null, rows: new Map(), review: policy !== "off", peak: 0,
      interruption: el("interruption").value};
    session = s;
    text("clock", "00:00");
    status("本机正在准备，请稍候…");
    s.safetyTimer = setTimeout(() => {
      if (session === s) stopAll("已达 90 秒上限，收音和试听均已停止。");
    }, 90000);
    const request = {
      op: "start", mode: "manual", consent: true, policy, review: s.review,
      semantic: el("semantic").checked, interruption: s.interruption, end_ms: Number(el("end-ms").value)
    };
    s.request = request;
    if (!send({...request, op: "prepare"})) disconnected();
    render();
  }

  function onSamples(s, samples) {
    if (session !== s || s.stage !== "active" || !online || document.hidden) return;
    if (ws.bufferedAmount > 64000) {
      stopAll("处理暂时跟不上收音，已停止以免积压。");
      return;
    }
    const limit = 90 * 16000;
    for (let pos = 0; pos < samples.length && session === s;) {
      const n = Math.min(3200, samples.length - pos, limit - s.samples);
      if (n <= 0) break;
      const bytes = new ArrayBuffer(2 * n);
      const view = new DataView(bytes);
      for (let i = 0; i < n; i++) {
        const value = Math.max(-1, Math.min(1, samples[pos + i] || 0));
        s.peak = Math.max(s.peak, Math.abs(value));
        view.setInt16(2 * i, Math.round(value * (value < 0 ? 32768 : 32767)), true);
      }
      if (!send(bytes)) return disconnected();
      pos += n;
      s.samples += n;
      if (s.samples === limit) {
        stopAll("已达 90 秒上限，收音和试听均已停止。");
        return;
      }
    }
  }

  async function capture() {
    const s = session;
    if (!s || s.stage !== "wait" || !online || document.hidden) return;
    s.stage = "opening";
    status("请在浏览器中允许本次使用麦克风。");
    render();
    try {
      const handle = await window.TurnLiltCapture.start(s.abort.signal,
        samples => onSamples(s, samples),
        () => { if (session === s) stopAll("音频输入已中断。"); });
      if (s !== session || s.abort.signal.aborted || document.hidden || !online) {
        handle?.stop();
        if (session === s) stopAll("已取消收音。");
        return;
      }
      s.stage = "active";
      s.handle = handle;
      s.started = performance.now();
      status("正在听写，请自然说话。");
      el("bars").classList.add("hot");
      for (const bar of bars) bar.dataset.level = "0";
      s.meterTimer = setInterval(() => {
        if (session !== s || s.stage !== "active") return;
        const elapsed = (performance.now() - s.started) / 1000;
        text("clock", fmt(elapsed));
        if (elapsed >= 90) return stopAll("已达 90 秒上限，收音和试听均已停止。");
        for (let i = 0; i < bars.length - 1; i++)
          bars[i].dataset.level = bars[i + 1].dataset.level;
        bars[bars.length - 1].dataset.level = String(Math.min(6, Math.round(Math.sqrt(s.peak) * 9)));
        s.peak = 0;
      }, 100);
      render();
    } catch {
      if (session !== s) return;
      stopAll("没有开始录音。");
      notice("麦克风不可用，请检查浏览器权限和音频输入设备。");
    }
  }

  function testTone() {
    const sampleRate = 16000, phraseSeconds = 2, repeats = 9;
    const phrase = new Int16Array(sampleRate * phraseSeconds);
    for (let i = 0; i < phrase.length; i++) {
      const t = i / sampleRate;
      const envelope = Math.min(1, t * 20, (phraseSeconds - t) * 20);
      phrase[i] = Math.round(2300 * envelope * Math.sin(2 * Math.PI * (t < 1 ? 330 : 440) * t));
    }
    const size = 2 * phrase.length * repeats;
    const bytes = new ArrayBuffer(44 + size);
    const view = new DataView(bytes);
    const fourcc = (offset, value) => {
      for (let i = 0; i < 4; i++) view.setUint8(offset + i, value.charCodeAt(i));
    };
    fourcc(0, "RIFF");
    view.setUint32(4, 36 + size, true);
    fourcc(8, "WAVE");
    fourcc(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    fourcc(36, "data");
    view.setUint32(40, size, true);
    for (let i = 0; i < phrase.length; i++) view.setInt16(44 + i * 2, phrase[i], true);
    const data = new Uint8Array(bytes, 44);
    for (let repeat = 1; repeat < repeats; repeat++) {
      data.copyWithin(repeat * phrase.byteLength, 0, phrase.byteLength);
    }
    return bytes;
  }

  function requestSound(op) {
    if (!online || track || cancelling || document.hidden || el(op).disabled) return;
    notice();
    const t = {stage: "waiting", op, bot: false, key: Symbol("audio")};
    track = t;
    if (op === "demo") return receiveSound(testTone());
    t.timer = setTimeout(() => {
      if (track === t) stopSound("等待超时，已取消");
    }, 90000);
    soundStatus("正在本机合成…");
    if (!send({op, text: el("tts-text").value.trim()})) disconnected();
    render();
  }

  function receiveSound(bytes) {
    const t = track;
    if (!t || t.stage !== "waiting" || !online || document.hidden || cancelling) return;
    clearTimeout(t.timer);
    t.url = URL.createObjectURL(new Blob([bytes], {type: "audio/wav"}));
    t.stage = "ready";
    const player = t.player = new Audio();
    player.preload = "none";
    player.onplaying = () => {
      if (track !== t || document.hidden || !online) return;
      if (t.stage === "held" || player.paused) return;
      t.stage = "playing";
      if (!t.bot) send({op: "bot", playing: true});
      t.bot = true;
      soundStatus("正在播放");
      render();
    };
    player.onended = () => {
      if (track === t) stopSound("播放完毕", false);
    };
    player.onerror = () => {
      if (track === t) stopSound("音频不可用，请重试");
    };
    player.src = t.url;
    soundStatus(t.op === "demo" ? "测试音已就绪" : "语音已就绪");
    render();
  }

  async function resume(t) {
    if (!online || !t || track !== t || document.hidden || cancelling || stopping ||
        t.stage !== "held" || session?.stage !== "active" || (!t.manual && session.current?.turn !== t.heldTurn)) return;
    t.stage = "resuming";
    t.manual = false;
    delete t.heldTurn;
    render();
    try { await t.player.play(); }
    catch { if (track === t && t.stage === "resuming") stopSound("未能续播，请重试"); }
  }

  async function play() {
    const t = track;
    if (t?.stage === "held" && t.manual) return resume(t);
    if (!online || t?.stage !== "ready" || document.hidden) return;
    t.stage = "starting";
    t.timer = setTimeout(() => {
      if (track === t) stopSound("播放达到上限，已停止");
    }, 90000);
    render();
    try { await t.player.play(); }
    catch { if (track === t) stopSound("未能播放，请重试"); }
  }

  function updateText(current, lane, value) {
    if (!value || !value.trim()) return;
    const container = el(lane);
    const follow = container.scrollHeight - container.scrollTop - container.clientHeight < 35;
    if (!current.number) current.number = ++rowNumber;
    if (!current[lane]) {
      current[lane] = document.createElement("p");
      current[lane].dataset.turn = String(current.turn);
      current[lane].dataset.n = String(current.number).padStart(2, "0");
      const next = Array.from(container.children).find(row => Number(row.dataset.n) > current.number);
      container.insertBefore(current[lane], next || null);
    }
    current[lane].textContent = value;
    if (follow) container.scrollTop = container.scrollHeight;
  }

  function showDecision(row, label) {
    const score = Number.isFinite(row.score) ? " · 模型分数 " + row.score.toFixed(3) : "";
    updateText(row, "review-text", label + score);
    const line = row["review-text"];
    line.classList.add("decision");
    line.dataset.decision = row.review ? "review" : "skip";
  }

  // Only insert a single missing Chinese clause boundary. Never replace
  // letters, numeric separators, spaces, names, symbols, or any existing mark.
  function compareBreak(raw, checked) {
    if (!raw || !checked) return -1;
    const read = value => {
      const stops = new Map();
      let body = "", index = 0;
      for (const c of value) {
        if ("，。！？；".includes(c)) stops.set(body.length, {c, index});
        else if (!/\s/u.test(c)) body += c;
        index += c.length;
      }
      stops.delete(body.length);
      return {body, stops};
    };
    if (!/^[\p{Script=Han}，。！？；\s]+$/u.test(raw + checked)) return -1;
    const a = read(raw), b = read(checked);
    if (!a.body || a.body !== b.body || b.stops.size !== a.stops.size + 1) return -1;
    for (const i of a.stops.keys()) if (!b.stops.has(i)) return -1;
    const pos = [...b.stops.keys()].find(i => !a.stops.has(i));
    if (!pos || b.stops.get(pos).c !== "，") return -1;
    let n = 0, idx = 0;
    for (const c of raw) {
      idx += c.length;
      if (/\p{Script=Han}/u.test(c)) n += c.length;
      if (n === pos) return idx;
    }
    return -1;
  }

  function showBreak(row) {
    const line = row.draft, proof = row["review-text"];
    if (!row.final || !row.reviewed || !line || !proof || line.dataset.break) return;
    const raw = line.textContent, idx = compareBreak(raw, proof.textContent);
    if (proof.dataset.decision === "done") {
      const skeleton = v => v.toLowerCase().replace(/\s+/gu, "")
        .replace(/[。？！；!?;]|(?<!\d)[，,.]|[，,.](?!\d)/gu, "");
      if (skeleton(raw) !== skeleton(proof.textContent)) {
        proof.dataset.conflict = "true";
        proof.title = "两稿文字有差异，请核对改口和数字";
      }
    }
    if (idx < 0) return;
    line.dataset.break = "suggestion";
    const change = document.createElement("mark");
    change.textContent = "，";
    change.title = "复核稿建议在这里停顿";
    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "punct-toggle";
    const paint = suggested => {
      if (suggested) line.replaceChildren(raw.slice(0, idx), change, raw.slice(idx));
      else line.textContent = raw;
      line.dataset.break = suggested ? "suggestion" : "original";
      toggle.textContent = suggested ? "建议断句 · 看原稿" : "原稿 · 看建议";
      toggle.setAttribute("aria-pressed", String(suggested));
    };
    toggle.onclick = () => paint(line.dataset.break !== "suggestion");
    line.after(toggle);
    paint(true);
  }

  function clearPreview(row) {
    if (row?.draft?.dataset.preview === "true") {
      row.draft.remove();
      row.draft = null;
    }
  }

  function turnEvent(msg) {
    const s = session;
    if (!s || s.stage !== "active" || document.hidden || !Number.isInteger(msg.turn)) return;
    if (msg.event === "authorized" && (!s.current || msg.turn > s.current.turn)) {
      clearPreview(s.current);
      s.current = {turn: msg.turn, number: ++rowNumber, audioKey: track?.bot ? track.key : null};
      s.rows.set(msg.turn, s.current);
      if (s.interruption === "natural" && track && !track.manual &&
          ["playing", "resuming", "held"].includes(track.stage)) {
        track.stage = "held";
        track.heldTurn = msg.turn;
        track.manual = false;
        if (!track.player.paused) track.player.pause();
        soundStatus("已暂停，正在听你说");
        render();
      } else if (s.interruption !== "voice" && track?.stage === "playing") {
        track.duckedTurn = msg.turn;
        track.player.volume = .18;
        soundStatus("已临时压低音量");
      }
      status("正在听写，请自然说话。");
      text("draft-state", "识别中");
      text("review-state", s.review ? "等待停顿" : "已关闭");
      return;
    }
    const c = s.current;
    // A segment boundary can arrive before its final transcript and
    // interruption. Wait for the decision issued by the start strategy.
    if (msg.event === "segment-stop") {
      const row = s.rows.get(msg.turn);
      if (row?.draft?.dataset.preview === "true") {
        clearPreview(row);
        if (row === c) text("draft-state", "识别中");
      }
      return;
    }
    if (["short-final","hold-final","empty-final"].includes(msg.event)) {
      if (c?.turn !== msg.turn || !track || c.audioKey !== track.key || s.interruptedTurn >= msg.turn) return;
      if (track.stage === "held" && track.heldTurn === msg.turn) {
        if (msg.event === "short-final" && c.final) resume(track);
        else {
          track.manual = true;
          soundStatus(msg.event === "empty-final" ? "没听清，已暂停" : "已暂停，可手动继续");
          render();
        }
      } else if (track.duckedTurn === msg.turn) {
        track.player.volume = 1;
        delete track.duckedTurn;
        soundStatus("正在播放");
      }
      return;
    }
    if (msg.event === "interrupt") {
      if (s.interruptedTurn >= msg.turn || (c && (msg.turn < c.turn || (msg.turn === c.turn && c.ended)))) return;
      s.interruptedTurn = msg.turn;
      if (track && track.key === c?.audioKey) {
        stopSound("已被说话打断");
        status("已停止试听，继续听写。");
      }
      return;
    }
    const row = s.rows.get(msg.turn);
    if (!row) return;
    // Only final results and decisions may update earlier rows in this listening session.
    const current = row === c;
    switch (msg.event) {
      case "preview":
        if (!current || row.ended || row.final || row.draft || !msg.text?.trim()) break;
        updateText(row, "draft", msg.text);
        row.draft.dataset.preview = "true";
        text("draft-state", "预览 · 待确认");
        break;
      case "live":
      case "draft":
        if (row.final || (msg.event === "live" && (!current || row.ended))) break;
        updateText(row, "draft", msg.text);
        if (row.draft) delete row.draft.dataset.preview;
        row.final = msg.event === "draft";
        showBreak(row);
        if (current) text("draft-state", row.final ? "已成稿" : "识别中");
        break;
      case "decision": {
        if (row.reviewed || row.review !== undefined || typeof msg.review !== "boolean") break;
        row.review = s.review && msg.review;
        row.score = msg.score;
        const label = row.review ? "正在复核" : "已跳过复核";
        showDecision(row, label);
        if (current) text("review-state", label);
        break;
      }
      case "review": {
        if (!s.review || row.reviewed || row.review === false) break;
        const result = msg.text?.trim();
        updateText(row, "review-text", result || "未返回复核稿");
        const line = row["review-text"];
        line.classList.remove("decision");
        line.dataset.decision = "done";
        if (Number.isFinite(row.score)) line.title = "模型分数 " + row.score.toFixed(3);
        const panes = [el("review-text"),el("draft")].filter(
          v => v.scrollHeight - v.scrollTop - v.clientHeight < 35);
        row.reviewed = true;
        showBreak(row);
        if (current) text("review-state", line.dataset.conflict ? "请核对" : result ? "已复核" : "无结果");
        for (const pane of panes) pane.scrollTop = pane.scrollHeight;
        break;
      }
      case "end":
        row.ended = true;
        if (current) {
          status("本句已结束，继续收音。");
          if (s.review && !row.reviewed && row.review === undefined)
            text("review-state", "等待结果");
        }
        break;
    }
  }

  function onMessage({data}) {
    if (ws.readyState !== WebSocket.OPEN) return;
    if (typeof data !== "string") return receiveSound(data);
    let msg;
    try { msg = JSON.parse(data); }
    catch { return; }
    switch (msg?.event) {
      case "ready":
        online = true;
        el("connection").dataset.state = "ready";
        text("connection", "本机已连接");
        status(idleHint());
        break;
      case "prepared": {
        const s = session;
        if (!s?.request || s.stage !== "wait" || !online || stopping || document.hidden ||
            s.abort.signal.aborted || !el("consent").checked) return;
        const request = s.request;
        s.request = null;
        if (!send(request)) disconnected();
        return;
      }
      case "listen": return capture();
      case "stopped":
        if (stopping) stopping = false;
        else if (session) {
          stopInput("本次收音已停止。", false);
          stopSound("试听已停止");
        }
        break;
      case "cancelled":
        cancelling = false;
        break;
      case "error":
        stopSound("试听已停止");
        stopInput("本次收音已结束。");
        notice(msg.message || "本机处理失败，请稍后重试。");
        break;
      case "tts-error":
        if (track && !cancelling) {
          stopSound("未能生成音频", false);
          notice(msg.message || "语音处理失败，请重试。");
        }
        break;
      default: return turnEvent(msg);
    }
    render();
  }

  el("consent").onchange = () => { status(idleHint()); render(); };
  for (const name of ["policy","semantic","interruption","end-ms"]) el(name).onchange = render;
  let speechRequested = false;
  el("tts-text").oninput = event => {
    render();
    if (event.isTrusted && online && !document.hidden && !speechRequested &&
        el("tts-text").value.trim()) speechRequested = send({op: "warm-tts"});
  };
  el("listen").onclick = event => { if (event.isTrusted) requestInput(); };
  el("panic").onclick = el("stop").onclick = () => stopAll("已停止收音和试听。");
  el("demo").onclick = event => { if (event.isTrusted) requestSound("demo"); };
  el("tts").onclick = event => { if (event.isTrusted) requestSound("tts"); };
  el("play").onclick = event => { if (event.isTrusted) play(); };
  el("cancel").onclick = () => stopSound("试听已取消");
  el("clear").onclick = () => {
    if (session) return;
    el("draft").replaceChildren();
    el("review-text").replaceChildren();
    rowNumber = 0;
    render();
  };
  document.addEventListener("keydown", e => {
    if (e.key === "Escape") stopAll("已停止收音和试听。");
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stopAll("页面已转入后台，收音和试听均已停止。");
  });
  window.addEventListener("pagehide", () => {
    stopAll();
    disconnected();
  });

  el("consent").checked = false;
  render();
  if (!token || location.hostname !== "127.0.0.1") return disconnected();
  try {
    ws = new WebSocket("ws://" + location.host + "/voice");
    ws.binaryType = "arraybuffer";
    ws.onopen = () => {
      send({op: "auth", token});
      token = "";
    };
    ws.onmessage = onMessage;
    ws.onclose = ws.onerror = disconnected;
  } catch { disconnected(); }
})();
