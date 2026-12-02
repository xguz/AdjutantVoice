"""The playback control page served at /control by the MCP server."""

CONTROL_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AdjutantVoice</title>
<style>
  :root { --bg: #f6f7f9; --card: #fff; --text: #1d2330; --muted: #677085; --line: #e2e5eb;
          --accent: #2f6fde; --ok: #1f9d55; --warn: #c27c0e; --bad: #c43d3d; }
  @media (prefers-color-scheme: dark) {
    :root { --bg: #14171d; --card: #1d2129; --text: #e6e9ef; --muted: #959cab; --line: #2c313b;
            --accent: #6d9cf2; --ok: #3ccf7e; --warn: #e3a33a; --bad: #ec6b6b; }
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text);
         font: 15px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
  main { max-width: 560px; margin: 0 auto; padding: 24px 16px; }
  h1 { font-size: 20px; margin: 0 0 16px; display: flex; align-items: center; gap: 10px; }
  .dot { width: 12px; height: 12px; border-radius: 50%; background: var(--muted); }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 12px;
          padding: 16px; margin-bottom: 16px; }
  .state { font-weight: 600; text-transform: capitalize; }
  .now { color: var(--muted); margin-top: 4px; min-height: 1.45em; overflow-wrap: anywhere; }
  .buttons { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
  button { font: inherit; padding: 7px 14px; border-radius: 8px; border: 1px solid var(--line);
           background: var(--card); color: var(--text); cursor: pointer; }
  button:hover:not(:disabled) { border-color: var(--accent); }
  button:disabled { opacity: .45; cursor: default; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  .vol { display: flex; align-items: center; gap: 12px; }
  input[type=range] { flex: 1; accent-color: var(--accent); }
  ul { list-style: none; margin: 0; padding: 0; }
  li { display: flex; gap: 10px; align-items: baseline; padding: 8px 0; border-top: 1px solid var(--line); }
  li:first-child { border-top: 0; }
  li .text { flex: 1; overflow-wrap: anywhere; }
  li .meta { color: var(--muted); font-size: 13px; white-space: nowrap; }
  .empty { color: var(--muted); }
  .error { color: var(--bad); }
</style>
</head>
<body>
<main>
  <h1><span class="dot" id="dot"></span>AdjutantVoice</h1>
  <div class="card">
    <div class="state" id="state">Connecting…</div>
    <div class="now" id="now"></div>
    <div class="buttons">
      <button class="primary" id="toggle">Pause</button>
      <button id="skip">Skip</button>
      <button id="clear">Clear queue</button>
      <button id="mute">Mute</button>
    </div>
  </div>
  <div class="card vol">
    <span id="model">Model: not loaded</span>
    <button id="free">Free memory</button>
  </div>
  <div class="card vol">
    <label for="volume">Volume</label>
    <input type="range" id="volume" min="0" max="100" step="1" value="100">
    <span id="volval">100%</span>
  </div>
  <div class="card">
    <strong>Recent messages</strong>
    <ul id="history"></ul>
  </div>
</main>
<script>
const $ = (id) => document.getElementById(id);
const colors = { idle: "--accent", speaking: "--ok", paused: "--warn", muted: "--muted", down: "--bad" };
let dragging = false, volTimer = null;

async function post(action, body) {
  const r = await fetch("/control/" + action, {
    method: "POST", headers: { "X-AdjutantVoice": "1", "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined });
  if (r.ok) render(await r.json());
}

function render(s) {
  const state = s ? s.state : "down";
  $("dot").style.background = getComputedStyle(document.documentElement).getPropertyValue(colors[state]);
  $("state").textContent = s ? state + (s.queue.length ? ` · ${s.queue.length} queued` : "") : "Server not reachable";
  $("state").className = s ? "state" : "state error";
  $("now").textContent = s && s.current ? "“" + s.current.text + "”" : "";
  for (const id of ["toggle", "skip", "clear", "mute", "volume", "free"]) $(id).disabled = !s;
  $("model").textContent = "Model: " + (s ? modelText(s.model) : "unknown");
  if (!s) return;
  $("free").disabled = !(s.model && s.model.loaded && s.model.can_free);
  $("toggle").textContent = s.paused ? "Resume" : "Pause";
  $("mute").textContent = s.muted ? "Unmute" : "Mute";
  $("skip").disabled = !s.current;
  $("clear").disabled = !s.queue.length;
  if (!dragging) { $("volume").value = Math.round(s.volume * 100); $("volval").textContent = $("volume").value + "%"; }
  const ul = $("history"); ul.replaceChildren();
  if (!s.history.length) { const li = document.createElement("li"); li.className = "empty"; li.textContent = "Nothing yet."; ul.append(li); }
  for (const h of s.history.slice(0, 15)) {
    const li = document.createElement("li");
    const text = document.createElement("span"); text.className = "text"; text.textContent = h.text;
    const meta = document.createElement("span"); meta.className = "meta";
    meta.textContent = new Date(h.time * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) + " · " + h.status;
    li.append(text, meta);
    if (h.replayable) { const b = document.createElement("button"); b.textContent = "Replay"; b.onclick = () => post("replay", { id: h.id }); li.append(b); }
    ul.append(li);
  }
}

function modelText(m) {
  if (!m || !m.loaded) return "not loaded (starts with the next message)";
  return "loaded" + (m.memory_bytes ? ` · ${(m.memory_bytes / 2 ** 30).toFixed(1)} GB` : "");
}

async function poll() {
  try { const r = await fetch("/control/status"); render(r.ok ? await r.json() : null); }
  catch { render(null); }
}

$("toggle").onclick = () => post("toggle");
$("skip").onclick = () => post("skip");
$("clear").onclick = () => post("clear");
$("mute").onclick = () => post("toggle-mute");
$("free").onclick = () => post("free-memory");
$("volume").oninput = () => {
  dragging = true; $("volval").textContent = $("volume").value + "%";
  clearTimeout(volTimer);
  volTimer = setTimeout(async () => { await post("volume", { value: $("volume").value / 100 }); dragging = false; }, 150);
};
poll(); setInterval(poll, 1000);
</script>
</body>
</html>
"""
