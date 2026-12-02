"""
AdjutantVoice MCP Server — OmniVoice TTS exposed via FastMCP.

Tools:
  tts_file    — synthesise a text file → returns an audio file path on disk
  tts_stream  — synthesise a text snippet → returns raw MP3 bytes
  tts_speak   — synthesise text and queue it for playback on the server machine

Playback (pause, mute, volume, skip, history) can be controlled over HTTP at
/control — used by the tray app (``av tray``).

Run via the unified CLI:
  av mcp start                                # streamable-http (default)
  av mcp start --transport stdio             # stdio, for MCP clients that launch the server
  av mcp start [--transport stdio|streamable-http] [--port PORT]

Run directly:
  python -m adjutantvoice.mcp                 # streamable-http (default)

MCP port is configured via AV_MCP_PORT (default: 8222 — see config.py),
or overridden with --port.

"""

from __future__ import annotations

import asyncio
import io
import sys
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import soundfile as sf
from fastmcp import FastMCP, Context
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response

from adjutantvoice import engine
from adjutantvoice.config import settings
from adjutantvoice.control_page import CONTROL_PAGE
from adjutantvoice.player import get_player


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def _lifespan(server: FastMCP):
    settings.tts_output_dir.mkdir(parents=True, exist_ok=True)
    engine.load()
    try:
        yield
    finally:
        engine.unload()


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------

mcp = FastMCP(
    name="AdjutantVoice TTS",
    lifespan=_lifespan,
)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@mcp.tool(
    name="tts_file",
    description=(
        "Read plain text from a local file and synthesise it with the "
        "Adjutant voice clone. Returns the absolute path to the resulting "
        "MP3 file written to disk."
    ),
)
def tts_file(text_file_path: str, ctx: Context) -> str:
    """Synthesise the contents of a text file and save the audio to disk.

    The output MP3 is written to ``settings.tts_output_dir`` with a random
    hex filename.

    Args:
        text_file_path: Absolute or relative path to a UTF-8 text file.

    Returns:
        Absolute path to the generated MP3 file.

    Raises:
        FileNotFoundError: If ``text_file_path`` does not exist.
    """
    src = Path(text_file_path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Text file not found: {src}")

    text = src.read_text(encoding="utf-8")
    mp3_bytes = engine.synthesize(text)

    out_path = settings.tts_output_dir / f"{uuid.uuid4().hex}.mp3"
    out_path.write_bytes(mp3_bytes)
    return str(out_path.resolve())


@mcp.tool(
    name="tts_stream",
    description=(
        "Synthesise a short section of text with the Adjutant voice clone "
        "and return the audio as raw MP3 bytes. Useful when the caller wants "
        "to handle the audio data directly rather than write it to disk."
    ),
)
def tts_stream(text: str, ctx: Context) -> bytes:
    """Synthesise text and return raw MP3 bytes.

    Args:
        text: The text to convert to speech.

    Returns:
        Raw MP3 audio data as bytes.
    """
    return engine.synthesize(text)


@mcp.tool(
    name="tts_speak",
    description=(
        "Synthesise text with the Adjutant voice clone and play it aloud on the "
        "server machine's speakers. Returns as soon as the clip is queued; clips "
        "play one at a time, and the user can pause, mute or skip them."
    ),
)
def tts_speak(text: str, ctx: Context) -> str:
    """Synthesise text and queue it for playback on the server's speakers.

    Returns once the clip is queued, not when it has finished playing, so the
    caller isn't held up (or stuck while playback is paused). Clips play in
    the order the calls arrived — see :mod:`adjutantvoice.player`.

    Args:
        text: The text to speak aloud.

    Returns:
        A short status string, e.g. ``'Queued 3.2 s of audio.'``, or a note
        that nothing will play because the player is muted.
    """
    player = get_player()
    # Take a place in line on arrival, so clips play in the order they were
    # requested; synthesis still overlaps with an earlier clip's playback.
    clip = player.reserve(text)
    if clip is None:
        return "Muted: the message was not spoken."
    try:
        mp3_bytes, duration_s = engine.synthesize_with_duration(text)
        samples, sample_rate = sf.read(io.BytesIO(mp3_bytes), dtype="float32", always_2d=True)
    except BaseException:
        player.cancel(clip)
        raise
    ahead = player.fill(clip, samples.mean(axis=1), sample_rate)
    if clip.status == "dropped":
        return "Muted: the message was not spoken."
    notes = []
    if player.paused:
        notes.append("playback is paused")
    if ahead:
        notes.append(f"{ahead} clip(s) ahead of it")
    return f"Queued {duration_s} s of audio" + (f" ({', '.join(notes)})." if notes else ".")


# ---------------------------------------------------------------------------
# Playback control (HTTP, for the tray app and the control page)
# ---------------------------------------------------------------------------
#
#   GET  /control/status          player state, queue and recent clips (JSON)
#   POST /control/<action>        pause, resume, toggle, skip, clear, mute, unmute,
#                                 toggle-mute, volume {"value": 0..1}, replay {"id": n},
#                                 free-memory (stop the model worker now)
#   GET  /control                 a small control page
#
# Only for this machine: the Host header must be localhost (blocks DNS rebinding)
# and POSTs need an X-AdjutantVoice header, which a web page on another origin
# can't send without a CORS preflight this server never approves.

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]"}
_ACTIONS = {
    "pause": lambda p, _: p.pause(),
    "resume": lambda p, _: p.resume(),
    "toggle": lambda p, _: p.toggle_pause(),
    "skip": lambda p, _: p.skip(),
    "clear": lambda p, _: p.clear(),
    "mute": lambda p, _: p.set_muted(True),
    "unmute": lambda p, _: p.set_muted(False),
    "toggle-mute": lambda p, _: p.set_muted(not p.muted),
    "volume": lambda p, body: p.set_volume(body["value"]),
    "replay": lambda p, body: p.replay(int(body["id"])),
}


def _is_local(request: Request) -> bool:
    host = request.headers.get("host", "")
    host = host.rsplit(":", 1)[0] if not host.endswith("]") else host
    return host in _LOCAL_HOSTS


@mcp.custom_route("/control/status", methods=["GET"], include_in_schema=False)
async def control_status(request: Request) -> Response:
    if not _is_local(request):
        return JSONResponse({"error": "forbidden"}, status_code=403)
    return JSONResponse(_status())


def _status() -> dict:
    """Player status plus whether the model is in memory (``model``)."""
    return {**get_player().status(), "model": engine.worker_status()}


def _free_memory() -> None:
    # A request in progress holds the engine until it finishes; don't make the
    # caller wait for that. The tray and the control page poll, so they see the
    # model go once it has.
    stopper = threading.Thread(target=engine.free_memory, name="adjutantvoice-free-memory", daemon=True)
    stopper.start()
    stopper.join(3)


@mcp.custom_route("/control/{action}", methods=["POST"], include_in_schema=False)
async def control_action(request: Request) -> Response:
    if not _is_local(request) or request.headers.get("x-adjutantvoice") != "1":
        return JSONResponse({"error": "forbidden"}, status_code=403)
    name = request.path_params["action"]
    if name == "free-memory":
        await asyncio.to_thread(_free_memory)
        return JSONResponse(_status())
    action = _ACTIONS.get(name)
    if action is None:
        return JSONResponse({"error": "unknown action"}, status_code=404)
    try:
        body = await request.json() if await request.body() else {}
        action(get_player(), body)
    except (KeyError, TypeError, ValueError) as exc:
        return JSONResponse({"error": f"bad request: {exc}"}, status_code=400)
    return JSONResponse(_status())


@mcp.custom_route("/control", methods=["GET"], include_in_schema=False)
async def control_page(request: Request) -> Response:
    if not _is_local(request):
        return JSONResponse({"error": "forbidden"}, status_code=403)
    return HTMLResponse(CONTROL_PAGE)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def start(transport: str = "streamable-http", port: int = settings.mcp_port):
    """Start the MCP server.

    Called by ``__main__`` when the module is run directly. The normal
    entry point for end users is ``av mcp`` via the CLI (``cli.py``).

    Args:
        transport: FastMCP transport name. ``'stdio'`` for
            Claude Desktop / Claude Code; ``'streamable-http'`` (default) for
            remote HTTP clients.
        port: Port to listen on when using an HTTP transport. Defaults
            to ``settings.mcp_port`` (``AV_MCP_PORT`` env var).
    """
    if transport == "stdio":
        mcp.run()
    else:
        use_selector_loop_on_windows()
        mcp.run(transport=transport, port=port)


def use_selector_loop_on_windows() -> None:
    """Serve HTTP on asyncio's selector event loop on Windows.

    The default Proactor loop closes the listening socket for good when an
    accept fails with any OSError — e.g. WinError 64 when a client vanishes
    mid-connection around sleep/resume — so the process keeps running but
    refuses every new connection. The selector loop skips such connections.
    """
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


if __name__ == "__main__":
    start()