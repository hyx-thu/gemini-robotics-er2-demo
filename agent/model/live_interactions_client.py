"""Gemini Live Interactions API client for full-duplex streaming (`gemini-live-duplex-1`).

Connects to `wss://generativelanguage.googleapis.com/v1beta/interactions/live`
and exposes the exact same streaming interface as `GeminiLiveApiStream`
(`Start`, `Send`, `HalfClose`, `Shutdown`, `GetStatus`) while translating
between the agent's internal BidiGenerateContent-shaped JSON dicts and the
Live Interactions API event protocol:

  Outbound (client -> server):
    setup                 -> interaction.create (lowercase thinking_level,
                             array speech_config, flat lowercase-type tools,
                             audio_config input_stream)
    realtimeInput.audio   -> input.audio.append (plus 200ms zero-PCM keepalive
                             while connected so full-duplex inference never
                             stalls or hits the 60s idle timeout)
    realtimeInput.video   -> input.video.append (rate-limited to <= 1 FPS)
    toolResponse          -> function_result (one event per functionResponse)
    realtimeInput.audioStreamEnd / clientContent -> ignored on Duplex 1
    HalfClose / Shutdown  -> interaction.complete before closing socket

  Inbound (server -> client):
    interaction.created / interaction.connected -> setupComplete
    output.audio.append                         -> serverContent.modelTurn PCM
    output.transcript.{start,delta,stop}        -> inputTranscription /
                                                   outputTranscription
    function_call                               -> toolCall.functionCalls
    interaction.status_update (status == idle)  -> serverContent.turnComplete
    interaction.requires_reconnection           -> goAway
"""

from __future__ import annotations

import base64
import json
import logging
import struct
import threading
import time
from typing import Any, Callable

import websocket

logger = logging.getLogger(__name__)

_LIVE_INTERACTIONS_WSS_URL = (
    "wss://generativelanguage.googleapis.com/v1beta/interactions/live"
)

# 100 ms of 16 kHz, 16-bit mono silence (3,200 zero bytes). Sent every 200 ms
# whenever the microphone is idle so full-duplex inference keeps running.
_SILENCE_CHUNK_B64 = base64.b64encode(b"\x00" * 3200).decode("ascii")
_SILENCE_INTERVAL_S = 0.2
_SILENCE_IDLE_THRESHOLD_S = 0.18
_VIDEO_MIN_INTERVAL_S = 0.95

_DUPLEX_ALLOWED_THINKING = frozenset({"low", "medium", "high"})

_DUPLEX_GREET_ADDENDUM = (
    "\n\n[FULL-DUPLEX LIVE MODE] Listen continuously and respond naturally by"
    " voice. You may be interrupted mid-sentence at any time — yield smoothly"
    " when the user speaks. Speak concisely in the user's language."
)


def _lowercase_schema(node: Any) -> Any:
  """Recursively convert Gemini UPPERCASE JSON Schema types to lowercase."""
  if isinstance(node, list):
    return [_lowercase_schema(item) for item in node]
  if not isinstance(node, dict):
    return node
  out: dict[str, Any] = {}
  for k, v in node.items():
    if k == "behavior":
      continue
    if k == "type" and isinstance(v, str):
      out[k] = v.lower()
    else:
      out[k] = _lowercase_schema(v)
  return out


# Tools that belong strictly to heartbeat / text-only sessions and add schema
# clutter on full-duplex Live Interactions streams (which have no heartbeats
# and stream native audio directly).
_DUPLEX_EXCLUDED_TOOLS = frozenset({"ack", "send_message"})


def convert_tools_to_interactions(tools: list[dict] | None) -> list[dict]:
  """Convert BidiGenerateContent tool groups to flat Live Interactions tools."""
  flat: list[dict] = []
  for group in tools or []:
    if not isinstance(group, dict):
      continue
    decls = group.get("functionDeclarations")
    if isinstance(decls, list):
      for decl in decls:
        if not isinstance(decl, dict) or not decl.get("name"):
          continue
        if decl["name"] in _DUPLEX_EXCLUDED_TOOLS:
          continue
        entry: dict[str, Any] = {
            "type": "function",
            "name": decl["name"],
            "description": decl.get("description", ""),
        }
        params = decl.get("parameters")
        if params is not None:
          entry["parameters"] = _lowercase_schema(params)
        flat.append(entry)
    elif (
        group.get("type") == "function"
        and group.get("name")
        and group.get("name") not in _DUPLEX_EXCLUDED_TOOLS
    ):
      flat.append(_lowercase_schema(group))
  return flat


def build_interaction_create(setup: dict) -> dict:
  """Translate a BidiGenerateContent `setup` dict into `interaction.create`."""
  model = str(setup.get("model") or "gemini-live-duplex-1").removeprefix(
      "models/"
  )
  si_parts = (setup.get("systemInstruction") or {}).get("parts") or []
  si_text = "\n".join(
      str(p.get("text", "")) for p in si_parts if isinstance(p, dict) and p.get("text")
  ).strip()
  if "duplex" in model.lower():
    si_text = (si_text + _DUPLEX_GREET_ADDENDUM).strip()

  gen = setup.get("generationConfig") or {}
  thinking_cfg = gen.get("thinkingConfig") or {}
  req_level = str(thinking_cfg.get("thinkingLevel") or "medium").lower()
  if req_level not in _DUPLEX_ALLOWED_THINKING:
    req_level = "medium"

  voice_name = (
      ((gen.get("speechConfig") or {}).get("voiceConfig") or {})
      .get("prebuiltVoiceConfig", {})
      .get("voiceName")
      or "Puck"
  )

  generation_config: dict[str, Any] = {
      "thinking_level": req_level,
      "speech_config": [{"voice": voice_name, "language": "en-US"}],
      "audio_config": {"input_stream": "audio/pcm;rate=16000"},
  }

  payload: dict[str, Any] = {
      "event_type": "interaction.create",
      "model": model,
      "store": False,
      "generation_config": generation_config,
  }
  if si_text:
    payload["system_instruction"] = si_text
  tools = convert_tools_to_interactions(setup.get("tools"))
  if tools:
    payload["tools"] = tools
  return payload


# pylint: disable=invalid-name


class LiveInteractionsApiStream:
  """WebSocket stream wrapper for the Gemini Live Interactions API."""

  def __init__(self, ws, *, enable_silence_keepalive: bool = True):
    self._ws = ws
    self._on_message: Callable[[dict], None] | None = None
    self._on_done: Callable[[], None] | None = None
    self._read_thread: threading.Thread | None = None
    self._keepalive_thread: threading.Thread | None = None
    self._send_lock = threading.Lock()
    self._stop_event = threading.Event()
    self._enable_silence_keepalive = enable_silence_keepalive
    self._connected = False
    self._interaction_id: str = ""
    self._last_audio_sent_at: float = 0.0
    self._last_video_sent_at: float = 0.0
    self._transcript_sources: dict[str, str] = {}
    self._had_output_since_idle = False

    # GeminiLiveApiStream-compatible diagnostics.
    self.close_code: int | None = None
    self.close_reason: str = ""
    self.closed: bool = False
    self.closed_locally: bool = False
    self.generation: int = 0
    self.model_resource_prefix: str | None = None

  def Start(
      self,
      on_message: Callable[[dict], None],
      on_done: Callable[[], None],
  ) -> None:
    self._on_message = on_message
    self._on_done = on_done
    self._read_thread = threading.Thread(target=self._read_loop, daemon=True)
    self._read_thread.start()
    if self._enable_silence_keepalive:
      self._keepalive_thread = threading.Thread(
          target=self._silence_keepalive_loop, daemon=True
      )
      self._keepalive_thread.start()

  def _send_json(self, payload: dict) -> None:
    raw = json.dumps(payload)
    with self._send_lock:
      if self.closed or self.closed_locally:
        return
      self._ws.send(raw)

  def _silence_keepalive_loop(self) -> None:
    """Continuously feed 16 kHz silence PCM when mic input is idle."""
    while not self._stop_event.wait(_SILENCE_INTERVAL_S):
      if self.closed or self.closed_locally:
        return
      if not self._connected:
        continue
      now = time.monotonic()
      if now - self._last_audio_sent_at < _SILENCE_IDLE_THRESHOLD_S:
        continue
      try:
        self._send_json({
            "event_type": "input.audio.append",
            "data": _SILENCE_CHUNK_B64,
        })
        self._last_audio_sent_at = time.monotonic()
      except Exception:  # pylint: disable=broad-except
        return

  def _emit(self, translated: dict) -> None:
    if self._on_message is not None and not self.closed:
      self._on_message(translated)

  def _translate_and_emit(self, msg: dict) -> bool:
    """Translate one Live Interactions server event; return False to stop loop."""
    event_type = str(msg.get("event_type") or "")

    if event_type in ("interaction.created", "interaction.connected"):
      interaction = msg.get("interaction") or {}
      self._interaction_id = str(
          msg.get("interaction_id") or interaction.get("id") or ""
      )
      self._connected = True
      logger.info(
          "Live Interactions session ready: %s (id=%s)",
          event_type,
          self._interaction_id,
      )
      self._emit({"setupComplete": {"sessionId": self._interaction_id}})
      return True

    if event_type == "output.audio.append":
      data = msg.get("data")
      if data:
        # Full-duplex streams send continuous silent/low-floor PCM even while
        # listening; only mark model output active on real audible speech
        # (or model transcript / tool calls) so idle ticks do not emit spurious
        # turnComplete events that split the user's speech bubble.
        try:
          raw = base64.b64decode(data)
          n = min(len(raw) // 2, 128)
          if n > 0:
            peak = max(abs(s) for s in struct.unpack_from(f"<{n}h", raw))
            if peak > 400:
              self._had_output_since_idle = True
        except Exception:  # pylint: disable=broad-except
          pass
        self._emit({
            "serverContent": {
                "modelTurn": {
                    "parts": [{
                        "inlineData": {
                            "mimeType": "audio/pcm;rate=24000",
                            "data": data,
                        }
                    }]
                }
            }
        })
      return True

    if event_type == "output.transcript.start":
      tid = str(msg.get("transcript_id") or "")
      src = str(msg.get("source") or "model").lower()
      if tid:
        self._transcript_sources[tid] = src
      return True

    if event_type == "output.transcript.delta":
      if str(msg.get("transcription_type") or "").lower() == "interim":
        return True
      text = str(msg.get("text") or "")
      if not text:
        return True
      tid = str(msg.get("transcript_id") or "")
      src = self._transcript_sources.get(
          tid, str(msg.get("source") or "model").lower()
      )
      if src == "user":
        payload: dict[str, Any] = {"text": text}
        if tid:
          payload["transcriptId"] = tid
        self._emit({"serverContent": {"inputTranscription": payload}})
      else:
        self._had_output_since_idle = True
        self._emit({"serverContent": {"outputTranscription": {"text": text}}})
      return True

    if event_type == "output.transcript.stop":
      tid = str(msg.get("transcript_id") or "")
      self._transcript_sources.pop(tid, None)
      return True

    if event_type == "function_call":
      call_id = str(msg.get("call_id") or "")
      name = str(msg.get("name") or "")
      arguments = msg.get("arguments")
      if not isinstance(arguments, dict):
        arguments = {}
      if name:
        self._had_output_since_idle = True
        logger.info(
            "Live Interactions function_call: name=%s call_id=%s", name, call_id
        )
        self._emit({
            "toolCall": {
                "functionCalls": [{
                    "id": call_id,
                    "name": name,
                    "args": arguments,
                }]
            }
        })
      return True

    if event_type == "interaction.status_update":
      status = str(msg.get("status") or "").lower()
      if status == "idle" and self._had_output_since_idle:
        self._had_output_since_idle = False
        self._emit({"serverContent": {"turnComplete": True}})
      return True

    if event_type == "interaction.requires_reconnection":
      logger.info("Live Interactions server requested reconnection")
      self._emit({"goAway": {"timeLeft": "5s"}})
      return True

    if event_type in ("interaction.completed", "interaction.complete"):
      logger.info("Live Interactions session completed by server")
      return False

    if event_type == "error":
      err_obj = msg.get("error") or msg
      err_msg = (
          err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
      )
      logger.warning("Live Interactions error event: %s", err_obj)
      if not self.close_reason and err_msg:
        self.close_reason = str(err_msg)
      return True

    return True

  def _read_loop(self) -> None:
    try:
      while True:
        opcode, data = self._ws.recv_data()
        if opcode == websocket.ABNF.OPCODE_CLOSE:
          code = 1000
          reason = ""
          if len(data) >= 2:
            code = struct.unpack("!H", data[0:2])[0]
            reason = data[2:].decode("utf-8", errors="replace")
          self.close_code = code
          self.close_reason = reason or self.close_reason
          logger.info(
              "Live Interactions WebSocket closed by server. code=%s, reason=%s",
              code,
              reason,
          )
          break

        if opcode not in (
            websocket.ABNF.OPCODE_TEXT,
            websocket.ABNF.OPCODE_BINARY,
        ):
          continue

        raw = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
        if not isinstance(raw, str):
          continue
        try:
          parsed_msg = json.loads(raw)
        except json.JSONDecodeError as e:
          logger.warning("Live Interactions invalid JSON: %s", e)
          continue

        if not isinstance(parsed_msg, dict):
          continue
        if not self._translate_and_emit(parsed_msg):
          break
    except Exception as e:  # pylint: disable=broad-except
      if self.closed_locally:
        logger.info("Live Interactions read loop ended after local close")
      else:
        logger.warning("Error in Live Interactions read loop: %s", e)
        if not self.close_reason:
          self.close_reason = f"{type(e).__name__}: {e}"
    finally:
      self._connected = False
      self._stop_event.set()
      self.closed = True
      if self._on_done:
        self._on_done()

  def Send(self, msg: Any) -> None:
    if self.closed or self.closed_locally or not isinstance(msg, dict):
      return
    if "setup" in msg:
      create_evt = build_interaction_create(msg["setup"])
      self._send_json(create_evt)
      return

    rt = msg.get("realtimeInput")
    if isinstance(rt, dict):
      audio = rt.get("audio")
      if isinstance(audio, dict) and audio.get("data"):
        self._send_json({
            "event_type": "input.audio.append",
            "data": audio["data"],
        })
        self._last_audio_sent_at = time.monotonic()
      video = rt.get("video")
      if isinstance(video, dict) and video.get("data"):
        now = time.monotonic()
        if now - self._last_video_sent_at >= _VIDEO_MIN_INTERVAL_S:
          self._send_json({
              "event_type": "input.video.append",
              "mime_type": video.get("mimeType") or "image/jpeg",
              "data": video["data"],
          })
          self._last_video_sent_at = now
      # audioStreamEnd is intentionally ignored: Duplex 1 forbids input.audio.stop.
      return

    tr = msg.get("toolResponse")
    if isinstance(tr, dict):
      for fr in tr.get("functionResponses") or []:
        if not isinstance(fr, dict):
          continue
        resp = fr.get("response")
        is_err = bool(isinstance(resp, dict) and resp.get("error"))
        self._send_json({
            "event_type": "function_result",
            "call_id": fr.get("id") or "",
            "name": fr.get("name") or "",
            "is_error": is_err,
            "result": resp if resp is not None else {},
        })
      return

    if "clientContent" in msg:
      # Duplex 1 does not accept mid-session discrete text turns (`input`).
      logger.debug(
          "Ignoring discrete clientContent turn on Live Interactions Duplex stream"
      )

  def _send_complete_and_close(self) -> None:
    self.closed_locally = True
    self._connected = False
    self._stop_event.set()
    try:
      with self._send_lock:
        if not self.closed:
          try:
            self._ws.send(json.dumps({"event_type": "interaction.complete"}))
          except Exception:  # pylint: disable=broad-except
            pass
          self._ws.close()
    except Exception as e:  # pylint: disable=broad-except
      logger.warning("LiveInteractionsApiStream close error: %s", e)

  def HalfClose(self) -> None:
    self._send_complete_and_close()

  def GetStatus(self) -> Any:
    return None

  def Shutdown(self) -> None:
    self._send_complete_and_close()


class LiveInteractionsApiClient:
  """Client for the Gemini Live Interactions API over WSS."""

  def __init__(self, api_key: str | None = None):
    if not api_key:
      raise ValueError(
          "api_key is required for the Gemini Live Interactions API endpoint."
      )
    self._api_key = api_key
    self._url = _LIVE_INTERACTIONS_WSS_URL
    logger.info("LiveInteractionsApiClient initialized -> %s", self._url)

  def create_stream(self) -> LiveInteractionsApiStream:
    ws = websocket.create_connection(
        self._url,
        header={
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        },
    )
    logger.info(
        "WebSocket connection established to Gemini Live Interactions API"
    )
    return LiveInteractionsApiStream(ws)
