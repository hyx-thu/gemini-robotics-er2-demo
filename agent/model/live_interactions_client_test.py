"""Unit tests for LiveInteractionsApiStream and multi-region model upgrades."""

from __future__ import annotations

import json
import queue
import unittest

import websocket

from model import cascade_client
from model import live_api_client
from model import live_interactions_client
from model import tts_client
from model import vertex_rest


class _FakeWebSocket:

  def __init__(self):
    self.sent: list[dict] = []
    self._incoming: queue.Queue = queue.Queue()
    self.closed = False

  def push_server_event(self, payload: dict) -> None:
    self._incoming.put((websocket.ABNF.OPCODE_TEXT, json.dumps(payload)))

  def push_close(self) -> None:
    self._incoming.put((websocket.ABNF.OPCODE_CLOSE, b"\x03\xe8"))

  def send(self, raw: str) -> None:
    self.sent.append(json.loads(raw))

  def recv_data(self):
    return self._incoming.get(timeout=5)

  def close(self) -> None:
    self.closed = True
    self.push_close()


class LiveInteractionsClientTest(unittest.TestCase):

  def test_build_interaction_create_lowercases_schema_and_strips_behavior(self):
    setup = {
        "model": "models/gemini-live-duplex-1",
        "systemInstruction": {"parts": [{"text": "You are a robot."}]},
        "generationConfig": {
            "thinkingConfig": {"thinkingLevel": "MINIMAL"},
            "speechConfig": {
                "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Aoede"}}
            },
        },
        "tools": [{
            "functionDeclarations": [{
                "name": "detect",
                "description": "Detect an object",
                "behavior": "NON_BLOCKING",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "x": {"type": "INTEGER"},
                        "box": {
                            "type": "ARRAY",
                            "items": {"type": "NUMBER"},
                        },
                    },
                    "required": ["x"],
                },
            }]
        }],
    }
    evt = live_interactions_client.build_interaction_create(setup)
    self.assertEqual("interaction.create", evt["event_type"])
    self.assertEqual("gemini-live-duplex-1", evt["model"])
    self.assertFalse(evt["store"])
    # MINIMAL is unsupported on Duplex 1 -> clamped to medium.
    self.assertEqual("medium", evt["generation_config"]["thinking_level"])
    self.assertEqual(
        [{"voice": "Aoede", "language": "en-US"}],
        evt["generation_config"]["speech_config"],
    )
    self.assertEqual(
        {"input_stream": "audio/pcm;rate=16000"},
        evt["generation_config"]["audio_config"],
    )
    self.assertIn("FULL-DUPLEX LIVE MODE", evt["system_instruction"])
    self.assertEqual(1, len(evt["tools"]))
    tool = evt["tools"][0]
    self.assertEqual("function", tool["type"])
    self.assertNotIn("behavior", tool)
    self.assertEqual("object", tool["parameters"]["type"])
    self.assertEqual("integer", tool["parameters"]["properties"]["x"]["type"])
    self.assertEqual(
        "number", tool["parameters"]["properties"]["box"]["items"]["type"]
    )

  def test_outbound_and_inbound_event_translation(self):
    ws = _FakeWebSocket()
    stream = live_interactions_client.LiveInteractionsApiStream(
        ws, enable_silence_keepalive=False
    )
    received: list[dict] = []
    done_flag = []
    stream.Start(received.append, lambda: done_flag.append(True))

    # 1. Setup -> interaction.create
    stream.Send({"setup": {"model": "models/gemini-live-duplex-1"}})
    self.assertEqual("interaction.create", ws.sent[-1]["event_type"])

    # 2. Audio / video / ignored audioStreamEnd & clientContent / toolResponse
    stream.Send({"realtimeInput": {"audio": {"data": "AAAA"}}})
    self.assertEqual(
        {"event_type": "input.audio.append", "data": "AAAA"}, ws.sent[-1]
    )
    stream.Send({"realtimeInput": {"audioStreamEnd": True}})
    stream.Send({"clientContent": {"turns": [{"role": "user", "parts": [{"text": "hi"}]}]}})
    # Neither audioStreamEnd nor clientContent should emit any WS message.
    self.assertEqual(2, len(ws.sent))

    stream.Send({
        "realtimeInput": {
            "video": {"mimeType": "image/jpeg", "data": "JPG1"}
        }
    })
    self.assertEqual("input.video.append", ws.sent[-1]["event_type"])
    # Second frame immediately after is rate-limited (<1 FPS).
    stream.Send({
        "realtimeInput": {
            "video": {"mimeType": "image/jpeg", "data": "JPG2"}
        }
    })
    self.assertEqual(3, len(ws.sent))

    stream.Send({
        "toolResponse": {
            "functionResponses": [{
                "id": "call-1",
                "name": "stand",
                "response": {"ok": True},
            }]
        }
    })
    self.assertEqual(
        {
            "event_type": "function_result",
            "call_id": "call-1",
            "name": "stand",
            "is_error": False,
            "result": {"ok": True},
        },
        ws.sent[-1],
    )

    # 3. Inbound server events -> BidiGenerateContent-shaped dicts
    ws.push_server_event({
        "event_type": "interaction.created",
        "interaction_id": "ix-123",
    })
    ws.push_server_event({
        "event_type": "output.audio.append",
        "data": "PCM24K",
    })
    ws.push_server_event({
        "event_type": "output.transcript.start",
        "transcript_id": "t-u1",
        "source": "user",
    })
    ws.push_server_event({
        "event_type": "output.transcript.delta",
        "transcript_id": "t-u1",
        "text": "hello",
        "transcription_type": "interim",  # ignored
    })
    ws.push_server_event({
        "event_type": "output.transcript.delta",
        "transcript_id": "t-u1",
        "text": "hello robot",
        "transcription_type": "final",
    })
    ws.push_server_event({
        "event_type": "output.transcript.start",
        "transcript_id": "t-m1",
        "source": "model",
    })
    ws.push_server_event({
        "event_type": "output.transcript.delta",
        "transcript_id": "t-m1",
        "text": "Hi there!",
    })
    ws.push_server_event({
        "event_type": "function_call",
        "call_id": "fc-9",
        "name": "make_gesture",
        "arguments": {"gesture": "high_wave"},
    })
    ws.push_server_event({
        "event_type": "interaction.status_update",
        "status": "idle",
    })
    ws.push_server_event({"event_type": "interaction.requires_reconnection"})
    ws.push_close()
    stream._read_thread.join(timeout=3)  # pylint: disable=protected-access

    self.assertEqual({"setupComplete": {"sessionId": "ix-123"}}, received[0])
    self.assertEqual(
        "PCM24K",
        received[1]["serverContent"]["modelTurn"]["parts"][0]["inlineData"]["data"],
    )
    self.assertEqual(
        {
            "serverContent": {
                "inputTranscription": {
                    "text": "hello robot",
                    "transcriptId": "t-u1",
                }
            }
        },
        received[2],
    )
    self.assertEqual(
        {"serverContent": {"outputTranscription": {"text": "Hi there!"}}},
        received[3],
    )
    self.assertEqual(
        {
            "toolCall": {
                "functionCalls": [{
                    "id": "fc-9",
                    "name": "make_gesture",
                    "args": {"gesture": "high_wave"},
                }]
            }
        },
        received[4],
    )
    self.assertEqual({"serverContent": {"turnComplete": True}}, received[5])
    self.assertEqual({"goAway": {"timeLeft": "5s"}}, received[6])
    self.assertTrue(done_flag)

  def test_shutdown_sends_interaction_complete(self):
    ws = _FakeWebSocket()
    stream = live_interactions_client.LiveInteractionsApiStream(
        ws, enable_silence_keepalive=False
    )
    stream.Shutdown()
    self.assertTrue(ws.closed)
    self.assertEqual({"event_type": "interaction.complete"}, ws.sent[-1])

  def test_default_upgraded_models_and_vertex_hosts(self):
    self.assertEqual("gemini-transcribe-live-1", cascade_client.ASR_MODEL)
    self.assertEqual("gemini-3.8-flash-lite-tts", tts_client._DEFAULT_GEMINI_TTS_MODEL)  # pylint: disable=protected-access
    self.assertEqual("aiplatform.googleapis.com", vertex_rest.vertex_host("global"))
    self.assertEqual("aiplatform.us.rep.googleapis.com", vertex_rest.vertex_host("us"))
    self.assertEqual("aiplatform.eu.rep.googleapis.com", vertex_rest.vertex_host("eu"))
    self.assertEqual("us-central1-aiplatform.googleapis.com", vertex_rest.vertex_host("us-central1"))
    self.assertIn("v1beta", live_api_client._LIVE_API_WSS_URL)  # pylint: disable=protected-access
    client = live_api_client.make_client("models/gemini-live-duplex-1", "test-key")
    self.assertIsInstance(client, live_interactions_client.LiveInteractionsApiClient)


if __name__ == "__main__":
  unittest.main()
