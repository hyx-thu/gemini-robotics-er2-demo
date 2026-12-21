"""Tests for thinking level resolution."""

import unittest

import server
import session_config


class ThinkingLevelResolutionTest(unittest.TestCase):

  def test_model_default_level_is_used(self):
    for model_name, spec in session_config.KNOWN_MODELS.items():
      with self.subTest(model=model_name):
        self.assertEqual(
            spec.thinking_level,
            server.resolve_thinking_level(model_name),
        )

  def test_session_override_takes_precedence(self):
    # Use a model that supports thinking; unsupported ones always pin "none".
    model = "gemini-robotics-er-2-streaming-preview"
    override = "high"
    self.assertEqual(
        override,
        server.resolve_thinking_level(model, session_override=override),
    )

  def test_unknown_model_gets_global_default(self):
    self.assertEqual(
        session_config.DEFAULT_THINKING_LEVEL,
        server.resolve_thinking_level("some-unknown-model"),
    )

  def test_robotics_er_defaults_to_low(self):
    """The Robotics-ER streaming model (our default) thinks at 'low'."""
    for model in (
        "gemini-robotics-er-2-streaming-preview",
        "models/gemini-robotics-er-2-streaming-preview",
    ):
      with self.subTest(model=model):
        self.assertEqual("low", server.resolve_thinking_level(model))

  def test_gemini_4_live_defaults_to_low_thinking(self):
    """gemini-4-live defaults to 'low' (Hydrogen Thinker-Talker) and allows none/minimal."""
    self.assertEqual("low", server.resolve_thinking_level("gemini-4-live"))
    self.assertEqual("none", server.resolve_thinking_level("gemini-4-live", "none"))
    self.assertEqual("minimal", server.resolve_thinking_level("gemini-4-live", "minimal"))
    self.assertEqual("high", server.resolve_thinking_level("gemini-4-live", "xhigh"))
    self.assertEqual("none", server.resolve_thinking_level("gemini-4-live+er2"))

  def test_every_ui_level_is_accepted_as_override(self):
    """Every option in the UI dropdown must round-trip through resolution."""
    for level in session_config.THINKING_LEVELS:
      with self.subTest(level=level):
        self.assertEqual(
            level,
            server.resolve_thinking_level(
                "gemini-robotics-er-2-streaming-preview", session_override=level
            ),
        )

  def test_models_prefix_stripped(self):
    """Ensure models/ prefix is stripped for lookup."""
    model = next(iter(session_config.KNOWN_MODELS))
    self.assertEqual(
        session_config.KNOWN_MODELS[model].thinking_level,
        server.resolve_thinking_level(f"models/{model}"),
    )

  def test_all_levels_are_valid(self):
    """All THINKING_LEVELS should be accepted."""
    for level in session_config.THINKING_LEVELS:
      with self.subTest(level=level):
        result = server.resolve_thinking_level("any-model", session_override=level)
        self.assertEqual(level, result)


if __name__ == "__main__":
  unittest.main()


class ThinkingSupportGuardTest(unittest.TestCase):
  """Models that reject thinkingConfig must always resolve to 'none'."""

  def test_unsupported_model_ignores_override(self):
    for model in ("gemini-4-live+er2", "gemini-3.8-live"):
      for override in (None, "none", "low", "high"):
        with self.subTest(model=model, override=override):
          self.assertEqual(
              "none",
              server.resolve_thinking_level(model, override),
          )
          self.assertEqual(
              "none",
              server.resolve_thinking_level(f"models/{model}", override),
          )

  def test_supported_model_honours_override(self):
    self.assertEqual(
        "high",
        server.resolve_thinking_level(
            "gemini-robotics-er-2-streaming-preview", "high"
        ),
    )


class ModelCapabilityTest(unittest.TestCase):
  """Setup payload must never contain fields a model rejects with 1007."""

  def test_response_modality_is_clamped_for_text_only_models(self):
    self.assertEqual(
        "TEXT",
        server.resolve_response_modality(
            "models/gemini-robotics-er-2-streaming-preview", "AUDIO"
        ),
    )
    self.assertEqual(
        "AUDIO", server.resolve_response_modality("gemini-4-live", "AUDIO")
    )
    self.assertEqual(
        "AUDIO", server.resolve_response_modality("gemini-3.8-live", "AUDIO")
    )

  def test_gemini_4_live_mode_switching_and_legacy_behavior(self):
    import asyncio
    import session_manager

    class FakeStream:
      def __init__(self):
        self.sent = []

      def Send(self, d):
        self.sent.append(d)

    tool = {"functionDeclarations": [
        {"name": "drive", "behavior": "BLOCKING", "parameters": {}},
        {"name": "ack", "behavior": "NON_BLOCKING", "parameters": {}},
    ]}

    async def setup_for(model, thinking_level=None):
      resolved_level = server.resolve_thinking_level(model, thinking_level)
      sm = session_manager.SessionManager.__new__(session_manager.SessionManager)
      sm.model = model
      sm.tools = [tool]
      sm.supports_blocking_tools = session_config.supports_blocking_tools_for(
          model, resolved_level
      )
      sm.thinking_level = resolved_level
      sm.system_instruction = "si"
      sm.developer_instruction = ""
      sm.response_modality = server.resolve_response_modality(model, "AUDIO")
      sm.stream = FakeStream()
      sm._setup_complete = asyncio.Event()  # pylint: disable=protected-access
      await sm._send_setup()  # pylint: disable=protected-access
      return sm.stream.sent[0]["setup"]

    # Gemini 4 Live fast mode (none / minimal): Talker-only, preserves BLOCKING/NON_BLOCKING.
    g4_none = asyncio.run(setup_for("models/gemini-4-live", "none"))
    self.assertFalse(session_config.uses_thinker_talker("models/gemini-4-live", "none"))
    self.assertTrue(session_config.supports_blocking_tools_for("models/gemini-4-live", "none"))
    self.assertNotIn("thinkingConfig", g4_none["generationConfig"])
    self.assertEqual("BLOCKING", g4_none["tools"][0]["functionDeclarations"][0]["behavior"])
    self.assertEqual("NON_BLOCKING", g4_none["tools"][0]["functionDeclarations"][1]["behavior"])

    g4_min = asyncio.run(setup_for("models/gemini-4-live", "minimal"))
    self.assertFalse(session_config.uses_thinker_talker("models/gemini-4-live", "minimal"))
    self.assertEqual({"thinkingLevel": "MINIMAL"}, g4_min["generationConfig"]["thinkingConfig"])
    self.assertEqual("BLOCKING", g4_min["tools"][0]["functionDeclarations"][0]["behavior"])

    # Gemini 4 Live deeper thinking (low/medium/high): Hydrogen Thinker-Talker -> all NON_BLOCKING.
    for lvl in ("low", "medium", "high"):
      g4_think = asyncio.run(setup_for("models/gemini-4-live", lvl))
      self.assertTrue(session_config.uses_thinker_talker("models/gemini-4-live", lvl))
      self.assertFalse(session_config.supports_blocking_tools_for("models/gemini-4-live", lvl))
      self.assertEqual(
          {"thinkingLevel": lvl.upper(), "includeThoughts": True},
          g4_think["generationConfig"]["thinkingConfig"],
      )
      decls = g4_think["tools"][0]["functionDeclarations"]
      self.assertTrue(all(d.get("behavior") == "NON_BLOCKING" for d in decls))

    # Legacy 3.8 Live specs still remain safe if passed via custom model input.
    for model in ("gemini-3.8-live", "gemini-3.8-live-extended-thinking"):
      with self.subTest(model=model):
        setup = asyncio.run(setup_for(model))
        decls = setup["tools"][0]["functionDeclarations"]
        if "extended-thinking" in model:
          self.assertTrue(all(d.get("behavior") == "NON_BLOCKING" for d in decls))
        else:
          self.assertTrue(all("behavior" not in d for d in decls))
        self.assertEqual(["drive", "ack"], [d["name"] for d in decls])
        self.assertEqual({}, setup["inputAudioTranscription"])
        self.assertEqual({}, setup["outputAudioTranscription"])

    er_setup = asyncio.run(setup_for("gemini-robotics-er-2-streaming-preview"))
    decls = er_setup["tools"][0]["functionDeclarations"]
    self.assertEqual("BLOCKING", decls[0]["behavior"])
    self.assertEqual({}, er_setup["inputAudioTranscription"])
    self.assertNotIn("outputAudioTranscription", er_setup)
    # Original declarations are untouched (handler keeps blocking semantics).
    self.assertEqual("BLOCKING", tool["functionDeclarations"][0]["behavior"])

  def test_strips_text_only_comms_rules_for_native_audio(self):
    from agent import agent as agent_lib
    for name in ("robot", "spot"):
      ag = agent_lib.Agent.from_name(name)
      self.assertEqual("robot", ag.name)
      stripped = server._strip_text_only_comms_rules(ag.developer_instruction)  # pylint: disable=protected-access
      self.assertNotIn("You MUST NOT reply directly with text or audio", stripped)
      self.assertNotIn("talk to the user via the `send_message` tool", stripped)
      self.assertNotIn("send_message(target='user'", stripped)
      self.assertNotIn('send_message(target="user"', stripped)
      self.assertIn("LANGUAGE RULE", stripped)
      self.assertIn("Always speak and reply in the SAME language", stripped)
    for removed in ("human", "tinybot"):
      with self.assertRaises(ValueError):
        agent_lib.Agent.from_name(removed)

  def test_er2_routes_to_gemini_platform_vertex(self):
    import os
    from unittest import mock
    from model import live_api_client
    from model import vertex_rest

    self.assertIn("gemini-robotics-er-2-preview", vertex_rest.VERTEX_REST_MODELS)
    self.assertIn("gemini-robotics-er-2-preview", live_api_client.CASCADE_MODELS)
    self.assertIn(
        "gemini-robotics-er-2-streaming-preview",
        live_api_client.VERTEX_LIVE_MODELS,
    )
    self.assertEqual(
        "global",
        live_api_client.vertex_live_location(
            "models/gemini-robotics-er-2-streaming-preview"
        ),
    )
    with mock.patch.dict(
        os.environ,
        {"VERTEX_PROJECT": "test-proj", "LIVE_BACKEND": ""},
        clear=False,
    ), mock.patch.object(vertex_rest, "_token", return_value="tok"):
      self.assertTrue(
          live_api_client.uses_vertex(
              "models/gemini-robotics-er-2-streaming-preview"
          )
      )
      self.assertTrue(
          vertex_rest.uses_vertex("models/gemini-robotics-er-2-preview")
      )
      url, headers, backend = vertex_rest.endpoint(
          "models/gemini-robotics-er-2-preview", "generateContent", "k"
      )
      self.assertEqual("vertex", backend)
      self.assertEqual(
          "https://aiplatform.googleapis.com/v1/projects/test-proj/"
          "locations/global/publishers/google/models/"
          "gemini-robotics-er-2-preview:generateContent",
          url,
      )
      self.assertEqual("Bearer tok", headers["Authorization"])

  def test_thirty_voices_and_affective_audio_setup(self):
    import asyncio
    from fastapi import testclient
    from agent import agent as agent_lib
    from model import tts_client
    import session_manager

    # 1. All 30 official prebuilt voices match _GEMINI_PREBUILT_VOICES (14F + 16M).
    self.assertEqual(30, len(session_config.GEMINI_VOICES))
    self.assertEqual(
        {v["name"].lower() for v in session_config.GEMINI_VOICES},
        tts_client._GEMINI_PREBUILT_VOICES,  # pylint: disable=protected-access
    )
    females = [v for v in session_config.GEMINI_VOICES if v["gender"] == "Female"]
    males = [v for v in session_config.GEMINI_VOICES if v["gender"] == "Male"]
    self.assertEqual(14, len(females))
    self.assertEqual(16, len(males))
    self.assertEqual("Zephyr", session_config.normalize_voice_name("en-US-Chirp3-HD-Zephyr"))
    self.assertEqual("Aoede", session_config.normalize_voice_name("aoede"))
    self.assertEqual("Puck", session_config.normalize_voice_name("unknown-voice"))

    # 2. Affective mode strips anti-emotion persona damper in AUDIO mode.
    ag = agent_lib.Agent.from_name("robot")
    aff_di = server._strip_text_only_comms_rules(ag.developer_instruction, affective_dialog=True)  # pylint: disable=protected-access
    self.assertNotIn("without role-play, catchphrases, or exaggerated enthusiasm", aff_di)
    self.assertIn("natural human warmth", aff_di)
    neutral_di = server._strip_text_only_comms_rules(ag.developer_instruction, affective_dialog=False)  # pylint: disable=protected-access
    self.assertIn("without role-play, catchphrases, or exaggerated enthusiasm", neutral_di)

    # 3. _send_setup configures speechConfig + temperature without 1007 on 3.8,
    #    and enables wire enableAffectiveDialog on 2.5 native-audio models.
    class FakeStream:
      def __init__(self):
        self.sent = []

      def Send(self, d):
        self.sent.append(d)

    async def build_audio_setup(model, voice, affective):
      sm = session_manager.SessionManager.__new__(session_manager.SessionManager)
      sm.model = model
      sm.tools = []
      sm.supports_blocking_tools = False
      sm.thinking_level = "none"
      sm.system_instruction = "si"
      sm.developer_instruction = "di"
      sm.response_modality = "AUDIO"
      sm.voice_name = voice
      sm.affective_dialog = affective
      sm.stream = FakeStream()
      sm._setup_complete = asyncio.Event()  # pylint: disable=protected-access
      await sm._send_setup()  # pylint: disable=protected-access
      return sm.stream.sent[0]["setup"]

    s38 = asyncio.run(build_audio_setup("models/gemini-3.8-live", "Sulafat", True))
    self.assertEqual(
        "Sulafat",
        s38["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"],
    )
    self.assertEqual(1.0, s38["generationConfig"]["temperature"])
    self.assertNotIn("enableAffectiveDialog", s38["generationConfig"])

    s38_off = asyncio.run(build_audio_setup("models/gemini-3.8-live", "Charon", False))
    self.assertEqual(
        "Charon",
        s38_off["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"],
    )
    self.assertEqual(0.7, s38_off["generationConfig"]["temperature"])
    self.assertNotIn("enableAffectiveDialog", s38_off["generationConfig"])

    s25 = asyncio.run(build_audio_setup("models/gemini-2.5-flash-native-audio-latest", "Zephyr", True))
    self.assertTrue(s25["generationConfig"]["enableAffectiveDialog"])
    self.assertEqual(
        "Zephyr",
        s25["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"],
    )

    # 4. REST endpoints expose all 30 voices & persist voice/affective settings.
    app = server.create_app(server.ServerConfig(api_key="test-key"))
    client = testclient.TestClient(app)
    defs = client.get("/api/server_defaults").json()
    self.assertEqual(30, len(defs["voices"]))
    self.assertEqual("Puck", defs["default_voice"])
    self.assertTrue(defs["affective_dialog"])

    upd = client.post(
        "/api/config/voice",
        json={"voice_name": "Aoede", "affective_dialog": False},
    ).json()
    self.assertTrue(upd["success"])
    self.assertEqual("Aoede", upd["voice_name"])
    self.assertFalse(upd["affective_dialog"])

    acfg = client.get("/api/agent_config/robot").json()
    self.assertEqual("Aoede", acfg["voice_name"])
    self.assertFalse(acfg["affective_dialog"])
    self.assertEqual(30, len(acfg["voices"]))

  def test_hydrogen_model_modes_and_thinking_guards(self):
    import os
    from unittest import mock
    from fastapi import testclient
    from core import er_orchestrator
    from model import live_api_client
    from model import vertex_rest

    # 1. Registry & routing: new GA lineup (gemini-live-1, gemini-live-duplex-1,
    #    gemini-helium, gemini-4-neon, gemini-live-1+er2) + legacy compatibility.
    self.assertIn("gemini-live-1", session_config.KNOWN_MODELS)
    self.assertIn("gemini-live-duplex-1", session_config.KNOWN_MODELS)
    self.assertIn("gemini-helium", session_config.KNOWN_MODELS)
    self.assertIn("gemini-4-neon", session_config.KNOWN_MODELS)
    self.assertIn("gemini-live-1+er2", session_config.KNOWN_MODELS)
    self.assertNotIn("gemini-4-live+hydrogen", session_config.KNOWN_MODELS)
    self.assertIn("gemini-helium", vertex_rest.VERTEX_REST_MODELS)
    self.assertIn("gemini-4-neon", vertex_rest.VERTEX_REST_MODELS)
    self.assertIn("gemini-4-hydrogen", vertex_rest.VERTEX_REST_MODELS)
    self.assertIn("gemini-transcribe-1", vertex_rest.VERTEX_REST_MODELS)
    self.assertIn("gemini-embedding-2", vertex_rest.VERTEX_REST_MODELS)
    self.assertIn("gemini-helium", live_api_client.CASCADE_MODELS)
    self.assertIn("gemini-4-neon", live_api_client.CASCADE_MODELS)
    self.assertIn("gemini-4-hydrogen", live_api_client.CASCADE_MODELS)
    self.assertTrue(live_api_client.uses_live_interactions("models/gemini-live-duplex-1"))
    self.assertTrue(session_config.is_full_duplex("models/gemini-live-duplex-1"))
    self.assertFalse(session_config.is_full_duplex("models/gemini-live-1"))
    self.assertIsNone(
        live_api_client.orchestrator_model("models/gemini-4-live+hydrogen")
    )
    self.assertEqual(
        "gemini-robotics-er-2-preview",
        live_api_client.orchestrator_model("models/gemini-live-1+er2"),
    )
    self.assertEqual(
        "gemini-live-1",
        live_api_client.wire_model("models/gemini-live-1+er2"),
    )
    self.assertEqual(
        "gemini-robotics-er-2-preview",
        live_api_client.orchestrator_model("models/gemini-4-live+er2"),
    )
    self.assertEqual(
        "gemini-4-live",
        live_api_client.wire_model("models/gemini-4-live+er2"),
    )
    self.assertFalse(live_api_client.uses_vertex("models/gemini-live-1"))
    self.assertFalse(live_api_client.uses_vertex("models/gemini-4-live"))

    # 2. Vertex-first endpoints (global for Helium/Neon/Hydrogen, us rep for Transcribe/Embedding).
    with mock.patch.dict(
        os.environ,
        {"VERTEX_PROJECT": "test-proj", "LIVE_BACKEND": ""},
        clear=False,
    ), mock.patch.object(vertex_rest, "_token", return_value="tok"):
      self.assertTrue(vertex_rest.uses_vertex("models/gemini-helium"))
      self.assertTrue(vertex_rest.uses_vertex("models/gemini-4-neon"))
      self.assertTrue(vertex_rest.uses_vertex("models/gemini-4-hydrogen"))
      url, headers, backend = vertex_rest.endpoint(
          "models/gemini-4-neon", "generateContent", "k"
      )
      self.assertEqual("vertex", backend)
      self.assertEqual(
          "https://aiplatform.googleapis.com/v1/projects/test-proj/"
          "locations/global/publishers/google/models/"
          "gemini-4-neon:generateContent",
          url,
      )
      self.assertEqual("Bearer tok", headers["Authorization"])
      t_url, _, t_backend = vertex_rest.endpoint(
          "models/gemini-transcribe-1", "generateContent", "k"
      )
      self.assertEqual("vertex", t_backend)
      self.assertEqual(
          "https://aiplatform.us.rep.googleapis.com/v1/projects/test-proj/"
          "locations/us/publishers/google/models/"
          "gemini-transcribe-1:generateContent",
          t_url,
      )

    # 3. Thinking level guards:
    #    - Neon / Hydrogen accept low..xhigh and clamp none/minimal -> low.
    #    - Helium accepts minimal..xhigh and clamps none -> low.
    #    - Duplex 1 accepts low/medium/high (default medium).
    for ok_level in ("low", "medium", "high", "xhigh"):
      self.assertEqual(
          ok_level,
          server.resolve_thinking_level("models/gemini-4-neon", ok_level),
      )
      self.assertEqual(
          {"thinkingLevel": ok_level.upper()},
          session_config.build_rest_thinking_config("gemini-4-neon", ok_level),
      )
    for bad_level in ("none", "minimal"):
      self.assertEqual(
          "low",
          server.resolve_thinking_level("models/gemini-4-neon", bad_level),
      )
      cfg = session_config.build_rest_thinking_config("gemini-4-neon", bad_level)
      self.assertEqual({"thinkingLevel": "LOW"}, cfg)
      self.assertNotIn("thinkingBudget", cfg)

    self.assertEqual("minimal", server.resolve_thinking_level("models/gemini-helium", "minimal"))
    self.assertEqual("xhigh", server.resolve_thinking_level("models/gemini-helium", "xhigh"))
    self.assertEqual("low", server.resolve_thinking_level("models/gemini-helium", "none"))

    self.assertEqual("medium", server.resolve_thinking_level("models/gemini-live-duplex-1"))
    self.assertEqual("medium", server.resolve_thinking_level("models/gemini-live-duplex-1", "minimal"))
    self.assertEqual("high", server.resolve_thinking_level("models/gemini-live-duplex-1", "xhigh"))
    self.assertEqual("minimal", server.resolve_thinking_level("models/gemini-live-1"))
    self.assertTrue(session_config.uses_thinker_talker("models/gemini-live-1", "low"))
    self.assertFalse(session_config.uses_thinker_talker("models/gemini-live-1", "minimal"))
    self.assertFalse(session_config.supports_blocking_tools_for("models/gemini-live-1", "low"))
    self.assertTrue(session_config.supports_blocking_tools_for("models/gemini-live-1", "minimal"))

    # ER2 still clamps unsupported xhigh -> high cleanly.
    self.assertEqual(
        "high",
        server.resolve_thinking_level(
            "gemini-robotics-er-2-streaming-preview", "xhigh"
        ),
    )

    # 4. Composite Live+Hydrogen orchestrator labels itself "Hydrogen".
    orch = er_orchestrator.ErOrchestrator(
        session=object(),
        model="gemini-4-hydrogen",
        api_key="k",
        system_instruction="si",
        tools=[],
        thinking_level="none",
    )
    self.assertEqual("Hydrogen", orch._tag)  # pylint: disable=protected-access
    self.assertEqual("hydrogen", orch._agent_id)  # pylint: disable=protected-access

    # 5. /api/server_defaults exposes the upgraded GA model lineup + thinking levels.
    app = server.create_app(server.ServerConfig(api_key="test-key"))
    client = testclient.TestClient(app)
    defs = client.get("/api/server_defaults").json()
    self.assertIn("gemini-live-1", defs["models"])
    self.assertIn("gemini-live-duplex-1", defs["models"])
    self.assertIn("gemini-helium", defs["models"])
    self.assertIn("gemini-4-neon", defs["models"])
    self.assertIn("gemini-live-1+er2", defs["models"])
    self.assertNotIn("gemini-4-live+hydrogen", defs["models"])
    self.assertNotIn("gemini-4-argon", defs["models"])
    self.assertNotIn("gemini-3.8-live", defs["models"])
    self.assertNotIn("gemini-3.8-live-extended-thinking", defs["models"])
    self.assertEqual(
        ["none", "minimal", "low", "medium", "high"],
        defs["thinking"]["gemini-live-1"]["levels"],
    )
    self.assertEqual(
        ["low", "medium", "high"],
        defs["thinking"]["gemini-live-duplex-1"]["levels"],
    )
    self.assertEqual(
        ["minimal", "low", "medium", "high", "xhigh"],
        defs["thinking"]["gemini-helium"]["levels"],
    )
    self.assertEqual(
        ["low", "medium", "high", "xhigh"],
        defs["thinking"]["gemini-4-neon"]["levels"],
    )
    self.assertEqual("TEXT", server.resolve_response_modality("models/gemini-helium", "AUDIO"))
    self.assertEqual("TEXT", server.resolve_response_modality("models/gemini-4-neon", "AUDIO"))
    self.assertEqual("AUDIO", server.resolve_response_modality("models/gemini-live-1", "AUDIO"))
    self.assertEqual("AUDIO", server.resolve_response_modality("models/gemini-live-duplex-1", "AUDIO"))

  def test_legacy_heartbeat_loop_respects_idle_skip_and_native_audio_generation(self):
    import os
    # 1. index.html defaults the event-driven checkbox to checked and disables
    #    Update Instructions until loadAgentConfig() populates the form.
    index_path = os.path.join(os.path.dirname(__file__), "ui", "index.html")
    with open(index_path, encoding="utf-8") as f:
      html = f.read()
    self.assertIn(
        'id="config-use-event-driven-heartbeat" checked', html
    )
    self.assertIn(
        'id="update-prompt-btn" class="btn btn-primary" disabled', html
    )
    # 2. session_manager legacy heartbeat branch guards against idle-skip and
    #    active native-audio generation / user speech / thinker in progress.
    sm_path = os.path.join(os.path.dirname(__file__), "session_manager.py")
    with open(sm_path, encoding="utf-8") as f:
      sm_src = f.read()
    legacy_part = sm_src.split("# Legacy fixed-interval heartbeat", 1)[1]
    self.assertIn("self.heartbeat_only_when_task_active", legacy_part)
    self.assertIn("self.decision_making.model_generating.is_set()", legacy_part)
    self.assertIn("self.decision_making.interaction_in_progress.is_set()", legacy_part)
    self.assertIn("self.decision_making.user_speaking.is_set()", legacy_part)

  def test_extended_thinking_setup_and_action_intent_guards(self):
    import asyncio
    from agent import agent as agent_lib
    import session_manager
    from tool import grounding_tools

    # 1. Ordinary Q&A / info queries containing "本"/"收"/"放"/"取" must NOT
    #    be classified as physical manipulation commands.
    for non_action in (
        "查一下我的定位, 本人查得到吗?",
        "今天什么天气?",
        "我要抽血去哪里?",
        "放射科在哪里？",
        "哪里收费？",
        "附近有什么好吃的餐厅？",
        "药房几点开门？",
    ):
      self.assertFalse(
          session_manager._is_action_request_text(non_action),  # pylint: disable=protected-access
          non_action,
      )

    # Real tabletop manipulation requests still classify as action requests.
    for action in (
        "帮我把桌上的手机拿起来",
        "我怎么把这个笔放到笔记本上呢？",
        "Pick up the blue pen",
        "把眼镜取下来",
    ):
      self.assertTrue(
          session_manager._is_action_request_text(action),  # pylint: disable=protected-access
          action,
      )

    # 2. Polite concierge replies ("您可以去二楼抽血") and extended-thinking
    #    holding fillers ("好的，我来看一下") must NOT trigger strict arm-refusal
    #    fallback nudges when no manipulation request is pending.
    for benign_reply in (
        "您可以去二楼抽血窗口办理。",
        "好的，我来看一下您当前的位置和今天的天气。",
        "Let me look that up for you.",
    ):
      self.assertFalse(
          session_manager._is_unfulfilled_action_reply(  # pylint: disable=protected-access
              benign_reply, strict_only=True
          ),
          benign_reply,
      )
    self.assertTrue(
        session_manager._is_unfulfilled_action_reply(  # pylint: disable=protected-access
            "抱歉，我没有实体机械臂。", strict_only=True
        )
    )

    # 3. Extended-thinking setup sends explicit behavior=NON_BLOCKING on all
    #    function declarations, while non-extended 3.8-live strips behavior.
    class FakeStream:
      def __init__(self):
        self.sent = []

      def Send(self, d):
        self.sent.append(d)

    sample_tools = [
        {"functionDeclarations": [grounding_tools.get_current_location_tool()]}
    ]

    async def build_setup(model, thinking_level=None):
      resolved_level = server.resolve_thinking_level(model, thinking_level)
      sm = session_manager.SessionManager.__new__(session_manager.SessionManager)
      sm.model = model
      sm.tools = sample_tools
      sm.supports_blocking_tools = session_config.supports_blocking_tools_for(
          model, resolved_level
      )
      sm.thinking_level = resolved_level
      sm.system_instruction = "si"
      sm.developer_instruction = "di"
      sm.response_modality = "AUDIO"
      sm.voice_name = "Puck"
      sm.affective_dialog = True
      sm.stream = FakeStream()
      sm._setup_complete = asyncio.Event()  # pylint: disable=protected-access
      await sm._send_setup()  # pylint: disable=protected-access
      return sm.stream.sent[0]["setup"]

    ext_setup = asyncio.run(build_setup("models/gemini-4-live", "low"))
    ext_decl = ext_setup["tools"][0]["functionDeclarations"][0]
    self.assertEqual("NON_BLOCKING", ext_decl["behavior"])

    fast_setup = asyncio.run(build_setup("models/gemini-4-live", "none"))
    fast_decl = fast_setup["tools"][0]["functionDeclarations"][0]
    self.assertEqual("BLOCKING", fast_decl["behavior"])

    plain_setup = asyncio.run(build_setup("models/gemini-3.8-live"))
    plain_decl = plain_setup["tools"][0]["functionDeclarations"][0]
    self.assertNotIn("behavior", plain_decl)

    # 4. Extended-thinking audio addendum guides Talker fillers + Thinker handoff.
    ext_addendum = agent_lib.extended_thinking_audio_addendum()
    self.assertIn("get_current_location", ext_addendum)
    self.assertIn("needs_device_location", ext_addendum)
    self.assertIn("holding phrase", ext_addendum.lower())

    # 5. google_search resolution classifier flags missing-city answers cleanly
    #    without silently injecting GPS into google_search.
    resolved, needs_loc = grounding_tools.classify_google_search_resolution(
        "今天的天气具体取决于您所在的城市。请您告诉我您所在的地区或城市。",
        [],
    )
    self.assertFalse(resolved)
    self.assertTrue(needs_loc)

    resolved_ok, needs_loc_ok = grounding_tools.classify_google_search_resolution(
        "上海今天多云，15到22度。",
        [{"title": "Weather", "uri": "https://example.com"}],
    )
    self.assertTrue(resolved_ok)
    self.assertFalse(needs_loc_ok)




