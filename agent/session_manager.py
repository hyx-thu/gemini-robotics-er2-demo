r"""Manages a Gemini Live bidirectional streaming session (Lite version).

This is a simplified version of the session manager that uses only
the public Gemini Live API (WebSocket + JSON) with zero external dependencies.
"""

import asyncio
import base64
import datetime
import json
import logging
import os
import re
import time
from typing import Any, Mapping

from core import audio_handler
from core import decision_making
from core import event_bus
from core import observation
from core import tool_call_handler
from model import live_api_client
import session_config


logger = logging.getLogger(__name__)

# Lowest allowed spacing between two heartbeat turns, for every model/mode.
MIN_HEARTBEAT_INTERVAL_S = 3.0

_REAL_EMBODIMENT_ACTION_TOOLS = frozenset({
    "detect",
    "pick",
    "place",
    "look",
    "drive",
    "navigate",
    "get_waypoints",
    "stand",
    "sit",
    "make_gesture",
    "stow",
    "wait_for_pick_up",
    "stop",
    "confirm_action",
    "robot_task",
})

_INFO_AND_RAG_TOOLS = frozenset({
    "get_current_location",
    "google_search",
    "google_maps_search",
    "get_place_photos",
    "search_knowledge_base",
})

# Physical manipulation / tabletop inspection requests only. Avoid bare single
# CJK characters ("本", "收", "放", "取", "块", "纸", "移", "球", "把") that
# falsely match everyday Chinese words like "本人", "收费", "放射科", "取药".
_ACTION_INTENT_RE = re.compile(
    r"(把.{1,10}(?:拿|抓|放|移|夹|递|举|提|扔|捡|收|打开|合上|给|取下)|"
    r"拿起|拿起来|拿一下|拿过来|抓起|抓起来|抓住|抓取|拿取|取下|取下来|取过来|"
    r"摘下|摘下来|放到|放在|放下|放回|放置|放过去|放旁边|夹住|夹起|夹到|"
    r"移到|移过去|移动一下|移开|递给|递过来|捡起|捡起来|收拾|收起|收回|收好|"
    r"扔掉|扔到|打开|合上|笔记本|书本|本子|水杯|杯子|盒子|笔|"
    r"眼镜|手机|纸巾|纸杯|纸盒|白纸|纸团|小球|红球|蓝球|绿球|乒乓球|网球|"
    r"方块|积木|木块|色块|桌面|桌上|桌子|机械臂|抓手|夹爪|"
    r"\b(?:pick|place|grab|put|move|take|bring|lift|drop|detect|look|clip|"
    r"pen|notebook|cup|mug|glasses|phone|box|block)\b)",
    re.IGNORECASE,
)

_NAVIGATION_ONLY_RE = re.compile(
    r"(\b(take me|guide me|lead me|show me the way|walk me)\b|带我去|领我去|带路)",
    re.IGNORECASE,
)

_WAYFINDING_QA_RE = re.compile(
    r"(\b(where\s+(can|do|should|could|is|are)|which\s+(floor|window|counter|room|wing)|"
    r"pick(\s+up)?\s+(my\s+|the\s+)?medicine|get\s+my\s+medicine|blood\s+test)\b|"
    r"在哪|哪里|哪儿|去哪|几楼|哪个窗口|取药|拿药|领药|取号|拿报告|取报告|打报告)",
    re.IGNORECASE,
)

_INFO_QA_RE = re.compile(
    r"(\b(weather|forecast|temperature|location|where\s+am\s+i|nearby|around\s+here|"
    r"directions|news|search|what\s+time|opening\s+hours|parking|wifi|wi-fi|"
    r"pharmacy|radiology|registration|billing|payment|hospital|bank)\b|"
    r"定位|位置|天气|气温|温度|预报|附近|周边|地图|新闻|搜索|查询|查一下|"
    r"抽血|化验|挂号|缴费|收费|停车|放射科|药房|体检|门诊|急诊|医院|银行|"
    r"营业时间|几点开门|多少钱|怎么走)",
    re.IGNORECASE,
)

_EXPLICIT_REFUSAL_REPLY_RE = re.compile(
    r"(\b(i\s+cannot|i\s+can't|don't\s+have\s+its\s+location|not\s+in\s+my\s+directory|"
    r"don't\s+see\s+a\s+.*in\s+my\s+directory)\b|无法为您|无法替您送|目录中没有)",
    re.IGNORECASE,
)

_CHITCHAT_ONLY_RE = re.compile(
    r"^(你好|嗨|哈喽|喂|可以听到吗|能听到吗|听得到吗|在吗|你是谁|天气|几号|几点|"
    r"hello|hi|hey|can you hear me|how are you)[？?！!。.,\s]*$",
    re.IGNORECASE,
)

_UNFULFILLED_ACTION_REPLY_RE = re.compile(
    r"(我来看一下|让我看看|我看一下|您可以|你可以|双手|先打开|将笔|把笔|对准|"
    r"穿过线圈|展示的只是一个图像|没有实体|无法替您|let me look|let me see|"
    r"you can place|you can clip|i am an ai)",
    re.IGNORECASE,
)

# Unambiguous robotic-body refusal / manual-DIY fallback used only when ASR
# missed the user's manipulation wording (never matches polite concierge replies
# like "您可以去二楼抽血" or extended-thinking fillers like "好的，我来看一下").
_EXPLICIT_ARM_REFUSAL_OR_DIY_RE = re.compile(
    r"(展示的只是一个图像|没有实体|无法替您拿|穿过线圈|将笔.*对准|把笔.*对准|"
    r"\b(?:you can place|you can clip|i am an ai|i have no physical body|"
    r"i cannot pick that up)\b)",
    re.IGNORECASE,
)


def _is_action_request_text(text: str) -> bool:
  """Return True if user text requests physical manipulation or tabletop inspection."""
  cleaned = (text or "").strip()
  if not cleaned or cleaned.startswith("[HEARTBEAT]") or cleaned == "🎤 正在识别语音…":
    return False
  if _CHITCHAT_ONLY_RE.match(cleaned):
    return False
  if _NAVIGATION_ONLY_RE.search(cleaned):
    return False
  if _WAYFINDING_QA_RE.search(cleaned):
    return False
  if _INFO_QA_RE.search(cleaned):
    return False
  return bool(_ACTION_INTENT_RE.search(cleaned))


def _is_unfulfilled_action_reply(
    text: str, *, strict_only: bool = False
) -> bool:
  """Return True if assistant reply promised to look or gave human DIY instructions without calling tools."""
  cleaned = (text or "").strip()
  if not cleaned:
    return False
  pattern = (
      _EXPLICIT_ARM_REFUSAL_OR_DIY_RE
      if strict_only
      else _UNFULFILLED_ACTION_REPLY_RE
  )
  return bool(pattern.search(cleaned))


# ---- User language tracking (reply-language lock) ---------------------------

_LANGUAGE_NAMES = {
    "zh": "Mandarin Chinese (简体中文)",
    "ja": "Japanese (日本語)",
    "ko": "Korean (한국어)",
    "ru": "Russian (русский)",
    "ar": "Arabic (العربية)",
    "hi": "Hindi (हिन्दी)",
    "th": "Thai (ไทย)",
    "en": "English",
    "es": "Spanish (Español)",
    "fr": "French (Français)",
    "de": "German (Deutsch)",
    "pt": "Portuguese (Português)",
    "it": "Italian (Italiano)",
}

# Unambiguous short English conversational words / greetings that may contain
# fewer than 6 Latin letters ("Hi", "Hey", "Hello", "Yes", "Help", "Stop").
# Bare "ok" is intentionally omitted because speakers of all languages say "OK".
_EN_SHORT_WORDS_RE = re.compile(
    r"\b(hello|hi|hey|yes|yeah|yep|nope|okay|sure|thanks|thank|"
    r"please|sorry|help|stop|english|morning|afternoon|evening|bye|goodbye)\b",
    re.IGNORECASE,
)

# Function & high-frequency conversational words near-unique to each major
# Latin-script language. Non-English patterns MUST exclude words shared with
# everyday English ("a", "as", "o", "die", "in", "an", "on", "or", "me", "no",
# "come") so normal English sentences never match Portuguese/German/French/etc.
_LATIN_LANG_MARKERS = {
    "en": (
        r"\b("
        r"the|an|and|or|but|if|because|about|into|from|with|without|for|of|to|"
        r"at|by|up|out|off|over|under|again|here|there|now|today|"
        r"i|i'm|i'd|i'll|i've|my|mine|myself|you|you're|your|yours|"
        r"we|we're|our|us|they|them|their|he|him|his|she|her|it|it's|its|"
        r"what|what's|where|where's|when|who|whom|whose|why|how|which|"
        r"this|that|these|those|"
        r"am|is|isn't|are|aren't|was|wasn't|were|be|been|being|"
        r"do|does|doesn't|did|didn't|don't|have|has|had|haven't|"
        r"will|won't|would|can|can't|cannot|could|should|shall|may|might|must|"
        r"please|thank|thanks|hello|hi|hey|good|morning|afternoon|evening|"
        r"yes|yeah|okay|sure|sorry|excuse|help|need|want|get|got|go|going|"
        r"take|put|pick|place|look|see|show|tell|speak|talk|english|chinese|"
        r"room|floor|window|counter|appointment|doctor|hospital|bank|pay|bill|cold"
        r")\b"
    ),
    "de": (
        r"\b(und|ist|nicht|das|der|dem|des|ein|eine|einen|einem|"
        r"ich|du|sie|wir|ihr|mir|mich|dir|dich|sich|"
        r"habe|haben|werde|werden|sind|mit|für|auf|aus|nach|bei|oder|aber|"
        r"wenn|weil|können|kann|muss|bitte|danke|hallo|guten|jetzt|hier|"
        r"wo|wie|warum)\b|[äöüß]"
    ),
    "es": (
        r"\b(el|la|los|las|del|al|es|está|están|estoy|somos|para|con|por|"
        r"una|uno|unas|unos|pero|como|cómo|dónde|qué|cuál|quién|cuándo|"
        r"puedo|puede|quiero|necesito|tengo|tiene|vamos|voy|ahora|"
        r"usted|ustedes|nosotros|gracias|hola|buenos|buenas|aquí)\b|[ñ¿¡]"
    ),
    "fr": (
        r"\b(le|la|les|des|du|au|aux|est|sont|suis|sommes|êtes|pour|avec|"
        r"dans|sur|chez|une|mais|ou|donc|comme|vous|nous|je|tu|ils|elles|"
        r"ce|cet|cette|ces|c'est|j'ai|qu'il|n'est|ne|pas|très|bien|"
        r"merci|bonjour|bonsoir|voici|voilà|où|comment|quel|quelle|"
        r"puis|veux|besoin)\b|[àâçéèêëîïôûùüÿœ]"
    ),
    "pt": (
        r"\b(é|você|vocês|não|sim|obrigado|obrigada|estou|está|estão|"
        r"somos|são|para|com|pelo|pela|pelos|pelas|uma|uns|umas|"
        r"isso|isto|aquilo|aqui|onde|qual|quais|como|quando|"
        r"posso|pode|preciso|quero|tenho|tem|vamos|vou|muito|"
        r"bom|boa|tarde|noite|atendimento|dirija)\b|[ãõ]"
    ),
    "it": (
        r"\b(il|lo|gli|le|nel|nella|della|dello|dei|degli|delle|è|"
        r"sono|siamo|siete|per|con|una|uno|questo|questa|questi|queste|"
        r"quello|quella|anche|molto|grazie|ciao|buongiorno|buonasera|"
        r"ecco|dove|quale|quando|posso|vorrei|bisogno|favore)\b"
    ),
}


# Non-lexical vocal breath / hesitation sounds that ASR often emits at the
# start of an utterance ("Uh..." transcribed as "啊。" before pure English, or
# "嗯..." transcribed as "Hmm" / "Um" before Chinese). Stripped before language
# classification so isolated vocal fillers return None and never flip an active
# language lock.
_CJK_FILLER_CHARS_RE = re.compile(r"[啊嗯呃哦噢唉唔欸]+")
_LATIN_FILLER_WORDS_RE = re.compile(
    r"\b(?:uh+|um+|er+|ah+|eh+|hmm+|mm+)\b",
    re.IGNORECASE,
)


def detect_language(text: str) -> str | None:
  """Best-effort language code from script / function words; None if unknown."""
  raw = (text or "").strip()
  if not raw:
    return None
  s = _CJK_FILLER_CHARS_RE.sub(" ", raw)
  s = _LATIN_FILLER_WORDS_RE.sub(" ", s).strip()
  if not s:
    return None

  latin_words = re.findall(r"[A-Za-zÀ-ÿ']{2,}", s)
  latin_word_count = len(latin_words)
  lower = s.lower()
  en_hits = len(re.findall(_LATIN_LANG_MARKERS["en"], lower))

  kana_count = len(re.findall(r"[\u3040-\u30ff]", s))
  if kana_count > 0 and not (
      latin_word_count >= 4 and en_hits >= 3 and latin_word_count >= kana_count * 3
  ):
    return "ja"
  hangul_count = len(re.findall(r"[\uac00-\ud7af]", s))
  if hangul_count > 0 and not (
      latin_word_count >= 4 and en_hits >= 3 and latin_word_count >= hangul_count * 3
  ):
    return "ko"
  cjk_count = len(re.findall(r"[\u4e00-\u9fff]", s))
  if cjk_count > 0:
    # Guard against 1-2 stray ASR CJK homophones attached to a predominantly
    # English sentence (e.g. '好。Yes, can you take me to the self-service kiosk?'),
    # while preserving Chinese sentences that embed English loanwords
    # ('我想做个 MRI 检查', 'Hallo, hallo. 你可以听到吗?').
    if not (
        latin_word_count >= 3
        and en_hits >= 2
        and latin_word_count >= cjk_count * 2
    ):
      return "zh"
  if re.search(r"[\u0400-\u04ff]", s):
    return "ru"
  if re.search(r"[\u0600-\u06ff]", s):
    return "ar"
  if re.search(r"[\u0900-\u097f]", s):
    return "hi"
  if re.search(r"[\u0e00-\u0e7f]", s):
    return "th"
  latin_letters = len(re.findall(r"[A-Za-zÀ-ÿ]", s))
  if latin_letters < 2:
    return None
  has_non_ascii_latin = bool(re.search(r"[À-ÿ¿¡œŒ]", s))
  if not has_non_ascii_latin and _EN_SHORT_WORDS_RE.search(lower):
    # Short English greetings ("Hi", "Hello", "Thanks", "Help") unless a
    # non-English Latin greeting pair ("Hola gracias", "Bonjour merci") wins.
    if latin_letters < 6:
      return "en"
  if latin_letters < 4:
    return None
  best_other, best_other_hits = None, 0
  for code, pat in _LATIN_LANG_MARKERS.items():
    if code == "en":
      continue
    hits = len(re.findall(pat, lower))
    if hits > best_other_hits:
      best_other, best_other_hits = code, hits
  if best_other is not None and best_other_hits > en_hits:
    # In pure ASCII text (no accents/diacritics), require >=2 non-English hits
    # so a single cross-lingual word like "pour" ("pour water") never hijacks
    # an English utterance.
    if has_non_ascii_latin or best_other_hits >= 2:
      return best_other
  if en_hits > 0:
    return "en"
  if not has_non_ascii_latin and latin_letters >= 8:
    return "en"
  return None


def language_display_name(code: str | None) -> str | None:
  if not code:
    return None
  return _LANGUAGE_NAMES.get(code, code)


def reply_language_mismatch(user_lang: str | None, reply: str) -> str | None:
  """Return the detected reply language if it clearly differs from user_lang."""
  if not user_lang:
    return None
  r = (reply or "").strip()
  # Need enough signal: ignore short acks / numbers / tool echoes.
  if len(re.findall(r"[A-Za-zÀ-ÿ\u0400-\u04ff\u3040-\u30ff\uac00-\ud7af\u4e00-\u9fff]", r)) < 8:
    return None
  reply_lang = detect_language(r)
  if reply_lang is None or reply_lang == user_lang:
    return None
  # Chinese replies legitimately contain English tool / coordinate tokens.
  if user_lang == "zh" and re.search(r"[\u4e00-\u9fff]", r):
    return None
  # Japanese text contains kanji; a Chinese user reply with kana only is a mismatch.
  if user_lang == "ja" and re.search(r"[\u3040-\u30ff]", r):
    return None
  return reply_lang


def _strip_tool_behavior(tool: dict) -> dict:
  """Return a deep-ish copy of a tool group with 'behavior' removed."""
  if "functionDeclarations" not in tool:
    return {k: v for k, v in tool.items() if k != "behavior"}
  return {
      **tool,
      "functionDeclarations": [
          {k: v for k, v in decl.items() if k != "behavior"}
          for decl in tool["functionDeclarations"]
      ],
  }


def _set_tool_behavior_non_blocking(tool: dict) -> dict:
  """Return a copy of a tool group with every declaration set to NON_BLOCKING.

  Required by gemini-3.8-live-extended-thinking (Thinker-Talker), which
  rejects BLOCKING declarations with 1007 and executes function tools
  asynchronously through its background Thinker agent.
  """
  if "functionDeclarations" not in tool:
    return {**tool, "behavior": "NON_BLOCKING"}
  return {
      **tool,
      "functionDeclarations": [
          {**decl, "behavior": "NON_BLOCKING"}
          for decl in tool["functionDeclarations"]
      ],
  }


def get_generic_heartbeat_text() -> str:
  """Heartbeat text for models NOT trained on the ack protocol.

  Spells out that the tick is machine-generated and that anything the user
  said since the last tick must be handled first, so the model does not fall
  into answering the user with ``ack``.
  """
  return (
      "[HEARTBEAT] Automatic timer tick from the control loop - this is NOT"
      " the user speaking. PRIORITY ORDER: (1) If the user has said or typed"
      " anything since the last tick that you have not acted on yet, handle"
      " it NOW: call the required action tools (detect/pick/drive/look/...)"
      " and answer the user by voice. Do NOT call 'ack' in that case."
      " (2) Otherwise, if a task is active, observe the camera and continue"
      " the current step (tool call) or call 'ack' if it is still in"
      " progress. (3) Otherwise call 'ack' exactly once and end your turn."
  )


def get_default_heartbeat_text() -> str:
  """Returns the default heartbeat text to send to the model."""
  return (
      "[HEARTBEAT] If no task is active, call 'ack' exactly once and end"
      " your turn; you will receive another heartbeat shortly. If a task is"
      " active: observe the scene. If the current step is progressing"
      " correctly, call 'ack' once. If the current step is complete, call"
      " 'run_instruction' with the next step. If the overall goal is"
      " achieved, call 'reset' and inform the user."
  )


class SessionManager:
  """Manages a Gemini Live bidirectional streaming session.

  Uses an EventBus for typed pub/sub event dispatching. Components register
  as self-subscribing handlers; the session manager bridges UI-relevant
  events to the WebSocket via a ui_queue.
  """

  _DEFAULT_SYSTEM_INSTRUCTION = (
      "You are a helpful AI assistant. Keep your responses"
      " concise. You can see the user's camera or screen"
      " which is shared as realtime input images with you."
  )

  def __init__(
      self,
      model: str,
      embodiment_instance,
      input_sample_rate: int = 16000,
      tools=None,
      system_instruction: str | None = None,
      developer_instruction: str | None = None,
      response_modality: str = "AUDIO",
      dump_video_dir: str | None = None,
      api_key: str | None = None,
      heartbeat_interval_seconds: float = 2.0,
      heartbeat_enabled: bool = True,
      heartbeat_min_delay_seconds: float = 0.0,
      agent_peers: dict[str, str] | None = None,
      peer_name: str = "unknown",
      use_event_driven_heartbeat: bool = False,
      media_resolution: str = "low",
      heartbeat_text: str = "",
      enable_send_message_to_user: bool = False,
      endpoint_type: str = "gemini_live_api",
      thinking_level: str = "none",
      supports_blocking_tools: bool = True,
      heartbeat_only_when_task_active: bool = False,
      er_orchestrator_config: dict[str, Any] | None = None,
      voice_name: str | None = None,
      affective_dialog: bool = True,
  ):
    self.model = model
    self.voice_name = session_config.normalize_voice_name(voice_name) if voice_name else None
    self.affective_dialog = bool(affective_dialog)
    # Composite "Live + ER2" mode: config for the ER robot-task orchestrator
    # (model, tools, system_instruction, thinking_level); built in
    # start_session once the ToolCallHandler exists.
    self._er_orchestrator_config = er_orchestrator_config
    self.er_orchestrator = None
    # Opt-in dataset recorder (core/session_recorder.py), toggled from the UI.
    self.recorder = None
    self.recording_meta: dict[str, Any] = {}
    self.supports_blocking_tools = supports_blocking_tools
    # For models not trained on the ack protocol: skip heartbeats while no
    # task is active (idle ticks only teach them to answer with ack / to
    # hallucinate a stuck task). Heartbeats resume as soon as a plan starts
    # or an action awaits confirmation, so the observe->act loop still runs.
    self.heartbeat_only_when_task_active = heartbeat_only_when_task_active
    self._idle_skip_logged = False
    self.embodiment = embodiment_instance
    self.input_sample_rate = input_sample_rate
    self.tools = tools or []
    self.system_instruction = (
        system_instruction or self._DEFAULT_SYSTEM_INSTRUCTION
    )
    self.developer_instruction = developer_instruction or ""
    self.thinking_level = thinking_level
    self.response_modality = response_modality
    self.dump_video_dir = dump_video_dir
    self.heartbeat_interval_seconds = heartbeat_interval_seconds
    self.heartbeat_enabled = heartbeat_enabled
    self.heartbeat_min_delay_seconds = heartbeat_min_delay_seconds
    self._agent_peers = agent_peers or {}
    self._peer_name = peer_name
    self.use_event_driven_heartbeat = use_event_driven_heartbeat
    self.heartbeat_text = heartbeat_text
    self._enable_send_message_to_user = enable_send_message_to_user
    self._last_heartbeat_sent_time = 0.0
    self._interrupted = False

    self._heartbeat_sent_count = 0
    self._turn_completed_count = 0
    self._heartbeat_in_flight = False

    self.api_key = api_key
    self._endpoint_type = endpoint_type

    # Create the API client.
    # Vertex AI (OAuth) for gemini-3.8-live; Developer API key for the rest.
    self.client = live_api_client.make_client(model, api_key)
    self.stream = None
    self._stream_lock = asyncio.Lock()
    # --- Stream health (see _stream_health_loop / _reconnect) ---
    # Monotonic time of the last message received from the Live API.
    self._last_server_msg_at = 0.0
    # Latest resumable session handle announced by the server; used to
    # resume the conversation (plan, history) when the socket is replaced.
    self._resumption_handle: str | None = None
    self._setup_complete = asyncio.Event()
    self._ever_setup_complete = False
    self._ui_queue: asyncio.Queue | None = None
    self._reconnect_count = 0
    # Incremented for every socket we open. Callbacks from a superseded
    # socket (closed during a reconnect) carry the old number and are
    # ignored, so a dying old stream can never tear down its replacement.
    self._stream_generation = 0
    self.loop = asyncio.get_running_loop()

    # Create the event bus.
    self.bus = event_bus.EventBus()

    # Initialize Observation early to expose queues.
    self.observation = observation.Observation(
        self.bus,
        self.loop,
        self,  # SessionManager provides send_message for stream I/O
        0,  # Session start time not available yet
        self.embodiment,
        self.input_sample_rate,
        self.dump_video_dir,
        media_resolution=media_resolution,
    )
    self.decision_making = None
    self.tool_handler = None
    self.audio_handler = None
    # Latest browser geolocation fix ({latitude, longitude, accuracy,
    # timestamp}); consumed by get_current_location / google_maps_search.
    self.client_geolocation: dict[str, Any] | None = None
    # Language the user is currently speaking/typing (code + display name),
    # updated from every transcript; used to pin the model's reply language.
    self.user_language: str | None = None
    self.user_language_name: str | None = None
    self._last_user_input_time = 0.0
    # Ongoing conversation continuity state (survives sliding-window context
    # compression and socket reconnects so the robot never re-greets mid-chat).
    self.user_turn_count: int = 0
    self._last_counted_utterance_id: int | None = None
    self._greeted_in_session: bool = False
    self._recent_user_turns: list[str] = []

  def set_recording(self, enabled: bool) -> dict[str, Any]:
    """Start/stop recording this session to the private dataset bucket."""
    from core import session_recorder  # pylint: disable=g-import-not-at-top
    if enabled:
      if self.recorder is not None and not self.recorder.closed:
        return {"state": "on", **self.recorder.status()}
      bucket = session_recorder.recording_bucket()
      if not bucket:
        return {"state": "unavailable",
                "reason": "RECORDING_BUCKET is not configured on this server"}
      meta = {"model": self.model, "modality": self.response_modality,
              "thinking_level": self.thinking_level,
              "revision": os.environ.get("K_REVISION", "local"),
              **self.recording_meta}
      self.recorder = session_recorder.SessionRecorder(
          bucket, meta, sample_rate=self.input_sample_rate)
      plan = getattr(self.tool_handler, "_plan", None)
      if plan:
        self.recorder.event("plan_snapshot", plan)
      return {"state": "on", **self.recorder.status()}
    if self.recorder is None:
      return {"state": "off"}
    status = self.recorder.close()
    self.recorder = None
    return {"state": "off", **status}

  async def _record_bus_event(self, event: event_bus.Event) -> None:
    rec = self.recorder
    if rec is None:
      return
    data = event.data
    if isinstance(data, dict):
      data = {k: v for k, v in data.items() if k not in ("action_data",)}
    elif isinstance(data, (bytes, bytearray)):
      return
    rec.event(event.type.name.lower(), data)

  def note_user_language(self, text: str) -> None:
    """Update the tracked user language from a transcript / typed text."""
    code = detect_language(text)
    if code and code != self.user_language:
      logger.info("User language switched: %s -> %s", self.user_language, code)
      self._language_nudge_count = 0
      if getattr(self, "_pending_action_nudge", "").startswith(
          "[HEARTBEAT] LANGUAGE"
      ):
        self._pending_action_nudge = ""
    if code:
      self.user_language = code
      self.user_language_name = language_display_name(code)
    self._last_user_input_time = time.monotonic()

  def _language_lock_line(self) -> str:
    if not self.user_language_name:
      return ""
    if self.user_language == "en":
      return (
          "\n[LANGUAGE LOCK] The user is speaking English. Anything you say or"
          " write MUST be 100% in English ONLY (do NOT reply in Chinese,"
          " Portuguese, Spanish, or any other language)."
      )
    return (
        f"\n[LANGUAGE LOCK] The user speaks {self.user_language_name}. Anything"
        f" you say or write MUST be in {self.user_language_name} only (this"
        " tick is English for system reasons, not because the user switched)."
    )

  def note_user_utterance(
      self,
      text: str,
      utterance_id: int | None = None,
      is_replace: bool = False,
  ) -> None:
    """Record a genuine user utterance for cross-compression continuity."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if (
        not clean
        or clean == "🎤 正在识别语音…"
        or clean.startswith(("[HEARTBEAT]", "[ROBOT", "[SYSTEM", "[USER COMMAND]"))
    ):
      return
    snippet = clean[:90]
    if utterance_id is not None:
      if utterance_id != self._last_counted_utterance_id:
        self._last_counted_utterance_id = utterance_id
        self.user_turn_count += 1
        self._recent_user_turns.append(snippet)
      elif self._recent_user_turns:
        self._recent_user_turns[-1] = snippet
      else:
        self._recent_user_turns.append(snippet)
    else:
      if is_replace and self._recent_user_turns:
        self._recent_user_turns[-1] = snippet
      else:
        self.user_turn_count += 1
        self._recent_user_turns.append(snippet)
    if len(self._recent_user_turns) > 3:
      self._recent_user_turns = self._recent_user_turns[-3:]

  def conversation_continuity_line(self) -> str:
    """Compact state anchor keeping ongoing conversation natural post-compression."""
    if not self._greeted_in_session and self.user_turn_count <= 1:
      return ""
    recent = "; ".join(self._recent_user_turns[-3:])
    recent_clause = (
        f" Recent user topics: [{recent}]." if recent else ""
    )
    return (
        "\n[CONVERSATION STATE] Ongoing mid-session conversation (already"
        f" greeted earlier; user_turns={self.user_turn_count}).{recent_clause}"
        " Do NOT say 'Hello', 'Hi', 'Hey', 'Welcome to...', or re-introduce"
        " yourself on follow-up turns, and do NOT call"
        " make_gesture('high_wave') unless the user explicitly greets you,"
        " asks who you are, asks you to wave, or says goodbye. Stay stationary"
        " unless the user explicitly asks you to move or guide/escort them."
    )

  def _get_heartbeat_text(self) -> str:
    if self.heartbeat_text:
      base = self.heartbeat_text
    else:
      base = (
          getattr(self.embodiment, "heartbeat_text", None)
          or get_default_heartbeat_text()
      )
    # Action watchdog: tell the model what command is awaiting visual
    # confirmation, when to re-issue it, or that the task was aborted.
    handler = self.tool_handler
    context = handler.heartbeat_context() if handler is not None else ""
    if context:
      base = f"{base}\n{context}"
    return (
        base
        + self.conversation_continuity_line()
        + self._language_lock_line()
    )

  # ---- Realtime video throttle (TPM quota) ---------------------------------

  # Each 1 FPS webcam frame costs ~260 prompt tokens *per turn it stays in
  # context*; while the agent is idle that is pure quota burn. Frames are
  # therefore throttled when nothing is happening and streamed at full rate
  # while the user is talking, a task is running or an action was just sent.
  _IDLE_VIDEO_PERIOD_S = 3.0
  _IDLE_VIDEO_AFTER_S = 8.0

  def video_min_period(self) -> float:
    """Minimum seconds between realtime frames right now (0 = full rate)."""
    now = time.monotonic()
    dm = self.decision_making
    if dm is not None:
      if dm.user_speaking.is_set() or dm.model_generating.is_set():
        return 0.0
      if dm.last_user_speech_end and now - dm.last_user_speech_end < self._IDLE_VIDEO_AFTER_S:
        return 0.0
    if self._last_user_input_time and now - self._last_user_input_time < self._IDLE_VIDEO_AFTER_S:
      return 0.0
    th = self.tool_handler
    if th is not None and (th.task_active() or th.tool_executing.is_set()):
      return 0.0
    last_action = getattr(self, "_last_action_turn_time", 0.0)
    if last_action and self.loop.time() - last_action < self._IDLE_VIDEO_AFTER_S:
      return 0.0
    return self._IDLE_VIDEO_PERIOD_S

  def set_embodiment(self, embodiment):
    """Updates the embodiment dynamically."""
    self.embodiment = embodiment
    self.observation.set_embodiment(embodiment)
    if self.tool_handler:
      self.tool_handler.set_embodiment(embodiment)

  async def send_message(self, msg: Any) -> None:
    """Send a JSON message to the Gemini Live API stream.

    Serializes all writes through an asyncio.Lock to prevent concurrent
    stream.Send calls from different tasks.
    """
    assert self.stream is not None, "Stream is not initialized"
    async with self._stream_lock:
      await asyncio.get_running_loop().run_in_executor(
          None, self.stream.Send, msg
      )

  async def send_text_with_fresh_video(self, text: str) -> None:
    """Atomically send a current Spot frame followed by user text."""
    poller = getattr(self.embodiment, "poller", None)
    chunk = b""
    if poller is not None:
      try:
        chunk = await asyncio.wait_for(
            poller.wait_for_next_frame(), timeout=2.0
        )
      except asyncio.TimeoutError:
        logger.warning("Timed out waiting for a pre-text camera frame")
    else:
      latest = getattr(self.observation, "latest_frame", None)
      latest_t = float(getattr(self.observation, "latest_frame_time", 0.0) or 0.0)
      sent_t = float(getattr(self.observation, "last_frame_sent_time", 0.0) or 0.0)
      if latest and latest_t > sent_t:
        chunk = latest
        self.observation.last_frame_sent_time = time.monotonic()

    messages = []
    if chunk:
      await self.observation.dump_frame(chunk)
      messages.append({
          "realtimeInput": {
              "video": {
                  "mimeType": "image/jpeg",
                  "data": base64.b64encode(chunk).decode("utf-8"),
              }
          }
      })
    messages.append({
        "clientContent": {
            "turns": [{
                "role": "user",
                "parts": [{"text": text}],
            }],
            "turnComplete": True,
        }
    })

    assert self.stream is not None, "Stream is not initialized"
    async with self._stream_lock:
      for message in messages:
        await asyncio.get_running_loop().run_in_executor(
            None, self.stream.Send, message
        )
    if chunk:
      logger.info("Sent synchronized fresh video frame with user text")

  async def send_latest_video_frame(self, timeout: float = 2.0) -> bool:
    """Send the first poller frame captured after this method is called."""
    poller = getattr(self.embodiment, "poller", None)
    if poller is None:
      latest = getattr(self.observation, "latest_frame", None)
      latest_t = float(getattr(self.observation, "latest_frame_time", 0.0) or 0.0)
      sent_t = float(getattr(self.observation, "last_frame_sent_time", 0.0) or 0.0)
      if not latest or latest_t <= sent_t:
        return False
      await self.observation.dump_frame(latest)
      await self.send_message({
          "realtimeInput": {
              "video": {
                  "mimeType": "image/jpeg",
                  "data": base64.b64encode(latest).decode("utf-8"),
              }
          }
      })
      self.observation.last_frame_sent_time = time.monotonic()
      logger.info("Sent latest buffered webcam frame after tool call")
      return True
    try:
      chunk = await asyncio.wait_for(
          poller.wait_for_next_frame(), timeout=timeout
      )
    except asyncio.TimeoutError:
      logger.warning("Timed out waiting for a post-tool camera frame")
      return False
    if not chunk:
      logger.warning("Camera poller stopped before producing a post-tool frame")
      return False

    await self.observation.dump_frame(chunk)
    await self.send_message({
        "realtimeInput": {
            "video": {
                "mimeType": "image/jpeg",
                "data": base64.b64encode(chunk).decode("utf-8"),
            }
        }
    })
    logger.info("Sent synchronized fresh video frame")
    return True

  def get_audio_queue(self) -> asyncio.Queue:
    return self.observation.get_audio_queue()

  def get_video_queue(self) -> asyncio.Queue:
    return self.observation.get_video_queue()

  def get_text_queue(self) -> asyncio.Queue:
    return self.observation.get_text_queue()

  def _on_message(self, msg, generation: int | None = None):
    """Callback for incoming Gemini stream messages (JSON dicts)."""
    if msg is None:
      return
    if generation is not None and generation != self._stream_generation:
      # A socket we already replaced is still draining; nothing it says
      # applies to the current session anymore.
      logger.debug("Dropping message from superseded stream #%d", generation)
      return
    logger.debug("Received message: %s", msg)
    # Runs on the stream's reader thread: plain attribute writes only.
    self._last_server_msg_at = time.monotonic()
    if isinstance(msg, dict):
      update = msg.get("sessionResumptionUpdate")
      if isinstance(update, dict) and update.get("resumable"):
        handle = update.get("newHandle")
        if handle:
          self._resumption_handle = handle
      if "setupComplete" in msg:
        self._ever_setup_complete = True
        self.loop.call_soon_threadsafe(self._setup_complete.set)
    self.loop.call_soon_threadsafe(
        self.bus.publish_nowait,
        event_bus.Event(
            type=event_bus.EventType.MODEL_RESPONSE,
            source=event_bus.EventSource.ASSISTANT,
            data=msg,
        ),
    )

  def _on_done(self, generation: int | None = None):
    """Callback when the Gemini stream ends."""
    if generation is not None and generation != self._stream_generation:
      logger.info("[Session] superseded stream #%d closed", generation)
      return
    if getattr(self, "_closing", False):
      logger.info("[Session] stream #%s closed at session end", generation)
      return
    logger.error(
        "[Session] on_done fired — stream #%s disconnected", generation
    )
    self.loop.call_soon_threadsafe(
        self.bus.publish_nowait,
        event_bus.Event(
            type=event_bus.EventType.SESSION_DONE,
            source=event_bus.EventSource.ASSISTANT,
            data={"generation": generation},
        ),
    )

  async def _start_stream(self):
    """Open a new Live API socket, make it current and start its reader.

    The TLS/WebSocket handshake blocks, so it runs off the event loop.
    """
    stream = await asyncio.get_running_loop().run_in_executor(
        None, self.client.create_stream
    )
    self._stream_generation += 1
    gen = self._stream_generation
    stream.generation = gen
    self.stream = stream
    stream.Start(
        lambda msg: self._on_message(msg, gen),
        lambda: self._on_done(gen),
    )
    return stream

  async def _send_setup(self, resume_handle: str | None = None) -> None:
    """Sends the JSON setup message to the Live API stream.

    Args:
      resume_handle: when set, asks the server to resume the previous
        session (conversation history, plan state) on this new socket.
    """
    # Vertex AI needs projects/…/models/X; GeminiLiveApiStream.Send rewrites
    # "models/X" to the full resource name, so keep the short form here.
    model_name = live_api_client.wire_model(self.model)
    if not model_name.startswith("models/"):
      model_name = f"models/{model_name}"

    # Combine SI and DI into a single system instruction.
    combined_prompt = self.system_instruction
    if self.developer_instruction:
      combined_prompt += "\n\n" + self.developer_instruction

    modality_str = self.response_modality.upper()
    if modality_str == "AUDIO":
      modality = "AUDIO"
    elif modality_str == "TEXT":
      modality = "TEXT"
    else:
      raise ValueError(f"Unsupported response modality: {self.response_modality}")

    setup_dict: dict[str, Any] = {
        "setup": {
            "model": model_name,
            "systemInstruction": {
                "role": "system",
                "parts": [{"text": combined_prompt}]
            },
            "generationConfig": {
                "responseModalities": [modality]
            },
            "inputAudioTranscription": {},
            "tools": []
        }
    }
    if modality == "AUDIO":
      setup_dict["setup"]["outputAudioTranscription"] = {}
      resolved_voice = session_config.normalize_voice_name(
          getattr(self, "voice_name", None)
      )
      setup_dict["setup"]["generationConfig"]["speechConfig"] = {
          "voiceConfig": {
              "prebuiltVoiceConfig": {
                  "voiceName": resolved_voice,
              }
          }
      }
      affective_on = bool(getattr(self, "affective_dialog", True))
      # Keep native-audio temperature >= 0.7 (1.0 when affective expressiveness
      # is ON for rich pitch/emotion dynamics; 0.7 when turned OFF for steadier
      # delivery; never <= 0.3 which can cause tonal humming).
      setup_dict["setup"]["generationConfig"]["temperature"] = (
          1.0 if affective_on else 0.7
      )
      if affective_on and session_config.uses_wire_affective_dialog_flag(
          model_name
      ):
        setup_dict["setup"]["generationConfig"]["enableAffectiveDialog"] = True

    # Add thinking config if a level is set. includeThoughts streams the
    # model's reasoning summaries back so the UI can render them.
    # For default-thinking Robotics-ER models, omitting thinkingConfig when
    # thinking_level == "none" leaves the model's built-in dynamic thinking
    # budget (~400-600 thought tokens) enabled; explicitly pass thinkingBudget=0
    # to disable thinking. Gemini 4 models (Hydrogen, Argon) reject
    # thinkingBudget=0 with HTTP 400 and always use thinkingLevel instead.
    if self.thinking_level and self.thinking_level != "none":
      thinking_cfg: dict[str, Any] = {
          "thinkingLevel": self.thinking_level.upper(),
      }
      if self.thinking_level.lower() != "minimal":
        thinking_cfg["includeThoughts"] = True
      setup_dict["setup"]["generationConfig"]["thinkingConfig"] = thinking_cfg
    elif self.thinking_level == "none" and "robotics" in model_name:
      setup_dict["setup"]["generationConfig"]["thinkingConfig"] = {
          "thinkingBudget": 0,
      }

    # Add tools. Wire behavior depends on both model and thinking level:
    # - Thinker-Talker sessions (gemini-4-live with LOW/MEDIUM/HIGH, or legacy
    #   gemini-3.8-live-extended-thinking) REQUIRE explicit NON_BLOCKING on all
    #   function declarations so the background Thinker routes tools
    #   asynchronously without stalling the Talker (BLOCKING -> 1007).
    # - Models supporting BLOCKING tools (ER streaming, gemini-4-live in fast
    #   none/minimal mode) preserve tool declarations as-is.
    # - Legacy non-blocking-only Live models (gemini-3.8-live) omit the field.
    # self.tools stays untouched so ToolCallHandler keeps client-side semantics.
    use_thinker_talker = session_config.uses_thinker_talker(
        model_name, self.thinking_level
    )
    allow_blocking = self.supports_blocking_tools and not use_thinker_talker
    for tool in self.tools:
      if allow_blocking:
        wire_tool = tool
      elif use_thinker_talker:
        wire_tool = _set_tool_behavior_non_blocking(tool)
      else:
        wire_tool = _strip_tool_behavior(tool)
      setup_dict["setup"]["tools"].append(wire_tool)

    # Server-side sliding-window context compression. The server drops the
    # OLDEST turns first and keeps the most recent ones (incl. their video
    # frames) up to targetTokens; the system instruction is never dropped.
    # Every turn re-bills the whole context against the per-minute quota, so
    # the window is a trade-off between memory and 1011 quota errors.
    #   ER (~8.6K SI, ~63 tok/frame):  trigger 40K -> keep 28K
    #     => ~19K of recent history ≈ 1 min of task activity.
    #   Live (~9.5-12.6K SI, ~260 tok/frame): trigger 48K -> keep 32K
    #     => ~20K of recent history ≈ 45-60 s.
    if getattr(self, "heartbeat_only_when_task_active", False):
      trigger, target = 48000, 32000
    else:
      # 40K/28K tripped 1011 (per-minute quota) about once a minute on ER;
      # 28K/20K stays well under quota while keeping ~6K tokens of chat history
      # beyond the ~14K system instruction + scenario RAG tool schemas.
      trigger, target = 28000, 20000
    trigger = int(os.environ.get("COMPRESSION_TRIGGER_TOKENS", trigger))
    target = int(os.environ.get("COMPRESSION_TARGET_TOKENS", target))
    setup_dict["setup"]["contextWindowCompression"] = {
        "triggerTokens": trigger,
        "slidingWindow": {"targetTokens": min(target, trigger - 1000)},
    }

    if resume_handle:
      setup_dict["setup"]["sessionResumption"] = {"handle": resume_handle}

    logger.info(
        "[Session] Sending setup: model=%s, modality=%s, tools=%d%s",
        model_name,
        modality_str,
        len(self.tools),
        " (resuming previous session)" if resume_handle else "",
    )

    assert self.stream is not None
    self._setup_complete.clear()
    await asyncio.get_running_loop().run_in_executor(
        None, self.stream.Send, setup_dict
    )

  # ---- Stream health & recovery --------------------------------------------

  # Speech started (server VAD) but the server then went completely silent:
  # no ACTIVITY_END, no transcription, not even resumption updates. Seen when
  # the Live API backend wedges before closing with 1011. After this long we
  # replace the socket ourselves instead of leaving the user unheard.
  _SPEECH_STALL_S = 12.0
  # Fallback flush when server VAD is stuck in SPEECH and no PCM audio chunks
  # have arrived from the browser for this long (e.g. abrupt mic mute/unplug
  # or a cached client that did not send mic_stopped).
  _AUDIO_GAP_FLUSH_S = 1.5
  # A heartbeat turn normally completes within ~1 s. If the server has sent
  # nothing at all for this long after a heartbeat, the socket is dead.
  _SERVER_SILENCE_S = 30.0
  _SETUP_COMPLETE_TIMEOUT_S = 6.0
  # Longest plausible single utterance. ``user_speaking`` set longer than
  # this without an ACTIVITY_END is treated as stale VAD state.
  _STALE_SPEECH_S = 30.0
  # Longest plausible background Thinker chain (interactionStatus=IN_PROGRESS
  # without IDLE) before treating the flag as stale.
  _STALE_THINKER_S = 30.0

  def _notify_ui(self, payload: dict) -> None:
    """Best-effort status notice for the browser (dropped when no UI)."""
    if self._ui_queue is None:
      return
    try:
      self._ui_queue.put_nowait(payload)
    except Exception:  # pylint: disable=broad-except
      pass

  notify_ui = _notify_ui

  def _reset_turn_state(self) -> None:
    """Forget per-socket state that would otherwise outlive a reconnect.

    The new session has no VAD / generation state, but our flags would keep
    reporting ``user_speaking`` / ``model_generating`` and hold every
    heartbeat (the 10 s "sending anyway" path is defeated by the final
    pre-send hold check), freezing the agent.
    """
    dm = self.decision_making
    if dm is not None:
      if dm.user_speaking.is_set():
        logger.info("Clearing stale user_speaking flag after reconnect")
      dm.user_speaking.clear()
      dm.model_generating.clear()
      dm.interaction_in_progress.clear()
      dm.interaction_in_progress_since = 0.0
      dm.last_user_speech_end = None
    obs = getattr(self, "observation", None)
    if obs is not None and hasattr(obs, "reset_audio_stream_state"):
      obs.reset_audio_stream_state()
    self._heartbeat_in_flight = False
    self._interrupted = False

  async def _close_stream(self, stream) -> None:
    """Close a stream off the event loop (websocket close() blocks)."""
    if stream is None:
      return
    try:
      await asyncio.get_running_loop().run_in_executor(None, stream.Shutdown)
    except Exception:  # pylint: disable=broad-except
      pass

  async def _wait_for_setup_complete(
      self, stream, resume_handle: str | None = None
  ) -> bool:
    """Wait up to _SETUP_COMPLETE_TIMEOUT_S for setupComplete on ``stream``."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + self._SETUP_COMPLETE_TIMEOUT_S
    while not self._setup_complete.is_set():
      if getattr(stream, "closed", False):
        logger.warning(
            "Stream closed before setupComplete (code=%s %s)%s",
            getattr(stream, "close_code", None),
            getattr(stream, "close_reason", ""),
            " (resume attempt)" if resume_handle else "",
        )
        return False
      remaining = deadline - loop.time()
      if remaining <= 0:
        logger.warning(
            "No setupComplete within %.0fs%s",
            self._SETUP_COMPLETE_TIMEOUT_S,
            " (resume attempt)" if resume_handle else "",
        )
        return False
      try:
        await asyncio.wait_for(
            self._setup_complete.wait(), timeout=min(0.25, remaining)
        )
      except asyncio.TimeoutError:
        pass
    return True

  async def _open_stream(self, resume_handle: str | None) -> bool:
    """Create a socket, send setup and wait for setupComplete."""
    # Hold the send lock while swapping sockets: the audio/video sender
    # tasks follow ``self.stream`` dynamically and must not slip a
    # realtimeInput frame onto the new socket before its setup message.
    async with self._stream_lock:
      old = self.stream
      stream = await self._start_stream()
      if old is not None and old is not stream:
        await self._close_stream(old)
      await self._send_setup(resume_handle)
    return await self._wait_for_setup_complete(stream, resume_handle)

  async def _reconnect(self, max_retries: int = 3) -> bool:
    """Replace the Gemini stream with exponential backoff.

    Tries to resume the previous session first (so the model keeps its
    conversation and plan context) and falls back to a fresh session.
    Returns False when the stream cannot be re-established.
    """
    dead = self.stream
    close_code = getattr(dead, "close_code", None)
    close_reason = getattr(dead, "close_reason", "") or ""
    if getattr(dead, "closed_locally", False) and close_code is None:
      close_reason = close_reason or "closed locally (stall detected)"

    vertex_fallback = False
    if (
        not getattr(self, "_ever_setup_complete", False)
        and isinstance(self.client, live_api_client.VertexLiveApiClient)
        and self.api_key
    ):
      live_api_client.disable_vertex_live(
          self.model, close_reason or f"code={close_code}"
      )
      self.client = live_api_client.GeminiLiveApiClient(api_key=self.api_key)
      vertex_fallback = True

    now = time.monotonic()
    last_rc = getattr(self, '_last_reconnect_time', 0)
    rapid_count = getattr(self, '_rapid_reconnect_count', 0)

    if vertex_fallback:
      rapid_count = 0
    elif now - last_rc < 5.0:
      rapid_count += 1
    else:
      rapid_count = 0

    self._last_reconnect_time = now
    self._rapid_reconnect_count = rapid_count

    if rapid_count >= max_retries:
      logger.error("Stream disconnecting too rapidly (%d times). Aborting.", rapid_count)
      self._notify_ui({
          "type": "stream_status", "state": "failed",
          "reason": "stream disconnecting too rapidly",
      })
      return False

    self._reconnect_count += 1
    # The old socket is gone: stale speech/turn flags must not survive it.
    self._reset_turn_state()

    quota_exhausted = "exhausted" in close_reason.lower() or "quota" in close_reason.lower()
    if quota_exhausted:
      # A per-minute token quota was tripped. Reconnecting right away and
      # sending a heartbeat would just trip it again; let the window roll.
      self._quota_cooldown_until = time.monotonic() + 45.0
      logger.warning(
          "Per-minute token quota exhausted; entering 45s low-activity"
          " cooldown (idle heartbeats paused, video throttled)."
      )

    for attempt in range(max_retries):
      wait_time = 0 if (vertex_fallback and attempt == 0) else 2**attempt
      if quota_exhausted:
        wait_time = max(wait_time, 6 * (attempt + 1))
      logger.warning(
          "Stream #%s disconnected (code=%s%s). Reconnecting in %ds"
          " (attempt %d/%d)...",
          getattr(dead, "generation", "?"),
          close_code,
          f" {close_reason}" if close_reason else "",
          wait_time,
          attempt + 1,
          max_retries,
      )
      self._notify_ui({
          "type": "stream_status", "state": "reconnecting",
          "attempt": attempt + 1, "max_attempts": max_retries,
          "code": close_code, "reason": close_reason,
      })
      await asyncio.sleep(wait_time)
      handle = self._resumption_handle
      for resume in ([True, False] if handle else [False]):
        try:
          ok = await self._open_stream(handle if resume else None)
        except Exception as e:  # pylint: disable=broad-except
          logger.error(
              "Reconnection attempt %d (%s) failed: %s",
              attempt + 1, "resume" if resume else "fresh", e,
          )
          ok = False
        if ok:
          self._reset_turn_state()
          self._last_server_msg_at = time.monotonic()
          logger.info(
              "Reconnected successfully on attempt %d (%s session).",
              attempt + 1, "resumed" if resume else "fresh",
          )
          self._notify_ui({
              "type": "stream_status", "state": "reconnected",
              "resumed": resume, "attempt": attempt + 1,
          })
          # Re-prime the model with a heartbeat as soon as the cadence allows.
          self._last_heartbeat_sent_time = 0.0
          return True
        if resume:
          # The server did not accept the handle; it is not going to.
          self._resumption_handle = None
    logger.error("All %d reconnection attempts failed.", max_retries)
    self._notify_ui({
        "type": "stream_status", "state": "failed",
        "reason": f"{max_retries} reconnection attempts failed",
    })
    return False

  async def _force_reconnect(self, why: str) -> None:
    """Drop the current socket; the read loop's on_done drives _reconnect."""
    logger.warning("Forcing stream reconnect: %s", why)
    self._notify_ui({"type": "stream_status", "state": "stalled", "reason": why})
    self._reset_turn_state()
    await self._close_stream(self.stream)

  async def _stream_health_loop(self) -> None:
    """Detect a wedged Live API socket and recover from it."""
    try:
      while True:
        await asyncio.sleep(1.0)
        if self.stream is None:
          continue
        now = time.monotonic()
        since_msg = now - (self._last_server_msg_at or now)
        dm = self.decision_making
        obs = getattr(self, "observation", None)
        if session_config.is_full_duplex(self.model):
          # Full-duplex Live Interactions streams manage continuous audio with
          # silence keepalive and do not use audioStreamEnd or heartbeat turns.
          continue
        if dm is not None and dm.user_speaking.is_set():
          if (
              obs is not None
              and hasattr(obs, "has_open_audio_stream")
              and obs.has_open_audio_stream()
              and getattr(obs, "last_audio_time", 0.0) > 0.0
              and now - obs.last_audio_time > self._AUDIO_GAP_FLUSH_S
          ):
            await obs.end_audio_stream("audio_gap_fallback")
          if dm.last_user_speech_start is not None:
            last_loud = (
                getattr(obs, "last_loud_audio_time", 0.0) or 0.0
                if obs is not None
                else 0.0
            )
            speech_ref = max(dm.last_user_speech_start, last_loud)
            if (
                now - speech_ref > self._SPEECH_STALL_S
                and since_msg > self._SPEECH_STALL_S
            ):
              await self._force_reconnect(
                  f"speech inactive for {now - speech_ref:.0f}s"
                  f" (started {now - dm.last_user_speech_start:.0f}s ago) and"
                  f" the server has been silent for {since_msg:.0f}s"
              )
              await asyncio.sleep(self._SPEECH_STALL_S)
              continue
        if (
            self._heartbeat_in_flight
            and self._last_heartbeat_sent_time
            and since_msg > self._SERVER_SILENCE_S
        ):
          await self._force_reconnect(
              f"no server message for {since_msg:.0f}s after a heartbeat"
          )
          await asyncio.sleep(self._SERVER_SILENCE_S)
    except asyncio.CancelledError:
      pass
    except Exception as e:  # pylint: disable=broad-except
      logger.error("Stream health loop failed: %s", e)

  async def start_session(
      self,
      audio_output_callback,
      audio_interrupt_callback=None,
      text_output_callback=None,
  ):
    self.session_start_time = self.loop.time()
    self.observation.session_start_time = self.session_start_time

    # --- Create the Gemini stream ---
    await self._start_stream()

    # --- Register handlers on the bus ---

    # DecisionMaking: routes MODEL_RESPONSE → typed events
    try:
      ctx_limit = int(os.environ.get("CONTEXT_WINDOW_LIMIT", "0")) or None
    except ValueError:
      ctx_limit = None
    self.decision_making = decision_making.DecisionMaking(
        self.bus,
        text_output_callback=text_output_callback,
        audio_interrupt_callback=audio_interrupt_callback,
        context_window_limit=ctx_limit,
        utterance_audio_provider=self.observation.consume_utterance_pcm,
        refine_audio_transcripts=(self.response_modality.upper() == "TEXT"),
        api_key=self.api_key,
        input_sample_rate=self.input_sample_rate,
    )

    # AudioResponseHandler: accumulates AUDIO_CHUNK → AUDIO_RESPONSE
    self.audio_handler = audio_handler.AudioResponseHandler(
        self.bus,
        audio_output_callback=audio_output_callback,
    )

    # ToolCallHandler: executes TOOL_CALL → TOOL_RESULT
    self.tool_handler = tool_call_handler.ToolCallHandler(
        self.bus,
        self,  # session_manager for send_message
        self.embodiment,
        agent_peers=self._agent_peers,
        peer_name=self._peer_name,
        text_output_callback=text_output_callback,
        enable_send_message_to_user=self._enable_send_message_to_user,
        blocking_tools=tool_call_handler.blocking_tool_names(self.tools),
    )
    if self._er_orchestrator_config:
      from core import er_orchestrator  # pylint: disable=g-import-not-at-top
      cfg = self._er_orchestrator_config
      self.er_orchestrator = er_orchestrator.ErOrchestrator(
          session=self,
          model=cfg["model"],
          api_key=self.api_key,
          system_instruction=cfg.get("system_instruction", ""),
          tools=cfg.get("tools") or [],
          thinking_level=cfg.get("thinking_level", "low"),
      )
      # The ER tools' blocking semantics must be known to the handler too.
      self.tool_handler._blocking_tools = frozenset(  # pylint: disable=protected-access
          self.tool_handler._blocking_tools  # pylint: disable=protected-access
          | tool_call_handler.blocking_tool_names(cfg.get("tools") or [])
      )

    # --- UI queue bridge: events → async generator yield ---

    ui_queue: asyncio.Queue = asyncio.Queue()
    # Lets the reconnect / stall logic post stream_status notices to the UI.
    self._ui_queue = ui_queue

    _UI_EVENT_TYPES = [
        event_bus.EventType.GEMINI_TEXT,
        event_bus.EventType.GEMINI_THOUGHT,
        event_bus.EventType.USER_TRANSCRIPT,
        event_bus.EventType.AUDIO_RESPONSE,
        event_bus.EventType.TOOL_RESULT,
        event_bus.EventType.TURN_COMPLETE,
        event_bus.EventType.TELEMETRY,
        event_bus.EventType.INTERRUPTED,
        event_bus.EventType.ERROR,
        event_bus.EventType.LOG,
        event_bus.EventType.SESSION_DONE,
        event_bus.EventType.TEXT_INPUT,
        event_bus.EventType.TRANSPARENT_HISTORY,
    ]

    self.bus.subscribe(
        [
            event_bus.EventType.USER_TRANSCRIPT,
            event_bus.EventType.GEMINI_TEXT,
            event_bus.EventType.GEMINI_THOUGHT,
            event_bus.EventType.TOOL_RESULT,
            event_bus.EventType.TURN_COMPLETE,
            event_bus.EventType.TEXT_INPUT,
            event_bus.EventType.INTERRUPTED,
        ],
        self._record_bus_event,
    )

    async def _track_user_language(event: event_bus.Event):
      """Track user language & turn continuity across all session modes."""
      if event.type == event_bus.EventType.USER_TRANSCRIPT:
        uid = None
        is_replace = False
        if isinstance(event.data, dict):
          full_txt = event.data.get("full_text") or event.data.get("text") or ""
          uid = event.data.get("utterance_id")
          is_replace = bool(event.data.get("replace"))
        else:
          full_txt = str(event.data or "")
        if full_txt.strip() and full_txt.strip() != "🎤 正在识别语音…":
          self.note_user_language(full_txt)
          self.note_user_utterance(
              full_txt, utterance_id=uid, is_replace=is_replace
          )
      elif event.type == event_bus.EventType.TEXT_INPUT:
        txt = str(event.data or "").strip()
        if (
            txt
            and not txt.startswith("[HEARTBEAT]")
            and not txt.startswith("[ROBOT")
            and not txt.startswith("[SYSTEM")
            and not txt.startswith("[USER COMMAND]")
        ):
          self.note_user_language(txt)
          self.note_user_utterance(txt)
      elif event.type == event_bus.EventType.GEMINI_TEXT:
        txt = (
            event.data.get("text", "")
            if isinstance(event.data, dict)
            else str(event.data or "")
        )
        if txt.strip() and self.user_turn_count >= 1:
          self._greeted_in_session = True

    self.bus.subscribe(
        [
            event_bus.EventType.USER_TRANSCRIPT,
            event_bus.EventType.TEXT_INPUT,
            event_bus.EventType.GEMINI_TEXT,
        ],
        _track_user_language,
    )

    async def _ui_handler(event: event_bus.Event):
      await ui_queue.put(event)

    self.bus.subscribe(_UI_EVENT_TYPES, _ui_handler)

    # --- Send Setup Message ---

    await self._send_setup()
    self._last_server_msg_at = time.monotonic()
    if (
        isinstance(self.client, live_api_client.VertexLiveApiClient)
        and self.api_key
    ):
      if not await self._wait_for_setup_complete(self.stream):
        reason = (
            getattr(self.stream, "close_reason", "")
            or f"code={getattr(self.stream, 'close_code', None)}"
        )
        live_api_client.disable_vertex_live(self.model, reason)
        self.client = live_api_client.GeminiLiveApiClient(api_key=self.api_key)
        await self._open_stream(None)
        self._last_server_msg_at = time.monotonic()

    # --- Start input tasks and heartbeat ---

    has_poller = getattr(self.embodiment, "poller", None) is not None
    self.observation.start_input_tasks(
        skip_video=self.use_event_driven_heartbeat and has_poller
    )

    heartbeat_trigger = None
    if self.use_event_driven_heartbeat:
      heartbeat_signal = asyncio.Event()
      _trigger_source = [""]
      loop = asyncio.get_running_loop()
      # If a heartbeat turn gets no turnComplete for this long, assume the
      # turn is stuck and send a recovery heartbeat.
      safety_timeout = 10.0
      # Quiet time required after the user stops speaking before a heartbeat
      # may be injected, so the model answers the user instead of the
      # heartbeat. Reuses the configurable min-delay knob (floor 1 s).
      post_speech_grace = max(1.0, self.heartbeat_min_delay_seconds)
      # After a turn that executed an action tool, wait briefly so that a
      # function-response-driven continuation (NON_BLOCKING tools) can start
      # before we consider sending a heartbeat.
      post_action_settle = 1.0
      self._last_action_turn_time = 0.0
      self._pending_user_action_text = ""
      self._last_user_action_utterance_id: int | None = None
      self._last_user_was_non_action = False
      self._current_turn_assistant_text = ""
      self._pending_action_nudge = ""
      self._action_nudge_retries = 0
      self._language_nudge_count = 0
      if not hasattr(self, "_quota_cooldown_until"):
        self._quota_cooldown_until = 0.0

      def _clear_non_language_action_nudge() -> None:
        self._pending_user_action_text = ""
        if not self._pending_action_nudge.startswith("[HEARTBEAT] LANGUAGE"):
          self._pending_action_nudge = ""
        self._action_nudge_retries = 0

      async def _on_user_or_assistant_text(event: event_bus.Event):
        if event.type == event_bus.EventType.USER_TRANSCRIPT:
          txt = (
              event.data.get("text", "")
              if isinstance(event.data, dict)
              else str(event.data or "")
          )
          full_txt = (
              (event.data.get("full_text") or txt)
              if isinstance(event.data, dict)
              else txt
          )
          uid = (
              event.data.get("utterance_id")
              if isinstance(event.data, dict)
              else None
          )
          if full_txt.strip() and full_txt.strip() != "🎤 正在识别语音…":
            self.note_user_language(full_txt)
          is_replace = (
              bool(event.data.get("replace"))
              if isinstance(event.data, dict)
              else False
          )
          if full_txt.strip() == "🎤 正在识别语音…":
            return
          if is_replace:
            if _is_action_request_text(txt):
              self._pending_user_action_text = txt.strip()[:200]
              self._last_user_was_non_action = False
              self._action_nudge_retries = 0
            else:
              self._last_user_was_non_action = True
              _clear_non_language_action_nudge()
          else:
            if (
                uid is not None
                and uid != self._last_user_action_utterance_id
            ):
              self._last_user_action_utterance_id = uid
              self._pending_user_action_text = ""
              if not self._pending_action_nudge.startswith(
                  "[HEARTBEAT] LANGUAGE"
              ):
                self._pending_action_nudge = ""
              self._action_nudge_retries = 0
            candidate = full_txt.strip()
            if _is_action_request_text(candidate):
              self._pending_user_action_text = candidate[-200:]
              self._last_user_was_non_action = False
              self._action_nudge_retries = 0
            else:
              self._last_user_was_non_action = True
              _clear_non_language_action_nudge()
        elif event.type == event_bus.EventType.TEXT_INPUT:
          txt = str(event.data or "").strip()
          if (
              txt
              and not txt.startswith("[HEARTBEAT]")
              and not txt.startswith("[ROBOT")
              and not txt.startswith("[SYSTEM")
          ):
            self.note_user_language(txt)
            self._last_user_action_utterance_id = None
            if _is_action_request_text(txt):
              self._pending_user_action_text = txt[:200]
              self._last_user_was_non_action = False
              self._action_nudge_retries = 0
            else:
              self._last_user_was_non_action = True
              _clear_non_language_action_nudge()
        elif event.type == event_bus.EventType.GEMINI_TEXT:
          txt = (
              event.data.get("text", "")
              if isinstance(event.data, dict)
              else str(event.data or "")
          )
          self._current_turn_assistant_text = (
              f"{self._current_turn_assistant_text}{txt}"[-300:]
          )

      async def _on_interrupt(event: event_bus.Event):
        if isinstance(event.data, dict) and event.data.get("tts_preempt"):
          return  # Internal TTS pre-emption, not a user barge-in.
        self._interrupted = True

      async def _on_heartbeat_trigger(event: event_bus.Event):
        source = event.type.value
        if event.type == event_bus.EventType.TURN_COMPLETE:
          self._heartbeat_in_flight = False
          had_tool_call = (
              event.data.get("had_tool_call", False)
              if isinstance(event.data, dict)
              else False
          )
          tool_names = (
              list(event.data.get("tool_names", []))
              if isinstance(event.data, dict)
              else []
          )
          interaction_status = (
              str(event.data.get("interaction_status", "") or "")
              if isinstance(event.data, dict)
              else ""
          )
          assistant_reply = self._current_turn_assistant_text
          self._current_turn_assistant_text = ""
          called_embodiment_action = bool(
              set(tool_names) & _REAL_EMBODIMENT_ACTION_TOOLS
          )
          called_info_or_rag = bool(set(tool_names) & _INFO_AND_RAG_TOOLS)
          # Reply-language lock: native-audio Live models occasionally drift
          # into German / Spanish / English after a run of English-formatted
          # tool responses and heartbeats. If the spoken reply is clearly not
          # in the user's language, correct it right away (bounded so a
          # stubborn model cannot loop).
          wrong_lang = reply_language_mismatch(
              self.user_language, assistant_reply
          )
          if (
              wrong_lang
              and self.user_language_name
              and self._language_nudge_count < 3
          ):
            self._language_nudge_count += 1
            logger.warning(
                "Reply language mismatch: user=%s reply=%s (%r); correcting",
                self.user_language, wrong_lang, assistant_reply[:80],
            )
            self._pending_action_nudge = (
                "[HEARTBEAT] LANGUAGE CORRECTION: Your last spoken reply was"
                f" in {language_display_name(wrong_lang)}, but the user is"
                f" speaking {self.user_language_name}. Immediately repeat the"
                " essential content of that reply in"
                f" {self.user_language_name} (one or two short sentences), and"
                f" from now on speak ONLY {self.user_language_name} until the"
                " user switches language. Continue any pending tool calls as"
                " normal."
            )
            # Delivered at the next heartbeat slot (respects the 3 s floor).
          elif not wrong_lang and assistant_reply.strip():
            self._language_nudge_count = 0

          if (
              called_embodiment_action
              or called_info_or_rag
              or _EXPLICIT_REFUSAL_REPLY_RE.search(assistant_reply)
          ):
            _clear_non_language_action_nudge()
          elif interaction_status == "IN_PROGRESS":
            # Extended-thinking (Thinker-Talker) Live models emit an
            # intermediate turnComplete with interactionStatus=IN_PROGRESS
            # right after speaking their opening holding phrase while the
            # background Thinker is still running tools. NEVER queue an action
            # nudge or send clientContent while Thinker is IN_PROGRESS.
            self._last_action_turn_time = loop.time()
          elif self._pending_action_nudge:
            pass  # A language correction is already queued for this turn.
          elif (
              ("update_plan" in tool_names or "draw_points" in tool_names)
              and self._pending_user_action_text
              and self.tool_handler is not None
              and self.tool_handler.task_active()
              and self._action_nudge_retries < 2
          ):
            self._action_nudge_retries += 1
            self._pending_action_nudge = (
                "[HEARTBEAT] You called update_plan, but you have NOT called"
                " the embodiment action tool for the current step yet. Execute"
                " the current step right now by calling"
                " detect(instruction=..., x=..., y=...,"
                " box_2d=[ymin,xmin,ymax,xmax], grasp_part=...) or"
                " pick/place/look immediately. Do NOT only speak or call ack."
            )
            # Delivered at the next heartbeat slot (respects the 3 s floor).
          elif (
              not called_embodiment_action
              and not self._last_user_was_non_action
              and (
                  _is_action_request_text(self._pending_user_action_text)
                  or _is_unfulfilled_action_reply(
                      assistant_reply,
                      strict_only=not bool(self._pending_user_action_text),
                  )
              )
              and self._action_nudge_retries < 2
          ):
            self._action_nudge_retries += 1
            req_desc = self._pending_user_action_text or "user manipulation request"
            self._pending_action_nudge = (
                "[HEARTBEAT] SYSTEM MANDATE: The user just requested a physical"
                f" robot task ({req_desc!r}). You are the embodied robot"
                " arm — NEVER give manual human DIY instructions and NEVER"
                " stop after saying you will look. Right now in this turn, you"
                " MUST call update_plan(goal=..., steps=['detect() - ...',"
                " 'pick() - ...', 'detect() - ...', 'place() - ...'],"
                " current_step=0, status='in_progress') AND call"
                " detect(instruction=..., x=..., y=...,"
                " box_2d=[ymin,xmin,ymax,xmax], grasp_part=...) on the target"
                " object in the camera frame!"
            )
            # Delivered at the next heartbeat slot (respects the 3 s floor).

          if had_tool_call:
            self._last_action_turn_time = loop.time()
          if self._interrupted:
            # The user barged in; the model is now serving the user. The
            # hold logic (user_speaking / post_speech_grace /
            # model_generating) keeps the heartbeat away until that is done.
            self._interrupted = False
            source = (
                "turn_complete_action"
                if had_tool_call
                else "turn_complete_after_interrupt"
            )
          elif had_tool_call:
            # An *action* tool ran this turn (ack-only turns are reported as
            # idle by DecisionMaking). Give any function-response-driven
            # continuation a moment to start (post_action_settle hold), then
            # continue the observe→act loop at the configured cadence.
            source = "turn_complete_action"
          else:
            source = "turn_complete"
        elif event.data and isinstance(event.data, dict):
          source = event.data.get("source", source)
        _trigger_source[0] = source
        heartbeat_signal.set()

      if self.heartbeat_enabled:
        self.bus.subscribe(
            [
                event_bus.EventType.USER_TRANSCRIPT,
                event_bus.EventType.TEXT_INPUT,
                event_bus.EventType.GEMINI_TEXT,
            ],
            _on_user_or_assistant_text,
        )
        self.bus.subscribe(
            [
                event_bus.EventType.TURN_COMPLETE,
                event_bus.EventType.HEARTBEAT_TRIGGER,
            ],
            _on_heartbeat_trigger,
        )
        self.bus.subscribe(
            [event_bus.EventType.INTERRUPTED],
            _on_interrupt,
        )

      def _heartbeat_hold_reason() -> str | None:
        """Why a heartbeat must wait right now (None when it may be sent)."""
        if (
            self.tool_handler is not None
            and self.tool_handler.tool_executing.is_set()
        ):
          return "blocking_tool"
        if (
            not self._pending_action_nudge
            and loop.time() - self._last_action_turn_time < post_action_settle
        ):
          return "post_action_settle"
        dm = self.decision_making
        if dm is None:
          return None
        last_loud = getattr(self.observation, "last_loud_audio_time", 0.0)
        if last_loud and time.monotonic() - last_loud < 0.6:
          return "mic_active"
        if dm.user_speaking.is_set():
          started = dm.last_user_speech_start or time.monotonic()
          if time.monotonic() - started < self._STALE_SPEECH_S:
            return "user_speaking"
          # ACTIVITY_START with no ACTIVITY_END for a very long time: the
          # server VAD state is stale (seen when the Live API audio pipeline
          # wedges). Stop treating it as live speech.
          logger.warning(
              "user_speaking set for >%.0fs without ACTIVITY_END; clearing",
              self._STALE_SPEECH_S,
          )
          dm.user_speaking.clear()
        if not self._pending_action_nudge and dm.last_user_speech_end is not None:
          since_speech = time.monotonic() - dm.last_user_speech_end
          if since_speech < post_speech_grace:
            return "post_speech_grace"
        if dm.interaction_in_progress.is_set():
          last_activity = max(
              getattr(dm, "interaction_in_progress_since", 0.0) or 0.0,
              getattr(dm, "last_model_output_time", 0.0) or 0.0,
          ) or time.monotonic()
          if time.monotonic() - last_activity < self._STALE_THINKER_S:
            return "thinker_in_progress"
          logger.warning(
              "interaction_in_progress idle for >%.0fs without IDLE; clearing",
              self._STALE_THINKER_S,
          )
          dm.interaction_in_progress.clear()
          dm.interaction_in_progress_since = 0.0
        if dm.model_generating.is_set():
          return "model_generating"
        if dm.speaking.is_set():
          return "tts_speaking"
        return None

      def _effective_heartbeat_interval() -> float:
        """Heartbeat cadence; never below MIN_HEARTBEAT_INTERVAL_S (3 s)."""
        return max(MIN_HEARTBEAT_INTERVAL_S, _raw_heartbeat_interval())

      def _raw_heartbeat_interval() -> float:
        if self._pending_action_nudge:
          return 0.0  # next slot, i.e. exactly the 3 s floor
        base = max(0.1, self.heartbeat_interval_seconds)
        now = loop.time()
        task_active = (
            self.tool_handler is not None and self.tool_handler.task_active()
        )
        if task_active:
          # Active task: observe -> act at the floor cadence for every model
          # (non-native Live models have a slower idle base of 6 s).
          return MIN_HEARTBEAT_INTERVAL_S
        recent_action = (now - self._last_action_turn_time) < 8.0
        if recent_action:
          return base
        # Idle: an ack tick is pure quota cost. Back off progressively the
        # longer the user has been silent, and pause during a quota cooldown.
        if time.monotonic() < getattr(self, "_quota_cooldown_until", 0.0):
          return max(base, 30.0)
        since_user = time.monotonic() - (self._last_user_input_time or 0.0)
        if self._last_user_input_time and since_user < 60.0:
          return max(base, 12.0)
        return max(base, 25.0)

      async def _heartbeat_loop():
        try:
          _trigger_source[0] = "session_start"
          heartbeat_signal.set()

          while True:
            interval = _effective_heartbeat_interval()

            # 1) Wait for an idle turn to complete, or fall back to a timer:
            #    the configured interval when nothing is in flight, the
            #    safety timeout when a heartbeat turn appears stuck.
            now = loop.time()
            if self._heartbeat_in_flight:
              deadline = self._last_heartbeat_sent_time + safety_timeout
            else:
              deadline = self._last_heartbeat_sent_time + interval
            try:
              await asyncio.wait_for(
                  heartbeat_signal.wait(), timeout=max(0.0, deadline - now)
              )
              trigger = _trigger_source[0]
            except asyncio.TimeoutError:
              if self._heartbeat_in_flight:
                trigger = "safety_timeout"
                logger.warning(
                    "No turnComplete within %.0fs of the last heartbeat,"
                    " sending recovery heartbeat",
                    safety_timeout,
                )
              else:
                trigger = "idle_interval"
            heartbeat_signal.clear()

            try:
              # 2) Enforce the cadence: never send heartbeats closer together
              #    than the effective interval, re-evaluating every 0.25s so
              #    we immediately switch to fast cadence when a task starts.
              while True:
                interval = _effective_heartbeat_interval()
                wait = self._last_heartbeat_sent_time + interval - loop.time()
                if wait <= 0:
                  break
                await asyncio.sleep(min(0.25, wait))

              # 3) Hold while a heartbeat turn would disrupt something more
              #    important. A blocking robot action or active user speech
              #    holds until complete (user_speaking is bounded by
              #    _STALE_SPEECH_S); other soft holds (TTS / model generating)
              #    are bounded by safety_timeout.
              hold_started = loop.time()
              initial_hold_started = hold_started
              last_reason = None
              forced_reason = None
              while True:
                reason = _heartbeat_hold_reason()
                if reason is None:
                  break
                if reason != last_reason:
                  logger.info("Holding %s heartbeat: %s", trigger, reason)
                  last_reason = reason
                if reason in (
                    "blocking_tool",
                    "user_speaking",
                    "mic_active",
                    "thinker_in_progress",
                ):
                  hold_started = loop.time()
                elif (
                    reason == "model_generating"
                    and self.decision_making is not None
                    and time.monotonic()
                    - getattr(self.decision_making, "last_model_output_time", 0.0)
                    < 3.0
                    and loop.time() - initial_hold_started < 30.0
                ):
                  # Spoken audio / outputTranscription chunks are actively
                  # streaming right now (not wedged) — do not interrupt a
                  # 12-second spoken RAG answer at 10s.
                  hold_started = loop.time()
                elif loop.time() - hold_started > safety_timeout:
                  logger.warning(
                      "Heartbeat held for %.0fs (%s); sending anyway",
                      safety_timeout,
                      reason,
                  )
                  forced_reason = reason
                  break
                await asyncio.sleep(0.1)
              if last_reason is not None:
                # Something happened meanwhile; re-evaluate from the top so a
                # fresh trigger / cadence window is honoured.
                heartbeat_signal.clear()
                while True:
                  interval = _effective_heartbeat_interval()
                  wait = self._last_heartbeat_sent_time + interval - loop.time()
                  if wait <= 0:
                    break
                  await asyncio.sleep(min(0.25, wait))

              # 3b) Idle-skip for models not trained on the heartbeat protocol.
              if (
                  self.heartbeat_only_when_task_active
                  and not self._pending_action_nudge
                  and not (
                      self.tool_handler is not None
                      and self.tool_handler.task_active()
                  )
              ):
                if not self._idle_skip_logged:
                  logger.info(
                      "Skipping idle heartbeats (no active task; model is not"
                      " heartbeat-native)"
                  )
                  self._idle_skip_logged = True
                # Advance the cadence clock without sending so the loop does
                # not spin; the next trigger / interval re-evaluates.
                self._last_heartbeat_sent_time = loop.time()
                continue
              self._idle_skip_logged = False

              # 4) Attach the freshest visual context.
              if has_poller:
                chunk = await self.observation.get_video_queue().get()
                video_msg = {
                    "realtimeInput": {
                        "video": {
                            "mimeType": "image/jpeg",
                            "data": base64.b64encode(chunk).decode("utf-8"),
                        }
                    }
                }
                await self.observation.dump_frame(chunk)
                await self.send_message(video_msg)
                logger.info("Sent video frame with heartbeat")
              else:
                # Webcam frames stream continuously (1 FPS); only wait for a
                # new one if the latest frame is already stale.
                frame_age = time.monotonic() - getattr(
                    self.observation, "last_frame_sent_time", 0.0
                )
                if frame_age > 0.75:
                  try:
                    await asyncio.wait_for(
                        self.observation.wait_for_next_frame(), timeout=2.0
                    )
                  except asyncio.TimeoutError:
                    logger.warning(
                        "Timeout waiting for webcam frame, proceeding"
                    )

              heartbeat_signal.clear()

              # The frame wait can take up to a second; if the user started
              # talking (or anything else came up) meanwhile, start over
              # instead of injecting a heartbeat into their turn. A heartbeat
              # that was force-released after the hold timeout is not
              # re-aborted for that same (stale) reason, otherwise a stuck
              # flag would silence the agent for good.
              late_reason = _heartbeat_hold_reason()
              if late_reason is not None and late_reason != forced_reason:
                logger.info(
                    "Aborting %s heartbeat before send: %s", trigger, late_reason
                )
                continue

              # 5) Send the heartbeat turn.
              self._heartbeat_sent_count += 1
              self._heartbeat_in_flight = True
              if self._pending_action_nudge:
                hb_text = self._pending_action_nudge
                self._pending_action_nudge = ""
                if (
                    not hb_text.startswith("[HEARTBEAT] LANGUAGE")
                    and "[LANGUAGE LOCK]" not in hb_text
                ):
                  hb_text = hb_text + self._language_lock_line()
                trigger = f"{trigger}+action_nudge"
              else:
                hb_text = self._get_heartbeat_text()
              heartbeat_msg = {
                  "clientContent": {
                      "turns": [{
                          "role": "user",
                          "parts": [{"text": hb_text}],
                      }],
                      "turnComplete": True,
                  }
              }
              await self.send_message(heartbeat_msg)
              if self.recorder is not None:
                self.recorder.event("heartbeat", {"trigger": trigger, "text": hb_text})
              self._last_heartbeat_sent_time = loop.time()
              logger.info("Sent heartbeat (trigger=%s)", trigger)
              await ui_queue.put({"type": "heartbeat_sent", "trigger": trigger})
            except Exception as e:
              logger.error("Heartbeat send failed: %s", e)
              await asyncio.sleep(1.0)
        except asyncio.CancelledError:
          pass
        except Exception as e:
          logger.error("Heartbeat loop failed: %s", e)

      heartbeat_task = (
          asyncio.create_task(_heartbeat_loop())
          if self.heartbeat_enabled
          else None
      )

    else:
      # Legacy fixed-interval heartbeat with turn_complete chaining.
      heartbeat_trigger = asyncio.Event()

      async def _heartbeat_loop():
        try:
          await asyncio.sleep(2.0)
          while True:
            if (
                self.tool_handler is not None
                and self.tool_handler.tool_executing.is_set()
            ):
              await asyncio.sleep(0.5)
              continue
            # Respect idle-skip for non-heartbeat-native models (e.g. 3.8 Live,
            # 3.8 Live Extended Thinking, Hydrogen) even in legacy mode so
            # heartbeats never hijack normal conversation turns.
            if (
                self.heartbeat_only_when_task_active
                and not (
                    self.tool_handler is not None
                    and self.tool_handler.task_active()
                )
            ):
              await asyncio.sleep(0.5)
              continue
            if self.decision_making is not None and (
                self.decision_making.speaking.is_set()
                or self.decision_making.model_generating.is_set()
                or self.decision_making.interaction_in_progress.is_set()
                or self.decision_making.user_speaking.is_set()
            ):
              await asyncio.sleep(0.5)
              continue

            heartbeat_msg = {
                "clientContent": {
                    "turns": [{
                        "role": "user",
                        "parts": [{"text": self._get_heartbeat_text()}],
                    }],
                    "turnComplete": True,
                }
            }
            heartbeat_trigger.clear()
            await self.send_message(heartbeat_msg)
            hb_send_time = time.monotonic()
            logger.info("Sent heartbeat")
            self._heartbeat_sent_count += 1
            await ui_queue.put({"type": "heartbeat_sent"})
            try:
              await asyncio.wait_for(
                  heartbeat_trigger.wait(),
                  timeout=self.heartbeat_interval_seconds,
              )
            except asyncio.TimeoutError:
              pass
            elapsed = time.monotonic() - hb_send_time
            remaining = self.heartbeat_min_delay_seconds - elapsed
            if remaining > 0:
              await asyncio.sleep(remaining)
        except asyncio.CancelledError:
          pass
        except Exception as e:
          logger.error("Heartbeat loop failed: %s", e)

      heartbeat_task = (
          asyncio.create_task(_heartbeat_loop())
          if self.heartbeat_enabled
          else None
      )

    # --- Start the event bus ---

    self.bus.start()

    # Watches for a wedged Live API socket (speech started but the server
    # went silent / no reply to a heartbeat) and replaces it.
    health_task = asyncio.create_task(self._stream_health_loop())

    # --- Main loop: drain UI queue and yield to WebSocket ---

    try:
      while True:
        event = await ui_queue.get()

        if isinstance(event, dict):
          yield event
          continue

        if event.type == event_bus.EventType.SESSION_DONE:
          gen = (
              event.data.get("generation")
              if isinstance(event.data, dict)
              else None
          )
          if gen is not None and gen != self._stream_generation:
            # A socket that was already replaced finished closing.
            logger.info("Ignoring SESSION_DONE from superseded stream #%d", gen)
            continue
          if await self._reconnect():
            continue
          # Deliver any pending status notices (e.g. the "failed" one) so
          # the browser can tell the user why the session ended.
          while not ui_queue.empty():
            pending = ui_queue.get_nowait()
            if isinstance(pending, dict):
              yield pending
          break

        if event.type == event_bus.EventType.TURN_COMPLETE:
          self._turn_completed_count += 1

        # Forward INTERRUPTED to the UI only for real user barge-ins (the
        # browser then stops TTS playback). Interruptions caused by our own
        # heartbeat / text turns pre-empting an in-flight model turn are
        # internal noise and are suppressed. The server VAD tells the two
        # apart: a barge-in is preceded by voiceActivity ACTIVITY_START.
        if event.type == event_bus.EventType.INTERRUPTED:
          is_tts_preempt = isinstance(event.data, dict) and event.data.get(
              "tts_preempt"
          )
          user_barge_in = isinstance(event.data, dict) and bool(
              event.data.get("user_barge_in")
          )
          dm = self.decision_making
          if not user_barge_in and dm is not None:
            if dm.user_speaking.is_set():
              user_barge_in = True
            elif dm.last_user_speech_start is not None:
              user_barge_in = (
                  time.monotonic() - dm.last_user_speech_start
              ) < 2.0
          if not is_tts_preempt and not user_barge_in:
            logger.info("Suppressing INTERRUPTED — not a user barge-in")
            continue
          if user_barge_in:
            logger.info("User barge-in: forwarding INTERRUPTED to UI")

        ui_event = self._to_ui_event(event)
        yield ui_event
        if (
            ui_event.get("type") == "turn_complete"
            and not self.use_event_driven_heartbeat
        ):
          if heartbeat_trigger is not None:
            heartbeat_trigger.set()

    finally:
      self._closing = True
      if self.recorder is not None:
        try:
          self.recorder.close()
        except Exception:  # pylint: disable=broad-except
          logger.exception("recorder close failed")
        self.recorder = None
      health_task.cancel()
      if heartbeat_task:
        heartbeat_task.cancel()
      if self.tool_handler is not None:
        self.tool_handler.shutdown()
      await self.observation.stop_input_tasks()
      self.observation.close()
      await self.bus.shutdown()
      self._ui_queue = None
      if self.stream:
        try:
          self.stream.Shutdown()
        except Exception:  # pylint: disable=broad-except
          pass
        self.stream = None

  def _to_ui_event(self, event: event_bus.Event) -> Mapping[str, Any]:
    """Convert a typed Event to the UI dict format for the WebSocket."""

    if event.type == event_bus.EventType.GEMINI_TEXT:
      return {"type": "gemini", "text": event.data.get("text", "")}
    elif event.type == event_bus.EventType.GEMINI_THOUGHT:
      return {"type": "gemini_thought", "text": event.data.get("text", "")}
    elif event.type == event_bus.EventType.TEXT_INPUT:
      return {"type": "text_input", "text": event.data}
    elif event.type == event_bus.EventType.USER_TRANSCRIPT:
      d: dict[str, Any] = {
          "type": "user_transcript",
          "text": event.data.get("text", ""),
      }
      if event.data.get("full_text"):
        d["full_text"] = event.data["full_text"]
      if event.data.get("replace"):
        d["replace"] = True
      if "utterance_id" in event.data:
        d["utterance_id"] = event.data["utterance_id"]
      return d
    elif event.type == event_bus.EventType.AUDIO_RESPONSE:
      return {
          "type": "audio_response",
          "data": event.data.get("audio_data", ""),
      }
    elif event.type == event_bus.EventType.TOOL_RESULT:
      return event.data  # Already a dict
    elif event.type == event_bus.EventType.TURN_COMPLETE:
      d: dict[str, Any] = {"type": "turn_complete"}
      if isinstance(event.data, dict) and "had_tool_call" in event.data:
        d["had_tool_call"] = event.data["had_tool_call"]
      return d
    elif event.type == event_bus.EventType.TELEMETRY:
      d: dict[str, Any] = {"type": "telemetry"}
      if isinstance(event.data, dict):
        for key in ["token_usage", "server_ttft_ms"]:
          if key in event.data:
            d[key] = event.data[key]
      return d
    elif event.type == event_bus.EventType.INTERRUPTED:
      return {"type": "interrupted"}
    elif event.type == event_bus.EventType.ERROR:
      return {"type": "error", "error": event.data}
    elif event.type == event_bus.EventType.TRANSPARENT_HISTORY:
      # In Lite, transparent history data is already a dict (no proto).
      return {"type": "transparent_history", "data": event.data}
    elif event.type == event_bus.EventType.LOG:
      return {"type": "log", "data": event.data}
    else:
      logger.warning("Unknown UI event type: %s", event.type)
      return {"type": "unknown", "data": str(event.data)}
