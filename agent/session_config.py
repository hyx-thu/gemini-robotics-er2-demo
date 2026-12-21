"""Session configuration and model specification for Proactive Agent.

This module defines the per-session configuration and model abstraction layer.
ThinkingMode, ModelSpec, and KNOWN_MODELS live here because thinking mode is a
session-specific concern, not a server-level one.
"""

import dataclasses
import enum
import logging

logger = logging.getLogger(__name__)


class EndpointType(enum.Enum):
  GEMINI_LIVE_API = "gemini_live_api"


# Supported thinking levels for the Gemini API.
# "none" disables thinking (no thinkingConfig sent).
THINKING_LEVELS = ("none", "minimal", "low", "medium", "high")
ALL_THINKING_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh")
DEFAULT_THINKING_LEVEL = "low"

# Canonical catalog of all 30 official Gemini Live & Gemini TTS prebuilt human
# voices (14 Female + 16 Male), with official gender, pitch, and vocal style.
DEFAULT_VOICE_NAME = "Puck"

GEMINI_VOICES: tuple[dict[str, str], ...] = (
    # Female voices (14)
    {"name": "Aoede", "gender": "Female", "pitch": "Middle Pitch", "style": "Breezy, relaxed, conversational"},
    {"name": "Zephyr", "gender": "Female", "pitch": "Higher Pitch", "style": "Bright, sunny, highly cheerful"},
    {"name": "Sulafat", "gender": "Female", "pitch": "Middle Pitch", "style": "Warm, inviting, supportive"},
    {"name": "Leda", "gender": "Female", "pitch": "Higher Pitch", "style": "Youthful, relaxed, upbeat"},
    {"name": "Laomedeia", "gender": "Female", "pitch": "Higher Pitch", "style": "Upbeat, active, lively"},
    {"name": "Autonoe", "gender": "Female", "pitch": "Middle Pitch", "style": "Bright, energetic"},
    {"name": "Callirrhoe", "gender": "Female", "pitch": "Middle Pitch", "style": "Easy-going, friendly, casual"},
    {"name": "Despina", "gender": "Female", "pitch": "Middle Pitch", "style": "Smooth, conversational"},
    {"name": "Kore", "gender": "Female", "pitch": "Middle Pitch", "style": "Firm, steady, clear"},
    {"name": "Erinome", "gender": "Female", "pitch": "Middle Pitch", "style": "Clear, conversational"},
    {"name": "Vindemiatrix", "gender": "Female", "pitch": "Middle Pitch", "style": "Gentle, soft, calming"},
    {"name": "Achernar", "gender": "Female", "pitch": "Higher Pitch", "style": "Soft, quiet, gentle"},
    {"name": "Pulcherrima", "gender": "Female", "pitch": "Middle Pitch", "style": "Forward, direct, active"},
    {"name": "Gacrux", "gender": "Female", "pitch": "Middle Pitch", "style": "Mature, seasoned, expert"},
    # Male voices (16)
    {"name": "Puck", "gender": "Male", "pitch": "Middle Pitch", "style": "Upbeat, energetic"},
    {"name": "Fenrir", "gender": "Male", "pitch": "Lower-Middle Pitch", "style": "Excitable, upbeat"},
    {"name": "Umbriel", "gender": "Male", "pitch": "Lower-Middle Pitch", "style": "Easy-going, warm, friendly"},
    {"name": "Achird", "gender": "Male", "pitch": "Lower-Middle Pitch", "style": "Friendly, approachable, conversational"},
    {"name": "Sadachbia", "gender": "Male", "pitch": "Lower Pitch", "style": "Lively, active"},
    {"name": "Charon", "gender": "Male", "pitch": "Deep Pitch", "style": "Informative, deep, steady"},
    {"name": "Algieba", "gender": "Male", "pitch": "Lower Pitch", "style": "Smooth, calm, helpful"},
    {"name": "Orus", "gender": "Male", "pitch": "Lower-Middle Pitch", "style": "Firm, steady"},
    {"name": "Sadaltager", "gender": "Male", "pitch": "Middle Pitch", "style": "Knowledgeable, educational"},
    {"name": "Iapetus", "gender": "Male", "pitch": "High Register", "style": "Clear, crisp"},
    {"name": "Alnilam", "gender": "Male", "pitch": "Lower-Middle Pitch", "style": "Firm, balanced, authoritative"},
    {"name": "Rasalgethi", "gender": "Male", "pitch": "Middle Pitch", "style": "Informative, structured"},
    {"name": "Schedar", "gender": "Male", "pitch": "Lower-Middle Pitch", "style": "Even, neutral, steady"},
    {"name": "Zubenelgenubi", "gender": "Male", "pitch": "Lower-Middle Pitch", "style": "Casual, everyday conversational"},
    {"name": "Algenib", "gender": "Male", "pitch": "Lower Pitch", "style": "Gravelly, textured, conversational"},
    {"name": "Enceladus", "gender": "Male", "pitch": "Lower Pitch", "style": "Breathy, textured"},
)

_VOICE_LOOKUP: dict[str, str] = {v["name"].lower(): v["name"] for v in GEMINI_VOICES}


def normalize_voice_name(
    voice_name: str | None, default: str = DEFAULT_VOICE_NAME
) -> str:
  """Normalize any Gemini or Chirp3-HD voice string to a valid case-sensitive Gemini voiceName."""
  raw = (voice_name or "").strip()
  if not raw:
    return default
  candidate = raw.split("-")[-1] if "-" in raw else raw
  matched = _VOICE_LOOKUP.get(candidate.lower())
  if matched:
    return matched
  logger.warning("Unknown voice_name %r; falling back to %s", voice_name, default)
  return default


def uses_wire_affective_dialog_flag(model_name: str) -> bool:
  """Return True only for 2.5 native-audio Live models that take enableAffectiveDialog on the wire.

  On Gemini 3.8 / 4 Live (Beyond architecture), affective dialog is natively
  built into the model weights and sending the legacy 2.5
  `enableAffectiveDialog` JSON field closes the WebSocket with code 1007.
  """
  norm = (model_name or "").removeprefix("models/").lower()
  return "2.5" in norm and "tts" not in norm



@dataclasses.dataclass
class ModelSpec:
  """Specification for a model and its default attributes.

  Wraps the model name together with model-specific defaults (e.g. thinking
  budget). Use KNOWN_MODELS to register defaults for specific models. Users can
  still override individual attributes via CLI flags or ORCA eval query params.
  """

  name: str
  thinking_level: str = DEFAULT_THINKING_LEVEL
  # Whether the Live API accepts generationConfig.thinkingConfig for this
  # model. Sending it to a model that doesn't support it closes the socket
  # with 1007 "Thinking level is not supported for this model".
  supports_thinking: bool = True
  # Whether tool declarations may carry "behavior": "BLOCKING". Models
  # without support close the socket with 1007 "BLOCKING function calls are
  # not supported for this model"; for them the field is stripped from the
  # wire payload (the Live API default behaviour is blocking anyway, so the
  # agent-side scheduling semantics are unchanged).
  supports_blocking_tools: bool = True
  # Response modalities the model accepts. ER streaming models are text-only
  # (speech is produced by our TTS); requesting AUDIO from them is a 1007.
  response_modalities: tuple[str, ...] = ("AUDIO", "TEXT")
  # Whether the model was trained on the proactive "[HEARTBEAT] -> ack"
  # protocol (Robotics-ER family). General-purpose Live models are not: a
  # 2 s ack cadence quickly dominates their context and they start answering
  # the USER with ack too. For them the server slows the cadence, lengthens
  # the post-speech grace and uses a heartbeat text that spells out that
  # user requests take precedence over the timer.
  heartbeat_native: bool = True
  # Allowed thinking levels for this model. Gemini 4 models (Hydrogen, Argon)
  # reject MINIMAL and thinkingBudget=0 with HTTP 400; Hydrogen additionally
  # supports "xhigh".
  supported_thinking_levels: tuple[str, ...] = THINKING_LEVELS
  # Future attributes: temperature, max_output_tokens, etc.


# Registry of known models and their default attributes.
# Only public Gemini Live API models are included for Lite.
# thinking_level: "none" = disabled, "minimal"/"low"/"medium"/"high"/"xhigh" = API thinking levels.
KNOWN_MODELS: dict[str, ModelSpec] = {
    # Gemini 4 Live (GA on Gemini Developer API / AI Studio): unified endpoint
    # replacing both gemini-3.8-live and gemini-3.8-live-extended-thinking.
    # - thinking_level "none" / "minimal": fast Talker-only mode (>3x lower TTFA,
    #   supports BLOCKING + NON_BLOCKING tools and response scheduling).
    # Gemini Live 1 (GA): unified BidiGenerateContent Live API model replacing
    # gemini-4-live.
    # - thinking_level "none" / "minimal" (default): fast Talker-only mode
    #   (~0.7s first tool call, supports BLOCKING tools and response scheduling;
    #   recommended for interactive robot pick-and-place).
    # - thinking_level "low" / "medium" / "high": deeper Thinker-Talker mode
    #   (6K-8K thought tokens/step, requires NON_BLOCKING tools and omits
    #   response scheduling).
    "gemini-live-1": ModelSpec(
        name="gemini-live-1",
        thinking_level="minimal",
        supports_thinking=True,
        supports_blocking_tools=True,
        supported_thinking_levels=("none", "minimal", "low", "medium", "high"),
        heartbeat_native=False,
    ),
    # Gemini Live Duplex 1 (GA): full-duplex overlapping audio + 1 FPS video
    # over the Live Interactions API WebSocket (`v1beta/interactions/live`).
    # Accepts thinking_level low / medium / high only (no none / minimal).
    "gemini-live-duplex-1": ModelSpec(
        name="gemini-live-duplex-1",
        thinking_level="medium",
        supports_thinking=True,
        supports_blocking_tools=False,
        supported_thinking_levels=("low", "medium", "high"),
        heartbeat_native=False,
    ),
    "gemini-robotics-er-2-streaming-preview": ModelSpec(
        name="gemini-robotics-er-2-streaming-preview",
        thinking_level="low",
        response_modalities=("TEXT",),  # 1007 on AUDIO; speech comes from our TTS
    ),
    # Public Preview on Gemini Enterprise Agent Platform (Vertex AI global
    # generateContent); runs via CascadeClient (Vertex ASR -> ER2 REST -> TTS)
    # when selected directly, or via ErOrchestrator in gemini-live-1+er2.
    "gemini-robotics-er-2-preview": ModelSpec(
        name="gemini-robotics-er-2-preview",
        thinking_level="low",
        response_modalities=("TEXT",),
        heartbeat_native=True,
    ),
    # Gemini Helium (GA on Gemini Enterprise Agent Platform / Vertex AI global
    # generateContent, successor to gemini-4-hydrogen): runs via CascadeClient
    # (Vertex ASR -> Helium REST -> server TTS). Supports minimal..xhigh.
    "gemini-helium": ModelSpec(
        name="gemini-helium",
        thinking_level="low",
        supported_thinking_levels=("minimal", "low", "medium", "high", "xhigh"),
        response_modalities=("TEXT",),
        heartbeat_native=False,
    ),
    # Gemini 4 Neon (GA on Gemini Enterprise Agent Platform / Vertex AI global
    # generateContent, successor to deprecated gemini-4-argon): runs via
    # CascadeClient (Vertex ASR -> Neon REST -> server TTS). Rejects MINIMAL
    # and thinkingBudget=0 (HTTP 400).
    "gemini-4-neon": ModelSpec(
        name="gemini-4-neon",
        thinking_level="low",
        supported_thinking_levels=("low", "medium", "high", "xhigh"),
        response_modalities=("TEXT",),
        heartbeat_native=False,
    ),
    # Gemini Live 1 (fast Talker-only mode) talks to the user; robot task
    # orchestration is delegated to gemini-robotics-er-2-preview via robot_task.
    "gemini-live-1+er2": ModelSpec(
        name="gemini-live-1+er2",
        thinking_level="none",
        supports_thinking=False,
        supports_blocking_tools=True,
        supported_thinking_levels=("none",),
        heartbeat_native=False,
    ),
    "robotics_er_live_text_only_2p0_no_safety_classifiers": ModelSpec(
        name="robotics_er_live_text_only_2p0_no_safety_classifiers",
        thinking_level="low",
        response_modalities=("TEXT",),
    ),
    "robotics_er_live_text_only_2p0_2_no_safety_classifiers": ModelSpec(
        name="robotics_er_live_text_only_2p0_2_no_safety_classifiers",
        thinking_level="low",
        response_modalities=("TEXT",),
    ),
    "robotics_er_live_text_only_optimized": ModelSpec(
        name="robotics_er_live_text_only_optimized",
        thinking_level="low",
        response_modalities=("TEXT",),
    ),
}

# Legacy model specs kept out of KNOWN_MODELS (not shown in /api/server_defaults)
# so custom-model users or bookmarks referencing older model IDs still avoid
# 1007 / HTTP 400 errors.
_LEGACY_MODEL_SPECS: dict[str, ModelSpec] = {
    "gemini-4-live": ModelSpec(
        name="gemini-4-live",
        thinking_level="low",
        supports_thinking=True,
        supports_blocking_tools=True,
        supported_thinking_levels=("none", "minimal", "low", "medium", "high"),
        heartbeat_native=False,
    ),
    "gemini-4-live+er2": ModelSpec(
        name="gemini-4-live+er2",
        thinking_level="none",
        supports_thinking=False,
        supports_blocking_tools=True,
        supported_thinking_levels=("none",),
        heartbeat_native=False,
    ),
    "gemini-4-hydrogen": ModelSpec(
        name="gemini-4-hydrogen",
        thinking_level="low",
        supported_thinking_levels=("low", "medium", "high", "xhigh"),
        response_modalities=("TEXT",),
        heartbeat_native=False,
    ),
    "gemini-4-argon": ModelSpec(
        name="gemini-4-argon",
        thinking_level="low",
        supported_thinking_levels=("low", "medium", "high"),
        response_modalities=("TEXT",),
        heartbeat_native=False,
    ),
    "gemini-3.8-live": ModelSpec(
        name="gemini-3.8-live",
        thinking_level="none",
        supports_thinking=False,        # 1007: Thinking level is not supported
        supports_blocking_tools=False,  # 1007: BLOCKING function calls not supported
        supported_thinking_levels=("none",),
        heartbeat_native=False,
    ),
    "gemini-3.8-live-extended-thinking": ModelSpec(
        name="gemini-3.8-live-extended-thinking",
        thinking_level="low",
        supports_blocking_tools=False,  # 1007: BLOCKING function calls not supported
        heartbeat_native=False,
    ),
}

# Fallback spec for unknown models.
DEFAULT_MODEL_SPEC = ModelSpec(name="default", thinking_level=DEFAULT_THINKING_LEVEL)


def model_spec_for(model_name: str) -> ModelSpec:
  """Look up the ModelSpec for a (possibly ``models/``-prefixed) model name."""
  norm = (model_name or "").removeprefix("models/")
  return KNOWN_MODELS.get(
      norm, _LEGACY_MODEL_SPECS.get(norm, DEFAULT_MODEL_SPEC)
  )


def clamp_thinking_level(model_name: str, requested: str | None) -> str:
  """Return a valid thinking level for ``model_name`` (never triggers HTTP 400)."""
  spec = model_spec_for(model_name)
  if not spec.supports_thinking:
    return "none"
  candidate = (requested or spec.thinking_level or DEFAULT_THINKING_LEVEL).lower()
  if candidate in spec.supported_thinking_levels:
    return candidate
  if candidate == "xhigh" and "high" in spec.supported_thinking_levels:
    return "high"
  return spec.thinking_level


def is_full_duplex(model_name: str) -> bool:
  """Return True for full-duplex Live Interactions models (e.g. gemini-live-duplex-1)."""
  norm = (model_name or "").removeprefix("models/").lower()
  return "duplex" in norm


def uses_thinker_talker(
    model_name: str, thinking_level: str | None = None
) -> bool:
  """Return True when the Live session runs in split Thinker-Talker mode.

  Gemini Live 1 (and legacy Gemini 4 Live) dynamically switches to its
  Thinker-Talker backend when ``thinking_level`` is LOW, MEDIUM, or HIGH,
  whereas ``none`` / ``minimal`` run Talker-only fast mode. Legacy
  ``gemini-3.8-live-extended-thinking`` always uses Thinker-Talker.
  """
  norm = (model_name or "").removeprefix("models/").lower()
  if "extended-thinking" in norm:
    return True
  if norm in ("gemini-live-1", "gemini-4-live"):
    resolved = clamp_thinking_level(norm, thinking_level)
    return resolved in ("low", "medium", "high")
  return False


def supports_blocking_tools_for(
    model_name: str, thinking_level: str | None = None
) -> bool:
  """Return whether ``model_name`` accepts BLOCKING tools & response scheduling."""
  if uses_thinker_talker(model_name, thinking_level):
    return False
  return model_spec_for(model_name).supports_blocking_tools


def build_rest_thinking_config(
    model_name: str, thinking_level: str | None
) -> dict[str, object] | None:
  """Build a safe REST generateContent thinkingConfig dict for ``model_name``.

  Gemini 4 models (gemini-4-hydrogen, gemini-4-argon) reject thinkingBudget and
  THINKING_LEVEL_MINIMAL with HTTP 400; this helper clamps to a supported
  thinkingLevel and only emits thinkingBudget=0 for ER models that accept it.
  """
  norm = (model_name or "").removeprefix("models/").lower()
  spec = model_spec_for(norm)
  if not spec.supports_thinking:
    return None
  level = clamp_thinking_level(norm, thinking_level)
  if level == "none":
    if "robotics" in norm:
      return {"thinkingBudget": 0}
    return None
  return {"thinkingLevel": level.upper()}


@dataclasses.dataclass
class SessionConfig:
  """Configuration for a specific session/agent instance at runtime."""

  # Agent name ("robot")
  agent_name: str = "robot"

  # Custom system instruction (used if agent_name is "custom")
  custom_si: str = ""

  # Custom developer instruction
  custom_di: str = ""

  # List of tool names to enable. If empty, all tools from ServerConfig are enabled.
  enabled_tools: list[str] = dataclasses.field(default_factory=list)

  # Response modality override (AUDIO or TEXT). If None, use ServerConfig default.
  response_modality: str | None = None

  # Model override. If None, use ServerConfig default.
  model: str | None = None

  # Enable TTS override. If None, use ServerConfig default.
  use_tts: bool | None = None

  # Thinking level override. None = use model default from KNOWN_MODELS.
  # "none" = disabled, "minimal"/"low"/"medium"/"high" = API thinking levels.
  thinking_level: str | None = None

  # Heartbeat text override. If None, use ServerConfig default or built-in default.
  heartbeat_text: str | None = None

  # Endpoint type (gemini_live_api)
  endpoint_type: str = "gemini_live_api"

  # Active business scenario & RAG knowledge base ("default", "cymbal_hospital", "cymbal_bank")
  scenario: str = "default"

  # Selected prebuilt human voice name (e.g. "Puck", "Aoede", "Zephyr").
  voice_name: str | None = None

  # Whether emotionally expressive / affective vocal delivery is enabled.
  affective_dialog: bool | None = None
