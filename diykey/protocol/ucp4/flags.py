# SPDX-License-Identifier: AGPL-3.0-or-later
"""The feature flags getInfo sends Protect, and the AI settings Protect sends back. Protect only offers
a feature it sees a flag for, so the flags follow which features are on and can run here."""
import os
from diykey.core import config
from diykey.host import runtime_snapshot
from diykey.ai import vlm_describe
from diykey.ai import speech_to_text
from diykey.protocol.ucp4 import state as ucp4_state


def _truthy(value):
    return (value or "").strip().lower() in ("1", "true", "yes", "on")


def _feature(enabled):
    return {"enabled": bool(enabled), "version": "v1"}


def _enabled(env, key):
    """Capability switch: on unless the env var explicitly says otherwise.

    A real AI Key advertises its whole AI feature set and lets Protect's enable* settings
    decide what is dispatched. Missing models fail the individual task, not the device, so
    the default matches the hardware; set the key to 0/off to hide a capability instead.
    """
    return not config.switched_off(env.get(key))


def _deep_flags(env, vlm):
    on = vlm and _truthy(env.get("DIYKEY_DEEP_MODE"))
    return {"supportDeepMode": on, "supportVlm": on}


def _feature_flags(env=None):
    """featureFlags for getInfo (aiMode added by the caller). Capabilities default to on;
    each DIYKEY_* key below is an explicit off switch."""
    env = os.environ if env is None else env
    ram = _enabled(env, "DIYKEY_RAM_MODEL")
    # Only the backends vlm_describe implements can answer a summary. With DIYKEY_VLM
    # unset we still advertise it, like the firmware; setting it to an unsupported backend
    # is an explicit override and hides the flag.
    vlm = (env.get("DIYKEY_VLM") or "").strip().lower() in vlm_describe.RUNNERS
    stt = _feature(speech_to_text.enabled(env))
    return {
        "supportPoseEstimation": _feature(True),
        # Person re-identification (Protect 7.4: segmentation may ask for a re-ID embedding).
        # DIYKEY_PERSON_REID=0 turns it off.
        "supportPersonReId": _feature(_enabled(env, "DIYKEY_PERSON_REID")),
        "supportFaceEnhancement": _feature(_enabled(env, "DIYKEY_FACE_ENHANCE")),
        "supportRetroactiveProcessing": _feature(ram),
        "supportImageSearch": _feature(_enabled(env, "DIYKEY_CLIP")),
        "supportRecognizeAnything": _feature(ram),
        "supportFaceRecognition": _feature(_enabled(env, "DIYKEY_FACE")),
        "supportLicensePlateRecognition": _feature(_enabled(env, "DIYKEY_LPR")),
        "supportAiSummary": _feature("DIYKEY_VLM" not in env or vlm),
        # Speech to text, off unless DIYKEY_STT is set. Protect 7.4.114 turns a missing
        # supportStt on (its getInfo handler), so it is always sent, off when STT is off.
        "supportStt": stt,
        # Deep Understanding (Protect M/59223:106-117, M/643837:69-72: plain booleans, absent
        # reads false; supportVlm is the legacy alias, kept in sync). isDeepModeCapable
        # (M/387031:24) is what lets Protect send modelMode "deep" and, once the NVR's deepUnderstandingSettings
        # are on, RAM is switched off on this key (M/288811:12-14, M/851272:119) and the
        # work arrives as RequestAI :7968/describe instead. So it is opt-in
        # (DIYKEY_DEEP_MODE=1) and needs a working VLM: advertising it without one would trade
        # working recognizeKeyFrames for descriptions that never come.
        **_deep_flags(env, vlm),
        # The firmware's own description: "AI Key presents its TLS client certificate on
        # outbound Protect internal aiprocessors API requests". Protect only uses it to refuse
        # an internal request that presents no matching certificate (M/761379:83-104), while
        # the peer-address fallback still serves a device with no stored fingerprint. Every
        # DIY-Key call to :7444 (clip/image fetches, callbacks) passes cert=(CERT_PATH,
        # KEY_PATH), so enabling it changes nothing about how Protect connects.
        "supportAiProcessorInternalMtls": _feature(True),
        # Absent reads false (attr defaultValue false, M/59223): sent explicitly so it is
        # visibly off. A real key blinks its LED on `locate`, which DIY-Key can't do.
        "supportLocate": False,
    }


# Set by changeAiInferAgentSettings {modelMode}; Protect reads it back as featureFlags.aiMode.
_ai_mode = "basic"


# The featureFlags of the last getInfo reply, {"at", "flags"}; None until Protect asks.
_sent_flags = None


# The rest of changeAiInferAgentSettings: updateAiSettings sends enableFaceRecognize,
# enableLprRecognize, enableRAM, enableSTT, enableFaceEnhance, deepModeSupported and region
# (no modelMode) on every connect and whenever the NVR's AI settings change (Protect
# M/288811:15-26, M/738405:27-42). Read with ai_setting_enabled().
_ai_settings = {}


def ai_setting_enabled(name, default=False):
    """Whether Protect's last changeAiInferAgentSettings turned `name` on, e.g.
    "enableFaceRecognize" or "enableLprRecognize" (Protect M/288811:15-26). `default` until
    Protect has sent it; it does so on every connect (M/738405:27-42)."""
    value = _ai_settings.get(name)
    return default if value is None else bool(value)


# Fixed TOPS per feature, as the real AIKeyG1 reports in systemMetrics.aiFeatureMetrics
# (protocol.md §3, aikey_monitor.py calculate_ai_feature_metrics). ai-summary is always on;
# the others follow changeAiInferAgentSettings.
AI_FEATURE_TOPS = {
    "person-reverification": (1.1, "enableRAM"),
    "vehicle-reverification": (1.1, "enableRAM"),
    "animal-reverification": (1.1, "enableRAM"),
    "object-indexing": (7.5, "enableRAM"),
    "ai-summary": (12.5, None),
    "speech-to-text": (2.5, "enableSTT"),
    "lpr-legacy": (1.2, "enableLprRecognize"),
    "face-id-legacy": (1.5, "enableFaceRecognize"),
}


def _ai_feature_metrics():
    """Record<string, number> of TOPS per enabled feature, or {} when none applies."""
    return {name: tops for name, (tops, flag) in AI_FEATURE_TOPS.items()
            if flag is None or ai_setting_enabled(flag)}


def _getinfo_feature_flags():
    """getInfo's featureFlags. Kept as last sent, so the web UI shows what Protect has, not
    a recomputation."""
    global _sent_flags
    desc_hash = config.read_describe_prompts(ucp4_state.STATE_DIR).get("configHash")
    flags = _feature_flags()
    flags = {**flags,
             # Protect clamps anything but "deep" to basic (M/643837:72) and only
             # sends deep to a capable key, so never echo "deep" we don't support.
             "aiMode": _ai_mode if flags["supportDeepMode"] else "basic",
             **({"describeConfigHash": desc_hash} if desc_hash else {})}
    _sent_flags = {"at": runtime_snapshot.iso(), "flags": flags}
    return flags
