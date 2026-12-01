"""Streamlit interface for the project's ASL sign classifier."""

from __future__ import annotations

import base64
import threading
import time
from collections import Counter, deque

import cv2
import numpy as np
import streamlit as st

from camera_component import live_camera
from camera_settings import LIVE_CAMERA
from sign_recognition import (
    LABELS,
    SignRecognizer,
    SignRecognitionError,
)


COMMON_WORDS = (
    "a", "about", "after", "again", "all", "am", "an", "and", "are", "as", "at",
    "be", "because", "before", "can", "come", "could", "day", "do", "doing", "done",
    "feel", "find", "for", "friend", "from", "get", "give", "go", "good", "goodbye",
    "have", "he", "help", "hello", "here", "hey", "how", "i", "in", "is", "it", "like",
    "love", "me", "more", "my", "need", "no", "not", "now", "of", "on", "please",
    "say", "see", "she", "sorry", "thank", "thanks", "that", "the", "their", "there",
    "they", "this", "time", "to", "today", "want", "was", "we", "what", "when", "where",
    "who", "with", "would", "yes", "you", "your",
)
WORD_SIGNS = {label for class_id, label in LABELS.items() if class_id >= 26}
WORD_HOLD_SECONDS = 3.0
NO_HAND_SPACE_SECONDS = 3.0
NEXT_WORDS = {
    "hello": ["how", "are", "you"],
    "i": ["want", "need", "am", "love"],
    "thank": ["you"],
    "thanks": ["you"],
    "please": ["help", "come", "wait"],
    "need": ["help", "water", "food", "time"],
    "want": ["to", "help", "food", "water"],
    "you": ["are", "can", "help", "need"],
}


st.set_page_config(
    page_title="Sign to Text",
    page_icon="🤟",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: .65rem; padding-bottom: .4rem; }
    h1 { margin: 0 0 .2rem 0; padding: 0; font-size: 1.75rem; }
    [data-testid="stVerticalBlock"] { gap: .3rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_recognizer() -> SignRecognizer:
    return SignRecognizer()


def process_live_sample(recognizer: SignRecognizer, live_state: dict, sample: dict):
    """Run inference on one small browser snapshot and update stable live state."""
    try:
        encoded = base64.b64decode(sample["jpeg"], validate=True)
        frame = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return
        prediction, _ = recognizer.process_frame(frame, draw=False)
    except (KeyError, ValueError, SignRecognitionError):
        prediction = None

    tracker = live_state["tracker"]
    now = time.monotonic()
    if prediction is None:
        tracker["history"].clear()
        tracker["candidate_label"] = None
        tracker["candidate_since"] = None
        tracker["auto_added_for_candidate"] = False
        if tracker["no_hand_since"] is None:
            tracker["no_hand_since"] = now
        if (
            not tracker["no_hand_space_added"]
            and now - tracker["no_hand_since"] >= NO_HAND_SPACE_SECONDS
        ):
            with live_state["lock"]:
                live_state["auto_spaces"] += 1
            tracker["no_hand_space_added"] = True
        with live_state["lock"]:
            live_state["prediction"] = None
            live_state["word_hold_label"] = None
            live_state["word_hold_seconds"] = 0.0
            live_state["stream_playing"] = True
        return

    tracker["no_hand_since"] = None
    tracker["no_hand_space_added"] = False
    tracker["history"].append(prediction)
    votes = Counter(item["label"] for item in tracker["history"])
    label, vote_count = votes.most_common(1)[0]
    matching = [item for item in tracker["history"] if item["label"] == label]
    stable_count = max(3, int(len(tracker["history"]) * 0.6 + 0.999))
    average_confidence = sum(item["confidence"] for item in matching) / len(matching)
    if vote_count < stable_count:
        tracker["candidate_label"] = None
        tracker["candidate_since"] = None
        tracker["auto_added_for_candidate"] = False
        with live_state["lock"]:
            live_state["prediction"] = None
            live_state["word_hold_label"] = None
            live_state["word_hold_seconds"] = 0.0
            live_state["stream_playing"] = True
        return

    current = next(item for item in reversed(tracker["history"]) if item["label"] == label)
    stable_prediction = {
        "label": label,
        "confidence": average_confidence,
        "landmarks": current["landmarks"],
        "alternatives": current.get("alternatives", []),
    }
    if tracker["candidate_label"] != label:
        tracker["candidate_label"] = label
        tracker["candidate_since"] = now
        tracker["auto_added_for_candidate"] = False
    hold_seconds = max(0.0, now - tracker["candidate_since"])
    with live_state["lock"]:
        live_state["prediction"] = stable_prediction
        live_state["word_hold_label"] = label
        live_state["word_hold_seconds"] = hold_seconds
        live_state["stream_playing"] = True
        if hold_seconds >= WORD_HOLD_SECONDS and not tracker["auto_added_for_candidate"]:
            live_state["auto_added"].append({"label": label, "confidence": average_confidence})
            tracker["auto_added_for_candidate"] = True


def clear_live_camera(live_state: dict):
    with live_state["lock"]:
        live_state["prediction"] = None
        live_state["word_hold_label"] = None
        live_state["word_hold_seconds"] = 0.0
        live_state["stream_playing"] = False
    tracker = live_state["tracker"]
    tracker["history"].clear()
    tracker["candidate_label"] = None
    tracker["candidate_since"] = None
    tracker["no_hand_since"] = None
    tracker["no_hand_space_added"] = False


def read_live_prediction(live_state: dict):
    with live_state["lock"]:
        return (
            live_state["prediction"],
            live_state["word_hold_label"],
            live_state["word_hold_seconds"],
            live_state["stream_playing"],
        )


def sentence_suggestions(text: str) -> list[str]:
    """Offer simple phrase completions; the classifier itself predicts signs only."""
    words = text.strip().lower().split()
    if not words:
        return [
            "Try signing “Hello” to start a greeting.",
            "Spell a word with the alphabet signs, then add a space.",
        ]

    joined = " ".join(words)
    suggestions: list[str] = []
    if joined in {"hello", "hi", "good morning", "good afternoon"}:
        suggestions.extend([f"{text.strip()}, how are you?", f"{text.strip()}, nice to meet you."])
    if "i love you" in joined:
        suggestions.extend(["I love you too.", "I love you very much."])
    if "you are welcome" in joined:
        suggestions.extend(["You are welcome. Is there anything else you need?", "You're welcome."])
    if joined.endswith("thank you") or words[-1] in {"thank", "thanks"}:
        suggestions.extend(["Thank you very much.", "Thank you for helping me."])
    elif words[-1] in {"i", "we", "you", "they", "he", "she"}:
        subject = words[-1].capitalize()
        suggestions.extend([f"{subject} want to…", f"{subject} need help.", f"{subject} feel good."])
    elif words[-1] in {"please"}:
        suggestions.extend(["Please help me.", "Please come here."])
    if not suggestions:
        suggestions.extend([f"{text.strip()}…", f"Can you help me with {text.strip()}?"])
    return suggestions[:3]


def word_suggestions(
    text: str, live_prediction: dict | None = None
) -> tuple[str, list[str], str]:
    trimmed = text.rstrip()
    open_word = bool(text) and not text[-1].isspace()
    typed_prefix = trimmed.split()[-1].lower() if trimmed and open_word else ""
    prefix = typed_prefix
    if live_prediction and len(live_prediction["label"]) == 1 and live_prediction["label"].isalpha():
        live_letter = live_prediction["label"].lower()
        prefix = f"{prefix}{live_letter}" if prefix else live_letter
    if not prefix:
        if trimmed:
            previous_word = trimmed.lower().split()[-1].strip(".,!?;:")
            next_words = NEXT_WORDS.get(previous_word)
            if next_words:
                return "", next_words[:3], typed_prefix
        return "", ["hello", "help", "please"], typed_prefix
    matches = [word for word in COMMON_WORDS if word.startswith(prefix) and word != prefix]
    return prefix, matches[:3], typed_prefix


def sentence_suggestions_for_context(text: str, live_prediction: dict | None = None) -> list[str]:
    basis = text.strip()
    if not basis and live_prediction and live_prediction["label"] in WORD_SIGNS:
        basis = live_prediction["label"]
    return sentence_suggestions(basis)


if "recognized_text" not in st.session_state:
    st.session_state.recognized_text = ""
if "live_state" not in st.session_state:
    st.session_state.live_state = {
        "lock": threading.Lock(),
        "prediction": None,
        "word_hold_label": None,
        "word_hold_seconds": 0.0,
        "auto_added": [],
        "auto_spaces": 0,
        "stream_playing": False,
        "last_camera_sequence": 0,
        "tracker": {
            "history": deque(maxlen=7),
            "candidate_label": None,
            "candidate_since": None,
            "auto_added_for_candidate": False,
            "no_hand_since": None,
            "no_hand_space_added": False,
        },
    }
live_state = st.session_state.live_state
live_state.setdefault("last_camera_sequence", 0)
live_state.setdefault(
    "tracker",
    {
        "history": deque(maxlen=7),
        "candidate_label": None,
        "candidate_since": None,
        "auto_added_for_candidate": False,
        "no_hand_since": None,
        "no_hand_space_added": False,
    },
)
if "recognizer" not in st.session_state:
    try:
        st.session_state.recognizer = load_recognizer()
    except SignRecognitionError as exc:
        st.error(str(exc))
        st.stop()
recognizer = st.session_state.recognizer

st.title("🤟 Sign to Text")
capture_col, result_col = st.columns([1.2, 0.8], gap="small")

with capture_col:
    st.subheader("Live camera")
    input_mode = st.radio("Input mode", ["Live webcam", "Upload image"], horizontal=True, label_visibility="collapsed")
    image_file = None
    if input_mode == "Live webcam":
        @st.fragment
        def show_local_camera():
            with live_state["lock"]:
                prediction = live_state["prediction"]
            camera_result = live_camera(
                prediction=prediction,
                key="live-sign-recognition-local-camera",
            )
            sample = camera_result.frame
            if sample and sample.get("sequence") != live_state["last_camera_sequence"]:
                live_state["last_camera_sequence"] = sample["sequence"]
                process_live_sample(recognizer, live_state, sample)
            if camera_result.camera_stopped:
                clear_live_camera(live_state)

        show_local_camera()
    else:
        image_file = st.file_uploader(
            "Choose an image showing one hand",
            type=["jpg", "jpeg", "png"],
            key="sign_upload",
        )

    if image_file is not None:
        if st.button("Predict uploaded image", type="primary", use_container_width=True):
            try:
                st.session_state.image_prediction = recognizer.predict(image_file.getvalue())
            except SignRecognitionError as exc:
                st.session_state.image_prediction = None
                st.error(str(exc))

with result_col:
    st.subheader("Prediction")

    @st.fragment(run_every="300ms")
    def show_live_result():
        live_prediction, word_hold_label, word_hold_seconds, stream_playing = read_live_prediction(live_state)
        if input_mode == "Live webcam":
            if live_prediction:
                st.metric("Live sign", live_prediction["label"])
                st.progress(live_prediction["confidence"])
                st.caption(f"Confidence: {live_prediction['confidence']:.0%}")
                alternatives = [
                    f"{item['label']} ({item['confidence']:.0%})"
                    for item in live_prediction.get("alternatives", [])[1:]
                ]
                if alternatives:
                    st.caption("Other likely signs: " + " · ".join(alternatives))
                if word_hold_label:
                    remaining = max(0.0, WORD_HOLD_SECONDS - word_hold_seconds)
                    if remaining > 0:
                        st.caption(f"Hold “{word_hold_label}” steady — auto-adding in {remaining:.1f}s.")
                    else:
                        st.caption("Stable sign added to the message.")
            else:
                message = (
                    "Hold one hand in view while the prediction stabilizes."
                    if stream_playing
                    else "Start the stream and show one hand to the camera."
                )
                st.caption(message)
        else:
            image_prediction = st.session_state.get("image_prediction")
            if image_prediction:
                st.metric("Image prediction", image_prediction["label"])
                st.progress(image_prediction["confidence"])
                st.caption(f"Confidence: {image_prediction['confidence']:.0%}")
                st.image(image_prediction["preview"], caption="Detected hand landmarks", use_container_width=True)

    show_live_result()
    prediction_to_add = read_live_prediction(live_state)[0] if input_mode == "Live webcam" else st.session_state.get("image_prediction")
    if prediction_to_add:
        if st.button("Add current prediction to text", type="primary", use_container_width=True):
            token = prediction_to_add["label"]
            if token in LABELS.values() and len(token) == 1 and token.isalpha():
                st.session_state.recognized_text += token.lower()
            else:
                current_text = st.session_state.recognized_text
                spacer = " " if current_text and not current_text.endswith(" ") else ""
                st.session_state.recognized_text += spacer + token
            st.rerun()

@st.fragment(run_every="300ms")
def show_message_builder():
    with live_state["lock"]:
        newly_added = list(live_state["auto_added"])
        live_state["auto_added"].clear()
        auto_spaces = live_state["auto_spaces"]
        live_state["auto_spaces"] = 0
        live_prediction = live_state["prediction"]
    for item in newly_added:
        current_text = st.session_state.recognized_text
        label = item["label"]
        if len(label) == 1 and label.isalpha():
            st.session_state.recognized_text = f"{current_text}{label.lower()}"
        else:
            spacer = "" if not current_text or current_text.endswith(" ") else " "
            st.session_state.recognized_text = f"{current_text}{spacer}{label}"
    for _ in range(auto_spaces):
        current_text = st.session_state.recognized_text
        if current_text and not current_text[-1].isspace():
            st.session_state.recognized_text = f"{current_text} "

    st.subheader("Recognized message")
    st.caption("3s hold adds a sign - 3s no hand adds a space")
    if newly_added:
        st.success("Automatically added: " + ", ".join(item["label"] for item in newly_added))

    current_text = st.session_state.recognized_text
    prefix, suggestions, typed_prefix = word_suggestions(current_text, live_prediction)

    if suggestions:
        if prefix:
            st.caption(f"Word ideas for “{prefix}”")
        elif current_text.strip():
            st.caption("Possible next words")
        suggestion_cols = st.columns(len(suggestions))
        for index, word in enumerate(suggestions):
            with suggestion_cols[index]:
                if st.button(word.title(), key=f"word-suggestion-{index}-{prefix or 'common'}", use_container_width=True):
                    current = st.session_state.recognized_text
                    if typed_prefix and current.rstrip().lower().endswith(typed_prefix):
                        base = current.rstrip()[:-len(typed_prefix)]
                        separator = " " if base and not base.endswith(" ") else ""
                        st.session_state.recognized_text = f"{base}{separator}{word.title()} "
                    else:
                        separator = "" if not current or current.endswith(" ") else " "
                        st.session_state.recognized_text = f"{current}{separator}{word.title()} "
                    st.rerun()
    else:
        st.caption("No matching word yet — keep spelling or add a space.")

    space_col, undo_col, clear_col = st.columns(3)
    with space_col:
        if st.button("Space", help="Insert a space between words", use_container_width=True):
            if st.session_state.recognized_text and not st.session_state.recognized_text.endswith(" "):
                st.session_state.recognized_text += " "
            st.rerun()
    with undo_col:
        if st.button("Undo", help="Remove the last character", use_container_width=True):
            st.session_state.recognized_text = st.session_state.recognized_text[:-1]
            st.rerun()
    with clear_col:
        if st.button("Clear", help="Clear the recognized message", use_container_width=True):
            st.session_state.recognized_text = ""
            st.rerun()
    st.text_area("Recognized text", key="recognized_text", height=44, placeholder="Your signs will appear here…", label_visibility="collapsed")

    sentence_ideas = sentence_suggestions_for_context(st.session_state.recognized_text, live_prediction)
    st.caption("Sentence ideas: " + " / ".join(sentence_ideas[:2]))


with result_col:
    show_message_builder()
