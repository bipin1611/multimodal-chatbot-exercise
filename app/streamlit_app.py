"""
Smart Campus Tour & Information Multi-Modal Chatbot — Streamlit UI
==================================================================

Section 6.1 deliverable. Wires the trained pipeline
(``src.models.multimodal_chatbot.MultimodalChatbot``) to a three-mode
browser interface:

    * Image upload  → CLIP image encoder
    * Voice         → Whisper transcription (file upload or in-browser mic)
    * Text          → DistilBERT-base embedding

Available modalities are concatenated, padded modalities are zero-vectored,
and the fusion MLP returns the matched knowledge-base record with its
name, description, opening hours, events and relative location reference.

Per the project directive, **all report screenshots must be captured from
the Dockerised version of this UI**.
"""

from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image

# Make project modules importable when the app is launched from /app/.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.multimodal_chatbot import (   # noqa: E402
    ChatbotResponse, MultimodalChatbot,
)

KB_PATH = ROOT / "data" / "knowledge_base.json"
FUSION_DIR = ROOT / "models" / "fusion_mlp"


# -----------------------------------------------------------------------------
# Model loading
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading multimodal chatbot (CLIP + Whisper + DistilBERT + Fusion)…")
def load_bot() -> MultimodalChatbot:
    return MultimodalChatbot(
        fusion_dir=FUSION_DIR,
        kb_path=KB_PATH,
        whisper_size="base",
    )


# -----------------------------------------------------------------------------
# Optional mic recorder. Falls back to file upload if unavailable (e.g. some
# headless container deployments).
# -----------------------------------------------------------------------------
try:
    from streamlit_mic_recorder import mic_recorder   # type: ignore
    HAS_MIC = True
except Exception:                                      # noqa: BLE001
    HAS_MIC = False


# -----------------------------------------------------------------------------
# UI helpers
# -----------------------------------------------------------------------------
def render_match(response: ChatbotResponse) -> None:
    record = response.matched_record or {}
    st.subheader(f"📍 {response.top_location_name}")

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown(
            f"**Category:** `{record.get('category', '?')}`  \n"
            f"**Confidence:** {response.top_confidence:.1%}"
        )
        if record.get("description"):
            st.markdown(f"> {record['description']}")
    with col2:
        if record.get("relative_reference"):
            st.markdown("**Where to find it**")
            st.info(record["relative_reference"], icon="🗺️")

    # Opening hours
    hours = record.get("opening_hours") or {}
    if hours:
        st.markdown("**Opening hours**")
        rows = [
            {"Day(s)": key.replace("_", "/").title(), "Hours": val}
            for key, val in hours.items()
        ]
        st.table(rows)

    # Upcoming events
    events = record.get("events") or []
    if events:
        st.markdown("**Upcoming events**")
        for ev in events:
            st.markdown(
                f"- **{ev['name']}** — {ev['date']} ({ev['time']})  \n"
                f"  {ev['description']}"
            )

    # Top-3 candidates
    with st.expander("Top-3 candidates", expanded=False):
        for loc_id, name, score in response.top_k:
            st.markdown(f"- `{score:.3f}`  **{name}** [`{loc_id}`]")

    # Pipeline trace
    with st.expander("Pipeline trace", expanded=False):
        st.markdown(
            f"- **Image used:** {response.image_used}\n"
            f"- **Audio transcript:** "
            f"`{response.audio_transcript}`" if response.audio_transcript
            else "- **Audio transcript:** _(none)_"
        )
        st.markdown(
            f"- **Text routed to fusion:** `{response.text_used}`"
            if response.text_used
            else "- **Text routed to fusion:** _(none)_"
        )


def save_uploaded_audio(uploaded_file) -> Path:
    """Persist an UploadedFile to disk so Whisper can read it by path."""
    suffix = Path(uploaded_file.name).suffix or ".mp3"
    tmp = tempfile.NamedTemporaryFile(
        delete=False, suffix=suffix,
    )
    tmp.write(uploaded_file.read())
    tmp.flush()
    tmp.close()
    return Path(tmp.name)


def save_recorded_audio(audio_bytes: bytes, mime: str) -> Path:
    suffix = ".wav"
    if "ogg" in mime:
        suffix = ".ogg"
    elif "webm" in mime:
        suffix = ".webm"
    elif "mp3" in mime or "mpeg" in mime:
        suffix = ".mp3"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(audio_bytes)
    tmp.flush()
    tmp.close()
    return Path(tmp.name)


# -----------------------------------------------------------------------------
# Main page
# -----------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="BSBI Campus Chatbot",
        page_icon="🏛️",
        layout="wide",
    )

    st.title("🏛️ Smart Campus Tour & Information Chatbot")
    st.caption(
        "MSc in Artificial Intelligence — Multi-Modal Chatbots assignment · "
        "BSBI Berlin (Alte Post, Karl-Marx-Str. 97-99)"
    )

    with st.sidebar:
        st.header("About")
        st.markdown(
            "This proof-of-concept chatbot accepts **images**, **voice** and "
            "**text** queries about the BSBI Berlin campus and returns the "
            "matching knowledge-base record (location, opening hours, events)."
        )
        st.markdown(
            "**Pipeline:**\n"
            "1. **CLIP-ViT-B/32** encodes uploaded images.\n"
            "2. **Whisper-base** transcribes voice clips.\n"
            "3. **DistilBERT-base** embeds text / transcripts.\n"
            "4. **Fusion MLP** maps the joint vector to one of 20 locations."
        )
        st.markdown(
            "**Reference docs in the repo:**\n"
            "- `data/knowledge_base.json` (20 locations)\n"
            "- `docs/figures/evaluation_summary.txt` (Section 5 metrics)"
        )
        st.divider()
        st.caption("This UI runs inside the project's Docker container.")

    bot = load_bot()

    st.markdown("### Ask the campus chatbot")
    st.markdown(
        "Use any one — or any combination — of the input modes below, then "
        "click **Get answer**."
    )

    tab_image, tab_voice, tab_text = st.tabs(
        ["📷 Image", "🎙️ Voice", "⌨️ Text"]
    )

    if "image_data" not in st.session_state:
        st.session_state["image_data"] = None
    if "audio_path" not in st.session_state:
        st.session_state["audio_path"] = None
    if "text_input" not in st.session_state:
        st.session_state["text_input"] = ""

    with tab_image:
        uploaded_image = st.file_uploader(
            "Upload a photo of a campus building, sign or interior:",
            type=["jpg", "jpeg", "png", "webp"],
            key="image_uploader",
        )
        if uploaded_image is not None:
            img_bytes = uploaded_image.read()
            st.session_state["image_data"] = img_bytes
            st.image(img_bytes, caption=uploaded_image.name, width=320)
        else:
            st.session_state["image_data"] = None

    with tab_voice:
        if HAS_MIC:
            st.markdown("**Record a query in your browser:**")
            recording = mic_recorder(
                start_prompt="🎙️ Record",
                stop_prompt="⏹️ Stop",
                key="mic",
                format="wav",
            )
            if recording and recording.get("bytes"):
                audio_path = save_recorded_audio(
                    recording["bytes"],
                    recording.get("format", "audio/wav"),
                )
                st.session_state["audio_path"] = audio_path
                st.audio(recording["bytes"])
                st.caption(f"Saved to {audio_path}")
            st.markdown("**…or upload an audio file:**")
        uploaded_audio = st.file_uploader(
            "Upload a voice-query file (mp3 / wav / ogg / m4a):",
            type=["mp3", "wav", "ogg", "m4a", "flac", "webm"],
            key="audio_uploader",
        )
        if uploaded_audio is not None:
            audio_path = save_uploaded_audio(uploaded_audio)
            st.session_state["audio_path"] = audio_path
            st.audio(uploaded_audio)
            st.caption(f"Saved to {audio_path}")
        elif not HAS_MIC:
            st.session_state["audio_path"] = None

    with tab_text:
        st.session_state["text_input"] = st.text_area(
            "Type your question:",
            value=st.session_state.get("text_input", ""),
            placeholder=(
                "e.g. 'Where is the library?' "
                "or 'Is the cafeteria open on Sundays?'"
            ),
            height=120,
        )

    st.divider()
    submit = st.button("Get answer", type="primary", use_container_width=True)
    if submit:
        image_obj = None
        if st.session_state["image_data"]:
            image_obj = Image.open(io.BytesIO(st.session_state["image_data"])).convert("RGB")

        audio_path = st.session_state["audio_path"]
        text = st.session_state["text_input"].strip() or None

        if not (image_obj or audio_path or text):
            st.warning(
                "Please provide at least one input (image, voice or text)."
            )
            return

        with st.spinner("Running multimodal pipeline…"):
            response = bot.query(
                image=image_obj,
                audio_path=audio_path,
                text=text,
                k=3,
            )
        render_match(response)


if __name__ == "__main__":
    main()
