import streamlit as st
import time
import hashlib
from dotenv import load_dotenv

load_dotenv()

from state import (
    SupervisorState,
    MedicalRagState,
    SpecialistMatchingState
)
from agents.supervisor import supervisor_node
from agents.patient_history import history_agent_app
from agents.medical_rag import medical_rag_subgraph
from agents.risk_assessment import compiled_risk_graph
from agents.specialist_match import specialist_match_subgraph
from agents.booking import compiled_booking_graph
from agents.summary import compiled_summary_graph
from utils.voice_utils import transcribe_audio_bytes


def detect_language(text: str) -> str:
    if any("\u0D80" <= char <= "\u0DFF" for char in text):
        return "Sinhala"
    return "English"


LOCALIZED_COPY = {
    "English": {
        "voice_label": "Voice input (English or Sinhala)",
        "voice_help": "Record your symptoms or booking request using your microphone.",
        "language_label": "Language mode",
        "language_help": "Auto detects Sinhala or English. You can also lock the language manually.",
        "chat_placeholder": "Type your message here...",
        "voice_error": "I could not transcribe the audio. Please try again or type your message.",
        "follow_up": "Could you provide more details?",
        "summary_confirmed": "Great! Your appointment is officially confirmed. I have securely transmitted your triage notes and medical history to the doctor so they are fully prepared for your visit. Feel better soon!",
        "summary_terminated": "I understand. Your appointment has not been booked. We've saved your triage notes to your file. Please feel free to reach out again when you're ready to schedule.",
        "session_done": "This session has concluded. Please refresh to start a new triage.",
    },
    "Sinhala": {
        "voice_label": "හඬ ආදානය (සිංහල හෝ English)",
        "voice_help": "ඔබගේ රෝග ලක්ෂණ හෝ හමුවීමේ ඉල්ලීම මයික් එකෙන් පටිගත කරන්න.",
        "language_label": "භාෂා ක්‍රමය",
        "language_help": "සිංහල හෝ English ස්වයංක්‍රීයව හඳුනාගනී. අවශ්‍ය නම් භාෂාව අතින් තෝරාගන්න.",
        "chat_placeholder": "ඔබගේ පණිවිඩය මෙහි ටයිප් කරන්න...",
        "voice_error": "හඬ පටිගත කිරීම පෙළට හැරවීමට නොහැකි විය. කරුණාකර නැවත උත්සාහ කරන්න හෝ ටයිප් කරන්න.",
        "follow_up": "කරුණාකර තවත් විස්තර ලබා දෙන්න.",
        "summary_confirmed": "ඔබගේ හමුවීම තහවුරු කර ඇත. ඔබගේ triage සටහන් සහ රෝග ඉතිහාසය වෛද්‍යවරයාට ආරක්ෂිතව යවා ඇත. ඉක්මන් සුවය පතමි!",
        "summary_terminated": "ඔබගේ හමුවීම වෙන් කර නැත. අපි ඔබගේ triage සටහන් ගොනුවේ සුරකින ලදී. අවශ්‍ය වූ විට නැවත සම්බන්ධ වන්න.",
        "session_done": "මෙම සැසිය අවසන් වී ඇත. නව triage එකක් ආරම්භ කිරීමට පිටුව නැවත පූරණය කරන්න.",
    },
}


def text_for(language: str, key: str) -> str:
    normalized = "Sinhala" if (language or "").strip().lower().startswith("sinh") else "English"
    return LOCALIZED_COPY[normalized][key]


def resolve_language_choice(choice: str, text: str) -> str:
    if choice == "Auto":
        return detect_language(text)
    return choice


def transcript_audio(audio_file, language_choice: str) -> str:
    audio_bytes = audio_file.getvalue()
    transcript = transcribe_audio_bytes(audio_bytes, getattr(audio_file, "type", "audio/webm"), language_choice)
    return transcript.strip()


def reset_last_exchange() -> None:
    if len(st.session_state.messages) >= 2:
        last_two = st.session_state.messages[-2:]
        if last_two[0]["role"] == "user" and last_two[1]["role"] == "assistant":
            st.session_state.messages = st.session_state.messages[:-2]


def process_prompt(prompt_text: str, language_choice: str, *, edit_previous: bool = False) -> None:
    active_language = resolve_language_choice(language_choice, prompt_text)
    st.session_state.app_state["language"] = active_language

    if edit_previous:
        reset_last_exchange()

    st.session_state.messages.append({"role": "user", "content": prompt_text})
    with st.chat_message("user"):
        st.markdown(prompt_text)

    with st.chat_message("assistant"):
        current_state = SupervisorState(**st.session_state.app_state)
        current_state.user_message = prompt_text
        current_state.language = active_language

        with st.spinner("🧠 Agent is thinking..."):
            supervisor_updates = supervisor_node(current_state)
            for key, value in supervisor_updates.items():
                st.session_state.app_state[key] = value

        status_flag = st.session_state.app_state.get("booking_status", "")
        questions = st.session_state.app_state.get("follow_up_questions", [])

        if status_flag in ["awaits_symptoms", "awaits_nic"]:
            response_text = questions[0] if questions else text_for(active_language, "follow_up")
            full = stream_text(response_text)
            st.session_state.messages.append({"role": "assistant", "content": full})

        elif status_flag == "ready_for_analysis":

            STEPS = [
                {"label": "📂 Patient Medical Records",   "state": "pending"},
                {"label": "📚 Medical RAG Knowledge Base","state": "pending"},
                {"label": "⚠️ Patient triage risk",       "state": "pending"},
                {"label": "🎯 Specialist routing",         "state": "pending"},
                {"label": "📅 Appointment scheduling",     "state": "pending"},
            ]

            card_slot = st.empty()

            def render_pipeline(done: int, active: int):
                steps = []
                for i, s in enumerate(STEPS):
                    if i < done:
                        steps.append({**s, "state": "done"})
                    elif i == active:
                        steps.append({**s, "state": "active"})
                    else:
                        steps.append({**s, "state": "pending"})
                with card_slot:
                    pipeline_card(steps)

            render_pipeline(0, 0)
            history_input = {
                "patient_id":   st.session_state.app_state["patient_id"],
                "patient_name": st.session_state.app_state.get("patient_name", ""),
                "raw_json_data": {}, "previous_diseases": [],
                "allergies": [], "current_medications": [], "family_history": []
            }
            history_result = history_agent_app.invoke(history_input)
            st.session_state.app_state["previous_diseases"]   = history_result.get("previous_diseases", [])
            st.session_state.app_state["allergies"]           = history_result.get("allergies", [])
            st.session_state.app_state["current_medications"] = history_result.get("current_medications", [])
            st.session_state.app_state["family_history"]      = history_result.get("family_history", [])

            render_pipeline(1, 1)
            rag_input = MedicalRagState(**st.session_state.app_state)
            rag_result = medical_rag_subgraph.invoke(rag_input.model_dump())
            st.session_state.app_state["suspected_conditions"] = rag_result.get("suspected_conditions", [])

            render_pipeline(2, 2)
            risk_result = compiled_risk_graph.invoke(st.session_state.app_state)
            st.session_state.app_state["risk_level"] = risk_result.get("risk_level", "URGENT")
            st.session_state.app_state["risk_explanation"] = risk_result.get("risk_explanation", "")

            render_pipeline(3, 3)
            match_input = SpecialistMatchingState(**st.session_state.app_state)
            match_result = specialist_match_subgraph.invoke(match_input.model_dump())
            st.session_state.app_state["recommended_specialty"] = match_result.get("recommended_specialty", "General Medicine")
            st.session_state.app_state["specialist_reason"] = match_result.get("specialist_reason", "")

            render_pipeline(4, 4)
            booking_result = compiled_booking_graph.invoke(st.session_state.app_state)
            st.session_state.app_state["matched_doctors"] = booking_result.get("matched_doctors", [])
            st.session_state.app_state["proposed_appointment"] = booking_result.get("proposed_appointment", None)
            st.session_state.app_state["booking_status"] = booking_result.get("booking_status", "awaits_confirmation")

            render_pipeline(5, -1)
            ecg_divider()

            specialty = st.session_state.app_state["recommended_specialty"]
            appointment = st.session_state.app_state["proposed_appointment"]

            if appointment:
                doc_name = appointment.get("doctor_name", "a specialist") if isinstance(appointment, dict) else appointment.doctor_name
                date_str = appointment.get("date", "") if isinstance(appointment, dict) else appointment.date
                time_str = appointment.get("time", "") if isinstance(appointment, dict) else appointment.time
                if active_language == "Sinhala":
                    response_text = (
                        f"ස්තූතියි. ඔබගේ වාර්තා ලබා ගෙන ඇත. ඔබගේ රෝග ලක්ෂණ අනුව මම ඔබව **{specialty}** වෙත යොමු කරමි. "
                        f"{doc_name} සමඟ **{date_str} {time_str}**ට පවතින හමුවීමක් සොයා ගතිමි. "
                        f"මෙම වේලාව ඔබට සුදුසු ද?"
                    )
                else:
                    response_text = (
                        f"Thank you. I've pulled your records. Based on your symptoms, I am routing you to "
                        f"**{specialty}**. I found an available slot with {doc_name} on **{date_str} at {time_str}**. "
                        f"Does this time work for you to confirm the appointment?"
                    )
            else:
                if active_language == "Sinhala":
                    response_text = (
                        f"ඔබගේ රෝග ලක්ෂණ අනුව **{specialty}** වෛද්‍යවරයෙකු හමුවීම නිර්දේශ කරමි. එහෙත් අපගේ පද්ධතියෙන් "
                        f"ඉක්මන් වෙලාවක් සොයා ගත නොහැකි විය. triage හෙදියක් ඉතා ඉක්මනින් ඔබව සම්බන්ධ කරගනු ඇත."
                    )
                else:
                    response_text = (
                        f"Based on your symptoms, I recommend seeing a **{specialty}**. However, I couldn't find an "
                        f"immediate opening in our system. A triage nurse will contact you shortly."
                    )
                st.session_state.app_state["booking_status"] = "terminated"

            full = stream_text(response_text)
            st.session_state.messages.append({"role": "assistant", "content": full})

        elif status_flag in ["confirmed", "terminated"]:
            summary_slot = st.empty()
            with summary_slot:
                pipeline_card([{"label": "📝 Drafting Consultation Summary...", "state": "active"}])

            summary_result = compiled_summary_graph.invoke(st.session_state.app_state)
            st.session_state.app_state["final_summary"] = summary_result.get("final_summary", "")
            st.session_state.app_state["booking_status"] = "completed"

            with summary_slot:
                pipeline_card([{"label": "✅ Summary Saved to Database", "state": "done"}])

            ecg_divider()

            if status_flag == "confirmed":
                response_text = text_for(active_language, "summary_confirmed")
            else:
                response_text = text_for(active_language, "summary_terminated")

            full = stream_text(response_text)
            st.session_state.messages.append({"role": "assistant", "content": full})

        elif status_flag == "completed":
            response_text = questions[0] if questions else text_for(active_language, "session_done")
            full = stream_text(response_text)
            st.session_state.messages.append({"role": "assistant", "content": full})

# ==========================================
# 1. PAGE CONFIG
# ==========================================
st.set_page_config(
       page_title="MediDoc | Triage System",
    page_icon="🩺",
    layout="centered"
)

# ==========================================
# 2. SESSION STATE INIT
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = [
          {"role": "assistant", "content": "Hello! I am MediDoc, your intelligent triage assistant. Could you please describe your symptoms?"}
    ]

if "app_state" not in st.session_state:
    st.session_state.app_state = SupervisorState().model_dump()

# Dark mode default
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

if "language_choice" not in st.session_state:
    st.session_state.language_choice = "Auto"

if "last_voice_hash" not in st.session_state:
    st.session_state.last_voice_hash = ""

if "last_user_prompt" not in st.session_state:
    st.session_state.last_user_prompt = ""

if "last_user_language" not in st.session_state:
    st.session_state.last_user_language = "Auto"

# ==========================================
# 3. THEME VARIABLES
# ==========================================
dark = st.session_state.dark_mode

# Colours that vary by mode
if dark:
    BG_BASE        = "#0a1628"
    BG_GRADIENTS   = """
        radial-gradient(ellipse 80% 50% at 20% 30%, rgba(56,189,248,0.13) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 80% 70%, rgba(99,102,241,0.10) 0%, transparent 55%),
        radial-gradient(ellipse 50% 60% at 50% 10%, rgba(16,185,129,0.08) 0%, transparent 50%)"""
    SVG_CROSS_STROKE = "rgba(56,189,248,0.07)"
    SVG_HEX_STROKE   = "rgba(99,102,241,0.06)"

    PILL_BG     = "rgba(255,255,255,0.08)"
    PILL_BORDER = "rgba(255,255,255,0.16)"
    PILL_COLOR  = "#f0f9ff"
    PILL_SHADOW = "0 2px 16px rgba(0,0,0,0.20), inset 0 1px 0 rgba(255,255,255,0.18)"

    BOT_MSG_BG     = "rgba(255,255,255,0.09)"
    BOT_MSG_BORDER = "rgba(255,255,255,0.17)"
    BOT_MSG_COLOR  = "#e2f0fb"
    BOT_MSG_SHADOW = "0 4px 24px rgba(0,0,0,0.20), inset 0 1px 0 rgba(255,255,255,0.18)"

    USR_MSG_BG     = "rgba(56,189,248,0.13)"
    USR_MSG_BORDER = "rgba(56,189,248,0.28)"
    USR_MSG_COLOR  = "#bae6fd"
    USR_MSG_SHADOW = "0 4px 24px rgba(56,189,248,0.10), inset 0 1px 0 rgba(255,255,255,0.20)"

    CARD_BG     = "rgba(255,255,255,0.07)"
    CARD_BORDER = "rgba(255,255,255,0.14)"
    CARD_COLOR  = "#94d2f0"
    CARD_TITLE  = "#bae6fd"
    CARD_SHADOW = "0 4px 24px rgba(0,0,0,0.16), inset 0 1px 0 rgba(255,255,255,0.14)"

    INPUT_BG     = "rgba(255,255,255,0.09)"
    INPUT_BORDER = "rgba(255,255,255,0.20)"
    INPUT_SHADOW = "0 8px 32px rgba(0,0,0,0.22), inset 0 1px 0 rgba(255,255,255,0.22)"
    INPUT_COLOR  = "rgba(255,255,255,0.40)"
    INPUT_TEXT   = "rgba(255,255,255,0.85)"

    BTN_BG     = "rgba(56,189,248,0.20)"
    BTN_BORDER = "rgba(56,189,248,0.35)"
    BTN_COLOR  = "#38bdf8"

    TOGGLE_ACTIVE_BG     = "rgba(56,189,248,0.25)"
    TOGGLE_ACTIVE_COLOR  = "#bae6fd"
    TOGGLE_ACTIVE_BORDER = "rgba(56,189,248,0.35)"
    TOGGLE_IDLE_BG       = "rgba(255,255,255,0.10)"
    TOGGLE_IDLE_COLOR    = "rgba(255,255,255,0.70)"

    ECG_GRAD = "linear-gradient(90deg, transparent 0%, rgba(56,189,248,0) 30%, rgba(56,189,248,0.6) 48%, rgba(16,185,129,0.7) 52%, rgba(56,189,248,0) 70%, transparent 100%)"
    SCROLLBAR = "rgba(56,189,248,0.25)"

    STRONG_COLOR = "#e2f0fb"
    MD_COLOR     = "#94d2f0"

else:
    BG_BASE        = "#e8f4fd"
    BG_GRADIENTS   = """
        radial-gradient(ellipse 80% 50% at 20% 30%, rgba(14,116,199,0.10) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 80% 70%, rgba(79,70,229,0.08) 0%, transparent 55%),
        radial-gradient(ellipse 50% 60% at 50% 10%, rgba(5,150,105,0.07) 0%, transparent 50%)"""
    SVG_CROSS_STROKE = "rgba(14,116,199,0.10)"
    SVG_HEX_STROKE   = "rgba(79,70,229,0.08)"

    PILL_BG     = "rgba(255,255,255,0.72)"
    PILL_BORDER = "rgba(14,116,199,0.18)"
    PILL_COLOR  = "#0c4a6e"
    PILL_SHADOW = "0 2px 16px rgba(14,116,199,0.08), inset 0 1px 0 rgba(255,255,255,0.90)"

    BOT_MSG_BG     = "rgba(255,255,255,0.58)"
    BOT_MSG_BORDER = "rgba(14,116,199,0.18)"
    BOT_MSG_COLOR  = "#0c2340"
    BOT_MSG_SHADOW = "0 4px 20px rgba(14,116,199,0.08), inset 0 1px 0 rgba(255,255,255,0.82)"

    USR_MSG_BG     = "rgba(219,234,254,0.65)"
    USR_MSG_BORDER = "rgba(59,130,246,0.22)"
    USR_MSG_COLOR  = "#1e3a5f"
    USR_MSG_SHADOW = "0 4px 20px rgba(59,130,246,0.10), inset 0 1px 0 rgba(255,255,255,0.82)"

    CARD_BG     = "rgba(255,255,255,0.62)"
    CARD_BORDER = "rgba(14,116,199,0.14)"
    CARD_COLOR  = "#1e4d7a"
    CARD_TITLE  = "#0c447c"
    CARD_SHADOW = "0 4px 24px rgba(14,116,199,0.07), inset 0 1px 0 rgba(255,255,255,0.90)"

    INPUT_BG     = "rgba(255,255,255,0.68)"
    INPUT_BORDER = "rgba(14,116,199,0.22)"
    INPUT_SHADOW = "0 8px 28px rgba(14,116,199,0.08), inset 0 1px 0 rgba(255,255,255,0.90)"
    INPUT_COLOR  = "rgba(12,36,60,0.40)"
    INPUT_TEXT   = "rgba(12,36,60,0.85)"

    BTN_BG     = "rgba(14,116,199,0.15)"
    BTN_BORDER = "rgba(14,116,199,0.30)"
    BTN_COLOR  = "#0e74c7"

    TOGGLE_ACTIVE_BG     = "rgba(14,116,199,0.18)"
    TOGGLE_ACTIVE_COLOR  = "#0c447c"
    TOGGLE_ACTIVE_BORDER = "rgba(14,116,199,0.30)"
    TOGGLE_IDLE_BG       = "rgba(0,0,0,0.06)"
    TOGGLE_IDLE_COLOR    = "rgba(12,36,60,0.60)"

    ECG_GRAD = "linear-gradient(90deg, transparent 0%, rgba(14,116,199,0) 30%, rgba(14,116,199,0.5) 48%, rgba(5,150,105,0.6) 52%, rgba(14,116,199,0) 70%, transparent 100%)"
    SCROLLBAR = "rgba(14,116,199,0.25)"

    STRONG_COLOR = "#0c2340"
    MD_COLOR     = "#1e4d7a"

# ==========================================
# 4. INJECT CSS
# ==========================================
import urllib.parse
cross_stroke_enc = urllib.parse.quote(SVG_CROSS_STROKE)
hex_stroke_enc   = urllib.parse.quote(SVG_HEX_STROKE)

stethoscope_enc = urllib.parse.quote(
        """
        <svg xmlns='http://www.w3.org/2000/svg' width='240' height='240' viewBox='0 0 240 240'>
            <g fill='none' stroke='rgba(14,116,199,0.28)' stroke-width='8' stroke-linecap='round' stroke-linejoin='round'>
                <path d='M78 48v42c0 24 18 42 42 42s42-18 42-42V48'/>
                <path d='M120 132v26'/>
                <path d='M120 158c0 22-18 40-40 40'/>
                <circle cx='80' cy='198' r='10'/>
                <circle cx='160' cy='198' r='10'/>
            </g>
        </svg>
        """
)

syringe_enc = urllib.parse.quote(
        """
        <svg xmlns='http://www.w3.org/2000/svg' width='220' height='220' viewBox='0 0 220 220'>
            <g fill='none' stroke='rgba(5,150,105,0.24)' stroke-width='7' stroke-linecap='round' stroke-linejoin='round'>
                <path d='M64 156l62-62'/>
                <path d='M108 112l30 30'/>
                <path d='M122 98l22 22'/>
                <path d='M44 176l20-20'/>
                <path d='M152 68l20-20'/>
                <path d='M168 52l-18 18'/>
                <path d='M86 134l-22 22'/>
                <path d='M118 66l36 36'/>
                <path d='M46 174h30'/>
            </g>
        </svg>
        """
)

microscope_enc = urllib.parse.quote(
        """
        <svg xmlns='http://www.w3.org/2000/svg' width='220' height='220' viewBox='0 0 220 220'>
            <g fill='none' stroke='rgba(99,102,241,0.22)' stroke-width='7' stroke-linecap='round' stroke-linejoin='round'>
                <path d='M88 44l38 38'/>
                <path d='M118 74l-22 22'/>
                <path d='M74 118h48'/>
                <path d='M74 118c0-24 18-44 44-44'/>
                <path d='M74 118c0 30 20 52 50 52h22'/>
                <path d='M96 170h66'/>
            </g>
        </svg>
        """
)

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap');

*, *::before, *::after {{ box-sizing: border-box; }}

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stApp"] {{
    font-family: 'Inter', sans-serif !important;
    background-color: {BG_BASE} !important;
    background-image: {BG_GRADIENTS} !important;
    min-height: 100vh;
}}

/* Medical SVG tile */
[data-testid="stAppViewContainer"]::before {{
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    background-image:
        url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='120' height='120'%3E%3Crect x='52' y='30' width='16' height='60' rx='4' fill='none' stroke='{cross_stroke_enc}' stroke-width='1.5'/%3E%3Crect x='30' y='52' width='60' height='16' rx='4' fill='none' stroke='{cross_stroke_enc}' stroke-width='1.5'/%3E%3C/svg%3E"),
        url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='60' height='104'%3E%3Cpath d='M30,2 L58,17 L58,47 L30,62 L2,47 L2,17 Z' fill='none' stroke='{hex_stroke_enc}' stroke-width='1'/%3E%3Cpath d='M30,62 L58,77' fill='none' stroke='{hex_stroke_enc}' stroke-width='1'/%3E%3Cpath d='M30,62 L2,77' fill='none' stroke='{hex_stroke_enc}' stroke-width='1'/%3E%3C/svg%3E");
    background-repeat: repeat, repeat;
}}

[data-testid="stAppViewContainer"]::after {{
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    opacity: 0.10;
    background-image:
        url("data:image/svg+xml,{stethoscope_enc}"),
        url("data:image/svg+xml,{syringe_enc}"),
        url("data:image/svg+xml,{microscope_enc}");
    background-repeat: no-repeat, no-repeat, no-repeat;
    background-position: 7% 82%, 86% 18%, 68% 88%;
    background-size: 160px 160px, 150px 150px, 140px 140px;
}}

/* Hide Streamlit chrome */
#MainMenu, footer, header,
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"] {{ display: none !important; }}

/* Main block */
[data-testid="stMain"] > div > div {{
    position: relative;
    z-index: 1;
}}

/* ── HEADER PILL ── */
h1, h2, h3 {{
    display: inline-flex !important;
    align-items: center !important;
    gap: 8px !important;
    padding: 10px 18px !important;
    border-radius: 14px !important;
    font-size: 18px !important;
    font-weight: 600 !important;
    letter-spacing: -0.02em !important;
    background: {PILL_BG} !important;
    border: 1px solid {PILL_BORDER} !important;
    color: {PILL_COLOR} !important;
    box-shadow: {PILL_SHADOW} !important;
    backdrop-filter: blur(20px) !important;
    width: fit-content !important;
    margin-bottom: 12px !important;
}}

/* ── CHAT CONTAINER ── */
[data-testid="stChatMessageContainer"],
[data-testid="stChatMessage"] {{
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}}

/* ── ASSISTANT BUBBLE ── */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) .stChatMessageContent,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stMarkdownContainer"] p {{
    background: {BOT_MSG_BG} !important;
    border: 1px solid {BOT_MSG_BORDER} !important;
    border-radius: 18px 18px 18px 4px !important;
    color: {BOT_MSG_COLOR} !important;
    padding: 12px 16px !important;
    font-size: 13.5px !important;
    line-height: 1.65 !important;
    box-shadow: {BOT_MSG_SHADOW} !important;
    backdrop-filter: blur(24px) saturate(160%) !important;
    transition: all 0.4s ease !important;
}}

/* ── USER BUBBLE ── */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{
    flex-direction: row-reverse !important;
}}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) .stChatMessageContent,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdownContainer"] p {{
    background: {USR_MSG_BG} !important;
    border: 1px solid {USR_MSG_BORDER} !important;
    border-radius: 18px 18px 4px 18px !important;
    color: {USR_MSG_COLOR} !important;
    padding: 12px 16px !important;
    font-size: 13.5px !important;
    line-height: 1.65 !important;
    text-align: right !important;
    box-shadow: {USR_MSG_SHADOW} !important;
    backdrop-filter: blur(24px) saturate(180%) !important;
    transition: all 0.4s ease !important;
}}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdownContainer"] {{
    text-align: right !important;
}}

/* ── AVATARS ── */
[data-testid="stChatMessageAvatarAssistant"] {{
    background: linear-gradient(135deg, rgba(16,185,129,0.75), rgba(56,189,248,0.75)) !important;
    border: 1px solid rgba(255,255,255,0.28) !important;
    box-shadow: 0 2px 12px rgba(56,189,248,0.30) !important;
    color: #fff !important;
    font-weight: 600 !important;
}}
[data-testid="stChatMessageAvatarUser"] {{
    background: linear-gradient(135deg, rgba(99,102,241,0.75), rgba(167,139,250,0.65)) !important;
    border: 1px solid rgba(255,255,255,0.28) !important;
    box-shadow: 0 2px 12px rgba(99,102,241,0.30) !important;
    color: #fff !important;
    font-weight: 600 !important;
}}

/* ── CHAT INPUT ── */
[data-testid="stChatInput"] {{
    background: {INPUT_BG} !important;
    border: 1px solid {INPUT_BORDER} !important;
    border-radius: 16px !important;
    box-shadow: {INPUT_SHADOW} !important;
    backdrop-filter: blur(32px) saturate(200%) !important;
    transition: all 0.4s ease !important;
}}
[data-testid="stChatInput"] textarea {{
    background: transparent !important;
    color: {INPUT_TEXT} !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 13.5px !important;
    caret-color: #38bdf8 !important;
}}
[data-testid="stChatInput"] textarea::placeholder {{
    color: {INPUT_COLOR} !important;
}}
[data-testid="stChatInput"] button {{
    background: {BTN_BG} !important;
    border: 1px solid {BTN_BORDER} !important;
    border-radius: 50% !important;
    color: {BTN_COLOR} !important;
}}
[data-testid="stChatInput"] button:hover {{
    opacity: 0.8 !important;
}}

/* Force chat text color to black as requested */
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
[data-testid="stChatMessage"] .stChatMessageContent {{
    color: #000000 !important;
}}

/* ── SPINNER ── */
[data-testid="stSpinner"] {{ color: #38bdf8 !important; }}

/* ── EXPANDER / STATUS ── */
[data-testid="stExpander"],
[data-testid="stStatusContainer"] {{
    background: {CARD_BG} !important;
    border: 1px solid {CARD_BORDER} !important;
    border-radius: 14px !important;
    color: {CARD_COLOR} !important;
    box-shadow: {CARD_SHADOW} !important;
    backdrop-filter: blur(20px) !important;
    transition: all 0.4s ease !important;
}}
[data-testid="stExpander"] summary,
[data-testid="stStatusContainer"] [data-testid="stMarkdownContainer"] {{
    color: {CARD_COLOR} !important;
    font-size: 13px !important;
    font-family: 'Inter', sans-serif !important;
}}

/* ── GENERIC MARKDOWN ── */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] span {{
    color: {MD_COLOR};
    font-size: 13px;
    font-family: 'Inter', sans-serif;
}}
[data-testid="stMarkdownContainer"] strong {{
    color: {STRONG_COLOR};
    font-weight: 600;
}}

/* ── SCROLLBAR ── */
::-webkit-scrollbar {{ width: 4px; }}
::-webkit-scrollbar-track {{ background: transparent; }}
::-webkit-scrollbar-thumb {{
    background: {SCROLLBAR};
    border-radius: 99px;
}}

/* ── PIPELINE CARD (custom HTML) ── */
.pipeline-card {{
    padding: 14px 16px;
    border-radius: 14px;
    font-size: 13px;
    background: {CARD_BG};
    border: 1px solid {CARD_BORDER};
    color: {CARD_COLOR};
    box-shadow: {CARD_SHADOW};
    backdrop-filter: blur(20px);
    margin: 4px 0;
    font-family: 'Inter', sans-serif;
    transition: all 0.4s ease;
}}
.pipeline-card .p-title {{
    font-weight: 600;
    margin-bottom: 10px;
    font-size: 13px;
    color: {CARD_TITLE};
}}
.status-row {{
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 3px 0;
    font-size: 13px;
    color: {CARD_COLOR};
}}
.status-row.pending {{ opacity: 0.45; }}
.dot {{ width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0; }}
.dot-done   {{ background: #10b981; }}
.dot-active {{ background: #38bdf8; animation: dotPulse 1.2s ease-in-out infinite; }}
.dot-pending {{ background: rgba(180,180,180,0.3); }}

@keyframes dotPulse {{
    0%, 100% {{ opacity: 1; transform: scale(1); }}
    50%       {{ opacity: 0.5; transform: scale(0.8); }}
}}

/* ── ECG DIVIDER ── */
.ecg-line {{
    height: 1px;
    border-radius: 99px;
    background: {ECG_GRAD};
    background-size: 200% 100%;
    animation: ecgPulse 2.8s ease-in-out infinite;
    margin: 6px 0;
}}
@keyframes ecgPulse {{
    0%   {{ background-position: 200% center; opacity: 0.4; }}
    50%  {{ background-position: 0% center;   opacity: 1;   }}
    100% {{ background-position: -200% center; opacity: 0.4; }}
}}

/* ── THEME TOGGLE BUTTON (rendered via st.button) ── */
[data-testid="stButton"] > button {{
    background: {TOGGLE_IDLE_BG} !important;
    color: {TOGGLE_IDLE_COLOR} !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 5px 14px !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    font-family: 'Inter', sans-serif !important;
    cursor: pointer !important;
    transition: all 0.2s ease !important;
    letter-spacing: 0.02em !important;
}}
[data-testid="stButton"] > button:hover {{
    background: {TOGGLE_ACTIVE_BG} !important;
    color: {TOGGLE_ACTIVE_COLOR} !important;
    border: 1px solid {TOGGLE_ACTIVE_BORDER} !important;
}}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 5. HELPERS
# ==========================================
def ecg_divider():
    st.markdown('<div class="ecg-line"></div>', unsafe_allow_html=True)

def pipeline_card(steps: list):
    rows = ""
    for s in steps:
        state   = s["state"]
        dot_cls = {"done": "dot-done", "active": "dot-active", "pending": "dot-pending"}.get(state, "dot-pending")
        row_cls = "status-row pending" if state == "pending" else "status-row"
        rows += f'<div class="{row_cls}"><div class="dot {dot_cls}"></div><span>{s["label"]}</span></div>'
    html = f"""
    <div class="pipeline-card">
        <div class="p-title">🧠 Processing Medical Pipeline...</div>
        {rows}
    </div>"""
    st.markdown(html, unsafe_allow_html=True)

def stream_text(text: str) -> str:
    placeholder = st.empty()
    full = ""
    for chunk in text.split():
        full += chunk + " "
        time.sleep(0.05)
        placeholder.markdown(full + "▌")
    placeholder.markdown(full)
    return full

# ==========================================
# 6. HEADER + THEME TOGGLE
# ==========================================
col_title, col_spacer, col_toggle = st.columns([6, 2, 2])

with col_title:
       st.header("🩺 MediDoc")

with col_toggle:
    toggle_label = "☀️ Light" if dark else "🌙 Dark"
    if st.button(toggle_label, key="theme_toggle"):
        st.session_state.dark_mode = not st.session_state.dark_mode
        st.rerun()

st.markdown("### Select language")
lang_col_1, lang_col_2, lang_col_3 = st.columns([1, 1, 1])

with lang_col_1:
    if st.button("Auto", use_container_width=True, key="lang_auto"):
        st.session_state.language_choice = "Auto"
        st.rerun()
with lang_col_2:
    if st.button("English", use_container_width=True, key="lang_english"):
        st.session_state.language_choice = "English"
        st.rerun()
with lang_col_3:
    if st.button("Sinhala", use_container_width=True, key="lang_sinhala"):
        st.session_state.language_choice = "Sinhala"
        st.rerun()

st.markdown("### Add a prompt")
input_mode = st.radio(
    "Choose how to send your next prompt",
    ["Type", "Voice"],
    horizontal=True,
    index=0,
    label_visibility="collapsed",
    key="input_mode_choice",
)

prompt = None
if input_mode == "Voice":
    voice_audio = st.audio_input(
        text_for(st.session_state.language_choice, "voice_label"),
        help=text_for(st.session_state.language_choice, "voice_help"),
        key="voice_input",
    )
    if voice_audio:
        voice_hash = hashlib.sha256(voice_audio.getvalue()).hexdigest()
        if voice_hash != st.session_state.last_voice_hash:
            transcript = transcript_audio(voice_audio, st.session_state.language_choice)
            if transcript:
                st.session_state.last_voice_hash = voice_hash
                prompt = transcript
            else:
                st.warning(text_for(st.session_state.language_choice, "voice_error"))
else:
    prompt = st.chat_input(text_for(st.session_state.language_choice, "chat_placeholder"))

with st.expander("Edit your last input and regenerate", expanded=False):
    if st.session_state.last_user_prompt:
        edited_prompt = st.text_area(
            "Edit the last prompt",
            value=st.session_state.last_user_prompt,
            height=120,
            key="edit_last_prompt_box",
        )
        if st.button("Regenerate with edited input", use_container_width=True, key="regenerate_last_prompt"):
            st.session_state.last_user_prompt = edited_prompt.strip()
            if st.session_state.last_user_prompt:
                process_prompt(
                    st.session_state.last_user_prompt,
                    st.session_state.last_user_language,
                    edit_previous=True,
                )
                st.rerun()
    else:
        st.caption("Send one prompt first. Then you can edit it here if the answer is not what you want.")

# ==========================================
# 7. RENDER CHAT HISTORY
# ==========================================
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ==========================================
# 8. CHAT INPUT & PIPELINE
# ==========================================
if prompt:
    st.session_state.last_user_prompt = prompt
    st.session_state.last_user_language = st.session_state.language_choice
    process_prompt(prompt, st.session_state.language_choice)