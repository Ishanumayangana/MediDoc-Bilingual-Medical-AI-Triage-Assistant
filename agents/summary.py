# agents/summary.py
import sys
import os
from datetime import datetime
from typing import Dict, Any

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END

from state import SupervisorState, AppointmentProposal
from utils.llm import get_llm
from utils.db_utils import upsert_booking_record


def _language_instruction(language: str) -> str:
    normalized = (language or "Auto").strip().lower()
    if normalized.startswith("sinh"):
        return "Write the final summary in Sinhala script. Keep the tone professional, warm, and concise."
    return "Write the final summary in English. Keep the tone professional, warm, and concise."


def save_summary_record(state: SupervisorState, text_summary: str) -> None:
    """
    Saves structured booking data to SQLite for all booking statuses,
    EXCEPT cancelled/terminated ones. If the patient already exists (by patient_id),
    their entry is updated.
    """
    # Statuses that should NOT be saved
    excluded_statuses = {"cancelled", "canceled", "terminated", "rejected"}

    current_status = (state.booking_status or "").strip().lower()
    if current_status in excluded_statuses:
        print(f"⏭️ [SUMMARY] Skipping save – booking status '{state.booking_status}' is terminal.")
        return

    # Guard: require patient ID and a proposal
    if not state.patient_id or state.patient_id == "Unknown":
        print("⏭️ [SUMMARY] Skipping save – missing patient ID.")
        return
    if not state.proposed_appointment:
        print("⏭️ [SUMMARY] Skipping save – no appointment proposal.")
        return

    record = {
        "patient_id": state.patient_id,
        "patient_name": state.patient_name or "Unknown",
        "suspected_conditions": state.suspected_conditions,
        "risk_level": state.risk_level,
        "risk_explanation": state.risk_explanation,
        "recommended_specialty": state.recommended_specialty,
        "appointment": {
            "doctor_name": state.proposed_appointment.doctor_name,
            "hospital": state.proposed_appointment.hospital,
            "date": state.proposed_appointment.date,
            "time": state.proposed_appointment.time
        },
        "booking_status": state.booking_status,
        "old_medical_report": {
            "previous_diseases": state.previous_diseases,
            "allergies": state.allergies,
            "current_medications": state.current_medications,
            "family_history": state.family_history
        },
        "clinical_summary": text_summary,
        "generated_at": datetime.now().isoformat()
    }
    upsert_booking_record(record)
    print(f"💾 [SUMMARY] Booking record saved for patient {state.patient_id} in SQLite.")


def summary_node(state: SupervisorState) -> Dict[str, Any]:
    """
    Generates a comprehensive final summary, saves it as JSON (if status is not terminal),
    and stores the text summary in state.final_summary.
    """
    print("📋 [SUMMARY] Generating final patient summary...")

    # Extract all relevant fields
    patient_name = state.patient_name or "Not provided"
    symptoms = ", ".join(state.symptoms) if state.symptoms else "No symptoms recorded"
    duration = state.duration or "Not specified"
    severity = state.severity or "Not specified"

    # Suspected conditions
    if state.suspected_conditions:
        conditions_text = "\n".join(
            f"- {cond.get('condition', 'Unknown')} (confidence: {cond.get('confidence', 'N/A')}) - {cond.get('reasoning', '')}"
            for cond in state.suspected_conditions
        )
    else:
        conditions_text = "No suspected conditions identified."

    risk_level = state.risk_level or "Not assessed"
    risk_explanation = state.risk_explanation or "No explanation provided."
    recommended_specialty = state.recommended_specialty or "Not determined"

    # Appointment details
    proposal = state.proposed_appointment
    if proposal:
        appt_text = (f"Doctor: {proposal.doctor_name}\n"
                     f"Hospital: {proposal.hospital}\n"
                     f"Date: {proposal.date}\n"
                     f"Time: {proposal.time}")
    else:
        appt_text = "No appointment proposal available."

    booking_status = state.booking_status or "Pending"
    language_instruction = _language_instruction(getattr(state, "language", "Auto"))

    # Build prompt for LLM
    prompt = f"""
You are a clinical assistant preparing a final summary for a patient. Use the information below to write a clear, concise, and empathetic summary.

Patient Name: {patient_name}

Symptoms: {symptoms}
Duration: {duration}
Severity: {severity}

Suspected Conditions:
{conditions_text}

Risk Assessment:
- Level: {risk_level}
- Explanation: {risk_explanation}

Recommended Specialty: {recommended_specialty}

Appointment Proposal:
{appt_text}

Booking Status: {booking_status}

Write a final summary (maximum 200 words) that:
- Addresses the patient by name.
- Summarises the symptoms and the suspected conditions.
- States the risk level and what it means.
- Mentions the recommended specialty and the appointment details if available.
- Ends with a reassuring note and clear next steps.

Do not add any extra medical advice. Keep the tone professional yet warm.
{language_instruction}
"""

    llm = get_llm(temperature=0.2)
    response = llm.invoke([HumanMessage(content=prompt)])

    final_summary = response.content.strip()
    print("✅ [SUMMARY] Text summary generated successfully.")

    # Save JSON (only if status is not cancelled/terminated)
    save_summary_record(state, final_summary)

    return {"final_summary": final_summary}


# ==========================================
# SELF-CONTAINED SUB-GRAPH EXPORT
# ==========================================
summary_workflow = StateGraph(SupervisorState)
summary_workflow.add_node("generate_summary", summary_node)
summary_workflow.set_entry_point("generate_summary")
summary_workflow.add_edge("generate_summary", END)

compiled_summary_graph = summary_workflow.compile()