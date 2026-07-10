import os
from datetime import datetime, timedelta
from typing import Dict, Any
from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END

from state import SupervisorState, AppointmentProposal
from utils.db_utils import get_doctors_by_specialty
from utils.llm import get_llm
# ==========================================
# 1. LLM Structured Output Schema
# ==========================================
class DoctorHandoffNote(BaseModel):
    clinical_summary: str = Field(
        description="A professional, concise 3-4 sentence medical summary of the patient's current symptoms, relevant history, and suspected conditions. Written specifically for the attending doctor to read before the appointment."
    )

# ==========================================
# 2. Node Logic
# ==========================================
def booking_node(state: SupervisorState) -> dict:
    print(f"📅 [Booking] Searching DB for {state.recommended_specialty} and generating clinical context...")
    
    # ---------------------------------------------------------
    # PART A: Deterministic DB Lookup (Keep math out of the LLM)
    # ---------------------------------------------------------
    specialty = state.recommended_specialty
    doctors = get_doctors_by_specialty(specialty)

    if state.selected_doctor:
        chosen = state.selected_doctor
        print(f"   → Using pre-selected doctor: {chosen['name']}")
    else:
        # Otherwise, query by specialty as before
        specialty = state.recommended_specialty
        doctors = get_doctors_by_specialty(specialty)
        if not doctors:
            doctors = get_doctors_by_specialty("General Practitioner")
            if not doctors:
                return {
                    "matched_doctors": [],
                    "proposed_appointment": None,
                    "booking_status": "terminated",
                    "error": "No available doctors found."
                }
        chosen = doctors[0]
    now = datetime.now()
    
    if state.risk_level == "EMERGENCY":
        slot_time = now + timedelta(hours=1)
    else:
        slot_time = now + timedelta(days=1)

    # ---------------------------------------------------------
    # PART B: The AI Handoff Synthesis
    # ---------------------------------------------------------
    print("🧠 [Booking] Synthesizing patient history and RAG data into a clinical note...")
    
    
    llm = get_llm(temperature=0.2)
    
    structured_llm = llm.with_structured_output(DoctorHandoffNote)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a clinical AI assistant preparing a handoff note for a doctor. Summarize the patient's case strictly using the provided data. Do not invent new symptoms."),
        ("human", """
        Patient ID: {patient_id}
        Current Symptoms: {symptoms} (Duration: {duration}, Severity: {severity})
        Previous History: {history}
        Current Meds: {meds}
        Suspected Conditions (from RAG): {conditions}
        Triage Risk Level: {risk}
        
        Write the clinical handoff summary for Dr. {doctor_name}.
        """)
    ])
    
    # Format the lists into readable strings
    conditions_str = ", ".join([c.get("condition", "") for c in state.suspected_conditions]) if state.suspected_conditions else "None identified"
    history_str = ", ".join(state.previous_diseases) if state.previous_diseases else "None reported"
    meds_str = ", ".join(state.current_medications) if state.current_medications else "None reported"
    
    # Invoke the LLM to generate the note
    response = (prompt | structured_llm).invoke({
        "patient_id": state.patient_id,
        "doctor_name": chosen["name"],
        "symptoms": ", ".join(state.symptoms),
        "duration": state.duration,
        "severity": state.severity,
        "history": history_str,
        "meds": meds_str,
        "conditions": conditions_str,
        "risk": state.risk_level
    })

    # ---------------------------------------------------------
    # PART C: Finalize the Proposal
    # ---------------------------------------------------------
    proposal = AppointmentProposal(
        doctor_name=chosen["name"],
        hospital=chosen["hospital"],
        date=slot_time.strftime("%Y-%m-%d"),
        time=slot_time.strftime("%H:%M"),
        clinical_note=response.clinical_summary # Attach the AI-generated context!
    )

    return {
        "matched_doctors": [chosen] if state.selected_doctor else doctors,
        "proposed_appointment": proposal,
        "booking_status": "awaits_confirmation",
        "user_booking_feedback": ""
    }

# ==========================================
# 3. Subgraph Export
# ==========================================
builder = StateGraph(SupervisorState)
builder.add_node("booking", booking_node)
builder.add_edge(START, "booking")
builder.add_edge("booking", END)

compiled_booking_graph = builder.compile()