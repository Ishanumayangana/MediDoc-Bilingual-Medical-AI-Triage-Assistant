import os
from typing import Dict, Any, List
from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate
from state import SupervisorState
from utils.llm import get_llm
from utils.db_utils import get_all_doctors


def _language_instruction(language: str) -> str:
    normalized = (language or "Auto").strip().lower()
    if normalized.startswith("sinh"):
        return "Respond in natural Sinhala script. Keep follow-up questions in Sinhala."
    return "Respond in English. Keep follow-up questions in English."

# ==========================================
# 1. Structured Output Schemas
# ==========================================
class SymptomExtraction(BaseModel):
    symptoms: List[str] = Field(description="List of symptom names, e.g. ['headache', 'fever']")
    duration: str = Field(description="Duration of symptoms, e.g. '3 days', 'unknown'")
    severity: str = Field(description="Severity: mild, moderate, or severe")
    associated_factors: List[str] = Field(description="Additional info, e.g. dizziness")
    follow_up_needed: bool = Field(description="True if duration, severity, or clear symptoms are missing.")
    follow_up_question: str = Field(description="A natural question to ask for missing details.")

class IdentityExtraction(BaseModel):
    patient_nic: str = Field(description="The patient's Sri Lankan NIC number. Can be 12 digits or 9 digits followed by 'V' or 'X'. Leave empty if not found.")
    patient_name: str = Field(description="The patient's full name. Leave as an empty string if not found.")

class BookingConfirmation(BaseModel):
    accepted: bool = Field(description="True if the user accepted the proposed time, False if they rejected or wanted a change.")

# ==========================================
# 2. Supervisor Node Logic
# ==========================================
def supervisor_node(state: SupervisorState) -> Dict[str, Any]:
    print("🚦 [Supervisor] Evaluating current state...")
    language_instruction = _language_instruction(getattr(state, "language", "Auto"))

    # ---------------------------------------------------------
    # SCENARIO 0: The Workflow is Already Finished (Trapdoor)
    # ---------------------------------------------------------
    if state.booking_status in ["confirmed", "terminated", "completed"]:
        print("🚦 [Supervisor] Workflow already finished. Ignoring chatter.")
        return {
            "booking_status": "completed",
            "follow_up_questions": ["Your session is complete! You can safely close this chat or refresh the page to start a new consultation."]
        } 

    # -----------------------------------------------------------------
    # 🌟 NEW SCENARIO: Direct Doctor Request Bypass
    # -----------------------------------------------------------------
    user_msg = (state.user_message or "").lower()
    doctors_db = get_all_doctors()
    
    # 1. Try to find any doctor's full name in the message
    matched_doctor = None
    for doc in doctors_db:
        if doc.get("name", "").lower() in user_msg:
            matched_doctor = doc
            break
    
    # 2. If found, bypass triage and go straight to booking
    if matched_doctor and state.booking_status in ["", "awaits_symptoms"]:
        print(f"🎯 [Supervisor] Direct match found for {matched_doctor['name']}! Bypassing triage.")
        return {
            "recommended_specialty": matched_doctor["specialty"],
            "symptoms": state.symptoms or ["Direct consultation request"],
            "duration": state.duration or "Not specified",
            "severity": state.severity or "moderate",
            "risk_level": "ROUTINE",
            "risk_explanation": f"Patient explicitly requested direct appointment scheduling with {matched_doctor['name']}.",
            "direct_booking": True,
            "selected_doctor": matched_doctor,
            "booking_status": "awaits_nic",
            "follow_up_questions": [
                f"Understood. I will route you directly to setup an appointment with {matched_doctor['name']}. "
                "To pull your records or initialize a profile, please provide your Full Name and your Sri Lankan NIC number."
            ]
        }
    
    # 3. No match, but user seems to be asking for a doctor → inform not found
    doctor_keywords = ["dr.", "doctor", "appointment with", "see dr", "meet dr", "schedule with"]
    if any(kw in user_msg for kw in doctor_keywords) and state.booking_status in ["", "awaits_symptoms"]:
        print("🚫 [Supervisor] Doctor not found in database. Asking for symptoms.")
        return {
            "follow_up_questions": [
                "I couldn't find that doctor in our system. Please describe your symptoms so I can help you find the right specialist."
            ],
            "booking_status": "awaits_symptoms"
            # No direct_booking or selected_doctor – fall back to normal triage
        }

    # ---------------------------------------------------------
    # SCENARIO A: Waiting for Booking Confirmation
    # ---------------------------------------------------------
    if state.booking_status == "awaits_confirmation":
        print("🚦 [Supervisor] Processing booking feedback...")
        llm = get_llm(temperature=0.2)
        structured_llm = llm.with_structured_output(BookingConfirmation)
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", f"Analyze the user's response to the proposed medical appointment. Did they accept the time slot? {language_instruction}"),
            ("human", "Proposed slot: {slot}nUser reply: {reply}")
        ])
        
        slot_info = "None"
        if state.proposed_appointment:
             slot_info = f"{state.proposed_appointment.date} at {state.proposed_appointment.time}"

        response = (prompt | structured_llm).invoke({
            "slot": slot_info,
            "reply": state.user_message
        })
        
        if response.accepted:
            return {"booking_status": "confirmed", "user_booking_feedback": state.user_message}
        else:
            return {"booking_status": "terminated", "user_booking_feedback": state.user_message}
        
    # ---------------------------------------------------------
    # SCENARIO B: Waiting for Identity (Name & NIC)
    # ---------------------------------------------------------
    if state.booking_status == "awaits_nic":
        print("🚦 [Supervisor] Extracting Identity details with AI...")
        
        llm = get_llm(temperature=0.2)
        structured_id_llm = llm.with_structured_output(IdentityExtraction)
        id_prompt = ChatPromptTemplate.from_messages([
            ("system", f"Extract the patient's full name and their Sri Lankan NIC number (either 12 digits or 9 digits ending in V/X). If either is missing, return an empty string for it. {language_instruction}"),
            ("human", "{message}")
        ])
        
        id_response = (id_prompt | structured_id_llm).invoke({"message": state.user_message})
        
        # Check if the AI successfully grabbed BOTH pieces of info
        if id_response.patient_nic and id_response.patient_name:
            # 🚨 RAW NIC DIRECTLY INTO THE DATABASE
            raw_nic = id_response.patient_nic.upper().replace(" ", "")
            
            return {
                "patient_id": raw_nic, 
                "patient_name": id_response.patient_name,
                "booking_status": "ready_for_analysis",
                "follow_up_questions": [] 
            }
        else:
            return {
                "follow_up_questions": ["I need both your Full Name and your valid Sri Lankan NIC number to pull your records. Could you please provide both?"]
            }

    # ---------------------------------------------------------
    # SCENARIO C: Initial Symptom Extraction
    # ---------------------------------------------------------
    print("🚦 [Supervisor] Extracting symptoms...")
    llm = get_llm(temperature=0.2)
    structured_llm = llm.with_structured_output(SymptomExtraction)

    prompt = ChatPromptTemplate.from_messages([
        ("system", f"You are a clinical intake assistant. Extract symptoms, severity, and duration. If critical info is missing, ask for it. {language_instruction}"),
        ("human", "{message}")
    ])

    response = (prompt | structured_llm).invoke({"message": state.user_message})

    updates = {
        "symptoms": response.symptoms,
        "duration": response.duration,
        "severity": response.severity,
        "associated_factors": response.associated_factors,
    }

    if response.follow_up_needed:
        updates["follow_up_questions"] = [response.follow_up_question]
        updates["booking_status"] = "awaits_symptoms"
    else:
        updates["follow_up_questions"] = ["Thank you. To securely pull your medical records and proceed, please provide your Full Name and your Sri Lankan NIC number."]
        updates["booking_status"] = "awaits_nic"

    return updates