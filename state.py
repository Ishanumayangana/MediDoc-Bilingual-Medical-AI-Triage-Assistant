from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class AppointmentProposal(BaseModel):
    doctor_name: str = ""
    hospital: str = ""
    date: str = ""
    time: str = ""
    clinical_note: str = "" # <--- Fixed!

# Medi_Friend State / Supervisor State
class SupervisorState(BaseModel):
    # 1. SUPERVISOR DOMAIN 
    user_message: str = ""
    language: str = "Auto"
    follow_up_questions: List[str] = []
    
    symptoms: List[str] = []
    duration: str = ""            
    severity: str = ""            # mild/moderate/severe
    associated_factors: List[str] = []

    # 2. PATIENT HISTORY DOMAIN
    patient_id: str = ""  
    patient_name: str = ""
    previous_diseases: List[str] = []    # <--- Fixed!
    allergies: List[str] = []            # <--- Fixed!
    current_medications: List[str] = []  # <--- Fixed!
    family_history: List[str] = []       # <--- Fixed!
    
    # 3. MEDICAL RAG DOMAIN 
    rag_documents: List[str] = [] # relevant text snippets
    suspected_conditions: List[Dict[str, Any]] = [] 

    # 4. RISK ASSESSMENT DOMAIN 
    risk_level: str = ""          # EMERGENCY / URGENT / ROUTINE
    risk_explanation: str = ""

    # 5. SPECIALIST MATCHING DOMAIN 
    recommended_specialty: str = ""
    specialist_reason: str = ""

    # 6. BOOKING & NEGOTIATION DOMAIN 
    matched_doctors: List[Dict[str, Any]] = []  # list of available doctors
    proposed_appointment: Optional[AppointmentProposal] = None
    user_booking_feedback: str = "" # "accept", "reject", "change_time", etc.
    booking_status: str = ""       

    direct_booking: bool = False
    selected_doctor: Optional[Dict[str, Any]] = None
    
    # 7. SUMMARY DOMAIN 
    final_summary: str = ""
    error: str = ""


# ==========================================
# SUB-STATES (For internal agent logic)
# All defaults added to prevent test script crashes
# ==========================================

class PatientHistoryState(BaseModel):
    patient_id: str = ""
    patient_name: str = ""
    language: str = "Auto"
    previous_diseases: List[str] = []
    allergies: List[str] = []
    current_medications: List[str] = []
    family_history: List[str] = []

class MedicalRagState(BaseModel):
    language: str = "Auto"
    symptoms: List[str] = []
    duration: str = ""
    severity: str = ""
    rag_documents: List[str] = []
    suspected_conditions: List[Dict[str, Any]] = []

class RiskAssessmentState(BaseModel):
    language: str = "Auto"
    symptoms: List[str] = []
    previous_diseases: List[str] = []
    rag_documents: List[str] = []
    suspected_conditions: List[Dict[str, Any]] = []
    risk_level: str = ""
    risk_explanation: str = ""

class SpecialistMatchingState(BaseModel):
    language: str = "Auto"
    suspected_conditions: List[Dict[str, Any]] = []
    risk_level: str = ""
    symptoms: List[str] = []
    recommended_specialty: str = ""
    specialist_reason: str = ""

class BookingState(BaseModel):
    language: str = "Auto"
    recommended_specialty: str = ""
    risk_level: str = ""
    user_booking_feedback: str = ""
    matched_doctors: List[Dict[str, Any]] = []
    proposed_appointment: Optional[AppointmentProposal] = None
    booking_status: str = ""

class SummaryState(BaseModel):
    language: str = "Auto"
    patient_name: str = ""
    symptoms: List[str] = []
    duration: str = ""
    severity: str = ""
    suspected_conditions: List[Dict[str, Any]] = []
    risk_level: str = ""
    recommended_specialty: str = ""
    proposed_appointment: Optional[AppointmentProposal] = None
    booking_status: str = ""
    final_summary: str = ""