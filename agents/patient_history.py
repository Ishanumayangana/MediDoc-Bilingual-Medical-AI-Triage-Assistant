import json
import os
from typing import TypedDict, Dict, Any, List
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv
import sys

load_dotenv()
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.llm import get_llm
from utils.db_utils import get_patient_by_id, upsert_patient_record

class HistoryState(TypedDict):
    patient_id: str
    patient_name: str
    raw_json_data: Dict[str, Any]
    
    previous_diseases: List[str]
    allergies: List[str]
    current_medications: List[str]
    family_history: List[str]

class PatientHistoryExtraction(BaseModel):
    previous_diseases: List[str] = Field(description="List of past diseases. If none, output ['No previous diseases reported'].")
    allergies: List[str] = Field(description="List of allergies. If none, output ['No known allergies'].")
    current_medications: List[str] = Field(description="List of current meds. If none, output ['No current medications'].")
    family_history: List[str] = Field(description="List of family history. If none, output ['No family history reported'].")



def load_json_node(state: HistoryState):
    """Reads the SQLite patient record. If NIC doesn't exist, saves as a new patient."""

    patient_id = state["patient_id"]
    patient_data = get_patient_by_id(patient_id)
    provided_name = state.get("patient_name", "").strip()

    # If patient not exit create new profile
    if not patient_data:
        
        if not provided_name or provided_name in ["Unknown Name", "Unknown"]:
            return {"raw_json_data": {"status": "New Patient, No History"}}
        
        upsert_patient_record(
            patient_id=patient_id,
            patient_name=provided_name,
            clinical_notes="New patient registered via AI triage system.",
        )
        return {"raw_json_data": {"status": "New Patient, No History"}}
            
    # IF PATIENT EXISTS BUT WAS SAVED TEMPORARILY WITH 'Unknown Name', UPDATE IT NOW
    current_saved_name = patient_data.get("patient_name", "")
    if current_saved_name in ["Unknown Name", "Unknown", ""] and provided_name and provided_name not in ["Unknown Name", "Unknown"]:
        upsert_patient_record(
            patient_id=patient_id,
            patient_name=provided_name,
            previous_diseases=patient_data.get("previous_diseases", []),
            allergies=patient_data.get("allergies", []),
            current_medications=patient_data.get("current_medications", []),
            family_history=patient_data.get("family_history", []),
            clinical_notes=patient_data.get("clinical_notes", ""),
        )
        patient_data["patient_name"] = provided_name

    return {"raw_json_data": patient_data}

def llm_analyzer_node(state: HistoryState):
    """analyzes the JSON as a Knowledge Graph."""

    if "status" in state["raw_json_data"]:
        return {
            "previous_diseases": ["No previous diseases reported"],
            "allergies": ["No known allergies"],
            "current_medications": ["No current medications"],
            "family_history": ["No family history reported"]
        }
        
    llm = get_llm(temperature=0.2)
    structured_llm = llm.with_structured_output(PatientHistoryExtraction)
    
    # Prompt
    prompt = f"""
    You are an expert medical data extractor. Review this patient's JSON records.
    Extract the information strictly into the requested fields.
    If any field is missing from the JSON, use the default fallback statement.
    
    PATIENT JSON:
    {json.dumps(state["raw_json_data"], indent=2)}
    """
    
    result = structured_llm.invoke(prompt)
    
    return {
        "previous_diseases": result.previous_diseases,
        "allergies": result.allergies,
        "current_medications": result.current_medications,
        "family_history": result.family_history
    }

workflow = StateGraph(HistoryState)

# Add the two nodes
workflow.add_node("load_data", load_json_node)
workflow.add_node("analyze_data", llm_analyzer_node)

# Create the linear edges
workflow.set_entry_point("load_data")
workflow.add_edge("load_data", "analyze_data")
workflow.add_edge("analyze_data", END)

# Compile the graph
history_agent_app = workflow.compile()