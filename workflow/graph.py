from typing import Literal
from langgraph.graph import StateGraph, START, END

# Import the global state
from state import SupervisorState
from langgraph.checkpoint.memory import MemorySaver
# Import the agents (Make sure names match exactly what's at the bottom of each file)
from agents.supervisor import supervisor_node
from agents.patient_history import history_agent_app
from agents.medical_rag import medical_rag_subgraph
from agents.risk_assessment import risk_assessment_node
from agents.specialist_match import specialist_match_subgraph
from agents.booking import booking_node
from agents.summary import summary_node

# ==========================================
# WRAPPER NODES (Translating big state -> small state)
# ==========================================
def patient_history_wrapper(state: SupervisorState) -> dict:
    result = history_agent_app.invoke({"patient_id": state.patient_id,
                                       "patient_name": state.patient_name, 
                                        "raw_json_data": {}})
    return {
        "previous_diseases": result.get("previous_diseases", []),
        "allergies": result.get("allergies", []),
        "current_medications": result.get("current_medications", []),
        "family_history": result.get("family_history", [])
    }

def medical_rag_wrapper(state: SupervisorState) -> dict:
    result = medical_rag_subgraph.invoke({
        "symptoms": state.symptoms,
        "duration": state.duration,
        "severity": state.severity
    })
    return {
        "rag_documents": result.get("rag_documents", []),
        "suspected_conditions": result.get("suspected_conditions", [])
    }

def specialist_match_wrapper(state: SupervisorState) -> dict:
    result = specialist_match_subgraph.invoke({
        "symptoms": state.symptoms,
        "suspected_conditions": state.suspected_conditions,
        "risk_level": state.risk_level
    })
    return {
        "recommended_specialty": result.get("recommended_specialty", ""),
        "specialist_reason": result.get("specialist_reason", "")
    }

# ==========================================
# ROUTING LOGIC (The HITL Engine)
# ==========================================
def route_from_supervisor(state: SupervisorState) -> Literal["PatientHistory", "Summary", "Booking", "__end__"]:
    status = state.booking_status
    if status == "ready_for_analysis":
        return "PatientHistory"
    elif status == "direct_booking_ready":         
        return "Booking"
    elif status in ["confirmed", "terminated"]:
        return "Summary"
    else:
        return "__end__"

def route_from_booking(state: SupervisorState) -> Literal["__end__"]:
    return "__end__"

# ==========================================
# BUILD THE GRAPH
# ==========================================
builder = StateGraph(SupervisorState)

builder.add_node("Supervisor", supervisor_node)
builder.add_node("PatientHistory", patient_history_wrapper) 
builder.add_node("MedicalRAG", medical_rag_wrapper)         
builder.add_node("RiskAssessment", risk_assessment_node)
builder.add_node("SpecialistMatch", specialist_match_wrapper) 
builder.add_node("Booking", booking_node)
builder.add_node("Summary", summary_node)

# Map the execution flow
builder.add_edge(START, "Supervisor")
builder.add_conditional_edges("Supervisor", route_from_supervisor)

builder.add_edge("PatientHistory", "MedicalRAG")
builder.add_edge("MedicalRAG", "RiskAssessment")
builder.add_edge("RiskAssessment", "SpecialistMatch")
builder.add_edge("SpecialistMatch", "Booking")

builder.add_conditional_edges("Booking", route_from_booking)
builder.add_edge("Summary", END)

memory = MemorySaver()
mediflow_app = builder.compile(checkpointer=memory) 