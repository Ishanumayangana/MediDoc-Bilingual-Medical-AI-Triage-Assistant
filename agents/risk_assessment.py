import json
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END

from state import SupervisorState
from utils.llm import get_llm

def risk_assessment_node(state: SupervisorState) -> dict:
    """
    Combine symptoms, history, and RAG documents to classify risk as:
    EMERGENCY / URGENT / ROUTINE
    """
    symptoms = state.symptoms
    previous_diseases = state.previous_diseases
    suspected_conditions = state.suspected_conditions

    # If no symptoms, assume ROUTINE
    if not symptoms:
        return {"risk_level": "ROUTINE", "risk_explanation": "No symptoms provided."}

    # Connect to your Gemini 2.5 Flash setup
    llm = get_llm(temperature=0.0)

    prompt = f"""
You are a clinical triage assistant. Based on the information below, classify the patient's risk as one of: EMERGENCY, URGENT, ROUTINE.

Symptoms: {json.dumps(symptoms)}
Patient history: {json.dumps(previous_diseases)}
Suspected conditions (from medical knowledge): {json.dumps(suspected_conditions)}

Definitions:
- EMERGENCY: Life-threatening signs (chest pain with sweating, stroke symptoms, severe bleeding, difficulty breathing, etc.)
- URGENT: Needs prompt medical attention within 24 hours, not immediately life-threatening (high fever, infection, severe pain, etc.)
- ROUTINE: Can wait a few days, mild or chronic complaints.

Return a JSON object with:
{{
  "risk_level": "EMERGENCY" or "URGENT" or "ROUTINE",
  "risk_explanation": "Brief explanation."
}}
Only return valid JSON. Do not include any markdown backticks.
"""

    # Using HumanMessage instead of SystemMessage ensures the Gemini SDK registers standard content payload
    response = llm.invoke([HumanMessage(content=prompt)])
    
    try:
        # Clean up potential markdown wrapper formatting safely
        clean_content = response.content.strip().replace("```json", "").replace("```", "")
        result = json.loads(clean_content)
    except Exception:
        result = {"risk_level": "URGENT", "risk_explanation": "Could not parse LLM payload, defaulting to urgent."}

    return {
        "risk_level": result.get("risk_level", "URGENT").upper(),
        "risk_explanation": result.get("risk_explanation", "")
    }

# ==========================================
# SELF-CONTAINED SUB-GRAPH EXPORT
# ==========================================
test_workflow = StateGraph(SupervisorState)
test_workflow.add_node("risk_assessment", risk_assessment_node)
test_workflow.set_entry_point("risk_assessment")
test_workflow.add_edge("risk_assessment", END)

compiled_risk_graph = test_workflow.compile()
