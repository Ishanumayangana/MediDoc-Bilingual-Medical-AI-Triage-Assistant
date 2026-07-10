import os
from typing import Dict, Any, List
from pydantic import BaseModel, Field

# LangGraph & LangChain Imports
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

# Import your state
from state import SpecialistMatchingState
from utils.db_utils import get_all_specialties


# ==========================================
# 1. LLM Structured Output Schema
# ==========================================
class SpecialistMatchOutput(BaseModel):
    recommended_specialty: str = Field(description="The exact medical specialty string.")
    specialist_reason: str = Field(description="A 2-sentence clinical justification.")

# ==========================================
# 2. Subgraph Nodes
# ==========================================
def determine_specialty_node(state: SpecialistMatchingState) -> Dict[str, Any]:
    print(f"🎯 [SpecialistMatch] Evaluating patient routing...")

    # ---------------------------------------------------------
    # 🚨 THE RED BUTTON PROTOCOL (DETERMINISTIC OVERRIDE)
    # If it's a known emergency, bypass the LLM entirely.
    # ---------------------------------------------------------
    symptoms_text = " ".join(state.symptoms).lower()
    
    if "chest" in symptoms_text or "heart" in symptoms_text:
        print("🚨 [URGENT OVERRIDE] Cardiac keywords detected. Bypassing AI.")
        return {
            "recommended_specialty": "Cardiologist", # Forces the exact string for your DB
            "specialist_reason": "Automated Urgent Routing: Patient reported severe chest/heart pain. Standard protocol dictates immediate routing to a Cardiologist without AI evaluation."
        }

    # You can add more red buttons here later!
    # if "stroke" in symptoms_text: return Neurologist...

    # ---------------------------------------------------------
    # STANDARD AI ROUTING (For non-emergencies like Diabetes, Asthma, etc.)
    # ---------------------------------------------------------
    print("🧠 [SpecialistMatch] No critical tripwires triggered. Engaging AI...")
    
    try:
        available_specialties = get_all_specialties()
    except Exception:
        available_specialties = ["General Practitioner"]

    from utils.llm import get_llm
    llm = get_llm(temperature=0.0) 
    
    structured_llm = llm.with_structured_output(SpecialistMatchOutput)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are an expert medical triaging AI. Analyze the patient's symptoms and risk level. "
            "AVAILABLE HOSPITAL ROSTER SPECIALTIES: {specialty_list}\n\n"
            "INSTRUCTIONS:\n"
            "1. You MUST select the most appropriate specialty from the exact list provided above.\n"
            "2. Do NOT invent or alter the specialty names."
        )),
        ("human", """
        [Patient Case File]
        - Symptoms: {symptoms}
        - Suspected Conditions: {conditions}
        - Triage Risk Level: {risk_level}
        
        Provide the recommended specialty from the roster, and your clinical reasoning.
        """)
    ])
    
    formatted_conditions = []
    for cond in state.suspected_conditions:
        name = cond.get("condition", "Unknown")
        conf = cond.get("confidence", 0.0)
        reason = cond.get("reasoning", "")
        formatted_conditions.append(f"- {name} (Confidence: {conf*100:.1f}%) | Reason: {reason}")
    
    chain = prompt | structured_llm
    response = chain.invoke({
        "specialty_list": available_specialties,
        "symptoms": ", ".join(state.symptoms),
        "conditions": "\n".join(formatted_conditions) if formatted_conditions else "None provided",
        "risk_level": state.risk_level
    })
    
    return {
        "recommended_specialty": response.recommended_specialty,
        "specialist_reason": response.specialist_reason
    }

# ==========================================
# 3. Build & Compile the Subgraph
# ==========================================
from langgraph.graph import StateGraph, START, END
builder = StateGraph(SpecialistMatchingState)
builder.add_node("determine_specialty", determine_specialty_node)
builder.add_edge(START, "determine_specialty")
builder.add_edge("determine_specialty", END)
specialist_match_subgraph = builder.compile()# ==========================================