import os
from typing import Dict, Any, List
from pydantic import BaseModel, Field

# LangGraph & LangChain Imports
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

# Import your state (assuming it's in state.py at the root)
from state import MedicalRagState
from utils.rag_utils import get_medical_retriever
# ==========================================
# 1. LLM Structured Output Schema
# ==========================================
# We define a strict schema for Gemini 2.5 Flash to guarantee 
# it outputs the exact List[Dict] format your MedicalRagState needs.
class ConditionPrediction(BaseModel):
    condition: str = Field(description="The medical name of the suspected condition")
    confidence: float = Field(description="A confidence score between 0.0 and 1.0")
    reasoning: str = Field(description="Brief 1-sentence reason linking symptoms to this condition")

class RagOutput(BaseModel):
    suspected_conditions: List[ConditionPrediction]

# ==========================================
# 2. Subgraph Nodes
# ==========================================
def retrieve_documents_node(state: MedicalRagState) -> Dict[str, Any]:
    """
    Node 1: Takes the symptoms and fetches relevant text chunks
    from the local Chroma Vector DB.
    """
    # Combine the extracted symptoms into a single search query
    query = f"Patient has symptoms: {', '.join(state.symptoms)}. Duration: {state.duration}. Severity: {state.severity}."
    print(f"🔍 [MedicalRAG] Querying Vector DB: '{query}'")
    
    # Initialize the retriever (will load from disk instantly)
    retriever = get_medical_retriever()
    
    # Perform the semantic search
    retrieved_docs = retriever.invoke(query)
    
    # Format the retrieved LangChain Document objects into readable strings for the LLM
    formatted_docs = []
    for doc in retrieved_docs:
        condition = doc.metadata.get("condition", "Unknown Condition")
        formatted_docs.append(f"Condition: {condition} | Evidence: {doc.page_content}")
        
    print(f"✅ [MedicalRAG] Found {len(formatted_docs)} matching clinical records.")
    
    # Pass the actual formatted documents to the state
    return {"rag_documents": formatted_docs}

def analyze_conditions_node(state: MedicalRagState) -> Dict[str, Any]:
    """
    Node 2: Feeds the symptoms and retrieved documents into Gemini 2.5 Flash 
    to extract structured suspected conditions.
    """
    print("🧠 [MedicalRAG] Analyzing symptoms with Gemini 2.5 Flash...")
    
    # Initialize the LLM (Flash is lightning fast and cheap for this)
    from utils.llm import get_llm
    llm = get_llm(temperature=0.2)
    # Bind the LLM to our strict Pydantic schema
    structured_llm = llm.with_structured_output(RagOutput)
    
    # Build the prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a clinical AI assistant. Analyze the user's symptoms and the provided medical reference documents. Output a list of suspected conditions with confidence scores. ONLY base your answer on the provided documents."),
        ("human", """
        Symptoms: {symptoms}
        Duration: {duration}
        Severity: {severity}
        
        Medical Knowledge Base Retrieved:
        {documents}
        """)
    ])
    
    # Chain the prompt and the structured LLM
    chain = prompt | structured_llm
    
    # Execute the chain
    response = chain.invoke({
        "symptoms": ", ".join(state.symptoms),
        "duration": state.duration,
        "severity": state.severity,
        "documents": "\n".join(state.rag_documents)
    })
    
    # Convert the Pydantic response back to standard dicts for your state
    conditions_list = [condition.model_dump() for condition in response.suspected_conditions]
    
    return {"suspected_conditions": conditions_list}

# ==========================================
# 3. Build & Compile the Subgraph
# ==========================================

# Initialize the StateGraph with the specific MedicalRagState
builder = StateGraph(MedicalRagState)

# Add nodes
builder.add_node("retrieve_documents", retrieve_documents_node)
builder.add_node("analyze_conditions", analyze_conditions_node)

# Define the flow
builder.add_edge(START, "retrieve_documents")
builder.add_edge("retrieve_documents", "analyze_conditions")
builder.add_edge("analyze_conditions", END)

# Compile the subgraph! 
# You will import this `medical_rag_subgraph` into your main `workflow/graph.py`
medical_rag_subgraph = builder.compile()