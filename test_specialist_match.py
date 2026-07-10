import os
import json
from dotenv import load_dotenv

# Absolute top-level safety fallback for protobuf in case your environment needs it
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

# Import your defined state structure
from state import SpecialistMatchingState
# Import the compiled routing subgraph
from agents.specialist_match import specialist_match_subgraph

def run_specialist_test():
    print("🎯 Initializing Specialist Matching Subgraph Test...\n")
    
    # Load environment variables from .env
    load_dotenv()
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        print("❌ ERROR: GEMINI_API_KEY missing from your .env file!")
        return

    # Mock the exact state structure that the RAG and Triage nodes would pass down
    test_state = {
        "symptoms": ["severe pounding headache", "nausea", "extreme sensitivity to light"],
        "suspected_conditions": [
            {
                "condition": "Migraine",
                "confidence": 0.88,
                "reasoning": "The combination of severe unilateral throbbing, light sensitivity, and nausea is highly specific to migraine episodes."
            },
            {
                "condition": "Cluster Headache",
                "confidence": 0.30,
                "reasoning": "Severe head pain matches, but the presence of clear light sensitivity and nausea makes cluster presentations less likely."
            }
        ],
        "risk_level": "Moderate"
    }
    
    print("========================================")
    print("📥 MOCK INPUT STATE:")
    print(f"Symptoms: {test_state['symptoms']}")
    print(f"Risk Level: {test_state['risk_level']}")
    print("Suspected Conditions Loaded:")
    for cond in test_state["suspected_conditions"]:
        print(f"  - {cond['condition']} ({cond['confidence']*100:.0f}%)")
    print("========================================\n")

    print("🧠 Invoking Specialist Matching Subgraph via Gemini 2.5 Flash...")
    
    try:
        # Run the subgraph in complete isolation
        final_state = specialist_match_subgraph.invoke(test_state)
    except Exception as e:
        print(f"❌ ERROR during execution: {e}")
        return

    # Print the resulting routing decisions
    print("\n========================================")
    print("📤 ROUTING RESULTS:")
    print("========================================")
    print(f"📋 Recommended Specialty: {final_state.get('recommended_specialty')}")
    print(f"✍️ Clinical Reason: {final_state.get('specialist_reason')}")
    print("========================================")
    print("\n✅ Test Complete! State successfully updated.")

if __name__ == "__main__":
    run_specialist_test()