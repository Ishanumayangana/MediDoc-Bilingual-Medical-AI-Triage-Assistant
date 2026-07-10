import os
import json
from dotenv import load_dotenv

# Import the specific state for this agent
from state import MedicalRagState
# Import the compiled subgraph we just built
from agents.medical_rag import medical_rag_subgraph

def run_test():
    print("🚀 Initializing Medical RAG Subgraph Test...\n")
    
    # 1. Load your API keys (make sure .env has GEMINI_API_KEY)
    load_dotenv()
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        print("❌ ERROR: GEMINI_API_KEY not found in .env file!")
        return

    # 2. Define a realistic initial state for testing
    # We leave rag_documents and suspected_conditions empty because 
    # that is exactly what the subgraph is supposed to generate.
    test_state = MedicalRagState(
        symptoms=["severe pounding headache", "nausea", "extreme sensitivity to light"],
        duration="48 hours",
        severity="Severe",
        rag_documents=[],
        suspected_conditions=[]
    )
    
    print("========================================")
    print("📥 INPUT STATE:")
    print(f"Symptoms: {test_state.symptoms}")
    print(f"Duration: {test_state.duration}")
    print(f"Severity: {test_state.severity}")
    print("========================================\n")

    # 3. Invoke the Subgraph
    # This will trigger Node 1 (Vector DB Search) -> Node 2 (Gemini Analysis)
    try:
        final_state = medical_rag_subgraph.invoke(test_state)
    except Exception as e:
        print(f"❌ ERROR during execution: {e}")
        return

    # 4. Print the Results Beautifully
    print("\n========================================")
    print("📤 OUTPUT RESULTS:")
    print("========================================")
    
    print("\n📚 Retrieved Documents (From Vector DB):")
    for idx, doc in enumerate(final_state.get("rag_documents", []), 1):
        print(f"  {idx}. {doc}")
        
    print("\n🧠 Suspected Conditions (From Gemini 2.5 Flash):")
    conditions = final_state.get("suspected_conditions", [])
    
    # Pretty print the structured JSON output
    print(json.dumps(conditions, indent=2))
    print("\n✅ Test Complete!")

if __name__ == "__main__":
    run_test()