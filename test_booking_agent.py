import os
from dotenv import load_dotenv

# Absolute top-level safety fallback for protobuf
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

from state import SupervisorState
from agents.booking import compiled_booking_graph

def run_llm_booking_test():
    print("🚀 Initializing AI-Powered Booking & Handoff Test...\n")
    
    # Load API keys for Gemini
    load_dotenv()
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        print("❌ ERROR: GEMINI_API_KEY missing from your .env file!")
        return

    # Scenario: A patient with classic diabetic symptoms routed to an Endocrinologist.
    # We MUST provide full context now because the LLM needs to read this to write the note.
    test_state = SupervisorState(
        patient_id="PID-9F8A2B",
        symptoms=["excessive thirst", "frequent urination", "blurry vision"],
        duration="2 weeks",
        severity="moderate",
        previous_diseases=["Hypertension"],
        current_medications=["Lisinopril 10mg"],
        suspected_conditions=[
            {
                "condition": "Type 2 Diabetes Mellitus",
                "confidence": 0.92,
                "reasoning": "Polydipsia and polyuria combined with blurry vision strongly suggest hyperglycemia."
            }
        ],
        recommended_specialty="Endocrinologist",
        risk_level="URGENT"
    )

    print("========================================")
    print("📥 MOCK STATE LOADED:")
    print(f"Patient ID: {test_state.patient_id}")
    print(f"Target Specialty: {test_state.recommended_specialty}")
    print(f"Symptoms: {test_state.symptoms}")
    print("========================================\n")

    print("🧠 Invoking compiled booking sub-graph... (Synthesizing Clinical Note)")
    
    try:
        final_state = compiled_booking_graph.invoke(test_state)
    except Exception as e:
        print(f"❌ ERROR during execution: {e}")
        return

    # Extract the proposal object
    proposal = final_state.get("proposed_appointment")

    print("\n========================================")
    print("📤 TEST RESULTS:")
    print("========================================")
    print(f"Booking Status:    {final_state.get('booking_status')}")
    
    if proposal:
        print(f"Doctor Proposed:   {proposal.doctor_name}")
        print(f"Hospital Match:    {proposal.hospital}")
        print(f"Scheduled Slot:    {proposal.date} at {proposal.time}")
        print("-" * 40)
        print("🩺 AI CLINICAL HANDOFF NOTE (For the Doctor):")
        print(f"{proposal.clinical_note}")
    else:
        print("Proposed Appointment: None")
        
    error_msg = final_state.get("error")
    if error_msg:
        print(f"Encountered Error: {error_msg}")
    print("========================================")
    print("\n✅ Test Complete!")

if __name__ == "__main__":
    run_llm_booking_test()