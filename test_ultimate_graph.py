import os
from dotenv import load_dotenv

# Bulletproof protobuf fallback
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
load_dotenv()

# Import your newly memorized graph
from workflow.graph import mediflow_app

def run_hitl_loop():
    print("🚀 Booting up the Ultimate Agentrix Workflow...")
    print("Type 'exit' or 'quit' to stop.\n")

    # The Thread ID is the secret sauce. This tells the MemorySaver 
    # to link all your terminal inputs to this specific state ledger.
    config = {"configurable": {"thread_id": "hackathon_demo_01"}}

    while True:
        # 1. Get the Human Input!
        user_text = input("\n🧑 You: ")
        
        if user_text.lower() in ["exit", "quit"]:
            print("Exiting workflow. Go win this hackathon!")
            break
            
        print("🤖 Agentrix is processing...")
        
        # 2. Pass the input into the graph. 
        # We only pass the new message; the MemorySaver handles the rest of the state!
        events = mediflow_app.stream(
            {"user_message": user_text}, 
            config=config, 
            stream_mode="values"
        )
        
        # 3. Read the final state from this execution run
        final_state = None
        for event in events:
            final_state = event
            
        # 4. Handle the AI's response based on where the graph paused
        if final_state:
            status = final_state.get("booking_status", "")
            questions = final_state.get("follow_up_questions", [])
            
            if status == "awaits_confirmation":
                proposal = final_state.get("proposed_appointment")
                print(f"\n🩺 CLINICAL SYSTEM: Dr. {proposal.doctor_name} at {proposal.hospital} is available at {proposal.time} on {proposal.date}.")
                print("Are you OK with this appointment time?")
                
            elif status == "confirmed":
                print("\n✅ BOOKING CONFIRMED!")
                print("========================================")
                print("📋 FINAL MEDICAL SUMMARY")
                print("========================================")
                print(final_state.get("final_summary"))
                break # End the chat!
                
            elif status == "terminated":
                print("\n❌ BOOKING TERMINATED BY USER.")
                break # End the chat!
                
            elif questions:
                # If the Supervisor asked a question (for symptoms or Patient ID), print it
                print(f"\n🩺 CLINICAL SYSTEM: {questions[-1]}")

if __name__ == "__main__":
    run_hitl_loop()