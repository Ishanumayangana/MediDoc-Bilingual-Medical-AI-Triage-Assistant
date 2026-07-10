# test_risk_assessment.py
from state import SupervisorState
from agents.risk_assessment import compiled_risk_graph

def run_isolated_test():
    print("🚀 Running external execution test for Risk Assessment Sub-Graph...")
    
    # Simulate an incoming emergency payload
    test_state = SupervisorState(
        symptoms=["Severe retrosternal chest pain", "Shortness of breath"],
        previous_diseases=["Ischemic Heart Disease", "Type 2 Diabetes"],
        suspected_conditions=[{"condition": "Acute Myocardial Infarction", "confidence": "high"}]
    )
    
    print("\nInvoking compiled sub-graph directly...")
    final_state = compiled_risk_graph.invoke(test_state)
    
    print("\n--- TEST RESULTS ---")
    print(f"Risk Level Assessed: {final_state.get('risk_level')}")
    print(f"Explanation:         {final_state.get('risk_explanation')}")
    print("--------------------")

if __name__ == "__main__":
    run_isolated_test()
