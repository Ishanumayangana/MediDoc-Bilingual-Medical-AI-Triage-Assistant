import os
import pandas as pd
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

CSV_PATH = "./data/Symptom2Disease.csv"

# Global variable to cache the retriever in RAM
_GLOBAL_RETRIEVER = None

def get_medical_retriever():
    """
    Initializes a local BM25 keyword retriever from the CSV dataset.
    Requires zero API keys and avoids all rate limits.
    """
    global _GLOBAL_RETRIEVER
    
    if _GLOBAL_RETRIEVER is not None:
        return _GLOBAL_RETRIEVER
        
    print("⏳ Building local BM25 Search Index from CSV... (Zero API calls)")
    
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Could not find dataset CSV at {CSV_PATH}")
        
    df = pd.read_csv(CSV_PATH)
    
    documents = []
    for _, row in df.iterrows():
        doc = Document(
            page_content=f"Symptoms reported: {row['text']}",
            metadata={"condition": row['label']}
        )
        documents.append(doc)
        
    # Build the BM25 index completely in memory
    retriever = BM25Retriever.from_documents(documents)
    
    # Configure it to pull the top 3 most relevant rows
    retriever.k = 3
    
    _GLOBAL_RETRIEVER = retriever
    print("✅ Local Search Index successfully built!")
    return _GLOBAL_RETRIEVER