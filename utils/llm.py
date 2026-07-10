from langchain_google_genai import ChatGoogleGenerativeAI
from config import GOOGLE_API_KEY, LLM_MODEL

def get_llm(temperature=0.2):
    """Return a Gemini chat model configured for the project."""
    model_kwargs = {"model": LLM_MODEL, "temperature": temperature}
    if GOOGLE_API_KEY:
        model_kwargs["google_api_key"] = GOOGLE_API_KEY
    return ChatGoogleGenerativeAI(**model_kwargs)
