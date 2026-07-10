# 🩺 MediDoc

MediDoc is a bilingual medical AI triage assistant built with Streamlit, LangGraph, LangChain, Gemini, and SQLite. It is designed to feel like a practical health-tech product rather than a demo: users can type, speak, switch between English and Sinhala, edit a previous input, and move through a structured triage workflow that routes to history lookup, RAG, risk assessment, specialist matching, booking, and final summary generation.

## Why this project is interesting

- It combines conversational AI with a real workflow graph instead of a single prompt-response loop.
- It supports typed and voice-based input in the same UI.
- It handles both English and Sinhala prompts.
- It persists patient, booking, and doctor data in SQLite instead of JSON files.
- It uses local retrieval plus LLM reasoning, which is closer to how production health assistants are actually designed.

## Technology Stack

### Frontend and UX

- Streamlit for the interactive medical chat interface.
- Custom CSS for medical-themed styling and black chat text.
- `st.chat_input` for typed prompts.
- `st.audio_input` for browser microphone capture.

### AI and Agent Orchestration

- LangGraph for the multi-step agent workflow.
- LangChain for prompting, structured output, and model integration.
- `langchain-google-genai` for Gemini chat model access.
- Google Gemini for triage reasoning, structured extraction, and summary generation.
- Google GenAI Python SDK for voice transcription.
- Pydantic for typed state and structured LLM outputs.

### Retrieval and Knowledge Layer

- BM25 retrieval for the symptom-to-disease knowledge base.
- `rank-bm25` as the BM25 engine.
- Pandas for loading the medical dataset from CSV.
- `langchain_community` retriever wrappers.

### Persistence and Data

- SQLite for patients, doctors, bookings, and consultation summaries.
- Python `sqlite3` helpers for database bootstrap and upserts.
- `data/Symptom2Disease.csv` for medical retrieval.

### Environment and Runtime

- `python-dotenv` for `.env` loading.
- Python 3.13.
- Streamlit runtime for local execution.

## Workflow

1. The user selects a language mode: Auto, English, or Sinhala.
2. The user chooses either typed input or voice input.
3. Voice is transcribed into text before entering the agent graph.
4. The supervisor agent decides whether to route directly to booking or start symptom triage.
5. Patient history, RAG, risk assessment, specialist matching, and booking run as a pipeline.
6. The assistant generates a final clinical summary and stores it in SQLite.
7. If the answer is not satisfying, the user can edit the last input and regenerate the result.

## Repository Layout

- `app.py` - Streamlit UI and prompt orchestration.
- `agents/` - LangGraph nodes for triage, history, retrieval, booking, and summary.
- `utils/db_utils.py` - SQLite storage and seed helpers.
- `utils/llm.py` - Gemini client factory.
- `utils/voice_utils.py` - Voice transcription helper.
- `utils/rag_utils.py` - BM25 retriever.
- `workflow/graph.py` - Workflow assembly.
- `state.py` - Shared state models.
- `data/medi_friend.db` - SQLite database.
- `data/Symptom2Disease.csv` - Symptom-to-disease dataset.
- `src/Medical_Assistance/` - Typed package namespace.

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment variables

Create or update a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key_here
GEMINI_API_KEY=your_google_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```

If both keys are present, the app prefers `GOOGLE_API_KEY`.

### 3. Run the app

```bash
streamlit run app.py
```

## Usage Tips

- Use the language buttons at the top to switch between Auto, English, and Sinhala.
- Choose whether you want to type or speak before sending a prompt.
- Use the microphone when you want to describe symptoms faster.
- Open the edit panel if you want to revise the last prompt and regenerate a better answer.

## Data Storage

MediDoc no longer uses JSON files for patient or booking storage. All structured app data is saved in SQLite at:

- `data/medi_friend.db`

The retrieval dataset remains in:

- `data/Symptom2Disease.csv`

## Troubleshooting

- If the app complains about a missing Gemini key, confirm `.env` contains `GOOGLE_API_KEY` or `GEMINI_API_KEY`.
- If BM25 retrieval fails, install the missing dependency with:

```bash
pip install rank-bm25
```

- If voice input does not work, make sure the browser allows microphone access.


