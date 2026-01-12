# 🧠 Multi-Agent RAG System

An autonomous multi-agent AI system using Gemini and ChromaDB that can:
- Plan
- Retrieve
- Validate
- Self-correct
- Answer using enterprise documents

## Features
- Planner–Executor–Validator agents
- RAG over PDFs
- Live agent trace
- Evaluation metrics
- Chat history
- Hallucination control

## Tech Stack
- Gemini (Google)
- LangChain
- ChromaDB
- Streamlit

## How to run
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
set GOOGLE_API_KEY=your_key
streamlit run app.py
