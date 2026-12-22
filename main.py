from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from database import init_db, save_chat, get_history
from rag_engine import answer_question

app = FastAPI(title="KLH Academic Rules RAG Assistant")
init_db()

app.mount("/static", StaticFiles(directory="static"), name="static")

class QueryRequest(BaseModel):
    query: str
    session_id: str = "default_session"

@app.get("/")
def serve_home():
    return FileResponse("static/index.html")

@app.post("/api/chat")
def chat_endpoint(req: QueryRequest):
    result = answer_question(req.query)
    save_chat(req.session_id, req.query, result["answer"], result["citations"], result["out_of_scope"])
    return result

@app.get("/api/history/{session_id}")
def history_endpoint(session_id: str):
    return {"history": get_history(session_id)}