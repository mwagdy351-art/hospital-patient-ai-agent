from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.agent import agent_service
from src.rag import add_uploaded_file, get_store

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Hospital Patient AI Agent", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class ChatRequest(BaseModel):
    message: str
    session_id: str = "hospital-session-1"


class ChatResponse(BaseModel):
    reply: str
    tools_used: list[str]


@app.on_event("startup")
def on_startup():
    get_store()


@app.get("/")
def serve_home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/sources")
def list_sources():
    store = get_store()
    return {
        "sources": store.list_sources(),
        "total_chunks": len(store.chunks),
    }


@app.post("/api/upload")
async def upload_patient_pdf(file: UploadFile = File(...)):
    filename = (file.filename or "").strip()
    ext = Path(filename).suffix.lower()
    if ext not in {".pdf", ".txt", ".md"}:
        raise HTTPException(
            status_code=400,
            detail="يرجى رفع ملف بصيغة PDF أو TXT أو MD فقط.",
        )

    raw_bytes = await file.read()
    info = add_uploaded_file(filename, raw_bytes)
    return {
        "ok": True,
        **info,
        "message": f"تم رفع ملف '{info['filename']}' وتحويله إلى متجهات (Embeddings) وتخزينه في Qdrant Vector DB بنجاح (إجمالي المقاطع: {info['total_chunks']}).",
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    try:
        res = agent_service.chat(req.message, session_id=req.session_id)
        return ChatResponse(**res)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent error: {str(e)}")
