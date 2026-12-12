import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

load_dotenv(override=True)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
VECTOR_DB_DIR = DATA_DIR / "vector_db"
COLLECTION_NAME = "hospital_patient_records"


def chunk_text(text: str, chunk_size: int = 650, chunk_overlap: int = 130) -> list[str]:
    """Split text into overlapping chunks so patient details are never lost at boundaries."""
    cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not cleaned:
        return []
    chunks = []
    start = 0
    step = max(1, chunk_size - chunk_overlap)
    while start < len(cleaned):
        end = start + chunk_size
        chunks.append(cleaned[start:end])
        if end >= len(cleaned):
            break
        start += step
    return chunks


def extract_pdf_text(pdf_path: Path) -> str:
    """Extract text page by page from an uploaded PDF file."""
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        if txt:
            pages.append(f"[صفحة {i}]\n{txt}")
    return "\n\n".join(pages)


class HospitalVectorStore:
    """Qdrant Vector Database with Gemini Embeddings and chunk overlap for RAG."""

    def __init__(self, data_dir: Path = DATA_DIR):
        self.data_dir = data_dir
        self.client = QdrantClient(path=str(VECTOR_DB_DIR))
        self.embeddings = self._init_embeddings()
        self.chunks = self._load_all_chunks()
        self._index_chunks()

    def _init_embeddings(self):
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            return None
        return GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=api_key,
        )

    def _load_all_chunks(self) -> list[str]:
        if not self.data_dir.exists():
            return []
        all_chunks: list[str] = []

        # Load .txt / .md files
        for txt_file in sorted(
            list(self.data_dir.glob("*.txt")) + list(self.data_dir.glob("*.md"))
        ):
            text = txt_file.read_text(encoding="utf-8", errors="ignore")
            for c in chunk_text(text, chunk_size=650, chunk_overlap=130):
                all_chunks.append(f"[المصدر: {txt_file.name}]\n{c}")

        # Load .pdf files
        for pdf_file in sorted(self.data_dir.glob("*.pdf")):
            text = extract_pdf_text(pdf_file)
            for c in chunk_text(text, chunk_size=650, chunk_overlap=130):
                all_chunks.append(f"[المصدر: {pdf_file.name}]\n{c}")

        return all_chunks

    def _index_chunks(self) -> None:
        if not self.chunks or self.embeddings is None:
            return
        vectors = self.embeddings.embed_documents(self.chunks)
        if not vectors:
            return
        dim = len(vectors[0])
        self.client.recreate_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        points = [
            PointStruct(id=idx + 1, vector=vec, payload={"text": chunk})
            for idx, (vec, chunk) in enumerate(zip(vectors, self.chunks))
        ]
        self.client.upsert(collection_name=COLLECTION_NAME, points=points)

    def search(self, query: str, top_k: int = 4) -> str:
        if not self.chunks:
            return "لا توجد ملفات مرضى مرفوعة حالياً في قاعدة البيانات."
        if self.embeddings is None:
            return "\n\n---\n\n".join(self.chunks[:top_k])

        collections = [c.name for c in self.client.get_collections().collections]
        if COLLECTION_NAME not in collections:
            self._index_chunks()

        q_vec = self.embeddings.embed_query(query)
        hits = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=q_vec,
            limit=top_k,
        ).points
        results = [
            f"(درجة التطابق: {h.score:.2f})\n{h.payload['text']}"
            for h in hits
            if h.payload and "text" in h.payload
        ]
        if not results:
            results = self.chunks[:top_k]
        return "\n\n---\n\n".join(results)

    def list_sources(self) -> list[str]:
        if not self.data_dir.exists():
            return []
        files = (
            list(self.data_dir.glob("*.pdf"))
            + list(self.data_dir.glob("*.txt"))
            + list(self.data_dir.glob("*.md"))
        )
        return sorted(f.name for f in files)


_store: HospitalVectorStore | None = None


def get_store() -> HospitalVectorStore:
    global _store
    if _store is None:
        _store = HospitalVectorStore()
    return _store


def add_uploaded_file(filename: str, raw_bytes: bytes) -> dict:
    """Save an uploaded PDF/TXT/MD file and re-index Qdrant Vector DB."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name
    target = DATA_DIR / safe_name
    target.write_bytes(raw_bytes)

    global _store
    _store = HospitalVectorStore()
    return {
        "filename": safe_name,
        "total_chunks": len(_store.chunks),
        "sources": _store.list_sources(),
    }


def search_patient_records(query: str) -> str:
    return get_store().search(query, top_k=4)
