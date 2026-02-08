from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from rag_engine import GreenGuideRAG
import uvicorn

# Global variable to hold our AI engine
rag_engine = None

# 1. Define the Startup/Shutdown logic
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load the model
    global rag_engine
    print("🚀 Loading GreenGuide RAG Engine...")
    try:
        rag_engine = GreenGuideRAG()
        print("✅ RAG Engine loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading RAG Engine: {e}")
    
    yield  # The application runs here
    
    # Shutdown: Cleanup (if needed)
    print("🛑 Shutting down GreenGuide...")

# 2. Initialize the App with the lifespan
app = FastAPI(title="GreenGuide API", lifespan=lifespan)

# 3. Allow Frontend to talk to Backend (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    message: str

@app.get("/")
def home():
    return {"status": "GreenGuide API is running"}

@app.post("/chat")
def chat_endpoint(request: QueryRequest):
    if not rag_engine:
        raise HTTPException(status_code=500, detail="RAG Engine not initialized")
    
    try:
        response = rag_engine.get_answer(request.message)
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)