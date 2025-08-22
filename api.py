from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag.rag_chain import get_rag_chain, run_rag_chain

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # You can restrict this to specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    query: str

@app.post("/query")
async def query_rag_chain(request: QueryRequest):
    """
    Endpoint to query the RAG chain with a user-provided query.

    Args:
        request (QueryRequest): The request containing the query string.

    Returns:
        dict: The result from the RAG chain.
    """
    result = run_rag_chain(request.query)
    return result

@app.get("/")
async def root():
    """
    Root endpoint to check if the API is running.

    Returns:
        dict: A simple message indicating the API is running.
    """
    return {"message": "RAG API is running. Use POST /query to query the RAG chain."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)