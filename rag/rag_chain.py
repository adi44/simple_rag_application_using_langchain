from langchain.chains import RetrievalQA
from langchain.chat_models import ChatOpenAI
from config import OPENAI_API_KEY
from rag.retriever import get_retriever


def get_rag_chain():
    """
    Create a RetrievalQA chain using ChatOpenAI and a Chroma retriever.

    Returns:
        RetrievalQA: The created RetrievalQA chain.
    """
    retriever = get_retriever()
    llm = ChatOpenAI(openai_api_key=OPENAI_API_KEY, temperature=0)
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )
    return qa_chain

def beautify_result(result):
    """
    Beautify the result from the RAG chain.

    Args:
        result (dict): The result from the RAG chain.

    Returns:
        dict: A dictionary containing the answer and source documents.
    """
    answer = result.get("result", "")
    source_documents = result.get("source_documents", [])
    sources = []
    for source in source_documents:
        metadata = source.metadata
        title = metadata.get("title", "Unknown Title")
        page = metadata.get("page", "Unknown Page")
        filename = metadata.get("source", "Unknown Source")
        snippet = source.page_content[:200]  # Get the first 200 characters as a snippet
        sources.append(f"{title} (Page {page}) - {filename}: {snippet}")
    if not sources:
        sources_str = "No sources found."
    else:
        sources_str = "\n".join(sources)

    # Return the answer and sources in a dictionary
    if not answer:
        answer = "No answer found." 
    
    return {
        "answer": answer,
        "sources": sources_str
    }

def run_rag_chain(query: str):
    """
    Run the RetrievalQA chain with a given query.

    Args:
        query (str): The input query string.

    Returns:
        dict: The result from the RetrievalQA chain.
    """
    qa_chain = get_rag_chain()
    result = qa_chain({"query": query})
    return beautify_result(result)