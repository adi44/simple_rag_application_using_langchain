from langchain.vectorstores import Chroma
from langchain.embeddings import OpenAIEmbeddings
from config import OPENAI_API_KEY

PERSIST_DIRECTORY = "chromadb_data"


def get_retriever(k: int = 4):
    """
    Get a Chroma vector store retriever.

    Args:
        k (int): The number of top documents to retrieve.

    Returns:
        Chroma: The Chroma vector store retriever.
    """
    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
    vectordb = Chroma(
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embeddings
    )
    return vectordb.as_retriever(search_kwargs={"k": k})



