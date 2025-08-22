from langchain.vectorstores import Chroma
from langchain.embeddings import OpenAIEmbeddings
from langchain.schema import Document
from typing import List
from config import OPENAI_API_KEY


PERSIST_DIRECTORY = "chromadb_data"


def create_vectorstore(documents: List[Document]) -> Chroma:
    """
    Create a Chroma vector store from the provided documents.

    Args:
        documents (List[Document]): A list of Document objects to be embedded and stored.

    Returns:
        Chroma: The created Chroma vector store.
    """
    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
    vectordb = Chroma.from_documents(
        documents,
        embeddings,
        persist_directory=PERSIST_DIRECTORY
    )
    vectordb.persist()
    return vectordb


def load_vectorstore() -> Chroma:
    """
    Load the Chroma vector store from the persistent directory.

    Returns:
        Chroma: The loaded Chroma vector store.
    """
    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
    vectordb = Chroma(
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embeddings
    )
    return vectordb