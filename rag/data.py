from langchain.document_loaders import PyMuPDFLoader
from langchain.schema import Document
from typing import List
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os

# Step 1: Load documents from a directory
# Step 2: Chunk documents into smaller pieces
# Step 3: Create embeddings for the chunks
# Step 4: Store the embeddings in a vector store
def load_documents_from_directory(directory: str) -> List[Document]:
    """
    Load documents from a specified directory.

    Args:
        directory (str): The path to the directory containing documents.

    Returns:
        List[Document]: A list of Document objects loaded from the directory.
    """
    documents = []
    for filename in os.listdir(directory):
        if filename.endswith(".pdf"):
            loader = PyMuPDFLoader(os.path.join(directory, filename))
            documents.extend(loader.load())
    return documents


def chunk_documents(documents: List[Document], chunk_size: int = 3000, chunk_overlap: int = 200) -> List[Document]:
    """
    Chunk documents into smaller pieces.

    Args:
        documents (List[Document]): A list of Document objects to be chunked.
        chunk_size (int): The size of each chunk.
        chunk_overlap (int): The overlap between chunks.

    Returns:
        List[Document]: A list of chunked Document objects.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return text_splitter.split_documents(documents)


def create_documents_from_texts(texts: List[str]) -> List[Document]:
    """
    Create Document objects from a list of texts.

    Args:
        texts (List[str]): A list of text strings to be converted into Document objects.

    Returns:
        List[Document]: A list of Document objects created from the texts.
    """
    return [Document(page_content=text, metadata={"source": f"text_{i}"}) for i, text in enumerate(texts)]





