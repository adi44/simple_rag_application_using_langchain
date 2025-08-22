from rag.data import load_documents_from_directory, chunk_documents, create_documents_from_texts
from rag.vectorstore import create_vectorstore, load_vectorstore
from rag.retriever import get_retriever
from rag.rag_chain import get_rag_chain, run_rag_chain

def main():
    # Load documents from a directory
    directory = "./documents"
    documents = load_documents_from_directory(directory)

    # Chunk documents into smaller pieces
    chunked_documents = chunk_documents(documents)

    print(f"Loaded and chunked {len(chunked_documents)} documents.")

    for i, doc in enumerate(chunked_documents):
        print(f"Document {i+1} metadata: {doc.metadata}")
        print(f"Document {i+1} content (first 500 chars): {doc.page_content}")
        print("-" * 80)

    # Optionally, load the vector store later
    loaded_vectorstore = load_vectorstore()

    print("Vector store created and loaded successfully.")

    # Example query to test the RAG chain
    query = "What is Research methodology used in the document?"
    result = run_rag_chain(query)
    print("RAG Chain Result:")
    print(result)



if __name__ == "__main__":
    main()