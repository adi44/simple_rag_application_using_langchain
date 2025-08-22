from langchain.embeddings import OpenAIEmbeddings
from config import OPENAI_API_KEY


def get_openai_embeddings() -> OpenAIEmbeddings:
    """
    Get an instance of OpenAIEmbeddings with the API key from the configuration.

    Returns:
        OpenAIEmbeddings: An instance of OpenAIEmbeddings.
    """
    return OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)