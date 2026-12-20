from typing import List
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

from src.config import config
from src.logger import get_logger
from src.exceptions import VectorStoreError

logger = get_logger(__name__)

class VectorStoreManager:
    def __init__(self):
        self.embeddings = GoogleGenerativeAIEmbeddings(model=config.EMBEDDING_MODEL)

    def get_or_create_index(self, batch_hash: str, chunks: List[Document]) -> tuple[FAISS, bool]:
        """Returns (FAISS_index, loaded_from_cache)."""
        index_path = config.CACHE_DIR / batch_hash
        try:
            if index_path.exists():
                logger.info(f"Cache hit for {batch_hash}. Loading FAISS index from disk.")
                store = FAISS.load_local(
                    str(index_path),
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                return store, True

            logger.info(f"Cache miss for {batch_hash}. Generating embeddings...")
            store = FAISS.from_documents(chunks, embedding=self.embeddings)
            store.save_local(str(index_path))
            return store, False
        except Exception as exc:
            logger.error(f"VectorStore failure: {exc}")
            raise VectorStoreError(f"Vector index operation failed: {exc}") from exc

    def similarity_search(self, vector_store: FAISS, query: str) -> List[Document]:
        try:
            return vector_store.similarity_search(query, k=config.TOP_K_RESULTS)
        except Exception as exc:
            logger.error(f"Similarity search failed: {exc}")
            raise VectorStoreError(f"Document retrieval failed: {exc}") from exc
