class DocReaderError(Exception):
    """Base application exception."""

class DocumentValidationError(DocReaderError):
    """Raised when file size, format, or page limits are exceeded."""

class DocumentParsingError(DocReaderError):
    """Raised when text extraction fails."""

class VectorStoreError(DocReaderError):
    """Raised when FAISS caching, building, or querying fails."""

class LLMGenerationError(DocReaderError):
    """Raised when Gemini API generation fails."""
