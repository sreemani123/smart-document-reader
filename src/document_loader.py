import hashlib
import io
from typing import List, Tuple
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import config
from src.logger import get_logger
from src.exceptions import DocumentValidationError, DocumentParsingError

logger = get_logger(__name__)

class DocumentProcessor:
    def __init__(self):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""]
        )

    @staticmethod
    def compute_batch_hash(files_data: List[Tuple[str, bytes]]) -> str:
        """Generates a unique SHA-256 hash for a set of uploaded files."""
        hasher = hashlib.sha256()
        for name, raw_bytes in sorted(files_data, key=lambda x: x[0]):
            hasher.update(name.encode("utf-8"))
            hasher.update(raw_bytes)
        return hasher.hexdigest()[:16]

    def _validate_bytes(self, filename: str, raw_bytes: bytes) -> None:
        if not raw_bytes:
            raise DocumentValidationError(f"'{filename}' is empty (0 bytes).")
        size_mb = len(raw_bytes) / (1024 * 1024)
        if size_mb > config.MAX_FILE_SIZE_MB:
            raise DocumentValidationError(
                f"'{filename}' ({size_mb:.1f} MB) exceeds the {config.MAX_FILE_SIZE_MB} MB limit."
            )

    def _parse_pdf(self, filename: str, raw_bytes: bytes) -> List[Document]:
        docs: List[Document] = []
        try:
            pdf = fitz.open(stream=raw_bytes, filetype="pdf")
            if pdf.is_encrypted:
                raise DocumentValidationError(f"'{filename}' is password-protected.")
            if len(pdf) > config.MAX_PAGES_PER_DOC:
                raise DocumentValidationError(
                    f"'{filename}' has {len(pdf)} pages (max allowed: {config.MAX_PAGES_PER_DOC})."
                )

            for page_num, page in enumerate(pdf, start=1):
                text = page.get_text()
                if not text.strip():
                    try:
                        pix = page.get_pixmap()
                        img = Image.open(io.BytesIO(pix.tobytes("png")))
                        text = pytesseract.image_to_string(img)
                    except Exception:
                        text = ""

                if text.strip():
                    docs.append(
                        Document(
                            page_content=text.strip(),
                            metadata={"source": filename, "page": page_num}
                        )
                    )
            return docs
        except DocumentValidationError:
            raise
        except Exception as exc:
            logger.error(f"PDF parse error on {filename}: {exc}")
            raise DocumentParsingError(f"Could not parse '{filename}': {exc}") from exc

    def process_files(self, uploaded_files) -> Tuple[str, List[Document]]:
        if not uploaded_files:
            raise DocumentValidationError("Please upload at least one document.")

        files_data: List[Tuple[str, bytes]] = []
        for f in uploaded_files:
            raw_bytes = f.getvalue()
            self._validate_bytes(f.name, raw_bytes)
            files_data.append((f.name, raw_bytes))

        batch_hash = self.compute_batch_hash(files_data)
        all_docs: List[Document] = []

        for filename, raw_bytes in files_data:
            logger.info(f"Extracting text from {filename}")
            if filename.lower().endswith(".pdf"):
                all_docs.extend(self._parse_pdf(filename, raw_bytes))
            elif filename.lower().endswith(".txt"):
                text = raw_bytes.decode("utf-8", errors="ignore").strip()
                if text:
                    all_docs.append(Document(page_content=text, metadata={"source": filename, "page": 1}))
            else:
                raise DocumentValidationError(f"Unsupported format for '{filename}'.")

        if not all_docs:
            raise DocumentParsingError("No readable text found in the uploaded file(s).")

        chunks = self.splitter.split_documents(all_docs)
        logger.info(f"Created {len(chunks)} chunks (batch_hash={batch_hash})")
        return batch_hash, chunks
