"""
engine/document_processor.py
Extracts plain text from various file types.
Returns a list of (page_number, text) tuples so page metadata is preserved.

Supported:
  .pdf     – agentic ocr through Gemini if text extraction fails
  .docx    – python-docx
  .doc     – handled as plain-text (advise converting upstream)
  .txt     – direct read
  .md      – markdown → stripped text
  .png/.jpg/.jpeg/.tiff/.bmp  – Gemini Vision OCR
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import NamedTuple
from pydantic.dataclasses import dataclass
from core.config import get_settings
from core.logging_config import logger
from engine.llm_client import get_llm_router

import shutil
import subprocess
import tempfile

from typing import Optional

class PageText(NamedTuple):
    page: int          # 0-based page / section index
    text: str
    char_offset: int   # cumulative character offset in document


class ExtractionResult(NamedTuple):
    pages: list[PageText]
    full_text: str
    mime_type: str
    file_size: int
    checksum: str      # SHA-256
    target_path: Optional[Path] = None  # For tracking temp files that need cleanup after processing
    batch_temp_files: Optional[dict] = None  # Maps batch_number to temp PDF file path

@dataclass
class PageContent:
    """OCR-extracted (or raw) text for a single page, ready for chunking."""
    text: str
    page: int
    char_offset: int = 0

# MIME types rendered via fitz before OCR
_PDF_MIMES   = {"application/pdf", "application/x-pdf"}

# ── helpers ──────────────────────────────────────────────────────────────────

# engine/document_processor.py

async def _ocr_page_batch_via_llm(
    file_path: Path,
    raw_pages: list,
    mime_type: Optional[str]
) -> list[PageContent]:
    """
    Slices the requested pages from a PDF and sends them to Gemini for OCR.
    """
    mime = (mime_type or "").lower()
    is_pdf = mime in _PDF_MIMES or file_path.suffix.lower() == ".pdf"

    # If it's an image or txt file, we can fall back to the old raw text behavior
    # (Or you could extend LLMClient to handle single images here too)
    if not is_pdf:
        logger.debug("Not a PDF, skipping LLM OCR for {}", file_path.name)
        return [PageContent(text=p.text, page=p.page, char_offset=p.char_offset) for p in raw_pages]

    import fitz  # PyMuPDF
    import asyncio
    
    start_idx = raw_pages[0].page - 1
    end_idx = raw_pages[-1].page - 1
    num_pages = len(raw_pages)
    loop = asyncio.get_event_loop()

    # Slice the PDF in a thread to avoid blocking the event loop with file I/O
    def slice_pdf_to_bytes() -> bytes:
        src_doc = fitz.open(str(file_path))
        slice_doc = fitz.open()
        slice_doc.insert_pdf(src_doc, from_page=start_idx, to_page=end_idx)
        pdf_data = slice_doc.write()
        slice_doc.close()
        src_doc.close()
        return pdf_data

    pdf_bytes = await loop.run_in_executor(None, slice_pdf_to_bytes)

    # Call the LLM (Using get_llm_router since Gemini Flash is perfect for this)
    llm = get_llm_router()
    extracted_texts = await llm.ocr_pdf_batch(pdf_bytes, num_pages=num_pages)

    # Map the returned texts back to PageContent objects
    results: list[PageContent] = []
    for p, text in zip(raw_pages, extracted_texts):
        # Fallback to the DocumentProcessor's raw text if the LLM returned empty for a page
        final_text = text.strip() if text.strip() else p.text
        results.append(PageContent(text=final_text, page=p.page, char_offset=p.char_offset))

    return results

async def summarize_document(document_title: str, full_text: str) -> str:
    """
    Summarize document content with title using the configured LLM provider.
    
    Args:
        document_title: Name/title of the document
        full_text: Full text content of the document
    
    Returns:
        str: Summary text with title included (max 400 characters)
             Format: **[Summary Title]**\n[Summary Content]
    """
    if not full_text.strip():
        return ""
    
    llm = get_llm_router()
    
    # Import prompt templates
    from engine.prompt_templates import DOCUMENT_SUMMARY_SYSTEM, DOCUMENT_SUMMARY_USER
    
    system_prompt = DOCUMENT_SUMMARY_SYSTEM
    
    user_prompt = DOCUMENT_SUMMARY_USER.substitute(
        document_title=document_title,
        full_text=full_text[:8000]  # Limit context
    )
    
    try:
        response = await llm.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=512,
            temperature=0.3,
        )
        
        # Guard: handle None or non-string response
        if not response:
            return ""
        
        response_text = response.strip() if isinstance(response, str) else str(response)
        
        # Ensure max 400 characters
        summary = response_text[:400]
        
        return summary
            
    except Exception as e:
        logger.error("Summarization failed: {}", e)
        return ""

def _convert_to_pdf_libreoffice(input_path: Path) -> Path:
    """
    Sử dụng LibreOffice (soffice) để chuyển đổi .doc/.docx sang .pdf.
    Yêu cầu: Hệ thống đã cài đặt libreoffice.
    """
    if not shutil.which("soffice"):
        logger.error("Không tìm thấy LibreOffice (soffice). Vui lòng cài đặt trên OS.")
        raise RuntimeError("LibreOffice chưa được cài đặt.")

    settings = get_settings()
    temp_dir = settings.MEDIA_DIR / "temp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Chạy lệnh convert headless
        subprocess.run([
            "soffice",
            "--headless",
            "--convert-to", "pdf",
            "--outdir", str(temp_dir),
            str(input_path)
        ], capture_output=True, text=True, check=True)
        
        pdf_path = temp_dir / (input_path.stem + ".pdf")
        
        # Verify the PDF was actually created and is not empty
        if not pdf_path.exists():
            logger.error("LibreOffice conversion succeeded but output file not found: {}", pdf_path)
            raise RuntimeError(f"PDF conversion output not found: {pdf_path}")
        
        file_size = pdf_path.stat().st_size
        if file_size == 0:
            logger.error("LibreOffice created empty PDF: {} (0 bytes)", pdf_path)
            raise RuntimeError(f"LibreOffice created empty PDF file (0 bytes)")
        
        logger.info("LibreOffice conversion successful: {} → {} ({} bytes)", input_path.name, pdf_path.absolute(), file_size)
        logger.debug("PDF conversion successful: {} bytes", file_size)
        return pdf_path
        
    except subprocess.CalledProcessError as e:
        logger.error("LibreOffice conversion failed: {}", e.stderr)
        raise RuntimeError(f"Lỗi convert {input_path.name} sang PDF.")

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_text(text: str) -> str:
    """
    Vietnamese-aware text normalisation:
    - Unicode NFC compose (handles pre-composed vs. decomposed diacritics)
    - Collapse whitespace / remove zero-width chars
    - Keep newlines for paragraph boundary detection
    """
    # Guard: handle None or non-string input
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    
    text = unicodedata.normalize("NFC", text)
    # Remove zero-width and control characters (keep newlines/tabs)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Collapse multiple spaces / tabs → single space
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ consecutive newlines → 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _detect_mime(path: Path) -> str:
    """Best-effort MIME detection without python-magic (optional dep)."""
    suffix = path.suffix.lower()
    mapping = {
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".doc": "application/msword",
        ".txt": "text/plain",
        ".md": "text/markdown",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".tiff": "image/tiff",
        ".tif": "image/tiff",
        ".bmp": "image/bmp",
    }
    try:
        import magic
        return magic.from_file(str(path), mime=True)
    except Exception:
        return mapping.get(suffix, "application/octet-stream")


# ── per-type extractors ───────────────────────────────────────────────────────

# def _extract_pdf(path: Path) -> list[PageText]:
#     try:
#         from pypdf import PdfReader
#     except ImportError:
#         raise ImportError("pypdf not installed. Run: pip install pypdf")

#     reader = PdfReader(str(path))
#     pages: list[PageText] = []
#     offset = 0
#     for i, page in enumerate(reader.pages):
#         raw = page.extract_text() or ""
#         # Fallback to OCR if page is image-only
#         if not raw.strip():
#             raw = _ocr_pdf_page(page)
#         text = _normalize_text(raw)
#         pages.append(PageText(page=i, text=text, char_offset=offset))
#         offset += len(text) + 1  # +1 for '\n' separator
#     return pages


# def _gemini_ocr(image_bytes: bytes, mime_type: str = "image/jpeg") -> str:
#     """Sử dụng Gemini để trích xuất văn bản từ hình ảnh/scan."""
#     client = get_genai_client()
#     settings = get_settings()
    
#     prompt = "Trích xuất toàn bộ văn bản trong ảnh này. Giữ nguyên định dạng và xuống dòng. Output chỉ trả về nội dung văn bản."
    
#     try:
#         response = client.models.generate_content(
#             model=settings.GEMINI_OCR_MODEL,
#             contents=[
#                 types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
#                 prompt
#             ]
#         )
#         return response.text or ""
#     except Exception as e:
#         logger.error("Gemini OCR failed: {}", e)
#         return ""

# def _ocr_pdf_page(page) -> str:
#     """OCR trang PDF bằng cách gửi ảnh qua Gemini."""
#     try:
#         # Lấy hình ảnh đầu tiên từ trang (pypdf)
#         if not page.images:
#             return ""
            
#         img_file = page.images[0]
#         # Chuyển đổi sang định dạng chuẩn để gửi API
#         return _gemini_ocr(img_file.data, mime_type="image/jpeg")
#     except Exception as e:
#         logger.debug("OCR fallback via Gemini failed: {}", e)
#     return ""

# def _convert_to_pdf(input_path: Path) -> Path:
#     """
#     Uses the system's LibreOffice installation to convert .doc/.docx to .pdf.
#     """
#     # Check if LibreOffice is actually installed on the system
#     if not shutil.which("soffice"):
#         logger.error("LibreOffice (soffice) not found. Please install it on the OS.")
#         raise RuntimeError("LibreOffice not installed. Cannot convert .doc/.docx")

#     temp_dir = Path(tempfile.gettempdir())
    
#     try:
#         # Run the 'soffice' command in headless mode (no GUI)
#         result = subprocess.run([
#             "soffice",
#             "--headless",
#             "--convert-to", "pdf",
#             "--outdir", str(temp_dir),
#             str(input_path)
#         ], capture_output=True, text=True, check=True)
        
#         # The output file has the same name but .pdf suffix
#         pdf_path = temp_dir / (input_path.stem + ".pdf")
#         return pdf_path
        
#     except subprocess.CalledProcessError as e:
#         logger.error("LibreOffice conversion failed: {}", e.stderr)
#         raise RuntimeError(f"Failed to convert {input_path.name} to PDF.")

# def _extract_via_gemini_vision(path: Path, mime_type: str) -> list[PageText]:
#     """
#     Sends a file (PDF or Image) directly to Gemini for OCR.
#     This handles handwriting and complex layouts better than electronic extraction.
#     """
#     client = get_genai_client()
#     settings = get_settings()
    
#     # We use a prompt that specifically asks for handwriting and layout preservation
#     prompt = (
#         "Trích xuất toàn bộ văn bản từ tài liệu này, bao gồm cả chữ viết tay. "
#         "Giữ nguyên định dạng, bảng biểu và xuống dòng. "
#         "Chỉ trả về nội dung văn bản đã trích xuất."
#     )
    
#     with open(path, "rb") as f:
#         file_data = f.read()

#     try:
#         response = client.models.generate_content(
#             model=settings.GEMINI_OCR_MODEL,
#             contents=[
#                 types.Part.from_bytes(data=file_data, mime_type=mime_type),
#                 prompt
#             ]
#         )
#         text = _normalize_text(response.text or "")
#         # Since API returns one block for the whole file, we treat it as page 0 
#         # or split by form feeds if Gemini inserts them.
#         return [PageText(page=0, text=text, char_offset=0)]
#     except Exception as e:
#         logger.error("Gemini Vision OCR failed for {}: {}", path.name, e)
#         return []

# def _extract_docx(path: Path) -> list[PageText]:
#     """
#     Updated: Converts Word docs to PDF then uses Gemini OCR to 
#     ensure handwriting is captured.
#     """
#     logger.info("Converting {} to PDF for OCR processing...", path.name)
#     pdf_path = _convert_to_pdf(path)
    
#     try:
#         # Use the specialized Gemini Vision extractor on the converted PDF
#         return _extract_via_gemini_vision(pdf_path, "application/pdf")
#     finally:
#         # Clean up the temporary PDF
#         if pdf_path.exists():
#             pdf_path.unlink()



# def _extract_text(path: Path) -> list[PageText]:
#     text = _normalize_text(path.read_text(encoding="utf-8", errors="replace"))
#     return [PageText(page=0, text=text, char_offset=0)]


# def _extract_markdown(path: Path) -> list[PageText]:
#     try:
#         import markdown
#         from html.parser import HTMLParser

#         class _MLStripper(HTMLParser):
#             def __init__(self):
#                 super().__init__()
#                 self._buf: list[str] = []
#             def handle_data(self, d):
#                 self._buf.append(d)
#             def get_text(self):
#                 return " ".join(self._buf)

#         raw_md = path.read_text(encoding="utf-8", errors="replace")
#         html = markdown.markdown(raw_md)
#         s = _MLStripper()
#         s.feed(html)
#         plain = _normalize_text(s.get_text())
#     except ImportError:
#         plain = _normalize_text(path.read_text(encoding="utf-8", errors="replace"))

#     return [PageText(page=0, text=plain, char_offset=0)]


# def _extract_image(path: Path) -> list[PageText]:
#     """Trích xuất text từ file ảnh bằng Gemini Vision."""
#     logger.info("Extracting text from image via Gemini: {}", path.name)
    
#     with open(path, "rb") as f:
#         image_data = f.read()
    
#     # Detect mime type thực tế cho API
#     mime_type = _detect_mime(path)
    
#     raw = _gemini_ocr(image_data, mime_type=mime_type)
#     text = _normalize_text(raw)
    
#     return [PageText(page=0, text=text, char_offset=0)]
# ── public entry point ────────────────────────────────────────────────────────

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}
_SUPPORTED_SUFFIXES = {".pdf", ".docx", ".doc", ".txt", ".md"} | _IMAGE_SUFFIXES
    
def _get_pdf_structure(path: Path) -> tuple[list[PageText], Optional[dict]]:
    """
    Phase 1: Gets page count metadata and pre-slices PDF into batch files.
    
    Returns:
        (pages, batch_temp_files) where:
        - pages: List of PageText with empty text
        - batch_temp_files: Dict mapping batch_number to temp PDF file path (or None if already sliced)
    """
    import time
    import fitz
    
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ImportError("pypdf not installed. Run: pip install pypdf")

    # For converted PDFs (DOCX→PDF), wait for file to be fully written and readable
    max_wait = 10.0
    start_time = time.time()
    reader = None
    page_count = 0
    
    while time.time() - start_time < max_wait:
        try:
            # Attempt to open and validate the PDF
            reader = PdfReader(str(path))
            page_count = len(reader.pages)
            
            if page_count == 0:
                raise ValueError("PDF has 0 pages")
            
            logger.debug("PDF validated successfully ({} pages) after {:.1f}s", page_count, time.time() - start_time)
            
            # Close the reader to release file handle before returning
            reader = None
            
            # Extra buffer time for file system to fully flush
            time.sleep(0.3)
            break
            
        except Exception as e:
            elapsed = time.time() - start_time
            reader = None  # Release reader on error
            if elapsed > max_wait:
                logger.error("PDF still not readable after {:.1f}s: {}", max_wait, e)
                raise RuntimeError(f"Converted PDF not readable: {path} – {e}")
            logger.debug("PDF not yet ready, retrying in 0.5s... ({:.1f}s elapsed)", elapsed)
            time.sleep(0.5)
    
    if page_count == 0:
        raise RuntimeError(f"Timeout waiting for PDF to be fully written: {path}")
    
    # ── Pre-slice PDF into batch files ──────────────────────────────────────────
    settings = get_settings()
    temp_dir = settings.MEDIA_DIR / "temp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    batch_temp_files = {}
    batch_size = settings.PAGE_BATCH_SIZE  # Usually 10
    
    src_doc = fitz.open(str(path))
    
    for batch_num in range(1, ((page_count + batch_size - 1) // batch_size) + 1):
        start_idx = (batch_num - 1) * batch_size
        end_idx = min(batch_num * batch_size - 1, page_count - 1)
        
        temp_pdf_name = f"pdf_batch_{batch_num}.pdf"
        temp_pdf_path = temp_dir / temp_pdf_name
        
        try:
            # Create slice doc and write to temp file
            slice_doc = fitz.open()
            slice_doc.insert_pdf(src_doc, from_page=start_idx, to_page=end_idx)
            slice_doc.save(str(temp_pdf_path))
            slice_doc.close()
            
            batch_temp_files[batch_num] = str(temp_pdf_path)
            logger.debug("Pre-sliced PDF batch {} (pages {}-{}) to {}", batch_num, start_idx + 1, end_idx + 1, temp_pdf_path)
            
        except Exception as e:
            logger.error("Failed to pre-slice batch {}: {}", batch_num, e)
            src_doc.close()
            raise RuntimeError(f"Failed to pre-slice PDF batch {batch_num}: {e}") from e
    
    src_doc.close()
    
    # Create page placeholders
    pages = [PageText(page=i + 1, text="", char_offset=0) for i in range(page_count)]
    
    return pages, batch_temp_files
    

# ── Updated public entry point ────────────────────────────────────────────────

def extract(path: Path) -> ExtractionResult:
    """
    Entry point for Phase 1. 
    Returns the file's structure (pages) and basic raw text.
    For PDFs: pre-slices into batch files during extraction.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()
    temp_pdf = None
    batch_temp_files = None
    
    if suffix in (".doc", ".docx"):
        temp_pdf = _convert_to_pdf_libreoffice(path)
        target_path = temp_pdf
    else:
        target_path = path

    try:
        if target_path.suffix.lower() in _PDF_MIMES or target_path.suffix.lower() == ".pdf":
            pages, batch_temp_files = _get_pdf_structure(target_path)
        elif suffix in (".txt", ".md"):
            text = _normalize_text(path.read_text(encoding="utf-8", errors="replace"))
            pages = [PageText(page=1, text=text, char_offset=0)]
        elif suffix in _IMAGE_SUFFIXES:
            # For standalone images, we just register 1 page. The text will be OCR'd in Phase 2.
            pages = [PageText(page=1, text="", char_offset=0)]
        else:
            raise ValueError(f"Unsupported file type: {suffix}")
    except Exception as e:
        logger.error("Extraction failed for {}: {}", path.name, e)
        raise RuntimeError(f"Failed to extract {path.name}: {e}")

    full_text = "\n\n".join(p.text for p in pages if p.text)
    logger.info("Extraction completed for {}: {} pages, {} characters", target_path.absolute(), len(pages), len(full_text))
    return ExtractionResult(
        pages=pages,
        full_text=full_text,
        mime_type=_detect_mime(target_path),
        file_size=target_path.stat().st_size,
        checksum=_sha256(path),
        target_path=target_path if temp_pdf else None,
        batch_temp_files=batch_temp_files
    )

def scan_directory(directory: Path, recursive: bool = True) -> list[Path]:
    """
    Return all supported files under *directory*.
    Skips hidden files and __pycache__ directories.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")

    pattern = "**/*" if recursive else "*"
    found: list[Path] = []
    for p in directory.glob(pattern):
        if p.is_file() and not any(part.startswith(".") for part in p.parts):
            if p.suffix.lower() in _SUPPORTED_SUFFIXES:
                found.append(p)

    logger.info("Scan found {} supported files in {}", len(found), directory)
    return sorted(found)

# ── Phase 2: Batched LLM OCR ─────────────────────────────────────────────────

async def ocr_page_batch(
    file_path: Path, 
    raw_pages: list[PageText], 
    mime_type: Optional[str],
    batch_number: int = 0,
    batch_temp_file: Optional[str] = None
) -> list[PageContent]:
    """
    OCR a pre-sliced PDF batch using the LLM.
    
    Args:
        file_path: Original source file path
        raw_pages: List of PageText objects for this batch
        mime_type: MIME type of original file
        batch_number: Batch number (1-based)
        batch_temp_file: Path to the pre-sliced temp PDF (from extraction)

    Returns:
        List of PageContent objects, one per page in the batch.
        Falls back to raw_pages text when the LLM returns an empty string.
    """
    mime = (mime_type or "").lower()
    is_pdf = mime in _PDF_MIMES or file_path.suffix.lower() == ".pdf"
    
    # Native text files: OCR is meaningless, return raw text as-is.
    if not is_pdf and file_path.suffix.lower() not in _IMAGE_SUFFIXES:
        logger.debug("Text file, skipping LLM OCR for {}", file_path.name)
        return [PageContent(text=p.text, page=p.page, char_offset=p.char_offset) for p in raw_pages]

    llm = get_llm_router()
    
    # ── Single image file ─────────────────────────────────────────────────────
    if file_path.suffix.lower() in _IMAGE_SUFFIXES:
        logger.debug("Image file OCR via LLM for {}", file_path.name)
        try:
            # Reuse the PDF batch path via ocr_pdf_batch if a temp file was prepared,
            # otherwise fall back to returning raw text (image OCR is handled upstream).
            if batch_temp_file and Path(batch_temp_file).exists():
                extracted_data = await llm.ocr_pdf_batch(
                    pdf_file_path=batch_temp_file,
                    num_pages=len(raw_pages),
                    batch_start_page=raw_pages[0].page,
                )
            else:
                return [PageContent(text=p.text, page=p.page, char_offset=p.char_offset) for p in raw_pages]
        except Exception as exc:
            logger.warning("Image OCR failed for {}: {}. Using raw text.", file_path.name, exc)
            return [PageContent(text=p.text, page=p.page, char_offset=p.char_offset) for p in raw_pages]

        return _build_page_contents(extracted_data, raw_pages)

    # ── PDF batch ─────────────────────────────────────────────────────────────
    if batch_temp_file is None:
        raise ValueError(f"batch_temp_file not provided for OCR batch {batch_number}")
    
    if not Path(batch_temp_file).exists():
        raise FileNotFoundError(f"Temp PDF batch file not found: {batch_temp_file}")
    
    batch_start_page = raw_pages[0].page
    num_pages = len(raw_pages)
    
    try:
        extracted_data = await llm.ocr_pdf_batch(
            pdf_file_path=batch_temp_file,
            num_pages=num_pages,
            batch_start_page=batch_start_page,
        )
        logger.info(
            "OCR batch {} complete: {}/{} pages extracted from {}",
            batch_number, sum(1 for d in extracted_data if d.get("text")),
            len(extracted_data), batch_temp_file,
        )
        return _build_page_contents(extracted_data, raw_pages)
    except Exception as exc:
        logger.error("OCR batch {} failed for {}: {}. Falling back to raw text.", batch_number, file_path.name, exc)
        return [PageContent(text=p.text, page=p.page, char_offset=p.char_offset) for p in raw_pages]


def _build_page_contents(
    extracted_data: list[dict],
    raw_pages: list[PageText],
) -> list[PageContent]:
    """
    Merge LLM OCR results with raw_pages fallback into PageContent objects.

    *extracted_data* must be a list of dicts with at minimum the keys
    ``"page"`` (int), ``"text"`` (str), and optionally ``"char_offset"`` (int).

    For any page where the LLM returned an empty string the original raw text
    from *raw_pages* is used instead.
    """
    logger.debug("_build_page_contents: processing {} items from extracted_data", len(extracted_data))
    logger.debug("_build_page_contents: raw_pages count={}", len(raw_pages))
    
    # Build a fast lookup: page_number → raw_pages entry
    raw_by_page: dict[int, PageText] = {p.page: p for p in raw_pages}

    results: list[PageContent] = []
    for idx, item in enumerate(extracted_data):
        logger.debug("_build_page_contents: item[{}] type={}", idx, type(item).__name__)
        
        if not isinstance(item, dict):
            logger.warning("Unexpected OCR item type at index {}: {}", idx, type(item).__name__)
            continue

        page_num: int = item.get("page", 0)
        text_value = item.get("text")
        
        logger.debug("_build_page_contents: item[{}] page={}, text_type={}", idx, page_num, type(text_value).__name__)
        
        if text_value is None:
            logger.warning("_build_page_contents: item[{}] has None text value! page={}", idx, page_num)
            llm_text = ""
        else:
            try:
                llm_text: str = (text_value or "").strip()
            except AttributeError as e:
                logger.error("_build_page_contents: ERROR calling .strip() on text_value at index {}. Type={}, Error={}", idx, type(text_value).__name__, e)
                llm_text = str(text_value) if text_value else ""
        
        char_offset: int = item.get("char_offset", 0)
        logger.debug("_build_page_contents: item[{}] processed: page={}, text_len={}", idx, page_num, len(llm_text))

        # Fall back to raw text when LLM returned nothing for this page
        if not llm_text:
            raw = raw_by_page.get(page_num)
            llm_text = raw.text if raw else ""
            if llm_text:
                logger.debug("Page {} OCR empty → using raw text fallback", page_num)

        results.append(PageContent(text=llm_text, page=page_num, char_offset=char_offset))

    # Safety: if the LLM returned fewer items than expected, append empty entries
    returned_pages = {r.page for r in results}
    for raw in raw_pages:
        if raw.page not in returned_pages:
            logger.warning("Page {} missing from OCR response, inserting empty entry", raw.page)
            results.append(PageContent(text=raw.text, page=raw.page, char_offset=raw.char_offset))

    results.sort(key=lambda pc: pc.page)

    logger.info("Built PageContent list: {} pages total", len(results))
    return results