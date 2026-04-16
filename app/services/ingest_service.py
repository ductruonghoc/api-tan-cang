"""
app/services/ingest_service.py
Orchestrates the full ingestion pipeline:

  File(s) on disk
      │
      ▼
  DocumentProcessor  (extract text, detect MIME, checksum)
      │
      ▼
  Chunker            (parent → child splitting, token counting)
      │
      ▼
  SQLite             (upsert media_files, media_chunks, categories)
      │
      ▼
  Embedder           (encode child chunks → float32 vectors)
      │
      ▼
  FAISSStore + SQLite faiss_indexes  (persist vectors + metadata)

Idempotent: files with the same checksum are skipped.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
import asyncio

from core.config import get_settings
from core.database import (
    Category,
    FaissIndex,
    MediaChunk,
    MediaFile,
    MediaSimilarity,
    ProcessedState,
    StorageMethod,
)
from core.logging_config import logger
from engine.chunker import build_chunk_pairs
from engine.document_processor import ExtractionResult, extract, scan_directory, summarize_document, PageContent, ocr_page_batch
from engine.embedder import get_embedder
from engine.faiss_store import get_faiss_store
from engine.media_picker import compute_wh_score
from engine.metadata_extractor import FileMetadata, extract_doc_metadata

import numpy as np

# ── Result types ──────────────────────────────────────────────────────────────

@dataclass
class FileIngestResult:
    file_path: str
    status: str                   # "ok" | "skipped" | "error"
    message: str = ""
    media_file_id: Optional[int] = None
    parent_chunks: int = 0
    child_chunks: int = 0
    elapsed_seconds: float = 0.0


@dataclass
class BatchIngestResult:
    total: int = 0
    ok: int = 0
    skipped: int = 0
    errors: int = 0
    results: list[FileIngestResult] = field(default_factory=list)
    elapsed_seconds: float = 0.0


# ── helpers ──────────────────────────────────────────────────────────────────

async def _get_or_create_category(
    session: AsyncSession, name: str
) -> Category:
    stmt = select(Category).where(Category.category == name)
    result = await session.execute(stmt)
    cat = result.scalar_one_or_none()
    if cat is None:
        cat = Category(category=name)
        session.add(cat)
        await session.flush()   # get cat.id without full commit
    return cat


async def _check_duplicate(
    session: AsyncSession, checksum: str
) -> Optional[MediaFile]:
    stmt = select(MediaFile).where(MediaFile.checksum == checksum)
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


async def _compute_and_store_similarity(
    session: AsyncSession,
    new_file: MediaFile,
    new_meta: FileMetadata,
    summary_vector: "np.ndarray",
    top_neighbors: int = 10,
    min_score: float = 0.30,
) -> int:
    """
    Compare a newly ingested file against all existing files and persist
    the top-scoring pairs into the media_similarity table.

    Strategy
    --------
    1. Use the summary FAISS store to get the top-N most vector-similar
       existing files (cheap ANN search, already normalised → cosine).
    2. For each candidate, compute the same hybrid score used at query time:
           hybrid = wh_score × WH_WEIGHT + vector_score × VECTOR_WEIGHT
       using the 5W metadata (What, Which, Who, Why, When) already stored on both MediaFile rows.
    3. Keep pairs whose hybrid score ≥ min_score and upsert them using the
       canonical ordering  media1_id = min(a, b), media2_id = max(a, b)
       to avoid duplicates.

    Returns the number of new similarity rows written.
    """
    from engine.media_picker import WH_WEIGHT, VECTOR_WEIGHT

    doc_faiss_store = get_faiss_store(index_name="doc_summary")
    if doc_faiss_store.total_vectors < 2:
        return 0   # nothing to compare against yet

    # ── 1. Vector search for similar files (exclude the new file itself) ──────
    raw_hits = doc_faiss_store.search(summary_vector.reshape(1, -1) if summary_vector.ndim == 1 else summary_vector[0:1], top_k=top_neighbors + 1)
    neighbors = [(fid, score) for fid, score in raw_hits if fid != new_file.id][:top_neighbors]

    if not neighbors:
        return 0

    # ── 2. Fetch 5WH metadata for all candidate files in one query ─────────────
    neighbor_ids = [fid for fid, _ in neighbors]
    stmt = select(MediaFile).where(MediaFile.id.in_(neighbor_ids))
    existing_files: list[MediaFile] = (await session.execute(stmt)).scalars().all()
    existing_map = {f.id: f for f in existing_files}

    # Build FileMetadata view of the new file's stored columns (5W framework)
    new_meta_obj = FileMetadata(
        what=new_file.meta_what,
        which=new_file.meta_which,
        who=new_file.meta_who,
        why=new_file.meta_why,
        when=new_file.meta_when,
    )

    # ── 3. Score each neighbor & upsert similarity rows ───────────────────────
    written = 0
    for fid, vscore in neighbors:
        existing = existing_map.get(fid)
        if existing is None:
            continue

        # Symmetric WH score: average of both directions to be fair
        wh_new_vs_old, active_new = compute_wh_score(new_meta_obj, existing)
        existing_meta_obj = FileMetadata(
            what=existing.meta_what,
            which=existing.meta_which,
            who=existing.meta_who,
            why=existing.meta_why,
            when=existing.meta_when,
        )
        wh_old_vs_new, active_old = compute_wh_score(existing_meta_obj, new_file)

        # Use whichever direction has more active fields; fallback to mean
        if active_new >= active_old:
            wh_score = wh_new_vs_old
        elif active_old > active_new:
            wh_score = wh_old_vs_new
        else:
            wh_score = (wh_new_vs_old + wh_old_vs_new) / 2.0

        active = max(active_new, active_old)
        if active == 0:
            hybrid = float(vscore)
        else:
            hybrid = wh_score * WH_WEIGHT + float(vscore) * VECTOR_WEIGHT

        if hybrid < min_score:
            continue

        # Canonical order: smaller id first
        id_a, id_b = (new_file.id, fid) if new_file.id < fid else (fid, new_file.id)

        # Upsert: delete stale row if exists, then insert fresh
        from sqlalchemy import delete as sa_delete
        await session.execute(
            sa_delete(MediaSimilarity).where(
                MediaSimilarity.media1_id == id_a,
                MediaSimilarity.media2_id == id_b,
            )
        )
        session.add(MediaSimilarity(media1_id=id_a, media2_id=id_b, score=round(hybrid, 4)))
        written += 1

    if written:
        await session.flush()
        logger.info(
            "Similarity: {} new pairs for file_id={} (threshold={:.2f})",
            written, new_file.id, min_score,
        )

    return written


# ── core ingest logic ─────────────────────────────────────────────────────────

# ── Single-batch processing (chunk + persist + embed) ────────────────────────
 
async def _process_single_batch(
    page_contents: list[PageContent],
    media_file: MediaFile,
    category: Category,
    session: AsyncSession,
    embedder,
    faiss_store,
    s,
    parent_idx_offset: int = 0,
) -> tuple[int, int]:
    """
    Chunk, persist to SQLite, and embed one batch of OCR-cleaned pages.
 
    build_chunk_pairs receives one PageContent at a time so chunking stays
    entirely within a single page — no chunk ever crosses a page boundary.
 
    Returns
    -------
    (parents_added, children_added)
    """
    logger.debug("_process_single_batch: processing {} page_contents items", len(page_contents))
    
    non_empty = []
    for idx, pc in enumerate(page_contents):
        try:
            logger.debug("_process_single_batch: page_contents[{}] page={}, text_type={}", idx, getattr(pc, 'page', '?'), type(getattr(pc, 'text', None)).__name__)
            if pc.text is None:
                logger.warning("_process_single_batch: page_contents[{}] has None text!", idx)
                continue
            if pc.text.strip():
                non_empty.append(pc)
        except AttributeError as e:
            logger.error("_process_single_batch: ERROR on page_contents[{}]. Type={}, Error={}", idx, type(pc).__name__, e)
            continue
    if not non_empty:
        return 0, 0
 
    chunk_pairs = build_chunk_pairs(
        page_texts=non_empty,
        parent_size=s.PARENT_CHUNK_SIZE,
        parent_overlap=s.PARENT_CHUNK_OVERLAP,
        child_size=s.CHILD_CHUNK_SIZE,
        child_overlap=s.CHILD_CHUNK_OVERLAP,
    )
 
    if not chunk_pairs:
        return 0, 0
 
    # ── Parent chunks ─────────────────────────────────────────────────────────
    parent_db_ids: dict[int, int] = {}   # local chunk_index → DB id
 
    for pair in chunk_pairs:
        parent     = pair.parent
        global_idx = parent.chunk_index + parent_idx_offset
        db_parent  = MediaChunk(
            media_file_id=media_file.id,
            category_id=category.id,
            parent_id=None,
            content=parent.content,
            token_count=parent.token_count,
            page_number=parent.page_number,
            chunk_index=global_idx,
            char_start=parent.char_start,
            char_end=parent.char_end,
            checksum=parent.checksum,
        )
        session.add(db_parent)
        await session.flush()
        parent_db_ids[parent.chunk_index] = db_parent.id
 
    # ── Child chunks ──────────────────────────────────────────────────────────
    child_db_ids:   list[int] = []
    child_contents: list[str] = []
 
    for pair in chunk_pairs:
        parent_db_id = parent_db_ids[pair.parent.chunk_index]
        for child in pair.children:
            db_child = MediaChunk(
                media_file_id=media_file.id,
                category_id=category.id,
                parent_id=parent_db_id,
                content=child.content,
                token_count=child.token_count,
                page_number=child.page_number,
                chunk_index=child.chunk_index,
                char_start=child.char_start,
                char_end=child.char_end,
                checksum=child.checksum,
            )
            session.add(db_child)
            await session.flush()
            child_db_ids.append(db_child.id)
            child_contents.append(child.content)
 
    if not child_contents:
        return len(chunk_pairs), 0
    
    logger.info(
        "  Prepared {} child chunks for embedding and FAISS insertion",
        len(child_contents),
    )
    count = 0
    for chunk_content in child_contents:
        if len(child_contents) < 0 or len(chunk_content) > 256:
            logger.warning("Error Child content length: {}", len(chunk_content))
            count += 1
    logger.warning("Total child chunks with content length issues: {}", count)
    logger.warning("Max child content length: {}", max(len(c) for c in child_contents))
 
    # ── Embed + FAISS ─────────────────────────────────────────────────────────
    vectors = embedder.encode(child_contents, normalize=True, show_progress=False)
    faiss_store.add(chunk_ids=child_db_ids, vectors=vectors)

    logger.info(
        "  Embedded and indexed {} child chunks in FAISS",
        len(child_db_ids),
    )
 
    for chunk_id in child_db_ids:
        session.add(FaissIndex(id=chunk_id, model_name=embedder.model_name))
 
    await session.flush()
    return len(chunk_pairs), len(child_db_ids)

async def _process_page_batch_with_retry(
    file_path: Path,
    mime_type: Optional[str],
    raw_pages: list,
    media_file: MediaFile,
    category: Category,
    session: AsyncSession,
    embedder,
    faiss_store,
    s,
    parent_idx_offset: int = 0,
    batch_number: int = 0,
    batch_temp_files: Optional[dict] = None,
    max_retries: int = get_settings().MAX_BATCH_RETRIES,
) -> tuple[int, int, list[PageContent]]:
    """
    Attempt to process one 10-page batch, retrying up to *max_retries* times.
 
    Each attempt:
      1. Runs _ocr_page_batch() in a thread-pool executor (CPU-bound rendering).
      2. Calls _process_single_batch() for DB + FAISS writes.
 
    Back-off between retries is linear: 1 s, 2 s, …
 
    Raises RuntimeError when all retries are exhausted so the caller can
    decide to skip the whole document.
 
    Returns (parents_added, children_added) on success.
    """
    last_exc: Exception | None = None
    loop = asyncio.get_event_loop()
 
    for attempt in range(1, max_retries + 1):
        try:
            logger.info(
                "  Batch {}: pages {}-{}, attempt {}/{}",
                batch_number,
                raw_pages[0].page,
                raw_pages[-1].page,
                attempt,
                max_retries,
            )
 
            # Step A – OCR via LLM (Asynchronous Multimodal Extraction)
            batch_temp_file = None
            if batch_temp_files and batch_number in batch_temp_files:
                batch_temp_file = batch_temp_files[batch_number]
            
            page_contents: list[PageContent] = await ocr_page_batch(
                file_path=file_path,
                raw_pages=raw_pages,
                mime_type=mime_type,
                batch_number=batch_number,
                batch_temp_file=batch_temp_file,
            )       

            if sum(1 for d in page_contents if (d.text != None and d.text.strip())) == 0:
                raise RuntimeError(f"OCR failed for all pages in batch {batch_number}")  
 
            # Step B – chunk per page, persist, embed
            parents, children = await _process_single_batch(
                page_contents=page_contents,
                media_file=media_file,
                category=category,
                session=session,
                embedder=embedder,
                faiss_store=faiss_store,
                s=s,
                parent_idx_offset=parent_idx_offset,
            )
 
            logger.info(
                "  Batch {} OK – {} parents, {} children",
                batch_number, parents, children,
            )
            return parents, children, page_contents
 
        except Exception as exc:
            last_exc = exc
            logger.warning(
                "  Batch {} attempt {}/{} FAILED: {}",
                batch_number, attempt, max_retries, exc,
            )
            if attempt < max_retries:
                logger.info("  Batch {} waiting 60s before retry attempt {}", batch_number, attempt + 1)
                await asyncio.sleep(60.0)  # 60-second delay between retries
 
    raise RuntimeError(
        f"Batch {batch_number} (pages {raw_pages[0].page}–{raw_pages[-1].page}) "
        f"failed after {max_retries} retries. Last error: {last_exc}"
    ) from last_exc

async def ingest_file(
    session: AsyncSession,
    file_path: Path,
    category_name: Optional[str] = None,
    owner_id: Optional[int] = None,
    organization_id: Optional[int] = None,
    skip_duplicates: bool = True,
) -> FileIngestResult:
    """
    Ingest a single file into SQLite + FAISS.
 
    Pages are processed sequentially in 10-page batches.  Each batch:
      1. PDF pages are rendered to PIL Images via PyMuPDF at 200 dpi.
      2. OcrEngine extracts text from each image (PaddleOCR / EasyOCR /
         pytesseract, whichever is installed).
      3. Text is chunked per-page — no chunk crosses a page boundary.
      4. Parent + child MediaChunk rows are written to SQLite.
      5. Child chunks are embedded and pushed to FAISS.
 
    Each batch is retried up to MAX_BATCH_RETRIES (3) times on failure.
    If any batch exhausts all retries the file is marked FAILED with no
    partial commit.
 
    Returns a FileIngestResult describing what happened.
    """
    t0 = time.perf_counter()
    s  = get_settings()
    file_path       = Path(file_path)
    category_name   = category_name or s.DEFAULT_CATEGORY
    owner_id        = owner_id or s.DEFAULT_OWNER_ID
    organization_id = organization_id or s.DEFAULT_ORGANIZATION_ID
    settings = get_settings()
 
    result = FileIngestResult(file_path=str(file_path), status="error")
 
    # ── 1. Extract ────────────────────────────────────────────────────────────
    try:
        extraction: ExtractionResult = extract(file_path)
        file_path = Path(extraction.target_path) if extraction.target_path else file_path
        logger.info(
            "Extracted {} – MIME: {}, size: {} bytes, checksum: {}, pages: {}",
            file_path.name, extraction.mime_type, extraction.file_size,
            extraction.checksum[:8], len(extraction.pages),
        )
    except Exception as e:
        result.message = f"Extraction failed: {e}"
        logger.error("Ingest FAILED {}: {}", file_path.name, e)
        return result
 
    # ── 2. Dedup ──────────────────────────────────────────────────────────────
    if skip_duplicates:
        existing = await _check_duplicate(session, extraction.checksum)
        if existing:
            result.status        = "skipped"
            result.message       = f"Duplicate checksum (existing media_file.id={existing.id})"
            result.media_file_id = existing.id
            logger.info("SKIP {} – duplicate checksum {}", file_path.name, extraction.checksum[:8])
            return result
 
    # ── 3. Category ───────────────────────────────────────────────────────────
    category = await _get_or_create_category(session, category_name)
 
    # ── 4. Persist media_files row ────────────────────────────────────────────
    media_file = MediaFile(
        owner_id=owner_id,
        organization_id=organization_id,
        category_id=category.id,
        storage_path=str(file_path.resolve()),
        storage_method=StorageMethod.LOCAL.value,
        original_name=file_path.name,
        file_size_bytes=extraction.file_size,
        mime_type=extraction.mime_type,
        checksum=extraction.checksum,
        processed_state=ProcessedState.PROCESSING.value,
    )
    session.add(media_file)
    await session.flush()   # acquire media_file.id
 
    mime_type   = extraction.mime_type
    all_pages   = extraction.pages
    total_pages = len(all_pages)
 
    logger.info(
        "Processing {} (id={}) – {} pages | batch={}",
        file_path.name, media_file.id, total_pages,
        settings.PAGE_BATCH_SIZE, 
    )
 
    # ── 4. Sequential 10-page OCR → chunk → embed ────────────────────────────
    embedder          = get_embedder()
    faiss_store       = get_faiss_store()
    total_parents     = 0
    total_children    = 0
    parent_idx_offset = 0

    global_char_offset = 0          
    clean_document_text_blocks = []

    num_batches       = (total_pages + settings.PAGE_BATCH_SIZE - 1) // settings.PAGE_BATCH_SIZE
 
    for batch_num, batch_start in enumerate(range(0, total_pages, settings.PAGE_BATCH_SIZE), start=1):
        raw_batch = all_pages[batch_start : batch_start + settings.PAGE_BATCH_SIZE]
 
        logger.info(
            "[{}/{}] {} – OCR pages {}-{} of {}",
            batch_num, num_batches, file_path.name,
            raw_batch[0].page, raw_batch[-1].page, total_pages,
        )
 
        try:
            parents, children, page_contents = await _process_page_batch_with_retry(
                file_path=file_path,
                mime_type=mime_type,
                raw_pages=raw_batch,
                media_file=media_file,
                category=category,
                session=session,
                embedder=embedder,
                faiss_store=faiss_store,
                s=s,
                parent_idx_offset=parent_idx_offset,
                batch_number=batch_num,
                batch_temp_files=extraction.batch_temp_files,
                max_retries=settings.MAX_BATCH_RETRIES,
            )

            # After a successful batch, we update our running totals
            for pc in page_contents:
                pc.char_offset = global_char_offset
                global_char_offset += len(pc.text) + 1  # +1 for newline
                clean_document_text_blocks.append(pc.text)

        except RuntimeError as exc:
            logger.error(
                "Ingest FAILED {} – batch {}/{} exhausted retries: {}",
                file_path.name, batch_num, num_batches, exc,
            )
            media_file.processed_state = ProcessedState.FAILED.value
            result.message = str(exc)
            await session.commit()
            return result
 
        total_parents     += parents
        total_children    += children
        parent_idx_offset += parents
 
    # ── 5. Guard ──────────────────────────────────────────────────────────────
    if total_children == 0:
        logger.warning("No child chunks for {}. Marking FAILED.", file_path.name)
        media_file.processed_state = ProcessedState.FAILED.value
        result.message = "No child chunks generated across all page batches"
        await session.commit()
        return result
    # Combine all the perfectly clean LLM OCR text
    final_clean_text = "\n\n".join(clean_document_text_blocks)
    # ── 6. Finalise ───────────────────────────────────────────────────────────
    # Now run Summarization and 5W metadata extraction on the perfect text!
    if final_clean_text and final_clean_text.strip():
        # ── 6.1. Summary + embed ──────────────────────────────────────────────────
        summary_text: str = ""
        if not media_file.summary:
            summary_text       = await summarize_document(media_file.original_name, final_clean_text)
            media_file.summary = summary_text
            await session.flush()
    
            if summary_text:
                emb            = get_embedder()
                summary_vector = emb.encode([summary_text], normalize=True)
                doc_store      = get_faiss_store(index_name="doc_summary")
                doc_store.add(chunk_ids=[media_file.id], vectors=summary_vector)
                media_file.summary_embedded = 1
        
        # ── 6.2. 5W metadata extraction ──────────────────────────────────────────────────
        # Framework: What, Which, Who, Why, When (noun phrases for keyword search)
        doc_meta = FileMetadata()
        if not media_file.meta_what:
            doc_meta              = await extract_doc_metadata(final_clean_text)
            media_file.meta_what  = doc_meta.what
            media_file.meta_which = doc_meta.which
            media_file.meta_who   = doc_meta.who
            media_file.meta_why   = doc_meta.why
            media_file.meta_when  = doc_meta.when
    
            # Assign priority based on document classification (which field)
            _DOC_PRIORITY = {
                "nghị định": 1.5, "thông tư": 1.3,
                "quyết định": 1.2, "công văn": 1.0, "đơn": 0.9,
            }
            if doc_meta.which:
                for key, prio in _DOC_PRIORITY.items():
                    if key in doc_meta.which.lower():
                        media_file.doc_priority = prio
                        break
    
            await session.flush()
            logger.info(
                "5W metadata for {}: what={} which={} who={} why={} when={}",
                file_path.name,
                doc_meta.what, doc_meta.which, doc_meta.who,
                doc_meta.why, doc_meta.when,
            )
        
        # ── 6.3. Pairwise similarity ──────────────────────────────────────────────
        if media_file.summary_embedded and summary_text:
            _emb     = get_embedder()
            _sim_vec = _emb.encode([summary_text], normalize=True)
            await _compute_and_store_similarity(
                session=session,
                new_file=media_file,
                new_meta=doc_meta if not media_file.meta_what else FileMetadata(
                    what=media_file.meta_what,
                    which=media_file.meta_which,
                    who=media_file.meta_who,
                    why=media_file.meta_why,
                    when=media_file.meta_when,
                ),
                summary_vector=_sim_vec,
            )

    media_file.processed_state = ProcessedState.DONE.value
    await session.commit()
 
    elapsed                = time.perf_counter() - t0
    result.status          = "ok"
    result.message         = "Ingested successfully"
    result.media_file_id   = media_file.id
    result.parent_chunks   = total_parents
    result.child_chunks    = total_children
    result.elapsed_seconds = round(elapsed, 2)
 
    logger.info(
        "DONE {} – {} parents, {} children, {:.2f}s",
        file_path.name, total_parents, total_children, elapsed,
    )

    #Clean up pdf files after process by path
    if extraction.target_path:
        try:
            temp_pdf_path = Path(extraction.target_path)
            if temp_pdf_path.exists():
                temp_pdf_path.unlink()
                logger.info(f"Cleaned up temporary file: {extraction.target_path}")
        except Exception as e:
            logger.warning(f"Failed to clean up temporary file {extraction.target_path}: {e}")

    for batch_num, batch_temp_file in (extraction.batch_temp_files or {}).items():
        try:
            temp_path = Path(batch_temp_file)
            if temp_path.exists():
                temp_path.unlink()
                logger.info(f"Cleaned up temporary batch file: {batch_temp_file}")
        except Exception as e:
            logger.warning(f"Failed to clean up temporary batch file {batch_temp_file}: {e}")
            
    return result
 
 
# ── Directory ingest (sequential) ────────────────────────────────────────────
 
async def ingest_directory(
    session: AsyncSession,
    directory: Path,
    category_name: Optional[str] = None,
    recursive: bool = True,
    skip_duplicates: bool = True,
) -> BatchIngestResult:
    """Scan *directory* for supported files and ingest each one sequentially."""
    t0    = time.perf_counter()
    batch = BatchIngestResult()
    settings = get_settings()
 
    try:
        files = scan_directory(directory, recursive=recursive)
    except NotADirectoryError as e:
        logger.error("{}", e)
        return batch
 
    batch.total = len(files)
    logger.info(
        "Sequential ingest: {} files | batch_size={} | max_retries={}",
        batch.total, settings.PAGE_BATCH_SIZE, settings.MAX_BATCH_RETRIES,
    )
 
    for fp in files:
        res = await ingest_file(
            session=session,
            file_path=fp,
            category_name=category_name or _guess_category(fp),
            skip_duplicates=skip_duplicates,
        )
        batch.results.append(res)
        if res.status == "ok":
            batch.ok += 1
        elif res.status == "skipped":
            batch.skipped += 1
        else:
            batch.errors += 1
 
    batch.elapsed_seconds = round(time.perf_counter() - t0, 2)
    logger.info(
        "Batch complete – ok={} skipped={} errors={} in {:.1f}s",
        batch.ok, batch.skipped, batch.errors, batch.elapsed_seconds,
    )
    return batch
 
 
# ── Utilities ─────────────────────────────────────────────────────────────────
 
def _guess_category(path: Path) -> str:
    parts   = [p.lower() for p in path.parts]
    mapping = {
        "template": "template",
        "vanban":   "announcement",
        "văn bản":  "announcement",
        "contract": "contract",
        "hopdong":  "contract",
        "report":   "report",
        "baocao":   "report",
    }
    for part in reversed(parts[:-1]):
        for key, cat in mapping.items():
            if key in part:
                return cat
    return get_settings().DEFAULT_CATEGORY

def _guess_category(path: Path) -> str:
    """Infer category from parent directory name."""
    parts = [p.lower() for p in path.parts]
    mapping = {
        "template": "template",
        "vanban": "announcement",
        "văn bản": "announcement",
        "contract": "contract",
        "hopdong": "contract",
        "report": "report",
        "baocao": "report",
    }
    for part in reversed(parts[:-1]):
        for key, cat in mapping.items():
            if key in part:
                return cat
    return get_settings().DEFAULT_CATEGORY

async def purge_file(file_path: str) -> None: # Ensure 'self' is removed
    from core.database import _async_session_factory, MediaFile, MediaChunk
    from engine.faiss_store import get_faiss_store
 
    if _async_session_factory is None:
        return

    async with _async_session_factory() as session:
        # Match your MediaFile column name: 'storage_path'
        result = await session.execute(
            select(MediaFile).where(MediaFile.storage_path == file_path)
        )
        media_file = result.scalar_one_or_none()
        if media_file is None:
            return
 
        chunks = await session.execute(
            select(MediaChunk.id).where(MediaChunk.media_file_id == media_file.id)
        )
        chunk_ids = [row[0] for row in chunks.fetchall()]
 
        if chunk_ids:
            faiss_store = get_faiss_store()
            faiss_store.remove_ids(chunk_ids)
 
        await session.delete(media_file)
        await session.commit()
 
    logger.info(f"[Ingest] Purged {len(chunk_ids)} vectors for {file_path}")