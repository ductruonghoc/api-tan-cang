"""
app/routes/ingest.py
FastAPI router for the ingestion endpoints.

POST /ingest/directory   – Scan a directory and ingest all supported files.
POST /ingest/file        – Ingest a single file by path.
POST /ingest/upload      – Upload and ingest a file via multipart form.
GET  /ingest/status/{id} – Get processing status of a media_file.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.services.ingest_service import (
    BatchIngestResult,
    FileIngestResult,
    ingest_directory,
    ingest_file,
)
from core.config import get_settings
from core.database import MediaFile, get_session
from core.logging_config import logger

router = APIRouter(prefix="/ingest", tags=["ingestion"])


# ── Request / Response schemas ─────────────────────────────────────────────────

class IngestDirectoryRequest(BaseModel):
    directory: str = Field(
        default="./media",
        description="Absolute or relative path to the directory to scan",
        examples=["./media", "/data/eoffice"],
    )
    category: Optional[str] = Field(
        default=None,
        description="Override category for all files in this batch",
    )
    recursive: bool = Field(default=True, description="Scan subdirectories")
    skip_duplicates: bool = Field(
        default=True, description="Skip files with identical checksums"
    )


class IngestFileRequest(BaseModel):
    file_path: str = Field(
        description="Absolute or relative path to a single file",
        examples=["./media/EOFFICE/VanBan/document.pdf"],
    )
    category: Optional[str] = None
    owner_id: Optional[int] = None
    organization_id: Optional[int] = None


class FileResultOut(BaseModel):
    file_path: str
    status: str
    message: str
    media_file_id: Optional[int]
    parent_chunks: int
    child_chunks: int
    elapsed_seconds: float


class BatchIngestOut(BaseModel):
    total: int
    ok: int
    skipped: int
    errors: int
    elapsed_seconds: float
    results: list[FileResultOut]


class MediaFileStatusOut(BaseModel):
    id: int
    original_name: Optional[str]
    processed_state: str
    mime_type: Optional[str]
    file_size_bytes: Optional[int]
    checksum: Optional[str]
    created_at: str
    updated_at: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post(
    "/directory",
    response_model=BatchIngestOut,
    summary="Ingest all supported files from a directory",
)
async def ingest_directory_endpoint(
    body: IngestDirectoryRequest,
    session: AsyncSession = Depends(get_session),
) -> BatchIngestOut:
    """
    Recursively scans the given directory for PDF, DOCX, TXT, MD, and image
    files, then runs the full ingestion pipeline on each.
    """
    directory = Path(body.directory)
    if not directory.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Directory not found: {directory}",
        )

    logger.info("POST /ingest/directory path={} recursive={}", directory, body.recursive)

    batch: BatchIngestResult = await ingest_directory(
        session=session,
        directory=directory,
        category_name=body.category,
        recursive=body.recursive,
        skip_duplicates=body.skip_duplicates,
    )

    return BatchIngestOut(
        total=batch.total,
        ok=batch.ok,
        skipped=batch.skipped,
        errors=batch.errors,
        elapsed_seconds=batch.elapsed_seconds,
        results=[
            FileResultOut(
                file_path=r.file_path,
                status=r.status,
                message=r.message,
                media_file_id=r.media_file_id,
                parent_chunks=r.parent_chunks,
                child_chunks=r.child_chunks,
                elapsed_seconds=r.elapsed_seconds,
            )
            for r in batch.results
        ],
    )


@router.post(
    "/file",
    response_model=FileResultOut,
    summary="Ingest a single file by path",
)
async def ingest_single_file(
    body: IngestFileRequest,
    session: AsyncSession = Depends(get_session),
) -> FileResultOut:
    """Ingest one file by providing its filesystem path."""
    file_path = Path(body.file_path)
    if not file_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"File not found: {file_path}",
        )

    logger.info("POST /ingest/file path={}", file_path)

    result: FileIngestResult = await ingest_file(
        session=session,
        file_path=file_path,
        category_name=body.category,
        owner_id=body.owner_id,
        organization_id=body.organization_id,
    )

    if result.status == "error":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=result.message,
        )

    return FileResultOut(
        file_path=result.file_path,
        status=result.status,
        message=result.message,
        media_file_id=result.media_file_id,
        parent_chunks=result.parent_chunks,
        child_chunks=result.child_chunks,
        elapsed_seconds=result.elapsed_seconds,
    )


@router.post(
    "/upload",
    response_model=FileResultOut,
    summary="Upload and ingest a file via multipart form",
    status_code=status.HTTP_201_CREATED,
)
async def ingest_upload(
    file: UploadFile = File(..., description="File to upload and ingest"),
    category: Optional[str] = Form(default=None),
    owner_id: Optional[int] = Form(default=None),
    session: AsyncSession = Depends(get_session),
) -> FileResultOut:
    """
    Upload a file (multipart/form-data) and immediately run the ingestion pipeline.
    The file is saved to MEDIA_DIR before processing.
    """
    s = get_settings()
    media_dir = s.MEDIA_DIR
    media_dir.mkdir(parents=True, exist_ok=True)

    dest = media_dir / (file.filename or "upload")
    # Avoid collisions
    counter = 0
    while dest.exists():
        counter += 1
        dest = media_dir / f"{dest.stem}_{counter}{dest.suffix}"

    content = await file.read()
    dest.write_bytes(content)
    logger.info("Upload saved: {} ({} bytes)", dest, len(content))

    result: FileIngestResult = await ingest_file(
        session=session,
        file_path=dest,
        category_name=category,
        owner_id=owner_id,
    )

    if result.status == "error":
        dest.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=result.message,
        )

    return FileResultOut(
        file_path=result.file_path,
        status=result.status,
        message=result.message,
        media_file_id=result.media_file_id,
        parent_chunks=result.parent_chunks,
        child_chunks=result.child_chunks,
        elapsed_seconds=result.elapsed_seconds,
    )


@router.get(
    "/status/{media_file_id}",
    response_model=MediaFileStatusOut,
    summary="Get processing status of an ingested file",
)
async def get_ingest_status(
    media_file_id: int,
    session: AsyncSession = Depends(get_session),
) -> MediaFileStatusOut:
    """Check whether a file has been fully processed."""
    stmt = select(MediaFile).where(MediaFile.id == media_file_id)
    result = await session.execute(stmt)
    mf = result.scalar_one_or_none()

    if not mf:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"media_file id={media_file_id} not found",
        )

    return MediaFileStatusOut(
        id=mf.id,
        original_name=mf.original_name,
        processed_state=mf.processed_state,
        mime_type=mf.mime_type,
        file_size_bytes=mf.file_size_bytes,
        checksum=mf.checksum,
        created_at=mf.created_at.isoformat(),
        updated_at=mf.updated_at.isoformat(),
    )
