"""
app/routes/sync.py
───────────────────
SharePoint sync endpoints.

    POST /sync/run          Trigger a full sync cycle
    POST /sync/dry-run      Diff only — no download, no ingest
    GET  /sync/manifest     Inspect current manifest state
    GET  /sync/status       Quick health/status of last sync
"""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from pydantic import BaseModel

from app.services.sync_service import SharePointSyncService, SyncResult
from core.config import get_settings
from loguru import logger

router = APIRouter(prefix="/sync", tags=["sync"])

# In-memory "last sync" cache (single worker; replace with Redis for multi-worker)
_last_sync_result: dict | None = None
_sync_in_progress: bool = False


# ──────────────────────────────────────────────
# Request / Response models
# ──────────────────────────────────────────────

class SyncRunResponse(BaseModel):
    status:           str
    total_remote:     int
    new_files:        int
    modified:         int
    deleted:          int
    skipped:          int
    failed:           int
    manifest_summary: dict
    details:          list[dict]


class SyncStatusResponse(BaseModel):
    sp_site_url:      str
    sp_root_folder:   str
    sync_configured:  bool
    last_sync:        dict | None


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _result_to_response(result: SyncResult) -> SyncRunResponse:
    return SyncRunResponse(
        status           = "ok",
        total_remote     = result.total_remote,
        new_files        = result.new_files,
        modified         = result.modified,
        deleted          = result.deleted,
        skipped          = result.skipped,
        failed           = result.failed,
        manifest_summary = result.manifest_summary,
        details          = [
            {
                "path":    d.relative_path,
                "action":  d.action,
                "success": d.success,
                "error":   d.error,
            }
            for d in result.details
            if d.action != "skipped"   # omit noise; skipped can be thousands
        ],
    )


def _check_config() -> None:
    """Raise 503 if SharePoint credentials are not configured."""
    settings = get_settings() # Changed: Use instance
    required_vars = ("SP_TENANT_ID", "SP_CLIENT_ID", "SP_CLIENT_SECRET", "SP_SITE_URL")
    
    missing = [
        v for v in required_vars
        if not getattr(settings, v, None)
    ]
    if missing:
        raise HTTPException(
            status_code = 503,
            detail      = f"SharePoint not configured. Missing env vars: {missing}",
        )

# ──────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────

@router.post("/run", response_model=SyncRunResponse, summary="Run full SharePoint sync")
async def run_sync(background_tasks: BackgroundTasks):
    """
    Downloads changed/new files from SharePoint and ingests them into the
    vector DB. Deletes local+vector entries for files removed from SharePoint.

    The call is **synchronous** (waits for completion). For large corpora,
    move to a background task or Celery job.
    """
    global _sync_in_progress, _last_sync_result
    _check_config()

    if _sync_in_progress:
        raise HTTPException(status_code=409, detail="Sync already in progress.")

    _sync_in_progress = True
    try:
        service = SharePointSyncService()
        result  = await service.run_sync(dry_run=False)
        _last_sync_result = _result_to_response(result).model_dump()
        return _result_to_response(result)
    except Exception as exc:
        logger.error(f"[Sync API] run_sync failed: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        _sync_in_progress = False


@router.post(
    "/dry-run",
    response_model=SyncRunResponse,
    summary="Diff only — no download or ingest",
)
async def dry_run_sync():
    """
    Computes the diff between SharePoint and the local manifest without
    downloading any files or touching the vector DB. Useful for previewing
    what a real sync would do.
    """
    _check_config()

    try:
        service = SharePointSyncService()
        result  = await service.run_sync(dry_run=True)
        return _result_to_response(result)
    except Exception as exc:
        logger.error(f"[Sync API] dry-run failed: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/manifest", summary="Inspect current sync manifest")
async def get_manifest(
    ingested_only: bool = Query(False, description="Filter to ingested files only"),
):
    """
    Returns the full contents of db/sharepoint_manifest.json so you can audit
    which files are tracked, their etags, and ingest status.
    """
    from engine.sync_manifest import SyncManifest

    manifest = SyncManifest()
    data = {
        path: entry
        for path, entry in manifest._data.items()
        if not ingested_only or entry.get("ingested")
    }
    return {
        "summary": manifest.summary(),
        "files":   data,
    }


@router.get("/status", response_model=SyncStatusResponse, summary="Sync configuration status")
async def sync_status():
    """Returns configuration health and the result of the last sync run."""
    settings = get_settings() # Changed: Use instance
    
    required_vars = ("SP_TENANT_ID", "SP_CLIENT_ID", "SP_CLIENT_SECRET", "SP_SITE_URL")
    configured = all(getattr(settings, v, None) for v in required_vars)
    
    return SyncStatusResponse(
        sp_site_url     = settings.SP_SITE_URL,
        sp_root_folder  = settings.SP_ROOT_FOLDER,
        sync_configured = configured,
        last_sync       = _last_sync_result,
    )