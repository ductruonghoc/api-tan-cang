"""
app/services/sync_service.py
─────────────────────────────
Orchestrates the SharePoint → local media → vector DB sync pipeline.

Pipeline steps
──────────────
1.  List all files from SharePoint root folder (recursive).
2.  Diff against the local manifest (etag comparison).
3.  For NEW / MODIFIED files:
      a. Download to ./media/<relative_path>
      b. Trigger existing ingest_service pipeline
      c. Mark ingested in manifest
4.  For DELETED files (present in manifest, missing from SharePoint):
      a. Remove local file
      b. Purge from SQLite + FAISS via ingest_service
      c. Remove from manifest
5.  Persist manifest.
6.  Return a structured SyncResult.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from loguru import logger

from core.config import get_settings
from engine.sharepoint_client import SharePointClient, SPFile
from engine.sync_manifest import SyncManifest


# ──────────────────────────────────────────────
# Result schema
# ──────────────────────────────────────────────

@dataclass
class FileSyncResult:
    relative_path: str
    action: str          # "new" | "modified" | "deleted" | "skipped"
    success: bool
    error: Optional[str] = None


@dataclass
class SyncResult:
    total_remote:  int = 0
    new_files:     int = 0
    modified:      int = 0
    deleted:       int = 0
    skipped:       int = 0
    failed:        int = 0
    details: list[FileSyncResult] = field(default_factory=list)
    manifest_summary: dict        = field(default_factory=dict)


# ──────────────────────────────────────────────
# Service
# ──────────────────────────────────────────────

class SharePointSyncService:
    def __init__(self) -> None:
        # Get the actual loaded settings instance
        settings = get_settings() 

        self._client = SharePointClient(
            tenant_id     = settings.SP_TENANT_ID,
            client_id     = settings.SP_CLIENT_ID,
            client_secret = settings.SP_CLIENT_SECRET,
            site_url      = settings.SP_SITE_URL,
            root_folder   = settings.SP_ROOT_FOLDER,
        )
        self._manifest  = SyncManifest()
        # settings.MEDIA_DIR is now correctly a Path object
        self._media_dir = settings.MEDIA_DIR

    # ── Public entry point ────────────────────

    async def run_sync(self, dry_run: bool = False) -> SyncResult:
        """
        Execute a full sync cycle.
        Set dry_run=True to compute the diff without downloading or ingesting.
        """
        result = SyncResult()
        logger.info(f"[Sync] Starting SharePoint sync (dry_run={dry_run})")

        # ── Step 1: list remote files ──────────
        try:
            remote_files: list[SPFile] = await self._client.list_files()
        except Exception as exc:
            logger.error(f"[Sync] Failed to list SharePoint files: {exc}")
            raise

        result.total_remote = len(remote_files)
        remote_paths = {f.relative_path for f in remote_files}

        # ── Step 2: diff — new / modified ─────
        for sp_file in remote_files:
            rp = sp_file.relative_path

            if self._manifest.needs_ingest(rp, sp_file.etag):
                action = "new" if self._manifest.get(rp) is None else "modified"
                fr = await self._handle_upsert(sp_file, action, dry_run)
                result.details.append(fr)
                if fr.success:
                    if action == "new":      result.new_files += 1
                    else:                    result.modified  += 1
                else:
                    result.failed += 1
            else:
                result.skipped += 1
                result.details.append(FileSyncResult(rp, "skipped", True))

        # ── Step 3: diff — deleted ─────────────
        manifest_paths = self._manifest.all_paths()
        deleted_paths  = manifest_paths - remote_paths

        for rp in deleted_paths:
            fr = await self._handle_delete(rp, dry_run)
            result.details.append(fr)
            if fr.success: result.deleted += 1
            else:          result.failed  += 1

        # ── Step 4: persist manifest ───────────
        if not dry_run:
            self._manifest.save()

        result.manifest_summary = self._manifest.summary()
        logger.info(
            f"[Sync] Done — new={result.new_files} modified={result.modified} "
            f"deleted={result.deleted} skipped={result.skipped} failed={result.failed}"
        )
        return result

    # ── Internal handlers ─────────────────────

    async def _handle_upsert(
        self, sp_file: SPFile, action: str, dry_run: bool
    ) -> FileSyncResult:
        rp         = sp_file.relative_path
        local_path = str(self._media_dir / rp)
        logger.info(f"[Sync] {action.upper()} {rp} (etag: {sp_file.etag}) -> {local_path}")

        if dry_run:
            # Update manifest metadata but don't download or ingest
            self._manifest.upsert(
                relative_path  = rp,
                drive_item_id  = sp_file.drive_item_id,
                etag           = sp_file.etag,
                size           = sp_file.size,
                last_modified  = sp_file.last_modified,
                local_path     = local_path,
                ingested       = False,
            )
            return FileSyncResult(rp, action, True)

        try:
            # a. Download
            await self._client.download_file(sp_file, local_path)

            # b. Update manifest (before ingest — so partial ingest is retryable)
            self._manifest.upsert(
                relative_path  = rp,
                drive_item_id  = sp_file.drive_item_id,
                etag           = sp_file.etag,
                size           = sp_file.size,
                last_modified  = sp_file.last_modified,
                local_path     = local_path,
                ingested       = False,
            )

            # c. If modified, purge old vectors first
            if action == "modified":
                await self._purge_from_vector_db(local_path)

            # d. Ingest into vector DB
            await self._ingest_file(local_path)

            self._manifest.mark_ingested(rp)
            return FileSyncResult(rp, action, True)

        except Exception as exc:
            logger.error(f"[Sync] Failed to process {rp}: {exc}")
            return FileSyncResult(rp, action, False, str(exc))

    async def _handle_delete(self, relative_path: str, dry_run: bool) -> FileSyncResult:
        logger.info(f"[Sync] DELETED {relative_path}")
        entry = self._manifest.get(relative_path)
        local_path = entry.get("local_path", "") if entry else ""

        if dry_run:
            return FileSyncResult(relative_path, "deleted", True)

        try:
            # Remove from vector DB first
            if local_path:
                await self._purge_from_vector_db(local_path)

            # Remove local file
            p = Path(local_path)
            if p.exists():
                p.unlink()
                logger.debug(f"[Sync] Removed local file: {local_path}")

            self._manifest.remove(relative_path)
            return FileSyncResult(relative_path, "deleted", True)

        except Exception as exc:
            logger.error(f"[Sync] Failed to delete {relative_path}: {exc}")
            return FileSyncResult(relative_path, "deleted", False, str(exc))

    # ── Ingest / purge hooks ──────────────────
    async def _ingest_file(self, local_path: str) -> None:
        """
        Delegate to the existing standalone ingest_file function.
        """
        from app.services.ingest_service import ingest_file
        # Import the factory variable from core.database
        from core.database import _async_session_factory 
        from pathlib import Path

        if _async_session_factory is None:
            return

        # Ensure we use an absolute path so the document processor finds the file
        abs_path = Path(local_path).resolve()

        async with _async_session_factory() as session:
            await ingest_file(
                session=session,
                file_path=abs_path, # Pass the resolved absolute path
                skip_duplicates=False
            )

    async def _purge_from_vector_db(self, local_path: str) -> None:
        """
        Remove all chunks for a file from SQLite + FAISS.
        """
        from app.services.ingest_service import purge_file

        # Call the standalone function
        await purge_file(file_path=local_path)