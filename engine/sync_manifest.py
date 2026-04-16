"""
engine/sync_manifest.py
────────────────────────
JSON-backed manifest that tracks every synced SharePoint file.
Stored at  db/sharepoint_manifest.json  (same db/ directory as SQLite).

Schema (per file entry):
    {
        "<relative_path>": {
            "drive_item_id":  str,
            "etag":           str,   # Graph eTag — diff trigger
            "size":           int,
            "last_modified":  str,   # ISO-8601
            "local_path":     str,   # absolute path under ./media/
            "ingested":       bool,
            "ingested_at":    str | null
        }
    }
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from loguru import logger

MANIFEST_PATH = Path("db/sharepoint_manifest.json")


class SyncManifest:
    """Load-modify-save wrapper around the JSON manifest file."""

    def __init__(self, path: Path = MANIFEST_PATH) -> None:
        self._path = path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, dict] = self._load()

    # ── Persistence ───────────────────────────

    def _load(self) -> dict:
        if self._path.exists():
            try:
                return json.loads(self._path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                logger.warning("[Manifest] Corrupt manifest — starting fresh.")
        return {}

    def save(self) -> None:
        self._path.write_text(
            json.dumps(self._data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.debug(f"[Manifest] Saved {len(self._data)} entries → {self._path}")

    # ── Query helpers ─────────────────────────

    def get(self, relative_path: str) -> Optional[dict]:
        return self._data.get(relative_path)

    def all_paths(self) -> set[str]:
        return set(self._data.keys())

    def needs_ingest(self, relative_path: str, new_etag: str) -> bool:
        """
        Returns True when:
          • file is new (not in manifest), OR
          • file's eTag changed (content was modified in SharePoint)
        """
        entry = self._data.get(relative_path)
        if entry is None:
            return True
        return entry.get("etag", "") != new_etag

    # ── Mutations ─────────────────────────────

    def upsert(
        self,
        relative_path: str,
        drive_item_id: str,
        etag:          str,
        size:          int,
        last_modified: str,
        local_path:    str,
        ingested:      bool = False,
    ) -> None:
        self._data[relative_path] = {
            "drive_item_id": drive_item_id,
            "etag":          etag,
            "size":          size,
            "last_modified": last_modified,
            "local_path":    local_path,
            "ingested":      ingested,
            "ingested_at":   datetime.now(timezone.utc).isoformat() if ingested else None,
        }

    def mark_ingested(self, relative_path: str) -> None:
        if relative_path in self._data:
            self._data[relative_path]["ingested"] = True
            self._data[relative_path]["ingested_at"] = datetime.now(timezone.utc).isoformat()

    def remove(self, relative_path: str) -> Optional[dict]:
        """Remove an entry and return it (for caller to clean up local file)."""
        return self._data.pop(relative_path, None)

    # ── Stats snapshot ────────────────────────

    def summary(self) -> dict:
        total     = len(self._data)
        ingested  = sum(1 for v in self._data.values() if v.get("ingested"))
        pending   = total - ingested
        return {"total": total, "ingested": ingested, "pending_ingest": pending}