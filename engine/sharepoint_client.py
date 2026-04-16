"""
engine/sharepoint_client.py
───────────────────────────
Async Microsoft Graph API client for SharePoint file enumeration + download.
Uses Client-Credentials (app-only) OAuth2 via MSAL — no user login required.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import AsyncIterator, Optional
from urllib.parse import quote

import httpx
import msal
from loguru import logger


# ──────────────────────────────────────────────
# Data model
# ──────────────────────────────────────────────

@dataclass
class SPFile:
    """Represents a single file entry returned from Graph API."""
    drive_item_id: str          # Graph DriveItem id  (stable across renames)
    name: str                   # Filename, e.g. "circular.pdf"
    relative_path: str          # Path relative to the synced root folder
    size: int                   # Bytes
    last_modified: str          # ISO-8601 datetime string from Graph
    etag: str                   # Graph eTag — changes on every file mutation
    download_url: str           # Pre-auth @microsoft.graph.downloadUrl
    drive_id: Optional[str] = None # Populated during download for fallback URL construction


# ──────────────────────────────────────────────
# Client
# ──────────────────────────────────────────────

class SharePointClient:
    """
    Thin async wrapper around Microsoft Graph v1.0 for SharePoint drives.

    Credentials come from core.config (injected at construction time so this
    class stays unit-testable without env vars).
    """

    GRAPH_BASE = "https://graph.microsoft.com/v1.0"
    SCOPE      = ["https://graph.microsoft.com/.default"]

    def __init__(
        self,
        tenant_id:     str,
        client_id:     str,
        client_secret: str,
        site_url:      str,   # e.g. "https://contoso.sharepoint.com/sites/EOffice"
        root_folder:   str,   # e.g. "/Shared Documents/EOffice_Data"
        timeout:       int = 60,
    ) -> None:
        self._tenant_id     = tenant_id
        self._client_id     = client_id
        self._client_secret = client_secret
        self._site_url      = site_url.rstrip("/")
        self._root_folder   = root_folder.rstrip("/")
        self._timeout       = timeout

        # MSAL confidential-client app (token is cached in memory)
        self._msal_app = msal.ConfidentialClientApplication(
            client_id=client_id,
            client_credential=client_secret,
            authority=f"https://login.microsoftonline.com/{tenant_id}",
        )
        self._access_token: Optional[str] = None

    # ── Auth ──────────────────────────────────

    async def _get_token(self) -> str:
        """
        Fetch/refresh an app-only access token via MSAL.
        MSAL handles in-memory caching and expiry automatically.
        """
        result = await asyncio.to_thread(
            self._msal_app.acquire_token_for_client,
            scopes=self.SCOPE,
        )
        if "access_token" not in result:
            error = result.get("error_description", result.get("error", "unknown"))
            raise RuntimeError(f"MSAL token acquisition failed: {error}")
        return result["access_token"]

    def _auth_headers(self, token: str) -> dict:
        return {"Authorization": f"Bearer {token}", "Accept": "application/json"}

    # ── Site / Drive resolution ───────────────

    async def _resolve_drive_id(self, client: httpx.AsyncClient, token: str) -> str:
            """
            Resolve the SharePoint site's default document library drive ID.
            Graph path: GET /sites/{hostname}:/{relative-path}:/drive
            """
            # 1. Strip protocol to get hostname and path
            # Example: "https://contoso.sharepoint.com/sites/EOffice" 
            # becomes "contoso.sharepoint.com/sites/EOffice"
            path_all = self._site_url.replace("https://", "").replace("http://", "")
            
            # 2. Split into hostname and site path
            parts = path_all.split("/", 1)
            hostname = parts[0]
            site_relative_path = f"/{parts[1]}" if len(parts) > 1 else ""

            # 3. Construct the colon-wrapped URL for site-by-path lookup
            # Format: /sites/hostname:/path/to/site:/drive
            # Note: We must NOT double-quote the slashes inside the path here
            url = f"{self.GRAPH_BASE}/sites/{hostname}:{site_relative_path}:/drive"

            logger.debug(f"[SharePoint] Resolving drive via URL: {url}")

            resp = await client.get(url, headers=self._auth_headers(token))
            
            if resp.status_code != 200:
                logger.error(f"[SharePoint] Drive resolution failed: {resp.status_code} - {resp.text}")
                resp.raise_for_status()
                
            drive_id = resp.json()["id"]
            logger.debug(f"[SharePoint] Resolved drive_id={drive_id}")
            return drive_id
    
    # ── File enumeration ──────────────────────

    async def list_files(self) -> list[SPFile]:
        """
        Recursively list all supported files under `root_folder`.
        Returns a flat list of SPFile objects.
        """
        token = await self._get_token()

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            drive_id = await self._resolve_drive_id(client, token)
            files: list[SPFile] = []
            await self._recurse_folder(
                client, token, drive_id,
                folder_path=self._root_folder,
                relative_base="",
                accumulator=files,
            )
            
            for file in files:
                file.drive_id = drive_id  # Use dot notation instead of brackets

        logger.info(f"[SharePoint] Listed {len(files)} files from {self._root_folder}")
        return files

    async def _recurse_folder(
        self,
        client:        httpx.AsyncClient,
        token:         str,
        drive_id:      str,
        folder_path:   str,
        relative_base: str,
        accumulator:   list[SPFile],
    ) -> None:
        """Graph: GET /drives/{drive-id}/root:{folder_path}:/children"""
        encoded_path = quote(folder_path, safe="/")
        url = (
            f"{self.GRAPH_BASE}/drives/{drive_id}"
            f"/root:{encoded_path}:/children"
            f"?$select=id,name,size,lastModifiedDateTime,eTag,file,folder"
            f"&@microsoft.graph.downloadUrl"  # include pre-auth download URL
        )

        while url:
            resp = await client.get(url, headers=self._auth_headers(token))
            resp.raise_for_status()
            data = resp.json()

            for item in data.get("value", []):
                rel_path = f"{relative_base}/{item['name']}".lstrip("/")

                if "folder" in item:
                    # Recurse into sub-folder
                    await self._recurse_folder(
                        client, token, drive_id,
                        folder_path=f"{folder_path}/{item['name']}",
                        relative_base=rel_path,
                        accumulator=accumulator,
                    )

                elif "file" in item and self._is_supported(item["name"]):
                    accumulator.append(SPFile(
                        drive_item_id=item["id"],
                        name=item["name"],
                        relative_path=rel_path,
                        size=item.get("size", 0),
                        last_modified=item.get("lastModifiedDateTime", ""),
                        etag=item.get("eTag", ""),
                        download_url=item.get("@microsoft.graph.downloadUrl", ""),
                    ))

            # Follow @odata.nextLink for paginated results
            url = data.get("@odata.nextLink")

    @staticmethod
    def _is_supported(filename: str) -> bool:
        ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
        return ext in {"pdf", "docx", "doc", "txt", "md"}

    # ── Download ──────────────────────────────

    # # async def download_file(self, sp_file: SPFile, dest_path: str) -> None:
    #     """
    #     Stream a SharePoint file to `dest_path` on local disk.
    #     Uses the pre-auth download URL embedded in the listing response.
    #     """
    #     import aiofiles
    #     from pathlib import Path

    #     Path(dest_path).parent.mkdir(parents=True, exist_ok=True)
    #     token = await self._get_token()

    #     async with httpx.AsyncClient(timeout=self._timeout) as client:
    #         # Prefer pre-auth URL; fall back to Graph drive-item endpoint
    #         url = sp_file.download_url or (
    #             f"{self.GRAPH_BASE}/drives"
    #             # drive_id not stored on SPFile; caller should use download_url
    #         )
    #         async with client.stream(
    #             "GET", url, headers=self._auth_headers(token), follow_redirects=True
    #         ) as resp:
    #             resp.raise_for_status()
    #             async with aiofiles.open(dest_path, "wb") as fh:
    #                 async for chunk in resp.aiter_bytes(chunk_size=65_536):
    #                     await fh.write(chunk)

    #     logger.debug(f"[SharePoint] Downloaded → {dest_path} ({sp_file.size} B)")

    async def download_file(self, sp_file: SPFile, dest_path: str) -> None:
        import aiofiles
        from pathlib import Path

        Path(dest_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Do NOT use the token if we have a pre-auth download_url
        headers = {}
        url = sp_file.download_url

        # Fallback only if download_url is missing
        if not url:
            token = await self._get_token()
            headers = self._auth_headers(token)
            # Use the direct item content endpoint as a fallback
            url = f"{self.GRAPH_BASE}/drives/{sp_file.drive_id}/items/{sp_file.drive_item_id}/content"

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            async with client.stream(
                "GET", url, headers=headers, follow_redirects=True
            ) as resp:
                resp.raise_for_status()
                async with aiofiles.open(dest_path, "wb") as fh:
                    async for chunk in resp.aiter_bytes(chunk_size=65_536):
                        await fh.write(chunk)

        logger.debug(f"[SharePoint] Downloaded → {dest_path} ({sp_file.size} B)")