import pytest
import httpx

# Configure the base URL for your running server
BASE_URL = "http://localhost:8000"

@pytest.fixture(scope="session")
def client():
    """HTTP client for making requests to the live server."""
    return httpx.Client(base_url=BASE_URL, timeout=120)  # Increased timeout for sync tasks


# ─── SYNC CONFIGURATION & STATUS ───

def test_sync_status(client):
    """Check if sync configuration and last run metadata are accessible"""
    response = client.get("/sync/status")
    assert response.status_code == 200
    data = response.json()
    assert "sp_site_url" in data
    assert "sync_configured" in data
    assert "last_sync" in data
    assert isinstance(data["sync_configured"], bool)


def test_get_manifest(client):
    """Inspect the current manifest state"""
    response = client.get("/sync/manifest")
    assert response.status_code == 200
    data = response.json()
    assert "summary" in data
    assert "files" in data
    assert isinstance(data["files"], dict)


def test_get_manifest_filtered(client):
    """Check manifest filtering by ingested_only query param"""
    response = client.get("/sync/manifest", params={"ingested_only": True})
    assert response.status_code == 200
    data = response.json()
    # Ensure all returned files have ingested=True
    for file_info in data["files"].values():
        assert file_info.get("ingested") is True


# ─── SYNC EXECUTION (DRY RUN) ───

def test_sync_dry_run(client):
    """
    Test the dry-run endpoint. 
    Note: This may return 503 if env vars aren't set in the test environment.
    """
    response = client.post("/sync/dry-run")
    
    # If SharePoint is not configured in the test env, 503 is expected
    if response.status_code == 503:
        assert "SharePoint not configured" in response.json()["detail"]
    else:
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "total_remote" in data
        assert "manifest_summary" in data
        assert isinstance(data["details"], list)


# ─── SYNC EXECUTION (FULL RUN) ───

def test_sync_run_full(client):
    """
    Triggers a real sync. 
    Warning: This endpoint is synchronous and may take time depending on corpus size.
    """
    response = client.post("/sync/run")
    
    if response.status_code == 503:
        pytest.skip("SharePoint credentials not configured; skipping full sync test.")
    
    # Handle case where another sync is already running
    if response.status_code == 409:
        assert "Sync already in progress" in response.json()["detail"]
    else:
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        # Verify specific sync fields exist
        for key in ["new_files", "modified", "deleted", "skipped", "failed"]:
            assert key in data
            assert isinstance(data[key], int)