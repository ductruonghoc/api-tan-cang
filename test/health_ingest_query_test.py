import pytest
import httpx

# Configure the base URL for your running server
BASE_URL = "http://localhost:8000"

@pytest.fixture(scope="session")
def client():
    """HTTP client for making requests to the live server."""
    return httpx.Client(base_url=BASE_URL, timeout=30)


# ─── HEALTH TESTS ───

def test_health_check_returns_ok(client):
    """Health endpoint should always return 200 with ok status"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "timestamp" in data
    assert "version" in data


def test_health_readiness(client):
    """Readiness probe checks DB and FAISS"""
    response = client.get("/health/ready")
    assert response.status_code == 200
    data = response.json()
    assert "db" in data
    assert "faiss" in data


def test_health_stats(client):
    """Stats endpoint returns index information"""
    response = client.get("/health/stats")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data["total_documents"], int)
    assert isinstance(data["embedding_dim"], int)


# ─── INGEST TESTS ───

def test_ingest_directory_valid(client):
    """Ingest valid directory"""
    payload = {"directory": "./media", "recursive": True}
    response = client.post("/ingest/directory", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "total" in data
    assert "ok" in data
    assert "results" in data


def test_ingest_file_invalid_path(client):
    """Should handle missing files gracefully"""
    payload = {"file_path": "./nonexistent/file.pdf"}
    response = client.post("/ingest/file", json=payload)
    assert response.status_code >= 400


def test_ingest_status(client):
    """Get status of ingested file"""
    response = client.get("/ingest/status/1")
    # May be 200 if file exists, 404 if not
    assert response.status_code in [200, 404]


# ─── QUERY TESTS ───

def test_query_invalid_question_too_short(client):
    """Question too short should fail validation"""
    payload = {"question": "ab"}  # Less than min_length=3
    response = client.post("/query", json=payload)
    assert response.status_code == 422  # Validation error


def test_query_with_valid_question(client):
    """Query with valid question (assumes some documents ingested)"""
    payload = {"question": "Biện pháp tăng cường các biện pháp phòng, chống bệnh truyền nhiễm mùa Đông-Xuân?"}
    response = client.post("/query", json=payload)
    # Will be 200 if docs exist, may fail if no documents ingested yet
    if response.status_code == 200:
        data = response.json()
        print(f"Query response: {data}")
        assert "question" in data
        assert "answer" in data
        assert "sources" in data
        assert isinstance(data["sources"], list)


def test_query_with_category_hint(client):
    """Query with category hint"""
    payload = {
        "question": "What are the contract details?",
        "category_hint": "contract"
    }
    response = client.post("/query", json=payload)
    if response.status_code == 200:
        data = response.json()
        assert "question" in data
        assert "answer" in data