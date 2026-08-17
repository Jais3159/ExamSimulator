"""
Tests for /api/health endpoint.
"""


def test_health_returns_200(client):
    """Health endpoint should return 200 with expected fields."""
    response = client.get("/api/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "healthy"
    assert data["app"] == "ExamPilot"
    assert "version" in data
    assert "timestamp" in data
    assert data["database"] == "sqlite"


def test_health_contains_lm_studio_url(client):
    """Health response should expose the configured LM Studio URL."""
    response = client.get("/api/health")
    data = response.json()
    assert "lm_studio_url" in data
    assert data["lm_studio_url"].startswith("http")
