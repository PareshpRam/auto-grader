from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_read_root():
    """Verify that the main dashboard HTML page loads successfully."""
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]

def test_get_test_assignments():
    """Verify the test assignments endpoint returns valid data."""
    response = client.get("/test-assignments")
    assert response.status_code == 200

def test_grade_endpoint_validation():
    """Verify the grade endpoint handles malformed or empty payloads gracefully."""
    response = client.post("/grade", json={})
    # FastAPI validation should return 422 for missing required fields
    assert response.status_code in [400, 422]