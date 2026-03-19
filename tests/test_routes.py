"""HTTP-level tests for the FastAPI app."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_root() -> None:
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert body["docs"] == "/docs"
    assert body["api"] == "/api"


def test_upload_dataset_csv() -> None:
    files = {"file": ("data.csv", b"t,o\n0,1.0\n1,2.0\n", "text/csv")}
    data = {"treatment": "t", "outcome": "o"}
    r = client.post("/api/datasets", files=files, data=data)
    assert r.status_code == 200
    payload = r.json()
    assert payload["rows"] == 2
    assert payload["treatment"] == "t"
    did = payload["id"]

    r2 = client.get(f"/api/datasets/{did}")
    assert r2.status_code == 200
    assert r2.json()["id"] == did

    listed = client.get("/api/datasets")
    assert listed.status_code == 200
    assert len(listed.json()) == 1


def test_upload_empty_file_400() -> None:
    files = {"file": ("empty.csv", b"", "text/csv")}
    data = {"treatment": "t", "outcome": "o"}
    r = client.post("/api/datasets", files=files, data=data)
    assert r.status_code == 400


def test_get_dataset_404() -> None:
    r = client.get("/api/datasets/00000000-0000-0000-0000-000000000000")
    assert r.status_code == 404


def test_causal_missing_column_400() -> None:
    files = {"file": ("d.csv", b"t,y\n0,1\n1,2\n", "text/csv")}
    r = client.post(
        "/api/datasets",
        files=files,
        data={"treatment": "t", "outcome": "y"},
    )
    assert r.status_code == 200
    did = r.json()["id"]
    r2 = client.post(
        f"/api/datasets/{did}/causal",
        json={
            "treatment": "t",
            "outcome": "y",
            "common_causes": ["not_a_column"],
            "effect_modifiers": [],
        },
    )
    assert r2.status_code == 400
