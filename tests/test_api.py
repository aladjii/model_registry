import os
import sys
import tempfile
import zipfile

import pytest
from httpx import AsyncClient, ASGITransport

# Use a temp FILE db (not :memory:) because aiosqlite opens new connections each time
_test_db = os.path.join(tempfile.mkdtemp(), "test.db")
os.environ["DB_PATH"] = _test_db
os.environ["STORAGE_DIR"] = tempfile.mkdtemp()

from app.main import app
from app.database import init_db


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_full_workflow():
    await init_db()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Health
        r = await client.get("/health")
        assert r.status_code == 200

        # Create model
        r = await client.post("/models", json={
            "name": "test_model",
            "team": "mlds_1",
            "description": "Test model"
        })
        assert r.status_code == 201
        model = r.json()
        model_id = model["id"]

        # List models
        r = await client.get("/models")
        assert len(r.json()) == 1

        # Filter by team
        r = await client.get("/models", params={"team": "mlds_1"})
        assert len(r.json()) == 1
        r = await client.get("/models", params={"team": "mlds_999"})
        assert len(r.json()) == 0

        # Create a dummy artifact zip
        tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
        with zipfile.ZipFile(tmp.name, "w") as zf:
            zf.writestr("model.bin", b"fake model data" * 100)
        tmp.close()

        # Upload version
        with open(tmp.name, "rb") as f:
            r = await client.post(
                f"/models/{model_id}/versions",
                data={
                    "version": "1.0.0",
                    "metrics": '{"auc": 0.95}',
                    "parameters": '{"lr": 0.001}',
                    "dataset": "train_v1",
                },
                files={"artifact": ("model.zip", f, "application/zip")},
            )
        assert r.status_code == 201
        ver = r.json()
        assert ver["version"] == "1.0.0"
        assert ver["status"] == "dev"

        # List versions
        r = await client.get(f"/models/{model_id}/versions")
        assert len(r.json()) == 1

        # Update status
        r = await client.patch(
            f"/models/{model_id}/versions/1.0.0/status",
            json={"status": "production"},
        )
        assert r.json()["status"] == "production"

        # Download
        r = await client.get(f"/models/{model_id}/versions/1.0.0/download")
        assert r.status_code == 200
        assert "application/zip" in r.headers["content-type"]

        # Duplicate model should fail
        r = await client.post("/models", json={
            "name": "test_model",
            "team": "mlds_1",
        })
        assert r.status_code == 400

        os.unlink(tmp.name)