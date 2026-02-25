import json
import os
import shutil
import tempfile
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Query
from fastapi.responses import FileResponse

from .database import get_db, init_db
from .schemas import ModelCreate, ModelOut, VersionOut, StatusUpdate, ImportResult

STORAGE_DIR = os.environ.get("STORAGE_DIR", "models_storage")


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    os.makedirs(STORAGE_DIR, exist_ok=True)
    yield


app = FastAPI(
    title="Model Registry",
    description="Simple ML Model Registry",
    version="1.0.0",
    lifespan=lifespan,
)


# ──────────────── Models CRUD ────────────────


@app.post("/models", response_model=ModelOut, status_code=201)
async def create_model(body: ModelCreate):
    db = await get_db()
    try:
        cursor = await db.execute(
            "INSERT INTO models (name, team, description) VALUES (?, ?, ?)",
            (body.name, body.team, body.description),
        )
        await db.commit()
        row = await db.execute("SELECT * FROM models WHERE id = ?", (cursor.lastrowid,))
        model = await row.fetchone()
        return dict(model)
    except Exception as e:
        if "UNIQUE" in str(e):
            raise HTTPException(400, f"Model '{body.name}' already exists")
        raise
    finally:
        await db.close()


@app.get("/models", response_model=list[ModelOut])
async def list_models(
    team: str | None = Query(None),
    name: str | None = Query(None),
):
    db = await get_db()
    try:
        query = "SELECT * FROM models WHERE 1=1"
        params = []
        if team:
            query += " AND team = ?"
            params.append(team)
        if name:
            query += " AND name LIKE ?"
            params.append(f"%{name}%")
        query += " ORDER BY created_at DESC"
        cursor = await db.execute(query, params)
        rows = await cursor.fetchall()
        return [dict(r) for r in rows]
    finally:
        await db.close()


@app.get("/models/{model_id}", response_model=ModelOut)
async def get_model(model_id: int):
    db = await get_db()
    try:
        cursor = await db.execute("SELECT * FROM models WHERE id = ?", (model_id,))
        row = await cursor.fetchone()
        if not row:
            raise HTTPException(404, "Model not found")
        return dict(row)
    finally:
        await db.close()


@app.delete("/models/{model_id}", status_code=204)
async def delete_model(model_id: int):
    db = await get_db()
    try:
        cursor = await db.execute("SELECT * FROM models WHERE id = ?", (model_id,))
        model = await cursor.fetchone()
        if not model:
            raise HTTPException(404, "Model not found")
        # Delete all version artifacts
        vcursor = await db.execute(
            "SELECT artifact_path FROM versions WHERE model_id = ?", (model_id,)
        )
        versions = await vcursor.fetchall()
        for v in versions:
            p = Path(v["artifact_path"])
            if p.exists():
                shutil.rmtree(p)
        await db.execute("DELETE FROM models WHERE id = ?", (model_id,))
        await db.commit()
    finally:
        await db.close()


# ──────────────── Versions CRUD ────────────────


@app.post("/models/{model_id}/versions", response_model=VersionOut, status_code=201)
async def create_version(
    model_id: int,
    version: str = Form(...),
    metrics: str = Form("{}"),
    parameters: str = Form("{}"),
    dataset: str = Form(""),
    artifact: UploadFile = File(...),
):
    db = await get_db()
    try:
        # Check model exists
        cursor = await db.execute("SELECT * FROM models WHERE id = ?", (model_id,))
        model = await cursor.fetchone()
        if not model:
            raise HTTPException(404, "Model not found")

        # Validate JSON fields
        try:
            json.loads(metrics)
            json.loads(parameters)
        except json.JSONDecodeError:
            raise HTTPException(400, "metrics and parameters must be valid JSON")

        # Save artifact
        artifact_dir = os.path.join(STORAGE_DIR, model["name"], version)
        os.makedirs(artifact_dir, exist_ok=True)

        artifact_file = os.path.join(artifact_dir, artifact.filename)
        with open(artifact_file, "wb") as f:
            content = await artifact.read()
            f.write(content)

        # If zip, extract
        if artifact.filename.endswith(".zip"):
            with zipfile.ZipFile(artifact_file, "r") as z:
                z.extractall(artifact_dir)

        cursor = await db.execute(
            """INSERT INTO versions (model_id, version, metrics, parameters, dataset, artifact_path)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (model_id, version, metrics, parameters, dataset, artifact_dir),
        )
        await db.commit()

        row = await db.execute("SELECT * FROM versions WHERE id = ?", (cursor.lastrowid,))
        ver = await row.fetchone()
        return dict(ver)
    except HTTPException:
        raise
    except Exception as e:
        if "UNIQUE" in str(e):
            raise HTTPException(400, f"Version '{version}' already exists for this model")
        raise
    finally:
        await db.close()


@app.get("/models/{model_id}/versions", response_model=list[VersionOut])
async def list_versions(
    model_id: int,
    status: str | None = Query(None),
):
    db = await get_db()
    try:
        query = "SELECT * FROM versions WHERE model_id = ?"
        params: list = [model_id]
        if status:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC"
        cursor = await db.execute(query, params)
        rows = await cursor.fetchall()
        return [dict(r) for r in rows]
    finally:
        await db.close()


@app.get("/models/{model_id}/versions/{version}", response_model=VersionOut)
async def get_version(model_id: int, version: str):
    db = await get_db()
    try:
        cursor = await db.execute(
            "SELECT * FROM versions WHERE model_id = ? AND version = ?",
            (model_id, version),
        )
        row = await cursor.fetchone()
        if not row:
            raise HTTPException(404, "Version not found")
        return dict(row)
    finally:
        await db.close()


@app.patch("/models/{model_id}/versions/{version}/status", response_model=VersionOut)
async def update_status(model_id: int, version: str, body: StatusUpdate):
    valid = {"dev", "staging", "production", "archived"}
    if body.status not in valid:
        raise HTTPException(400, f"Status must be one of: {valid}")

    db = await get_db()
    try:
        # If promoting to production, demote current production version
        if body.status == "production":
            await db.execute(
                """UPDATE versions SET status = 'archived'
                   WHERE model_id = ? AND status = 'production'""",
                (model_id,),
            )

        await db.execute(
            "UPDATE versions SET status = ? WHERE model_id = ? AND version = ?",
            (body.status, model_id, version),
        )
        await db.commit()

        cursor = await db.execute(
            "SELECT * FROM versions WHERE model_id = ? AND version = ?",
            (model_id, version),
        )
        row = await cursor.fetchone()
        if not row:
            raise HTTPException(404, "Version not found")
        return dict(row)
    finally:
        await db.close()


@app.get("/models/{model_id}/versions/{version}/download")
async def download_version(model_id: int, version: str):
    db = await get_db()
    try:
        cursor = await db.execute(
            "SELECT v.*, m.name as model_name FROM versions v JOIN models m ON v.model_id = m.id WHERE v.model_id = ? AND v.version = ?",
            (model_id, version),
        )
        row = await cursor.fetchone()
        if not row:
            raise HTTPException(404, "Version not found")

        artifact_path = row["artifact_path"]
        if not os.path.exists(artifact_path):
            raise HTTPException(404, "Artifacts not found on disk")

        # Create zip of the artifact directory
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".zip")
        with zipfile.ZipFile(tmp.name, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, dirs, files in os.walk(artifact_path):
                for file in files:
                    filepath = os.path.join(root, file)
                    arcname = os.path.relpath(filepath, artifact_path)
                    zf.write(filepath, arcname)

        return FileResponse(
            tmp.name,
            media_type="application/zip",
            filename=f"{row['model_name']}_{version}.zip",
        )
    finally:
        await db.close()


# ──────────────── Import legacy models ────────────────


@app.post("/import", response_model=ImportResult)
async def import_legacy(source_dir: str = Form(...)):
    """Import models from legacy directory structure like models/mlds_1/my_model_v1/"""
    if not os.path.exists(source_dir):
        raise HTTPException(400, f"Directory '{source_dir}' not found")

    db = await get_db()
    imported = 0
    skipped = 0
    details = []

    try:
        for team_dir in sorted(os.listdir(source_dir)):
            team_path = os.path.join(source_dir, team_dir)
            if not os.path.isdir(team_path):
                continue

            for model_dir in sorted(os.listdir(team_path)):
                model_path = os.path.join(team_path, model_dir)
                if not os.path.isdir(model_path):
                    continue

                model_name = f"{team_dir}__{model_dir}"

                # Create or get model
                cursor = await db.execute(
                    "SELECT id FROM models WHERE name = ?", (model_name,)
                )
                existing = await cursor.fetchone()
                if existing:
                    skipped += 1
                    details.append(f"SKIP {model_name}: already exists")
                    continue

                cursor = await db.execute(
                    "INSERT INTO models (name, team, description) VALUES (?, ?, ?)",
                    (model_name, team_dir, f"Imported from {team_dir}/{model_dir}"),
                )
                model_id = cursor.lastrowid

                # Copy artifacts
                dest = os.path.join(STORAGE_DIR, model_name, "v1")
                os.makedirs(dest, exist_ok=True)
                shutil.copytree(model_path, dest, dirs_exist_ok=True)

                await db.execute(
                    """INSERT INTO versions (model_id, version, artifact_path, dataset)
                       VALUES (?, 'v1', ?, ?)""",
                    (model_id, dest, f"Imported from {model_path}"),
                )
                imported += 1
                details.append(f"OK {model_name}")

        await db.commit()
    finally:
        await db.close()

    return ImportResult(imported=imported, skipped=skipped, details=details)


# ──────────────── Health ────────────────


@app.get("/health")
async def health():
    return {"status": "ok"}
