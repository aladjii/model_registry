from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class ModelCreate(BaseModel):
    name: str
    team: str
    description: str = ""


class ModelOut(BaseModel):
    id: int
    name: str
    team: str
    description: str
    created_at: str


class VersionOut(BaseModel):
    id: int
    model_id: int
    version: str
    status: str
    metrics: str
    parameters: str
    dataset: str
    artifact_path: str
    created_at: str


class StatusUpdate(BaseModel):
    status: str  # dev | staging | production | archived


class ImportResult(BaseModel):
    imported: int
    skipped: int
    details: list[str]
