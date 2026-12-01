"""FastAPI backend server for ML Lab Studio (ETMLML305)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .curriculum_data import CURRICULUM
from .ml_engine import (
    export_capstone_joblib,
    predict_capstone_attrition,
    run_safe_snippet,
    sim_unit1_cleaning,
    sim_unit1_csv,
    sim_unit2_knn,
    sim_unit2_logistic,
    sim_unit2_regression,
    sim_unit3_hierarchical,
    sim_unit3_kmeans,
    sim_unit3_pca,
    sim_unit3_segmentation,
    sim_unit4_bias_variance,
    sim_unit4_pipeline_lab,
    sim_unit4_scaling,
    sim_unit4_smote,
)

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
PROGRESS_FILE = (
    Path("/tmp/ml_lab_progress_store.json")
    if os.environ.get("VERCEL") or not os.access(BASE_DIR, os.W_OK)
    else BASE_DIR / "progress_store.json"
)

app = FastAPI(
    title="ML Lab Studio API",
    description="Python FastAPI + Scikit-learn backend powering interactive 3D ML simulations, notes, quizzes, and Capstone inference.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def no_cache_frontend(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, must-revalidate"
    return response


# ---------------------------------------------------------------------------
# Request Models
# ---------------------------------------------------------------------------
class Unit1CleanReq(BaseModel):
    seed: int = 1
    noise: float = 0.30
    iqrFilter: bool = False
    imputeMode: str = "none"


class Unit2RegReq(BaseModel):
    w1: float = 0.4
    w2: float = -0.2
    b: float = 0.0
    autoFit: bool = False


class Unit2KnnReq(BaseModel):
    k: int = 5
    qx: float = 0.2
    qy: float = 0.0
    qz: float = 0.1


class Unit3KmeansReq(BaseModel):
    k: int = 3
    iteration: int = 0


class Unit3PcaReq(BaseModel):
    alpha: float = 0.0


class Unit4ScalingReq(BaseModel):
    scalerMode: str = "raw"


class Unit4BiasVarReq(BaseModel):
    complexity: int = 4
    folds: int = 5


class Unit1CsvReq(BaseModel):
    csvText: str
    cols: Optional[List[str]] = None
    iqrFilter: bool = False
    imputeMode: str = "median"


class Unit2LogisticReq(BaseModel):
    threshold: float = 0.50


class Unit3HierReq(BaseModel):
    nClusters: int = 3


class Unit4SmoteReq(BaseModel):
    strategy: str = "none"


class Unit3SegReq(BaseModel):
    k: int = 5


class Unit4PipeLabReq(BaseModel):
    encodingMode: str = "ohe"
    workflowMode: str = "pipeline"


class SnippetReq(BaseModel):
    code: str


class CapstonePredictReq(BaseModel):
    monthlyIncome: float = 4500.0
    overtime: bool = True
    yearsAtCompany: int = 2
    jobSatisfaction: int = 2
    workLifeBalance: int = 2


class ProgressPayload(BaseModel):
    checked: Dict[str, bool] = {}
    quizPassed: Dict[str, bool] = {}
    missions: Dict[str, bool] = {}


def _read_progress() -> dict:
    if PROGRESS_FILE.exists():
        try:
            d = json.loads(PROGRESS_FILE.read_text(encoding="utf-8"))
            d.setdefault("checked", {})
            d.setdefault("quizPassed", {})
            d.setdefault("missions", {})
            return d
        except Exception:
            pass
    return {"checked": {}, "quizPassed": {}, "missions": {}}


def _write_progress(data: dict) -> None:
    try:
        PROGRESS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError:
        pass


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health():
    return {"status": "ok", "backend": "FastAPI + Scikit-learn"}


@app.get("/api/curriculum")
def get_curriculum():
    return CURRICULUM


@app.get("/api/progress")
def get_progress():
    return _read_progress()


@app.post("/api/progress")
def save_progress(payload: ProgressPayload):
    data = {"checked": payload.checked, "quizPassed": payload.quizPassed, "missions": payload.missions}
    _write_progress(data)
    return data


@app.delete("/api/progress")
def reset_progress():
    empty = {"checked": {}, "quizPassed": {}, "missions": {}}
    _write_progress(empty)
    return empty


@app.post("/api/sim/unit1/cleaning")
def run_unit1_cleaning(req: Unit1CleanReq):
    return sim_unit1_cleaning(req.seed, req.noise, req.iqrFilter, req.imputeMode)


@app.post("/api/sim/unit1/upload-csv")
def run_unit1_csv(req: Unit1CsvReq):
    try:
        return sim_unit1_csv(req.csvText, req.cols, req.iqrFilter, req.imputeMode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/sim/unit2/regression")
def run_unit2_regression(req: Unit2RegReq):
    return sim_unit2_regression(req.w1, req.w2, req.b, req.autoFit)


@app.post("/api/sim/unit2/knn")
def run_unit2_knn(req: Unit2KnnReq):
    return sim_unit2_knn(req.k, req.qx, req.qy, req.qz)


@app.post("/api/sim/unit2/logistic")
def run_unit2_logistic(req: Unit2LogisticReq):
    return sim_unit2_logistic(req.threshold)


@app.post("/api/sim/unit3/kmeans")
def run_unit3_kmeans(req: Unit3KmeansReq):
    return sim_unit3_kmeans(req.k, req.iteration)


@app.post("/api/sim/unit3/pca")
def run_unit3_pca(req: Unit3PcaReq):
    return sim_unit3_pca(req.alpha)


@app.post("/api/sim/unit3/hierarchical")
def run_unit3_hierarchical(req: Unit3HierReq):
    return sim_unit3_hierarchical(req.nClusters)


@app.post("/api/sim/unit3/segmentation")
def run_unit3_segmentation(req: Unit3SegReq):
    return sim_unit3_segmentation(req.k)


@app.post("/api/sim/unit4/scaling")
def run_unit4_scaling(req: Unit4ScalingReq):
    return sim_unit4_scaling(req.scalerMode)


@app.post("/api/sim/unit4/bias-variance")
def run_unit4_bias_variance(req: Unit4BiasVarReq):
    return sim_unit4_bias_variance(req.complexity, req.folds)


@app.post("/api/sim/unit4/smote")
def run_unit4_smote(req: Unit4SmoteReq):
    return sim_unit4_smote(req.strategy)


@app.post("/api/sim/unit4/pipeline-lab")
def run_unit4_pipeline_lab(req: Unit4PipeLabReq):
    return sim_unit4_pipeline_lab(req.encodingMode, req.workflowMode)


@app.post("/api/capstone/predict")
def run_capstone_predict(req: CapstonePredictReq):
    return predict_capstone_attrition(
        req.monthlyIncome,
        req.overtime,
        req.yearsAtCompany,
        req.jobSatisfaction,
        req.workLifeBalance,
    )


@app.get("/api/capstone/export")
def download_capstone_joblib():
    raw = export_capstone_joblib()
    return Response(
        content=raw,
        media_type="application/octet-stream",
        headers={"Content-Disposition": "attachment; filename=attrition_pipeline_v1.joblib"},
    )


@app.post("/api/run-snippet")
def execute_snippet(req: SnippetReq):
    return run_safe_snippet(req.code)


# ---------------------------------------------------------------------------
# Serve Frontend Static Assets
# ---------------------------------------------------------------------------
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))
