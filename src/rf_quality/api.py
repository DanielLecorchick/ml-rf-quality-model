"""Loopback-only FastAPI scoring service backed by a trusted model artifact.

No external Vector API requests are issued; alerts are stored in local SQLite.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .alerts import AlertPolicy, LocalStationMonitor
from .artifacts import load_model_bundle, predict_bundle
from .feature_artifacts import load_feature_bundle
from .features import FEATURE_NAMES, extract_features


class IQObservation(BaseModel):
    station_id: str = Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_.:-]+$")
    window_id: str | None = Field(default=None, max_length=256)
    i: list[float] = Field(min_length=8)
    q: list[float] = Field(min_length=8)

    @field_validator("i", "q")
    @classmethod
    def finite(cls, values: list[float]) -> list[float]:
        if not all(math.isfinite(v) for v in values):
            raise ValueError("I/Q samples must be finite")
        return values


class IQBatch(BaseModel):
    observations: list[IQObservation] = Field(min_length=1, max_length=64)


StationID = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_.:-]+$")]


class FeatureObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    station_id: StationID | None = None
    observation_id: Annotated[str, Field(min_length=1, max_length=256)] | None = None
    features: dict[str, Any] = Field(description="Exact ordered schema is listed by GET /model/features.")


class FeatureBatch(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    observations: list[FeatureObservation] = Field(min_length=1, max_length=64)


def create_app(model_directory: Path | None = None, *,
               alert_db: Path = Path("results/local_alerts.sqlite"),
               policy: AlertPolicy | None = None,
               feature_directory: Path | None = None,
               feature_alert_db: Path | None = None) -> FastAPI:
    """Load trusted local artifacts once at startup."""
    if model_directory is None and feature_directory is None:
        raise ValueError("At least one trusted I/Q or feature artifact is required")
    feature = load_feature_bundle(feature_directory) if feature_directory is not None else None
    if feature_alert_db is not None:
        if feature is None or feature.manifest["provenance"]["dataset_kind"] != "synthetic":
            raise ValueError("Feature station monitoring requires a synthetic training artifact")
        if model_directory is not None and Path(feature_alert_db).resolve() == Path(alert_db).resolve():
            raise ValueError("I/Q and simulated feature monitoring require different database paths")

    model, manifest, monitor = None, None, None
    if model_directory is not None:
        model, manifest = load_model_bundle(model_directory)
        if tuple(manifest["feature_names"]) != FEATURE_NAMES:
            raise ValueError("The trained feature schema does not match this application version")
        monitor = LocalStationMonitor(alert_db, policy)
    feature_monitor = (LocalStationMonitor(feature_alert_db, policy, stream="simulated_features")
                       if feature_alert_db is not None else None)
    app = FastAPI(title="PSWS RF Quality (local prototype)", version="0.1.0")

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        if request.url.path in {"/predict/features", "/predict/features/batch"}:
            # Validation errors can contain the original request's NaN/Infinity.
            return JSONResponse(status_code=422, content={"detail": [
                {key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()
            ]})
        return await request_validation_exception_handler(request, exc)

    @app.get("/health")
    def health():
        name = manifest["name"] if manifest is not None else feature.manifest["name"]
        return {"status": "ok", "model": name, "alerts": "local-only"}

    @app.get("/model")
    def model_info():
        if manifest is None:
            raise HTTPException(status_code=503, detail="No I/Q model configured")
        return {"name": manifest["name"], "project_version": manifest["project_version"],
                "schema_version": manifest["schema_version"],
                "signal_length": manifest["signal_length"],
                "feature_names": manifest["feature_names"],
                "decision_threshold": manifest["decision_threshold"],
                "score_is_probability": manifest["score_is_probability"]}

    def score_observations(observations: list[IQObservation]) -> list[dict]:
        if monitor is None:
            raise HTTPException(status_code=503, detail="No I/Q model configured")
        expected = int(manifest["signal_length"])
        if any(len(obs.i) != expected or len(obs.q) != expected for obs in observations):
            raise HTTPException(status_code=422,
                                detail=f"Expected exactly {expected} I and Q samples per observation")
        signals = np.asarray([[obs.i, obs.q] for obs in observations], dtype=np.float32)
        if not np.isfinite(signals).all():
            raise HTTPException(status_code=422, detail="I/Q must remain finite as float32")
        features = np.stack([extract_features(x) for x in signals])
        result = predict_bundle(model, manifest, signals, features, FEATURE_NAMES)
        output = []
        for obs, score, pred in zip(observations, result.score, result.predicted, strict=True):
            station = monitor.record(obs.station_id, float(score), bool(pred), obs.window_id)
            output.append({"station_id": obs.station_id, "window_id": obs.window_id,
                           "quality": "poor" if pred else "acceptable", "poor_quality": bool(pred),
                           "score": float(score), "score_is_probability": result.is_probability,
                           "threshold": float(model.threshold),
                           "features": {key: float(value) for key, value in zip(FEATURE_NAMES, features[len(output)], strict=True)},
                           "confidence_score": (float(max(score, 1 - score))
                                                if result.is_probability else None),
                           "confidence_calibrated": False,
                           "station": station})
        return output

    @app.post("/predict")
    def predict(observation: IQObservation):
        return score_observations([observation])[0]

    @app.post("/predict/batch")
    def predict_batch(batch: IQBatch):
        return {"predictions": score_observations(batch.observations)}

    @app.get("/stations/{station_id}")
    def station(station_id: str):
        if monitor is None:
            raise HTTPException(status_code=503, detail="No I/Q station monitor configured")
        return monitor.station(station_id)

    @app.get("/alerts")
    def alerts(limit: Annotated[int, Query(ge=1, le=500)] = 100):
        if monitor is None:
            raise HTTPException(status_code=503, detail="No I/Q station monitor configured")
        return {"delivery": "local-sqlite-only", "alerts": monitor.alerts(limit)}

    @app.get("/model/features")
    def feature_info():
        if feature is None:
            raise HTTPException(status_code=503, detail="No feature model configured")
        metadata = feature.manifest
        return {key: metadata[key] for key in (
            "name", "artifact_id", "model_version", "schema_version", "feature_schema",
            "feature_names", "missing_value_policy", "decision_threshold",
            "score_is_probability", "score_is_calibrated", "class_mapping",
        )}

    def score_features(observations: list[FeatureObservation]) -> list[dict]:
        metadata = feature_info()
        try:
            matrix = feature.input_matrix([obs.features for obs in observations])
            scores = feature.score(matrix)
        except (ValueError, FloatingPointError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        output = []
        threshold = metadata["decision_threshold"]
        for obs, value in zip(observations, scores, strict=True):
            score = float(value)
            poor = score >= threshold
            station = None
            if feature_monitor is not None and obs.station_id and obs.observation_id:
                station = feature_monitor.record(obs.station_id, score, poor, obs.observation_id)
            output.append({
                "observation_id": obs.observation_id, "station_id": obs.station_id,
                "quality": "poor" if poor else "acceptable", "predicted_label": int(poor),
                "score": score, "decision_threshold": threshold,
                "decision_margin": score - threshold,
                "model_name": metadata["name"], "artifact_id": metadata["artifact_id"],
                "model_version": metadata["model_version"],
                "feature_schema": metadata["feature_schema"],
                "schema_version": metadata["schema_version"],
                "score_is_probability": metadata["score_is_probability"],
                "score_is_calibrated": metadata["score_is_calibrated"],
                "station": station,
            })
        return output

    @app.post("/predict/features")
    def predict_features(observation: FeatureObservation):
        return score_features([observation])[0]

    @app.post("/predict/features/batch")
    def predict_features_batch(batch: FeatureBatch):
        return {"predictions": score_features(batch.observations)}

    @app.get("/stations/{station_id}/features")
    def feature_station(station_id: StationID):
        if feature_monitor is None:
            raise HTTPException(status_code=503, detail="Simulated feature monitoring is disabled")
        return feature_monitor.station_history(station_id)

    @app.get("/alerts/features")
    def feature_alerts(limit: Annotated[int, Query(ge=1, le=500)] = 100):
        if feature_monitor is None:
            raise HTTPException(status_code=503, detail="Simulated feature monitoring is disabled")
        return {"delivery": "local-sqlite-only", "alerts": feature_monitor.alerts(limit)}

    return app
