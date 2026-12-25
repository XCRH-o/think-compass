"""High-level orchestration pipeline for ThinkCompass."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
from scipy.spatial.distance import cosine

from .behavior import compute_behavioral_telemetry
from .neural import compute_neural_style_matrices
from .schema import Trajectory, load_trajectories
from .scoring import compute_fusion_matrix, score_against_anchors
from .stylometry import (
    compute_body_profile,
    compute_cot_matrices_and_axes,
    compute_cot_profile,
    family_weighted_mean_std,
)

DEFAULT_PALETTE = [
    "#00a5a6",
    "#ea4702",
    "#2e66fb",
    "#04777e",
    "#732db9",
    "#c2590a",
    "#0e7490",
    "#c81e1e",
    "#00692a",
    "#3b5bdb",
]


@dataclass
class ModelSpec:
    """Configuration for a single model to analyze."""

    id: str
    path: Union[str, Path]
    label: str = ""
    family: str = ""
    benchmark: str = "custom"
    color: str = ""
    archetype: str = "none"  # optional: "telegraphic" | "introspective" | "structured" | "none"
    max_records: Optional[int] = None

    def __post_init__(self) -> None:
        if not self.label:
            self.label = self.id
        if not self.family:
            self.family = self.id


@dataclass
class AnalysisResult:
    """Structured JSON-serializable output of `ThinkCompassPipeline.run()`."""

    payload: Dict[str, Any] = field(default_factory=dict)

    def to_json(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return p


class ThinkCompassPipeline:
    """End-to-end CoT stylometry, summary audit, neural style, and behavioral diagnostics pipeline."""

    def __init__(
        self,
        models: Sequence[ModelSpec],
        anchors: Optional[Sequence[str]] = None,
        enable_neural: bool = True,
        enable_bge: bool = False,
        exclude_summaries: bool = True,
        cache_dir: Optional[Union[str, Path]] = None,
        seed: int = 42,
    ) -> None:
        self.models = list(models)
        self.anchors = list(anchors) if anchors else []
        self.enable_neural = enable_neural
        self.enable_bge = enable_bge
        self.exclude_summaries = exclude_summaries
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.seed = seed

    @classmethod
    def from_config(cls, config_path: Union[str, Path]) -> "ThinkCompassPipeline":
        cfg_p = Path(config_path).resolve()
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        base = cfg_p.parent
        specs: List[ModelSpec] = []
        for idx, item in enumerate(cfg["models"]):
            mp = Path(item["path"])
            if not mp.is_absolute():
                mp = (base / mp).resolve()
            specs.append(
                ModelSpec(
                    id=item["id"],
                    path=mp,
                    label=item.get("label", item["id"]),
                    family=item.get("family", item["id"]),
                    benchmark=item.get("benchmark", "custom"),
                    color=item.get("color", DEFAULT_PALETTE[idx % len(DEFAULT_PALETTE)]),
                    archetype=item.get("archetype", "none"),
                    max_records=item.get("max_records"),
                )
            )
        return cls(
            models=specs,
            anchors=cfg.get("anchors", []),
            enable_neural=cfg.get("enable_neural", True),
            enable_bge=cfg.get("enable_bge", False),
            exclude_summaries=cfg.get("exclude_summaries", True),
            cache_dir=cfg.get("cache_dir"),
            seed=cfg.get("seed", 42),
        )

    def run(self) -> AnalysisResult:
        trajs_by_m: Dict[str, List[Trajectory]] = {}
        meta: Dict[str, Dict[str, Any]] = {}
        family_of: Dict[str, str] = {}
        archetypes: Dict[str, str] = {}

        for idx, spec in enumerate(self.models):
            trajs = load_trajectories(spec.path, max_records=spec.max_records)
            trajs_by_m[spec.id] = trajs
            family_of[spec.id] = spec.family
            archetypes[spec.id] = spec.archetype
            meta[spec.id] = {
                "id": spec.id,
                "label": spec.label,
                "family": spec.family,
                "benchmark": spec.benchmark,
                "color": spec.color or DEFAULT_PALETTE[idx % len(DEFAULT_PALETTE)],
                "archetype": spec.archetype,
                "n_trajectories": len(trajs),
                "is_anchor": spec.id in self.anchors,
            }

        # 1. CoT feature extraction & RAW-vs-Summary authenticity audit
        cot_feats_all: Dict[str, Dict[str, Any]] = {}
        audits: Dict[str, Dict[str, Any]] = {}
        cot_models: List[str] = []
        excluded_summary_models: List[str] = []

        for spec in self.models:
            prof = compute_cot_profile(trajs_by_m[spec.id], seed=self.seed)
            if prof is None:
                audits[spec.id] = {"verdict": "no_cot", "is_likely_summary": False}
                continue
            audits[spec.id] = prof["audit"]
            if self.exclude_summaries and prof["audit"]["is_likely_summary"]:
                excluded_summary_models.append(spec.id)
                continue
            cot_feats_all[spec.id] = prof
            cot_models.append(spec.id)

        cot_section: Dict[str, Any] = {
            "models": cot_models,
            "excluded_summaries": excluded_summary_models,
            "audits": audits,
            "profiles": {},
            "matrices": {},
            "axes_3d": {},
            "anchor_scoring": {},
            "fightin_words": {},
            "neural": {"enabled": False},
        }

        if len(cot_models) >= 2:
            core = compute_cot_matrices_and_axes(cot_feats_all, cot_models, family_of, seed=self.seed)
            matrices = core["matrices"]

            if self.enable_neural:
                neu = compute_neural_style_matrices(
                    trajs_by_m,
                    cot_models,
                    family_of,
                    enable_bge=self.enable_bge,
                    cache_dir=self.cache_dir,
                    seed=self.seed,
                )
                matrices.update(neu["matrices"])
                cot_section["neural"] = neu["info"]

            matrices["fusion_sim"] = compute_fusion_matrix(cot_models, matrices)
            anc_list = [a for a in self.anchors if a in cot_models]
            if not anc_list and len(cot_models) >= 3:
                anc_list = cot_models[:3]
            anchor_scoring = score_against_anchors(
                cot_models,
                anc_list,
                cot_feats_all,
                core["z_fw"],
                core["self_bd"],
                matrices,
                anchor_archetypes=archetypes,
            )

            cot_section["matrices"] = matrices
            cot_section["axes_3d"] = core["axes_3d"]
            cot_section["anchor_scoring"] = anchor_scoring
            cot_section["fightin_words"] = core["fightin_words"]
            cot_section["profiles"] = {
                m: {
                    "n_tasks": cot_feats_all[m]["n_tasks"],
                    "scalars": cot_feats_all[m]["scalars"],
                    "discourse": cot_feats_all[m]["discourse"],
                    "cog_roles": cot_feats_all[m]["cog_roles"],
                    "cog_trans_mat": cot_feats_all[m]["cog_trans_mat"],
                    "top_open3": cot_feats_all[m]["top_open3"],
                    "self_bd_floor": core["self_bd"][m],
                    "audit": cot_feats_all[m]["audit"],
                    "excerpts": cot_feats_all[m]["excerpts"],
                }
                for m in cot_models
            }

        # 2. Final Response (Body) stylometry
        body_feats: Dict[str, Dict[str, Any]] = {}
        for spec in self.models:
            bf = compute_body_profile(trajs_by_m[spec.id])
            if bf is not None:
                body_feats[spec.id] = bf
        b_models = list(body_feats.keys())
        body_matrices: Dict[str, Dict[str, Dict[str, float]]] = {"bd": {}, "bd_sim": {}, "cos_delta": {}}
        if len(b_models) >= 2:
            bfw_map = {m: body_feats[m]["fw_mean"] for m in b_models}
            mu_b, sd_b = family_weighted_mean_std(bfw_map, b_models, family_of)
            z_b = {m: (bfw_map[m] - mu_b) / sd_b for m in b_models}
            body_matrices = {
                "bd": {m: {} for m in b_models},
                "bd_sim": {m: {} for m in b_models},
                "cos_delta": {m: {} for m in b_models},
            }
            for m1 in b_models:
                for m2 in b_models:
                    bd = float(np.mean(np.abs(z_b[m1] - z_b[m2])))
                    body_matrices["bd"][m1][m2] = round(bd, 4)
                    body_matrices["bd_sim"][m1][m2] = round(math.exp(-((bd / 1.15) ** 1.7)) * 100.0, 1)
                    body_matrices["cos_delta"][m1][m2] = 0.0 if m1 == m2 else round(float(cosine(z_b[m1], z_b[m2])), 4)

        # 3. Behavioral telemetry
        behavior: Dict[str, Dict[str, Any]] = {}
        for spec in self.models:
            if trajs_by_m[spec.id]:
                behavior[spec.id] = compute_behavioral_telemetry(trajs_by_m[spec.id])

        return AnalysisResult(
            payload={
                "version": "0.1.0",
                "meta": meta,
                "cot": cot_section,
                "body": {
                    "models": b_models,
                    "profiles": {m: {"metrics": body_feats[m]["metrics"], "excerpts": body_feats[m]["excerpts"]} for m in b_models},
                    "matrices": body_matrices,
                },
                "behavior": behavior,
            }
        )
