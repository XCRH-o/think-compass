"""ThinkCompass: Topic-free Chain-of-Thought stylometry & agent behavioral diagnostics."""

from .audit import AuditResult, audit_cot_records, audit_cot_texts
from .behavior import compute_behavioral_telemetry
from .fingerprint import export_fingerprint_pack, render_score_markdown, score_against_pack
from .masking import mask_topic_free, strip_prose, to_style_skeleton
from .pipeline import AnalysisResult, ModelSpec, ThinkCompassPipeline
from .report import render_html_report, render_markdown_summary
from .schema import Trajectory, Turn, load_trajectories

__all__ = [
    "AnalysisResult",
    "AuditResult",
    "ModelSpec",
    "ThinkCompassPipeline",
    "Trajectory",
    "Turn",
    "audit_cot_records",
    "audit_cot_texts",
    "compute_behavioral_telemetry",
    "export_fingerprint_pack",
    "load_trajectories",
    "mask_topic_free",
    "render_html_report",
    "render_markdown_summary",
    "render_score_markdown",
    "score_against_pack",
    "strip_prose",
    "to_style_skeleton",
]

__version__ = "0.1.0"
