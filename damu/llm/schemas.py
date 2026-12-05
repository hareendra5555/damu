"""Typed contracts between the models and the deterministic pipeline.

Every LLM output is validated against these schemas; nothing free-form flows into geometry.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

Laterality = Literal["right", "left", "midline", "bilateral", "unknown"]
Attenuation = Literal["soft_tissue", "hypodense", "hyperdense", "ground_glass", "cystic", "calcified",
                      "fat", "unknown"]


class ImageRef(BaseModel):
    series_number: int | None = Field(None, description="Series number if stated, else null")
    image_number: int = Field(description="Image/instance number referenced in the report")


class Finding(BaseModel):
    finding_id: str = Field(description="Short id, e.g. F1")
    description: str = Field(description="Verbatim-faithful one-sentence description of the lesion")
    is_target: bool = Field(description="True if this lesion is a radiotherapy target candidate (primary "
                                        "tumour / suspicious malignant lesion); false for benign/incidental")
    target_rationale: str = Field(description="Why it is / is not a target, citing report wording")
    diagnosis: str | None = Field(None, description="Suspected diagnosis as stated in the report")
    organ: str = Field(description="Normalised organ, lower case: lung, liver, brain, kidney, pancreas, "
                                   "lymph_node, bone, breast, prostate, other")
    laterality: Laterality = Field(description="Patient laterality as stated in the report")
    sublocation: str | None = Field(None, description="Lobe/segment/sub-site, e.g. 'right lower lobe, "
                                                      "posterior basal segment' or 'segment 7'")
    size_mm: list[float] = Field(default_factory=list, description="Reported dimensions converted to mm, in "
                                                                   "the order reported; empty if none")
    image_refs: list[ImageRef] = Field(default_factory=list)
    attenuation: Attenuation = Field("unknown", description="Imaging appearance relative to surrounding tissue")
    confidence: float = Field(ge=0, le=1, description="Confidence that the extraction is correct")

    @field_validator("organ")
    @classmethod
    def _lower(cls, v: str) -> str:
        return v.strip().lower().replace(" ", "_")

    @field_validator("size_mm")
    @classmethod
    def _sizes(cls, v: list[float]) -> list[float]:
        if any(x <= 0 or x > 400 for x in v):
            raise ValueError("implausible lesion dimension (mm)")
        return v


class ReportParse(BaseModel):
    exam: str | None = None
    iv_contrast: bool | None = None
    findings: list[Finding]
    notes: str | None = Field(None, description="Ambiguities a physician should know about")


class SliceBox(BaseModel):
    box_2d: list[int] = Field(description="[ymin, xmin, ymax, xmax] normalised to 0-1000")
    label: str = Field(description="Short description of what is in the box")
    matches_description: bool = Field(description="True if this box plausibly is the described lesion")
    confidence: float = Field(description="0-1 confidence that this box contains a focal lesion")

    @field_validator("box_2d")
    @classmethod
    def _box(cls, v: list[int]) -> list[int]:
        if len(v) != 4:
            raise ValueError("box_2d needs 4 values")
        y0, x0, y1, x1 = (max(0, min(1000, int(round(t)))) for t in v)
        if y1 <= y0 or x1 <= x0:
            raise ValueError("degenerate box")
        return [y0, x0, y1, x1]

    @field_validator("confidence")
    @classmethod
    def _conf(cls, v: float) -> float:
        return float(min(1.0, max(0.0, v)))


class SliceDetections(BaseModel):
    boxes: list[SliceBox] = Field(default_factory=list)


class Candidate(BaseModel):
    """A 3D lesion candidate built from per-slice image-model boxes plus deterministic CT features."""

    candidate_id: str
    center_mm: list[float]
    extent_mm: list[float]  # x, y, z
    slice_indices: list[int]
    n_supporting_slices: int
    mean_confidence: float
    labels: list[str]
    matches_description_votes: float
    laterality: Laterality
    inside_lung_fraction: float
    infradiaphragmatic: bool
    core_hu: float
    shell_hu: float
    referenced_slice_distance_mm: float | None
    score: float = 0.0
    score_breakdown: dict[str, float] = Field(default_factory=dict)
    hard_violations: list[str] = Field(default_factory=list)


class FusionDecision(BaseModel):
    finding_id: str
    selected_candidate_id: str | None = Field(description="Chosen candidate id, or null to abstain")
    confidence: float = Field(ge=0, le=1)
    rationale: str
    concerns: list[str] = Field(default_factory=list)


class QAReview(BaseModel):
    acceptable: bool | None = Field(description="True if the draft is fit to send for physician review "
                                                "without obvious errors; null if the reviewer could not judge")
    issues: list[str] = Field(default_factory=list)
    confidence: float = Field(0.5, ge=0, le=1)
    reviewer: str = "unknown"
