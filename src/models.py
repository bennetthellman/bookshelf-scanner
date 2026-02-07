"""Pydantic data models shared across the pipeline.

Defines the core types: Frame, BoundingBox, RawTextExtraction, Book,
BookCategory, and ProcessingResult.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class ConfidenceLevel(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class DetectionSource(str, Enum):
    PER_FRAME = "per_frame"
    CONSOLIDATED = "consolidated"
    AUTHOR_LOOKUP = "author_lookup"


class Frame(BaseModel):
    index: int
    timestamp: float  # seconds into video
    path: str
    quality_score: float = Field(ge=0, le=100)
    blur_metric: float


class BoundingBox(BaseModel):
    x: int
    y: int
    width: int
    height: int


class RawTextExtraction(BaseModel):
    text: str
    confidence: float = Field(ge=0, le=100)
    bounding_box: Optional[BoundingBox] = None
    frame_index: int


class Book(BaseModel):
    title: str
    author: Optional[str] = None
    confidence: ConfidenceLevel
    raw_texts: list[str] = Field(default_factory=list)
    detected_in_frames: list[int] = Field(default_factory=list)
    resolution_reasoning: Optional[str] = None
    detection_source: DetectionSource = DetectionSource.PER_FRAME


class BookCategory(BaseModel):
    title: str
    author: Optional[str] = None
    primary_category: str
    secondary_categories: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    reasoning: str = ""


class ProcessingResult(BaseModel):
    metadata: dict
    books: list[BookCategory]
    category_summary: dict[str, int]
    processing_stats: dict = Field(default_factory=dict)
