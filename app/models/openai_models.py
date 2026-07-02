"""Pydantic models matching the OpenAI API schema."""

from __future__ import annotations

import time
from typing import Literal, Optional

from pydantic import BaseModel, Field


# ── Request Models ──────────────────────────────────────────────────────────


class ImageGenerationRequest(BaseModel):
    """OpenAI-compatible image generation request.

    See: https://platform.openai.com/docs/api-reference/images/create
    """

    prompt: str = Field(..., description="Text description of the desired image.")
    model: Optional[str] = Field(
        None,
        description="The model (workflow) to use. Maps to a workflow JSON filename.",
    )
    n: int = Field(
        default=1, ge=1, le=10, description="Number of images to generate."
    )
    size: str = Field(
        default="1024x1024",
        description="Image dimensions as WIDTHxHEIGHT (e.g. 512x512, 1024x1024).",
    )
    quality: Optional[str] = Field(
        default="standard",
        description="Quality level (standard or hd). Mapped to workflow steps if supported.",
    )
    response_format: Literal["url", "b64_json"] = Field(
        default="url",
        description="Return format: 'url' for a hosted link, 'b64_json' for base64 data.",
    )
    style: Optional[str] = Field(
        default=None, description="Style hint (passed as-is, workflow-dependent)."
    )

    @property
    def width(self) -> int:
        """Parse width from size string."""
        return int(self.size.split("x")[0])

    @property
    def height(self) -> int:
        """Parse height from size string."""
        return int(self.size.split("x")[1])


# ── Response Models ─────────────────────────────────────────────────────────


class ImageObject(BaseModel):
    """A single generated image in the response."""

    url: Optional[str] = None
    b64_json: Optional[str] = None
    revised_prompt: Optional[str] = None


class ImageGenerationResponse(BaseModel):
    """OpenAI-compatible image generation response."""

    created: int = Field(default_factory=lambda: int(time.time()))
    data: list[ImageObject] = []


# ── Model Listing ───────────────────────────────────────────────────────────


class ModelObject(BaseModel):
    """OpenAI-compatible model object."""

    id: str
    object: str = "model"
    created: int = 0
    owned_by: str = "comfyui-local"


class ModelListResponse(BaseModel):
    """OpenAI-compatible model list response."""

    object: str = "list"
    data: list[ModelObject] = []


# ── Error Models ────────────────────────────────────────────────────────────


class ErrorDetail(BaseModel):
    """OpenAI-compatible error detail."""

    message: str
    type: str = "invalid_request_error"
    param: Optional[str] = None
    code: Optional[str] = None


class ErrorResponse(BaseModel):
    """OpenAI-compatible error response."""

    error: ErrorDetail
