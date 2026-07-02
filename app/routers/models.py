"""GET /v1/models — OpenAI-compatible model listing endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from app.comfyui.workflow_manager import workflow_manager
from app.middleware.auth import verify_api_key
from app.models.openai_models import ModelListResponse, ModelObject

router = APIRouter(prefix="/v1", tags=["Models"], dependencies=[Depends(verify_api_key)])


@router.get("/models", response_model=ModelListResponse)
async def list_models():
    """List all available models (workflow templates).

    Each .json file in the workflows/ directory is returned as a model.
    """
    models_data = workflow_manager.list_models()

    return ModelListResponse(
        data=[
            ModelObject(
                id=m["id"],
                created=m["created"],
                owned_by=m["owned_by"],
            )
            for m in models_data
        ]
    )


@router.get("/models/{model_id}")
async def get_model(model_id: str):
    """Get details for a specific model (workflow template)."""
    model = workflow_manager.get_model(model_id)
    if not model:
        raise HTTPException(
            status_code=404,
            detail={
                "error": {
                    "message": f"Model '{model_id}' not found.",
                    "type": "invalid_request_error",
                    "code": "model_not_found",
                }
            },
        )
    return model
