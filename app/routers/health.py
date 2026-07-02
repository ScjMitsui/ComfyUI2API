"""Health check endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from app.comfyui.client import comfyui_client
from app.comfyui.workflow_manager import workflow_manager
from app.config import settings

router = APIRouter(tags=["Health"])


@router.get("/")
async def root():
    """Basic health check with ComfyUI connectivity status."""
    health = await comfyui_client.health_check()
    models = workflow_manager.list_models()

    return {
        "service": "ComfyUI2API",
        "status": "running",
        "comfyui": {
            "url": settings.comfyui_url,
            "status": health.get("status", "unknown"),
        },
        "models_loaded": len(models),
        "endpoints": {
            "images": "/v1/images/generations",
            "models": "/v1/models",
            "health": "/v1/health",
            "docs": "/docs",
        },
    }


@router.get("/v1/health")
async def detailed_health():
    """Detailed health check with ComfyUI system stats."""
    health = await comfyui_client.health_check()
    models = workflow_manager.list_models()

    return {
        "service": "ComfyUI2API",
        "status": "running",
        "comfyui": health,
        "models": [
            {
                "id": m["id"],
                "injection_points": m.get("injection_points", {}),
            }
            for m in models
        ],
        "config": {
            "comfyui_url": settings.comfyui_url,
            "api_port": settings.api_port,
            "auth_enabled": bool(settings.api_key),
            "image_ttl_seconds": settings.image_ttl_seconds,
        },
    }
