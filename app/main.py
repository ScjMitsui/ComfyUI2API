"""FastAPI application — ComfyUI2API wrapper."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.comfyui.client import comfyui_client
from app.comfyui.workflow_manager import workflow_manager
from app.config import settings
from app.routers import chat, health, images, models
from app.services.output_manager import output_manager

# ── Logging ─────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(name)s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("comfyui2api")


# ── Lifespan ────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle."""

    # ── Startup ─────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("  ComfyUI2API starting up")
    logger.info("  ComfyUI target: %s", settings.comfyui_url)
    logger.info("=" * 60)

    # Verify ComfyUI connectivity
    health_status = await comfyui_client.health_check()
    if health_status["status"] == "connected":
        logger.info("✓ ComfyUI is reachable")
    else:
        logger.warning(
            "✗ ComfyUI is NOT reachable at %s — %s",
            settings.comfyui_url,
            health_status.get("error", "unknown"),
        )
        logger.warning("  The server will start but image generation will fail.")

    # Load workflow templates
    count = workflow_manager.load_all()
    if count > 0:
        logger.info("✓ Loaded %d workflow(s):", count)
        for m in workflow_manager.list_models():
            pts = m.get("injection_points", {})
            status_parts = []
            if pts.get("positive_prompt"):
                status_parts.append("prompt")
            if pts.get("dimensions"):
                status_parts.append("size")
            if pts.get("seed"):
                status_parts.append("seed")
            logger.info("  • %s [%s]", m["id"], ", ".join(status_parts) or "no injection")
    else:
        logger.warning(
            "✗ No workflows found in %s", settings.workflows_path
        )
        logger.warning(
            "  Export a workflow from ComfyUI (API format) and drop the .json here."
        )

    # Start background cleanup task
    cleanup_task = asyncio.create_task(output_manager.start_cleanup_loop())

    logger.info("─" * 60)
    logger.info("  Listening on http://0.0.0.0:%d", settings.api_port)
    logger.info("  API docs at http://0.0.0.0:%d/docs", settings.api_port)
    logger.info("─" * 60)

    yield

    # ── Shutdown ────────────────────────────────────────────────────────
    cleanup_task.cancel()
    logger.info("ComfyUI2API shutting down")


# ── App ─────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="ComfyUI2API",
    description=(
        "OpenAI-compatible API wrapper for ComfyUI. "
        "Drop workflow JSON files into the workflows/ directory to expose them as models."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow all for local network use
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve generated images as static files
app.mount("/outputs", StaticFiles(directory=str(settings.outputs_path)), name="outputs")

# Register routers
app.include_router(health.router)
app.include_router(models.router)
app.include_router(images.router)
app.include_router(chat.router)
