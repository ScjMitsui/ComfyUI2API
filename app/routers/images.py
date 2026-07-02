"""POST /v1/images/generations — OpenAI-compatible image generation endpoint."""

from __future__ import annotations

import logging
import time

from fastapi import APIRouter, Depends, HTTPException, Request

from app.comfyui.client import comfyui_client
from app.comfyui.workflow_manager import workflow_manager
from app.middleware.auth import verify_api_key
from app.models.openai_models import (
    ImageGenerationRequest,
    ImageGenerationResponse,
    ImageObject,
)
from app.services.output_manager import output_manager

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["Images"], dependencies=[Depends(verify_api_key)])


@router.post("/images/generations", response_model=ImageGenerationResponse)
async def create_image(request: Request, body: ImageGenerationRequest):
    """Generate images using a ComfyUI workflow.

    Maps the OpenAI image generation request to a ComfyUI workflow:
    - `model` → selects the workflow template (filename in workflows/)
    - `prompt` → injected into CLIPTextEncode positive prompt node
    - `size` → injected into EmptyLatentImage width/height
    - `n` → batch_size or repeated submissions
    - `response_format` → 'url' serves the image, 'b64_json' returns base64
    """
    # Resolve model name
    model_name = body.model or workflow_manager.get_default_model()
    if not model_name:
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "message": (
                        "No model specified and no workflows found. "
                        "Drop a ComfyUI workflow JSON into the workflows/ directory."
                    ),
                    "type": "invalid_request_error",
                    "code": "model_not_found",
                }
            },
        )

    # Prepare the workflow with injected parameters
    try:
        workflow = workflow_manager.prepare_workflow(
            model_name=model_name,
            prompt=body.prompt,
            width=body.width,
            height=body.height,
            batch_size=body.n,
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail={
                "error": {
                    "message": str(exc),
                    "type": "invalid_request_error",
                    "code": "model_not_found",
                }
            },
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "message": str(exc),
                    "type": "invalid_request_error",
                    "code": "workflow_error",
                }
            },
        )

    # Submit to ComfyUI
    try:
        prompt_id = await comfyui_client.queue_prompt(workflow)
    except Exception as exc:
        logger.exception("Failed to queue prompt")
        raise HTTPException(
            status_code=502,
            detail={
                "error": {
                    "message": f"Failed to submit to ComfyUI: {exc}",
                    "type": "server_error",
                    "code": "comfyui_error",
                }
            },
        )

    # Wait for completion
    try:
        history = await comfyui_client.wait_for_completion(prompt_id)
    except RuntimeError as exc:
        logger.exception("Execution failed for prompt %s", prompt_id)
        raise HTTPException(
            status_code=500,
            detail={
                "error": {
                    "message": f"ComfyUI execution failed: {exc}",
                    "type": "server_error",
                    "code": "execution_error",
                }
            },
        )
    except TimeoutError:
        raise HTTPException(
            status_code=504,
            detail={
                "error": {
                    "message": "Image generation timed out.",
                    "type": "server_error",
                    "code": "timeout",
                }
            },
        )

    # Extract output images from history
    images_data = _extract_output_images(history)
    if not images_data:
        raise HTTPException(
            status_code=500,
            detail={
                "error": {
                    "message": "ComfyUI completed but no output images were found.",
                    "type": "server_error",
                    "code": "no_output",
                }
            },
        )

    # Fetch and serve each image
    base_url = str(request.base_url).rstrip("/")
    result_images: list[ImageObject] = []

    for img_info in images_data:
        try:
            image_bytes = await comfyui_client.get_image(
                filename=img_info["filename"],
                subfolder=img_info.get("subfolder", ""),
                folder_type=img_info.get("type", "output"),
            )
        except Exception as exc:
            logger.error("Failed to fetch image %s: %s", img_info["filename"], exc)
            continue

        if body.response_format == "b64_json":
            result_images.append(
                ImageObject(
                    b64_json=output_manager.image_to_base64(image_bytes),
                    revised_prompt=body.prompt,
                )
            )
        else:
            # Save locally and serve via URL
            saved_filename = output_manager.save_image(image_bytes)
            url = output_manager.get_image_url(saved_filename, base_url)
            result_images.append(
                ImageObject(url=url, revised_prompt=body.prompt)
            )

    if not result_images:
        raise HTTPException(
            status_code=500,
            detail={
                "error": {
                    "message": "Failed to retrieve any generated images.",
                    "type": "server_error",
                    "code": "image_fetch_error",
                }
            },
        )

    return ImageGenerationResponse(
        created=int(time.time()),
        data=result_images,
    )


def _extract_output_images(history: dict) -> list[dict]:
    """Extract image file info from ComfyUI history output.

    ComfyUI history format:
    {
        "outputs": {
            "<node_id>": {
                "images": [
                    {"filename": "...", "subfolder": "...", "type": "output"}
                ]
            }
        }
    }
    """
    images = []
    outputs = history.get("outputs", {})

    for node_id, node_output in outputs.items():
        if "images" in node_output:
            for img in node_output["images"]:
                if img.get("type") in ("output", "temp"):
                    images.append(img)

    return images
