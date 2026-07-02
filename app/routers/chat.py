"""POST /v1/chat/completions — OpenAI-compatible chat completions endpoint.

Translates chat messages into image generation requests.
When a user sends a message, the text is extracted as the prompt,
an image is generated via ComfyUI, and the result is returned
as a chat response with the image embedded.
"""

from __future__ import annotations

import logging
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Any, Literal, Optional

from app.comfyui.client import comfyui_client
from app.comfyui.workflow_manager import workflow_manager
from app.middleware.auth import verify_api_key
from app.services.output_manager import output_manager

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["Chat"], dependencies=[Depends(verify_api_key)])


# ── Request Models ──────────────────────────────────────────────────────────


class ChatMessage(BaseModel):
    role: str = "user"
    content: Any = ""


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: list[ChatMessage] = []
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    n: int = 1
    stream: bool = False
    stop: Optional[Any] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    user: Optional[str] = None


# ── Response Models ─────────────────────────────────────────────────────────


class ChatChoiceMessage(BaseModel):
    role: str = "assistant"
    content: str = ""


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatChoiceMessage
    finish_reason: str = "stop"


class ChatUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatChoice]
    usage: ChatUsage = ChatUsage()


# ── Streaming Models ────────────────────────────────────────────────────────


class ChatDeltaMessage(BaseModel):
    role: Optional[str] = None
    content: Optional[str] = None


class ChatStreamChoice(BaseModel):
    index: int = 0
    delta: ChatDeltaMessage
    finish_reason: Optional[str] = None


class ChatStreamChunk(BaseModel):
    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChatStreamChoice]


# ── Endpoint ────────────────────────────────────────────────────────────────


@router.post("/chat/completions")
async def chat_completions(request: Request, body: ChatCompletionRequest):
    """Chat completions endpoint that generates images from text prompts.

    Extracts the user's last message as the image prompt, generates
    an image via ComfyUI, and returns the result as a chat message
    containing a markdown image link.
    """
    # Extract the prompt from the last user message
    prompt = _extract_prompt(body.messages)
    if not prompt:
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "message": "No user message found in the request.",
                    "type": "invalid_request_error",
                    "code": "missing_prompt",
                }
            },
        )

    # Parse any size hints from the prompt (e.g. "512x512" or "--size 768x768")
    prompt_clean, width, height = _parse_size_from_prompt(prompt)

    # Resolve model
    model_name = body.model or workflow_manager.get_default_model()
    if not model_name:
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "message": "No model specified and no workflows found.",
                    "type": "invalid_request_error",
                    "code": "model_not_found",
                }
            },
        )

    # Prepare workflow
    try:
        workflow = workflow_manager.prepare_workflow(
            model_name=model_name,
            prompt=prompt_clean,
            width=width,
            height=height,
            batch_size=1,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"error": {"message": str(exc)}})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"error": {"message": str(exc)}})

    # Generate a response ID
    response_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    # If streaming, return SSE
    if body.stream:
        return StreamingResponse(
            _stream_generation(
                response_id, created, model_name, workflow, prompt_clean, request
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )

    # Non-streaming: generate and return
    image_url = await _generate_image(workflow, prompt_clean, request)

    content = f"![Generated Image]({image_url})\n\nGenerated from prompt: *{prompt_clean}*"

    return ChatCompletionResponse(
        id=response_id,
        created=created,
        model=model_name,
        choices=[
            ChatChoice(
                message=ChatChoiceMessage(content=content),
                finish_reason="stop",
            )
        ],
    )


# ── Helpers ─────────────────────────────────────────────────────────────────


def _extract_prompt(messages: list[ChatMessage]) -> str:
    """Extract the text prompt from the last user message."""
    for msg in reversed(messages):
        if msg.role == "user":
            # Handle string content
            if isinstance(msg.content, str):
                return msg.content.strip()
            # Handle multimodal content (list of parts)
            if isinstance(msg.content, list):
                text_parts = []
                for part in msg.content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        text_parts.append(part.get("text", ""))
                    elif isinstance(part, str):
                        text_parts.append(part)
                return " ".join(text_parts).strip()
    return ""


def _parse_size_from_prompt(prompt: str) -> tuple[str, int, int]:
    """Extract size hints from prompt text.

    Supports formats like:
    - "--size 512x768"
    - "--width 512 --height 768"
    - Standalone "512x512" at end of prompt

    Returns:
        (cleaned_prompt, width, height)
    """
    import re

    width, height = 1024, 1024  # defaults

    # Check for --size WxH
    size_match = re.search(r"--size\s+(\d+)x(\d+)", prompt, re.IGNORECASE)
    if size_match:
        width = int(size_match.group(1))
        height = int(size_match.group(2))
        prompt = prompt[: size_match.start()] + prompt[size_match.end() :]

    # Check for --width and --height
    w_match = re.search(r"--width\s+(\d+)", prompt, re.IGNORECASE)
    h_match = re.search(r"--height\s+(\d+)", prompt, re.IGNORECASE)
    if w_match:
        width = int(w_match.group(1))
        prompt = prompt[: w_match.start()] + prompt[w_match.end() :]
    if h_match:
        height = int(h_match.group(1))
        prompt = prompt[: h_match.start()] + prompt[h_match.end() :]

    return prompt.strip(), width, height


async def _generate_image(
    workflow: dict, prompt: str, request: Request
) -> str:
    """Submit workflow to ComfyUI and return the image URL."""
    try:
        prompt_id = await comfyui_client.queue_prompt(workflow)
    except Exception as exc:
        logger.exception("Failed to queue prompt")
        raise HTTPException(
            status_code=502,
            detail={"error": {"message": f"ComfyUI error: {exc}"}},
        )

    try:
        history = await comfyui_client.wait_for_completion(prompt_id)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=500,
            detail={"error": {"message": f"Execution failed: {exc}"}},
        )

    # Extract output images
    images = []
    for node_output in history.get("outputs", {}).values():
        if "images" in node_output:
            for img in node_output["images"]:
                if img.get("type") in ("output", "temp"):
                    images.append(img)

    if not images:
        raise HTTPException(
            status_code=500,
            detail={"error": {"message": "No output images found."}},
        )

    # Fetch the first image
    img_info = images[0]
    image_bytes = await comfyui_client.get_image(
        filename=img_info["filename"],
        subfolder=img_info.get("subfolder", ""),
        folder_type=img_info.get("type", "output"),
    )

    saved_filename = output_manager.save_image(image_bytes)
    base_url = str(request.base_url).rstrip("/")
    return output_manager.get_image_url(saved_filename, base_url)


async def _stream_generation(
    response_id: str,
    created: int,
    model_name: str,
    workflow: dict,
    prompt: str,
    request: Request,
):
    """Stream SSE chunks for chat completion.

    Sends a "generating..." message first, then the final image result.
    """
    import json

    # Send initial role chunk
    chunk = ChatStreamChunk(
        id=response_id,
        created=created,
        model=model_name,
        choices=[
            ChatStreamChoice(
                delta=ChatDeltaMessage(role="assistant", content=""),
            )
        ],
    )
    yield f"data: {chunk.model_dump_json()}\n\n"

    # Send "generating" status
    chunk = ChatStreamChunk(
        id=response_id,
        created=created,
        model=model_name,
        choices=[
            ChatStreamChoice(
                delta=ChatDeltaMessage(content="🎨 Generating image...\n\n"),
            )
        ],
    )
    yield f"data: {chunk.model_dump_json()}\n\n"

    # Generate the image
    try:
        image_url = await _generate_image(workflow, prompt, request)
        content = f"![Generated Image]({image_url})\n\nGenerated from prompt: *{prompt}*"
    except HTTPException as exc:
        error_detail = exc.detail
        if isinstance(error_detail, dict):
            content = f"❌ Error: {error_detail.get('error', {}).get('message', 'Unknown error')}"
        else:
            content = f"❌ Error: {error_detail}"

    # Send result chunk
    chunk = ChatStreamChunk(
        id=response_id,
        created=created,
        model=model_name,
        choices=[
            ChatStreamChoice(
                delta=ChatDeltaMessage(content=content),
            )
        ],
    )
    yield f"data: {chunk.model_dump_json()}\n\n"

    # Send finish chunk
    chunk = ChatStreamChunk(
        id=response_id,
        created=created,
        model=model_name,
        choices=[
            ChatStreamChoice(
                delta=ChatDeltaMessage(),
                finish_reason="stop",
            )
        ],
    )
    yield f"data: {chunk.model_dump_json()}\n\n"

    yield "data: [DONE]\n\n"
