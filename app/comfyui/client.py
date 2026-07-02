"""Async client for communicating with a ComfyUI server.

Handles prompt submission, WebSocket monitoring, and image retrieval.
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

import httpx
import websockets

from app.config import settings

logger = logging.getLogger(__name__)


class ComfyUIClient:
    """Async client wrapping the ComfyUI REST + WebSocket API."""

    def __init__(self, base_url: str | None = None, ws_url: str | None = None):
        self.base_url = (base_url or settings.comfyui_url).rstrip("/")
        self.ws_url = (ws_url or settings.comfyui_ws_url).rstrip("/")
        self.client_id = str(uuid.uuid4())

    # ── Connectivity ────────────────────────────────────────────────────────

    async def health_check(self) -> dict[str, Any]:
        """Check if ComfyUI is reachable and return system stats."""
        async with httpx.AsyncClient(timeout=5.0) as client:
            try:
                resp = await client.get(f"{self.base_url}/system_stats")
                resp.raise_for_status()
                return {"status": "connected", "system_stats": resp.json()}
            except (httpx.HTTPError, httpx.ConnectError) as exc:
                return {"status": "disconnected", "error": str(exc)}

    # ── Prompt Submission ───────────────────────────────────────────────────

    async def queue_prompt(self, workflow: dict[str, Any]) -> str:
        """Submit a workflow to the ComfyUI execution queue.

        Args:
            workflow: The workflow JSON in API format (node IDs as keys).

        Returns:
            The prompt_id assigned by ComfyUI.

        Raises:
            httpx.HTTPStatusError: If ComfyUI rejects the prompt.
        """
        payload = {
            "prompt": workflow,
            "client_id": self.client_id,
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{self.base_url}/prompt", json=payload
            )
            resp.raise_for_status()
            data = resp.json()

        prompt_id = data.get("prompt_id")
        if not prompt_id:
            raise RuntimeError(f"ComfyUI did not return a prompt_id: {data}")

        logger.info("Queued prompt %s", prompt_id)
        return prompt_id

    # ── WebSocket Monitoring ────────────────────────────────────────────────

    async def wait_for_completion(
        self, prompt_id: str, timeout: float = 300.0
    ) -> dict[str, Any]:
        """Wait for a prompt to finish executing via WebSocket.

        Listens for the 'executed' message matching our prompt_id, which
        contains the output metadata (filenames, etc.).

        Args:
            prompt_id: The ID returned by queue_prompt().
            timeout: Maximum seconds to wait.

        Returns:
            The output metadata dict from the execution.
        """
        ws_uri = f"{self.ws_url}/ws?clientId={self.client_id}"
        logger.info("Connecting to WebSocket: %s", ws_uri)

        async with websockets.connect(
            ws_uri,
            open_timeout=10,
            close_timeout=5,
            ping_interval=20,
            ping_timeout=20,
            max_size=2**24,  # 16 MB — some preview messages can be large
        ) as ws:
            import asyncio

            async def _listen():
                async for raw_msg in ws:
                    # Skip binary messages (image previews)
                    if isinstance(raw_msg, bytes):
                        continue

                    try:
                        msg = json.loads(raw_msg)
                    except json.JSONDecodeError:
                        continue

                    msg_type = msg.get("type")
                    msg_data = msg.get("data", {})

                    if msg_type == "status":
                        queue_remaining = (
                            msg_data.get("status", {})
                            .get("exec_info", {})
                            .get("queue_remaining", None)
                        )
                        if queue_remaining is not None:
                            logger.debug("Queue remaining: %s", queue_remaining)

                    elif msg_type == "executing":
                        # When node is None the prompt is done
                        if (
                            msg_data.get("prompt_id") == prompt_id
                            and msg_data.get("node") is None
                        ):
                            logger.info("Prompt %s finished executing", prompt_id)
                            # Fetch the full history to get output details
                            return await self.get_history(prompt_id)

                    elif msg_type == "execution_error":
                        if msg_data.get("prompt_id") == prompt_id:
                            error_msg = msg_data.get(
                                "exception_message", "Unknown execution error"
                            )
                            raise RuntimeError(
                                f"ComfyUI execution error: {error_msg}"
                            )

                    elif msg_type == "execution_cached":
                        logger.debug("Cached nodes: %s", msg_data.get("nodes", []))

            return await asyncio.wait_for(_listen(), timeout=timeout)

    # ── History & Outputs ───────────────────────────────────────────────────

    async def get_history(self, prompt_id: str) -> dict[str, Any]:
        """Fetch execution history for a prompt.

        Returns:
            The history entry containing output metadata.
        """
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{self.base_url}/history/{prompt_id}")
            resp.raise_for_status()
            history = resp.json()

        if prompt_id not in history:
            raise RuntimeError(f"No history found for prompt {prompt_id}")

        return history[prompt_id]

    async def get_image(
        self,
        filename: str,
        subfolder: str = "",
        folder_type: str = "output",
    ) -> bytes:
        """Download a generated image from ComfyUI.

        Args:
            filename: The image filename.
            subfolder: Subfolder within the output directory.
            folder_type: One of 'output', 'input', 'temp'.

        Returns:
            Raw image bytes.
        """
        params = {
            "filename": filename,
            "subfolder": subfolder,
            "type": folder_type,
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(f"{self.base_url}/view", params=params)
            resp.raise_for_status()

        logger.info("Retrieved image: %s (%d bytes)", filename, len(resp.content))
        return resp.content

    # ── Object Info ─────────────────────────────────────────────────────────

    async def get_object_info(self) -> dict[str, Any]:
        """Fetch available node type definitions from ComfyUI."""
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{self.base_url}/object_info")
            resp.raise_for_status()
            return resp.json()


# Module-level singleton
comfyui_client = ComfyUIClient()
