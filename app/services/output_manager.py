"""Output manager for storing and serving generated images."""

from __future__ import annotations

import asyncio
import base64
import logging
import time
import uuid
from pathlib import Path

from app.config import settings

logger = logging.getLogger(__name__)


class OutputManager:
    """Manages generated image files: saving, serving URLs, and cleanup."""

    def __init__(self):
        self.output_dir = settings.outputs_path
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_image(self, image_bytes: bytes, extension: str = "png") -> str:
        """Save image bytes to disk and return the filename.

        Args:
            image_bytes: Raw image data.
            extension: File extension (png, jpg, webp).

        Returns:
            The generated filename.
        """
        filename = f"{uuid.uuid4().hex}.{extension}"
        filepath = self.output_dir / filename
        filepath.write_bytes(image_bytes)
        logger.info("Saved image: %s (%d bytes)", filename, len(image_bytes))
        return filename

    def get_image_url(self, filename: str, request_base_url: str = "") -> str:
        """Build the full URL for a saved image.

        Args:
            filename: The image filename.
            request_base_url: The base URL from the incoming request.

        Returns:
            Full URL to access the image.
        """
        base = settings.base_url or request_base_url
        base = base.rstrip("/")
        return f"{base}/outputs/{filename}"

    def image_to_base64(self, image_bytes: bytes) -> str:
        """Encode image bytes as base64 string."""
        return base64.b64encode(image_bytes).decode("utf-8")

    def get_image_bytes(self, filename: str) -> bytes | None:
        """Read a saved image from disk."""
        filepath = self.output_dir / filename
        if filepath.exists():
            return filepath.read_bytes()
        return None

    async def cleanup_old_images(self) -> int:
        """Remove images older than the configured TTL.

        Returns:
            Number of files removed.
        """
        if settings.image_ttl_seconds <= 0:
            return 0

        cutoff = time.time() - settings.image_ttl_seconds
        removed = 0

        for filepath in self.output_dir.iterdir():
            if filepath.is_file() and filepath.stat().st_mtime < cutoff:
                filepath.unlink()
                removed += 1
                logger.debug("Cleaned up: %s", filepath.name)

        if removed:
            logger.info("Cleaned up %d expired image(s)", removed)
        return removed

    async def start_cleanup_loop(self, interval: int = 300):
        """Run periodic cleanup in the background.

        Args:
            interval: Seconds between cleanup runs.
        """
        while True:
            try:
                await self.cleanup_old_images()
            except Exception:
                logger.exception("Error during image cleanup")
            await asyncio.sleep(interval)


# Module-level singleton
output_manager = OutputManager()
