#!/usr/bin/env python3
"""Entry point for the ComfyUI2API wrapper."""

import uvicorn
from app.config import settings


def main():
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=settings.api_port,
        reload=True,
        log_level="info",
    )


if __name__ == "__main__":
    main()
