"""Workflow template manager.

Loads ComfyUI workflow JSON files from the workflows/ directory,
auto-detects injectable nodes (prompt, dimensions, seed), and
prepares workflows for execution with user-provided parameters.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from app.config import settings

logger = logging.getLogger(__name__)


# ── Data Structures ─────────────────────────────────────────────────────────


@dataclass
class InjectionPoints:
    """Detected or configured node injection points for a workflow."""

    # Node ID + field name for the positive prompt text
    positive_prompt: tuple[str, str] | None = None
    # Node ID + field name for the negative prompt text
    negative_prompt: tuple[str, str] | None = None
    # Node ID + (width_field, height_field) for image dimensions
    latent_image: tuple[str, str, str] | None = None
    # Node ID + seed field for the sampler
    sampler_seed: tuple[str, str] | None = None
    # Node ID + batch_size field
    batch_size: tuple[str, str] | None = None


@dataclass
class WorkflowTemplate:
    """A loaded workflow template with its injection metadata."""

    name: str
    description: str
    workflow: dict[str, Any]
    injection: InjectionPoints
    file_path: Path
    modified_time: float = 0.0


# ── Workflow Manager ────────────────────────────────────────────────────────


class WorkflowManager:
    """Manages ComfyUI workflow templates.

    Scans the workflows/ directory for .json files, auto-detects
    injectable nodes, and prepares workflows with user parameters.
    """

    def __init__(self, workflows_dir: str | Path | None = None):
        self.workflows_dir = Path(workflows_dir or settings.workflows_path)
        self._templates: dict[str, WorkflowTemplate] = {}

    # ── Loading ─────────────────────────────────────────────────────────

    def load_all(self) -> int:
        """Load all workflow JSON files from the workflows directory.

        Returns:
            Number of workflows loaded.
        """
        self._templates.clear()

        if not self.workflows_dir.exists():
            self.workflows_dir.mkdir(parents=True, exist_ok=True)
            logger.warning(
                "Created empty workflows directory: %s", self.workflows_dir
            )
            return 0

        count = 0
        for json_file in sorted(self.workflows_dir.glob("*.json")):
            try:
                self._load_single(json_file)
                count += 1
            except Exception:
                logger.exception("Failed to load workflow: %s", json_file.name)

        logger.info(
            "Loaded %d workflow(s) from %s", count, self.workflows_dir
        )
        return count

    def _load_single(self, json_path: Path) -> WorkflowTemplate:
        """Load a single workflow file and detect its injection points."""
        name = json_path.stem
        workflow = json.loads(json_path.read_text(encoding="utf-8"))

        # Try to load companion YAML manifest
        yaml_path = json_path.with_suffix(".yaml")
        yml_path = json_path.with_suffix(".yml")

        manifest = None
        if yaml_path.exists():
            manifest = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        elif yml_path.exists():
            manifest = yaml.safe_load(yml_path.read_text(encoding="utf-8"))

        # Determine injection points
        if manifest:
            injection = self._injection_from_manifest(manifest)
            description = manifest.get("description", f"Workflow: {name}")
        else:
            injection = self._auto_detect_injection(workflow)
            description = f"Auto-detected workflow: {name}"

        template = WorkflowTemplate(
            name=name,
            description=description,
            workflow=workflow,
            injection=injection,
            file_path=json_path,
            modified_time=json_path.stat().st_mtime,
        )

        self._templates[name] = template
        logger.info(
            "Loaded workflow '%s' — positive_prompt=%s, latent=%s, seed=%s",
            name,
            injection.positive_prompt,
            injection.latent_image,
            injection.sampler_seed,
        )
        return template

    def reload_if_changed(self) -> list[str]:
        """Check for new, modified, or removed workflow files.

        Returns:
            List of workflow names that were reloaded.
        """
        changed = []

        # Check for new or modified files
        if self.workflows_dir.exists():
            for json_file in self.workflows_dir.glob("*.json"):
                name = json_file.stem
                mtime = json_file.stat().st_mtime
                if name not in self._templates or self._templates[name].modified_time < mtime:
                    try:
                        self._load_single(json_file)
                        changed.append(name)
                    except Exception:
                        logger.exception("Failed to reload workflow: %s", name)

        # Check for removed files
        existing_files = {
            f.stem for f in self.workflows_dir.glob("*.json")
        } if self.workflows_dir.exists() else set()

        for name in list(self._templates.keys()):
            if name not in existing_files:
                del self._templates[name]
                changed.append(name)
                logger.info("Removed workflow: %s", name)

        return changed

    # ── Auto-Detection ──────────────────────────────────────────────────

    def _auto_detect_injection(self, workflow: dict[str, Any]) -> InjectionPoints:
        """Auto-detect injectable nodes by analyzing node types and titles."""
        points = InjectionPoints()

        clip_text_nodes: list[tuple[str, dict]] = []
        latent_nodes: list[tuple[str, dict]] = []
        sampler_nodes: list[tuple[str, dict]] = []

        for node_id, node in workflow.items():
            class_type = node.get("class_type", "")
            title = (
                node.get("_meta", {}).get("title", "").lower()
            )

            # Collect CLIPTextEncode nodes
            if class_type == "CLIPTextEncode":
                clip_text_nodes.append((node_id, node))

                # Check title for positive/negative hints
                if any(kw in title for kw in ("positive", "prompt")):
                    if not points.positive_prompt:
                        points.positive_prompt = (node_id, "text")
                elif any(kw in title for kw in ("negative",)):
                    if not points.negative_prompt:
                        points.negative_prompt = (node_id, "text")

            # Collect EmptyLatentImage nodes
            elif class_type == "EmptyLatentImage":
                latent_nodes.append((node_id, node))
                if not points.latent_image:
                    points.latent_image = (node_id, "width", "height")
                if not points.batch_size:
                    points.batch_size = (node_id, "batch_size")

            # Collect KSampler / KSamplerAdvanced nodes
            elif class_type in ("KSampler", "KSamplerAdvanced"):
                sampler_nodes.append((node_id, node))
                if not points.sampler_seed:
                    points.sampler_seed = (node_id, "seed")

        # Fallback: if no positive prompt was identified by title,
        # try to determine it by tracing connections to KSampler
        if not points.positive_prompt and clip_text_nodes and sampler_nodes:
            points.positive_prompt = self._detect_positive_by_connection(
                workflow, clip_text_nodes, sampler_nodes
            )

        # Last resort: just use the first CLIPTextEncode node
        if not points.positive_prompt and clip_text_nodes:
            node_id = clip_text_nodes[0][0]
            points.positive_prompt = (node_id, "text")
            logger.warning(
                "Could not determine positive prompt node; defaulting to node %s",
                node_id,
            )

        return points

    def _detect_positive_by_connection(
        self,
        workflow: dict[str, Any],
        clip_nodes: list[tuple[str, dict]],
        sampler_nodes: list[tuple[str, dict]],
    ) -> tuple[str, str] | None:
        """Try to find the CLIPTextEncode connected to a KSampler's 'positive' input."""
        for sampler_id, sampler_node in sampler_nodes:
            positive_input = sampler_node.get("inputs", {}).get("positive")
            if isinstance(positive_input, list) and len(positive_input) >= 1:
                # positive_input is [node_id, output_index]
                connected_node_id = str(positive_input[0])
                for clip_id, _ in clip_nodes:
                    if clip_id == connected_node_id:
                        return (clip_id, "text")
        return None

    # ── Manifest Parsing ────────────────────────────────────────────────

    def _injection_from_manifest(self, manifest: dict) -> InjectionPoints:
        """Build InjectionPoints from a YAML manifest."""
        points = InjectionPoints()
        nodes = manifest.get("nodes", {})

        if "positive_prompt" in nodes:
            pp = nodes["positive_prompt"]
            points.positive_prompt = (str(pp["id"]), pp.get("field", "text"))

        if "negative_prompt" in nodes:
            np_node = nodes["negative_prompt"]
            points.negative_prompt = (str(np_node["id"]), np_node.get("field", "text"))

        if "latent_image" in nodes:
            li = nodes["latent_image"]
            points.latent_image = (
                str(li["id"]),
                li.get("width", "width"),
                li.get("height", "height"),
            )
            if "batch_size" in li:
                points.batch_size = (str(li["id"]), li["batch_size"])

        if "sampler" in nodes:
            s = nodes["sampler"]
            seed_field = s.get("seed", "seed")
            if isinstance(s.get("fields"), dict):
                seed_field = s["fields"].get("seed", "seed")
            points.sampler_seed = (str(s["id"]), seed_field)

        return points

    # ── Workflow Preparation ────────────────────────────────────────────

    def prepare_workflow(
        self,
        model_name: str,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
        batch_size: int = 1,
    ) -> dict[str, Any]:
        """Prepare a workflow for execution by injecting user parameters.

        Args:
            model_name: Name of the workflow template to use.
            prompt: Positive prompt text.
            negative_prompt: Negative prompt text (optional).
            width: Image width in pixels.
            height: Image height in pixels.
            seed: Random seed (None = random).
            batch_size: Number of images to generate.

        Returns:
            A deep copy of the workflow with parameters injected.

        Raises:
            KeyError: If the model_name is not found.
            ValueError: If no prompt injection point is available.
        """
        # Hot-reload check
        self.reload_if_changed()

        if model_name not in self._templates:
            available = ", ".join(self._templates.keys()) or "(none)"
            raise KeyError(
                f"Model '{model_name}' not found. Available: {available}"
            )

        template = self._templates[model_name]
        workflow = copy.deepcopy(template.workflow)
        inj = template.injection

        # Inject positive prompt
        if inj.positive_prompt:
            node_id, field = inj.positive_prompt
            workflow[node_id]["inputs"][field] = prompt
            logger.debug("Injected positive prompt into node %s.%s", node_id, field)
        else:
            raise ValueError(
                f"Workflow '{model_name}' has no detected prompt injection point. "
                "Add a CLIPTextEncode node or create a companion YAML manifest."
            )

        # Inject negative prompt
        if inj.negative_prompt and negative_prompt:
            node_id, field = inj.negative_prompt
            workflow[node_id]["inputs"][field] = negative_prompt
            logger.debug("Injected negative prompt into node %s.%s", node_id, field)

        # Inject dimensions
        if inj.latent_image:
            node_id, w_field, h_field = inj.latent_image
            workflow[node_id]["inputs"][w_field] = width
            workflow[node_id]["inputs"][h_field] = height
            logger.debug(
                "Injected dimensions %dx%d into node %s", width, height, node_id
            )

        # Inject seed
        if inj.sampler_seed:
            node_id, field = inj.sampler_seed
            actual_seed = seed if seed is not None else random.randint(0, 2**63 - 1)
            workflow[node_id]["inputs"][field] = actual_seed
            logger.debug("Injected seed %d into node %s.%s", actual_seed, node_id, field)

        # Inject batch size
        if inj.batch_size and batch_size > 1:
            node_id, field = inj.batch_size
            workflow[node_id]["inputs"][field] = batch_size
            logger.debug("Injected batch_size %d into node %s.%s", batch_size, node_id, field)

        return workflow

    # ── Queries ─────────────────────────────────────────────────────────

    def list_models(self) -> list[dict[str, Any]]:
        """Return all available workflow templates as model metadata.

        Also performs a hot-reload check before returning.
        """
        self.reload_if_changed()
        models = []
        for name, tmpl in self._templates.items():
            models.append(
                {
                    "id": name,
                    "object": "model",
                    "created": int(tmpl.modified_time),
                    "owned_by": "comfyui-local",
                    "description": tmpl.description,
                    "injection_points": {
                        "positive_prompt": tmpl.injection.positive_prompt is not None,
                        "negative_prompt": tmpl.injection.negative_prompt is not None,
                        "dimensions": tmpl.injection.latent_image is not None,
                        "seed": tmpl.injection.sampler_seed is not None,
                    },
                }
            )
        return models

    def get_model(self, name: str) -> dict[str, Any] | None:
        """Get metadata for a specific model."""
        self.reload_if_changed()
        if name in self._templates:
            tmpl = self._templates[name]
            return {
                "id": name,
                "object": "model",
                "created": int(tmpl.modified_time),
                "owned_by": "comfyui-local",
                "description": tmpl.description,
            }
        return None

    def get_default_model(self) -> str | None:
        """Return the default model name."""
        self.reload_if_changed()
        if settings.default_model and settings.default_model in self._templates:
            return settings.default_model
        if self._templates:
            return next(iter(self._templates))
        return None

    @property
    def model_names(self) -> list[str]:
        """List of all loaded model names."""
        return list(self._templates.keys())


# Module-level singleton
workflow_manager = WorkflowManager()
