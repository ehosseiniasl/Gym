# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Preserve MCP video resources in the pinned Hermes multimodal tool-result format."""

from __future__ import annotations

import base64
import binascii
import copy
import functools
import hashlib
import json
from collections.abc import Callable, Mapping
from typing import Any


def _field(value: object, name: str, default: object = None) -> Any:
    python_name = {
        "mimeType": "mime_type",
        "isError": "is_error",
        "structuredContent": "structured_content",
        "_meta": "meta",
    }.get(name, name)
    if isinstance(value, Mapping):
        return value.get(name, value.get(python_name, default))
    return getattr(value, name, getattr(value, python_name, default))


def video_resource_result(
    result: object, *, enabled: bool, max_bytes: int, truncate_text: Callable[[str], str]
) -> dict[str, Any] | None:
    """Convert bounded MP4 resources while preserving the tool reply's content order."""
    blocks = _field(result, "content", ()) or ()
    has_video = any(
        _field(block, "type") == "resource"
        and str(_field(_field(block, "resource"), "mimeType", "")).lower().startswith("video/")
        for block in blocks
    )
    if not has_video or _field(result, "isError", False):
        return None
    if not enabled:
        raise ValueError("Hermes received a video resource; configure video_input=true or use image tool output")
    parts = []
    total_bytes = 0
    for block in blocks:
        kind = _field(block, "type")
        if kind == "text":
            parts.append({"type": "text", "text": truncate_text(str(_field(block, "text", "")))})
        elif kind == "image":
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{_field(block, 'mimeType')};base64,{_field(block, 'data')}"},
                }
            )
        elif kind == "resource":
            resource = _field(block, "resource")
            if str(_field(resource, "mimeType")).lower() != "video/mp4":
                raise ValueError("Hermes video tool output requires an embedded video/mp4 resource")
            encoded = _field(resource, "blob")
            if not isinstance(encoded, str) or len(encoded) > 4 * ((max_bytes + 2) // 3):
                raise ValueError("Hermes video tool output exceeds video_max_bytes or has no base64 blob")
            try:
                raw = base64.b64decode(encoded, validate=True)
            except (binascii.Error, ValueError) as error:
                raise ValueError("Hermes video resource is not valid base64") from error
            total_bytes += len(raw)
            if total_bytes > max_bytes:
                raise ValueError("Hermes video tool output exceeds video_max_bytes")
            if len(raw) < 12 or raw[4:8] != b"ftyp":
                raise ValueError("Hermes video resource does not contain an MP4 container")
            uri = str(_field(resource, "uri", ""))
            if uri.startswith("urn:nemo-gym:video:") and uri.rsplit(":", 1)[1] != hashlib.sha256(raw).hexdigest():
                raise ValueError("Hermes video resource content digest does not match its URI")
            parts.append({"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{encoded}"}})
        else:
            raise ValueError(f"Hermes video tool output cannot preserve MCP content type {kind!r}")
    summary = "\n".join(part["text"] for part in parts if part["type"] == "text")
    return {"_multimodal": True, "content": parts, "text_summary": summary}


def install_mcp_video_results(*, enabled: bool, max_bytes: int) -> None:
    """Adapt the pinned Hermes MCP boundary; ordinary image results keep their path."""
    # Hermes is installed only in the isolated harness runtime.
    from tools import mcp_tool_handlers as handlers

    renderer = handlers._render_call_tool_result
    installed = getattr(renderer, "_gym_video_result_adapter", None)
    if installed is not None:
        if installed != (enabled, max_bytes):
            raise ValueError("Hermes video resource settings cannot change inside a running harness worker")
        return
    finish_images = handlers._mcp_result_with_native_images

    @functools.wraps(renderer)
    def render(
        result: object, server_name: str, image_paths: list[str] | None = None, *, for_model: bool = False
    ) -> str:
        if for_model:
            converted = video_resource_result(
                result, enabled=enabled, max_bytes=max_bytes, truncate_text=handlers._truncate_mcp_text_result
            )
            if converted is not None:
                if _field(result, "structuredContent") is not None or _field(result, "_meta") is not None:
                    metadata_only = copy.copy(result)
                    if isinstance(metadata_only, dict):
                        metadata_only["content"] = []
                    else:
                        metadata_only.content = []
                    metadata_text = renderer(metadata_only, server_name, None, for_model=True)
                    if json.loads(metadata_text) != {"result": ""}:
                        converted["content"].append({"type": "text", "text": metadata_text})
                        converted["text_summary"] += "\n" + metadata_text
                if image_paths is not None:
                    image_paths.clear()
                return json.dumps(converted)
        return renderer(result, server_name, image_paths, for_model=for_model)

    @functools.wraps(finish_images)
    def finish(text: str, image_paths: list[str]) -> Any:
        if text.startswith('{"_multimodal": true,'):
            converted = json.loads(text)
            if any(part.get("type") == "video_url" for part in converted["content"]):
                return converted
        return finish_images(text, image_paths)

    render._gym_video_result_adapter = (enabled, max_bytes)
    handlers._render_call_tool_result = render
    handlers._mcp_result_with_native_images = finish
