# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
import hashlib
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
from mcp.types import CallToolResult

from nemo_gym.core.responses_api_types import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.models.chat_completions_converter import ChatCompletionsConverter
from responses_api_agents.hermes_agent.app import _hermes_message_content
from responses_api_agents.hermes_agent.mcp_video import install_mcp_video_results, video_resource_result


MP4 = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2"


def resource(data=MP4, **overrides):
    return {
        "type": "resource",
        "resource": {
            "uri": "urn:nemo-gym:video:" + hashlib.sha256(data).hexdigest(),
            "mimeType": "video/mp4",
            "blob": base64.b64encode(data).decode(),
            **overrides,
        },
    }


def test_mcp_video_resource_keeps_clip_crop_clip_order_and_bytes():
    image = {"type": "image", "mimeType": "image/png", "data": "cG5n"}
    result = CallToolResult(
        content=[{"type": "text", "text": "offset=18s"}, resource(), image, resource(MP4 + b"two")]
    )
    converted = video_resource_result(result, enabled=True, max_bytes=1024, truncate_text=str)
    assert converted is not None and converted["_multimodal"]
    parts = converted["content"]
    assert [part["type"] for part in parts] == ["text", "video_url", "image_url", "video_url"]
    assert base64.b64decode(parts[1]["video_url"]["url"].split(",")[1]) == MP4
    assert parts[2]["image_url"]["url"] == "data:image/png;base64,cG5n"
    assert converted["text_summary"] == "offset=18s"


@pytest.mark.parametrize(
    "block,enabled,budget,match",
    [
        (resource(), False, 1024, "video_input=true"),
        (resource(), True, 1, "video_max_bytes"),
        (resource(blob="%%%"), True, 1024, "base64"),
        (resource(b"not mp4"), True, 1024, "MP4 container"),
        (resource(uri="urn:nemo-gym:video:" + "0" * 64), True, 1024, "digest"),
        (resource(mimeType="video/webm"), True, 1024, "video/mp4"),
    ],
)
def test_invalid_or_unconfigured_video_resources_fail_explicitly(block, enabled, budget, match):
    with pytest.raises(ValueError, match=match):
        video_resource_result(CallToolResult(content=[block]), enabled=enabled, max_bytes=budget, truncate_text=str)


def test_total_video_payload_budget_covers_all_clips():
    with pytest.raises(ValueError, match="video_max_bytes"):
        video_resource_result(
            CallToolResult(content=[resource(), resource()]),
            enabled=True,
            max_bytes=len(MP4),
            truncate_text=str,
        )


def test_image_only_mcp_reply_stays_on_existing_hermes_path():
    result = CallToolResult(content=[{"type": "image", "mimeType": "image/png", "data": "cG5n"}])
    assert video_resource_result(result, enabled=False, max_bytes=1, truncate_text=str) is None


def test_installed_adapter_delivers_video_through_existing_tool_result_conversion(monkeypatch):
    tools = ModuleType("tools")
    handlers = ModuleType("tools.mcp_tool_handlers")
    calls = []

    def render(result, server_name, image_paths=None, *, for_model=False):
        calls.append((server_name, for_model))
        return "ordinary result"

    handlers._render_call_tool_result = render
    handlers._mcp_result_with_native_images = lambda text, paths: text
    handlers._truncate_mcp_text_result = str
    tools.mcp_tool_handlers = handlers
    monkeypatch.setitem(sys.modules, "tools", tools)
    monkeypatch.setitem(sys.modules, "tools.mcp_tool_handlers", handlers)
    install_mcp_video_results(enabled=True, max_bytes=1024)
    encoded = handlers._render_call_tool_result(CallToolResult(content=[resource()]), "claw", [], for_model=True)
    envelope = handlers._mcp_result_with_native_images(encoded, [])
    assert envelope["_multimodal"] is True
    converter = ChatCompletionsConverter(return_token_id_information=False, inline_tool_output_videos=True)
    history = converter.chat_completions_messages_to_responses_items(
        [{"role": "tool", "tool_call_id": "clip", "content": envelope["content"]}]
    )
    replay = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(input=[item.model_dump(mode="json") for item in history])
    )
    assert replay.messages[0]["content"] == envelope["content"]
    assert calls == []
    assert (
        handlers._render_call_tool_result(SimpleNamespace(content=[]), "claw", [], for_model=True) == "ordinary result"
    )
    assert calls == [("claw", True)]
    install_mcp_video_results(enabled=True, max_bytes=1024)
    with pytest.raises(ValueError, match="cannot change"):
        install_mcp_video_results(enabled=False, max_bytes=1024)


@pytest.mark.parametrize("shape", ["wire", "python", "object"])
def test_resource_field_aliases_preserve_mcp_sdk_versions(shape):
    block = resource(mimeType="VIDEO/MP4")
    if shape == "python":
        block["resource"]["mime_type"] = block["resource"].pop("mimeType")
    elif shape == "object":
        block = SimpleNamespace(type="resource", resource=SimpleNamespace(**block["resource"]))
    result = video_resource_result({"content": [block]}, enabled=True, max_bytes=1024, truncate_text=str)
    assert result is not None and result["content"][0]["type"] == "video_url"


def test_video_adapter_retains_structured_tool_metadata_without_mutating_reply(monkeypatch):
    tools = ModuleType("tools")
    handlers = ModuleType("tools.mcp_tool_handlers")

    def render(result, server_name, image_paths=None, *, for_model=False):
        assert result["content"] == []
        return json.dumps({"result": "", "structuredContent": result["structuredContent"], "_meta": result["_meta"]})

    handlers._render_call_tool_result = render
    handlers._mcp_result_with_native_images = lambda text, paths: text
    handlers._truncate_mcp_text_result = str
    tools.mcp_tool_handlers = handlers
    monkeypatch.setitem(sys.modules, "tools", tools)
    monkeypatch.setitem(sys.modules, "tools.mcp_tool_handlers", handlers)
    install_mcp_video_results(enabled=True, max_bytes=1024)
    reply = {"content": [resource()], "structuredContent": {"fps": 2}, "_meta": {"source_start": 18}}
    encoded = handlers._render_call_tool_result(reply, "claw", [], for_model=True)
    result = handlers._mcp_result_with_native_images(encoded, [])
    metadata = json.loads(result["content"][-1]["text"])
    assert metadata["structuredContent"] == {"fps": 2}
    assert metadata["_meta"] == {"source_start": 18}
    assert reply["content"] == [resource()]


@pytest.mark.parametrize("field,source", [("video_url", "file:///clip.mp4"), ("video", {"url": "file:///clip.mp4"})])
def test_hermes_direct_video_input_is_preserved_as_video(field, source):
    assert _hermes_message_content(
        [{"type": "input_text", "text": "inspect"}, {"type": "input_video", field: source}]
    ) == [
        {"type": "text", "text": "inspect"},
        {"type": "video_url", "video_url": {"url": "file:///clip.mp4"}},
    ]
