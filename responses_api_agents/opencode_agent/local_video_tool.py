# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Expose the shared video reader as an episode-local OpenCode MCP tool."""

import json
import os
import sys
from pathlib import Path

import mcp_server


class LocalVideoTool(mcp_server.MediaServer):
    def call(self, params: dict) -> dict:
        arguments = params.get("arguments")
        if params.get("name") != "ReadMedia" or not isinstance(arguments, dict):
            return {"content": [{"type": "text", "text": "Expected ReadMedia arguments."}], "isError": True}
        return super().call({
            "name": "ReadMedia",
            "arguments": {**arguments, "media_type": "video"},
        })

    def handle(self, message: dict) -> dict | None:
        response = super().handle(message)
        if response and message.get("method") == "tools/list":
            tool = response["result"]["tools"][0]
            tool["description"] = (
                "Inspect a workspace video clip. Choose the time window, frame budget, "
                "FPS and resolution. The clip is returned in this tool response."
            )
            tool["inputSchema"] = {
                **mcp_server.READ_MEDIA_SCHEMA,
                "properties": {
                    key: value for key, value in mcp_server.READ_MEDIA_SCHEMA["properties"].items()
                    if key != "media_type"
                },
            }
            response["result"]["tools"] = [tool]
        return response


def main() -> None:
    os.environ["CLAW_MEDIA_VIDEO_OUTPUT"] = "video"
    mcp_server.STATE_DIR = Path(__file__).parent / "video-observations"
    mcp_server.STATE_DIR.mkdir(mode=0o700, exist_ok=True)
    server = LocalVideoTool()
    for line in sys.stdin:
        response = server.handle(json.loads(line))
        if response is not None:
            print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
