# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import stat

import pytest
from pydantic import ValidationError

from environment_servers.harbor.app import HarborEnvironmentServer, HarborTasksetConfig, HarborWorkdirOverlayFile
from environment_servers.harbor.tests.test_multi_turn import (
    SetupSandbox,
    multi_turn_server_with_workdirs,
    request_for,
)


async def test_helper_deployment_is_immutable_and_precedes_setup_without_rewriting_task(tmp_path, monkeypatch):
    sandbox = SetupSandbox()
    original = "print('image observations')\n"
    refreshed = b"print('native video observations')\n"
    server, task, _, _ = multi_turn_server_with_workdirs(
        tmp_path,
        monkeypatch,
        {"build": {"setup.sh": "#!/bin/bash\nstart tools\n", ".claw_tools/mcp_server.py": original}},
        sandbox=sandbox,
    )
    helper = tmp_path / "operator_mcp_server.py"
    helper.write_bytes(refreshed)
    helper.chmod(0o600)
    native_modes = []
    original_upload = sandbox.upload

    async def inspect_upload(source, target):
        if target == "/app/.claw_tools/mcp_server.py":
            native_modes.append(stat.S_IMODE(source.stat().st_mode))
        await original_upload(source, target)

    monkeypatch.setattr(sandbox, "upload", inspect_upload)
    config = server.config.model_copy(deep=True)
    config.tasksets["ds"].workdir_overlay_files = {
        ".claw_tools/mcp_server.py": HarborWorkdirOverlayFile(
            path=helper, sha256=hashlib.sha256(refreshed).hexdigest()
        )
    }
    config.tasksets["ds"].workdir_setup_env = {"CLAW_MEDIA_VIDEO_OUTPUT": "video"}
    deployed = HarborEnvironmentServer(config=config, server_client=server.server_client)
    monkeypatch.setattr(deployed, "_create_sandbox", server._create_sandbox)
    # A mutable operator checkout cannot change the observation helper after startup.
    helper.write_text("print('changed after startup')\n")
    response = await deployed.run_request(request_for(task))
    assert response.failure is None, response.failure
    assert [turn.reward for turn in response.result.turns] == [1.0, 1.0, 1.0]
    assert (task.path / "steps/build/workdir/.claw_tools/mcp_server.py").read_text() == original
    overrides = [
        raw
        for (_, remote), raw in zip(sandbox.uploads, sandbox.uploaded_archives)
        if remote == "/app/.claw_tools/mcp_server.py"
    ]
    assert overrides == [refreshed]
    assert native_modes == [0o644]
    setup = next(entry for entry in sandbox.execs if entry["command"] == "bash /app/setup.sh")
    assert setup["env"] == {"CLAW_MEDIA_VIDEO_OUTPUT": "video"}
    assert all(
        entry.get("env", {}).get("CLAW_MEDIA_VIDEO_OUTPUT") is None
        for entry in sandbox.execs
        if entry["command"].startswith("timeout -s KILL") and entry.get("env") is not None
    )


def test_deployment_refuses_changed_helper_before_any_sandbox(tmp_path, monkeypatch):
    server, _, _, created = multi_turn_server_with_workdirs(tmp_path, monkeypatch, {})
    helper = tmp_path / "helper.py"
    helper.write_text("unexpected content")
    config = server.config.model_copy(deep=True)
    config.tasksets["ds"].workdir_overlay_files = {"helper.py": HarborWorkdirOverlayFile(path=helper, sha256="0" * 64)}
    with pytest.raises(ValueError, match="changed digest"):
        HarborEnvironmentServer(config=config, server_client=server.server_client)
    assert created == []


@pytest.mark.parametrize("target", ["../tests/grader.py", "/etc/profile", "tools/../helper.py", "."])
def test_deployment_targets_are_relative_shipped_workdir_files(tmp_path, target):
    with pytest.raises(ValidationError, match="normalized relative file paths"):
        HarborTasksetConfig(
            folder=tmp_path,
            tasks={},
            workdir_overlay_files={target: {"path": str(tmp_path / "helper.py"), "sha256": "0" * 64}},
        )
