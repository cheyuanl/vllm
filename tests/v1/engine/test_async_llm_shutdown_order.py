# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""AsyncLLM.shutdown keeps the renderer open while the engine drains."""

from unittest.mock import MagicMock

from vllm.v1.engine import async_llm as async_llm_module
from vllm.v1.engine.async_llm import AsyncLLM


def test_shutdown_drains_engine_before_closing_renderer(monkeypatch):
    monkeypatch.setattr(async_llm_module, "shutdown_prometheus", lambda: None)
    engine = object.__new__(AsyncLLM)
    calls: list[str] = []
    engine.engine_core = MagicMock()
    engine.engine_core.shutdown.side_effect = lambda timeout: calls.append(
        f"engine_core:{timeout}"
    )
    engine.renderer = MagicMock()
    engine.renderer.shutdown.side_effect = lambda: calls.append("renderer")
    engine.output_handler = None

    engine.shutdown(timeout=30)

    # New requests that arrive during the drain must still be rendered, so
    # the engine can reject them with a retryable 503 rather than the
    # renderer failing them with a 500.
    assert calls == ["engine_core:30", "renderer"]
