# Copyright (c) 2026 Black AI Inc.
# SPDX-License-Identifier: MIT
"""AI-agent integration: a protocol-independent skill layer (ArmService) and an MCP server.

    robotune-mcp                       # MCP server over stdio for Claude Code / Cursor / Codex / ...
    from robotune.agent import ArmService
"""
from .service import AgentError, ArmService, MotionPlan

__all__ = ["ArmService", "AgentError", "MotionPlan"]
