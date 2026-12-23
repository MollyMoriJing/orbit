"""Canonical CLI tool semantics, preserving native names and arguments on the action."""

from __future__ import annotations

from typing import Any

import atif
from atif.v2 import (
    Action,
    CanonicalAction,
    CanonicalMcpProvenance,
    CanonicalResourceDiscovery,
    CanonicalScriptExec,
    CanonicalSearch,
)

from orbit.core.trajectory import ORBIT
from orbit.run.desktop_actions import desktop_mcp
from orbit.run.tools import CUA_DESKTOP_NAME

_BUILTIN = atif.BuiltinActionNormalizer()
_ALIASES = {
    "readfile": "read_file",
    "writefile": "write_file",
    "editfile": "edit_file",
    "fetchurl": "web_fetch",
    "run_in_terminal": "shell",
    "run_bash_command": "shell",
    "run_terminal_command": "shell",
    "terminal_command": "shell",
    "file_write": "write_file",
    "search_file": "search_files",
    "sessions_spawn": "spawn_agent",
    "multi_agent.spawn_agent": "spawn_agent",
    "multi_agent.send_input": "send_message",
    "multi_agent_v1__spawn_agent": "spawn_agent",
    "delegate": "subagent",
}


def cli_action(
    *,
    action_id: str,
    name: str,
    arguments: dict[str, Any],
    extensions: dict[str, Any] | None = None,
    parent_action_id: str | None = None,
) -> Action:
    details = dict((extensions or {}).get(ORBIT, {}))
    mcp = details.pop("mcp", None)
    action = Action(
        action_id=action_id,
        type="tool",
        name=name,
        arguments=arguments,
        parent_action_id=parent_action_id,
        extensions={ORBIT: details} if details else None,
    )
    if mcp and mcp.get("server") and mcp.get("tool"):
        provenance = CanonicalMcpProvenance(server_name=mcp["server"], tool_name=mcp["tool"])
        canonical = None
        if mcp["server"] == CUA_DESKTOP_NAME:
            canonical = desktop_mcp(mcp["tool"], arguments)
        if canonical:
            canonical = canonical.model_copy(update={"mcp": provenance})
        else:
            canonical = CanonicalAction(type="mcp_tool", mcp=provenance)
        return action.model_copy(update={"canonical": canonical})
    # The native adapter knows whether a name is recoverable (e.g. shortened with a hash).
    if mcp or name.startswith("mcp__"):
        return action
    try:
        canonical = _canonical(action, arguments)
    except ValueError:
        # Malformed tool arguments are still evidence, including failed calls.
        return action
    return action.model_copy(update={"canonical": canonical}) if canonical else action


def _canonical(action: Action, args: dict[str, Any]) -> CanonicalAction | None:
    name = action.name.lower()
    if name == "tool_search_tool":
        query = args.get("query")
        if isinstance(query, str):
            return CanonicalAction(
                type="resource_discovery",
                resource_discovery=CanonicalResourceDiscovery(query=query),
            )
        return None
    if name == "web.run":
        query = args.get("query")
        if isinstance(query, str):
            return CanonicalAction(type="search", search=CanonicalSearch(query=query))
        return None
    if name in {"exec", "execute_code"} and isinstance(
        code := args.get("code", args.get("input")), str
    ):
        return CanonicalAction(type="script_exec", script_exec=CanonicalScriptExec(source=code))
    if name == "str_replace_editor" and args.get("command") == "view":
        name = "read_file"
    normalized = action.model_copy(update={"name": _ALIASES.get(name, name)})
    return _BUILTIN.normalize(normalized)
