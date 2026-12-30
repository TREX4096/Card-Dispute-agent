"""Thin entrypoint for the Northbank dispute-agent demo server.

All the logic lives in `mcp_tools.py`, which has no `mcp` import, so
`uv run pytest` (no `mcp` dependency group installed) still collects and
runs `tests/test_mcp_server.py` against it directly. This module is only
wiring: install the `mcp` optional dependency group (`uv sync --group mcp`)
to run it for real.
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from dispute_agent import mcp_tools

mcp = MCPServer("dispute-agent")

for _fn in (
    mcp_tools.list_cases,
    mcp_tools.start_case,
    mcp_tools.verify_customer,
    mcp_tools.list_transactions,
    mcp_tools.get_transaction,
    mcp_tools.get_evidence,
    mcp_tools.search_policy,
    mcp_tools.ask_customer,
    mcp_tools.block_card,
    mcp_tools.request_approval,
    mcp_tools.issue_credit,
    mcp_tools.close_case,
    mcp_tools.show_audit_log,
):
    mcp.tool()(_fn)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
