"""
The investigation tools over MCP (AI-14), so any MCP client - an agent, an IDE, the MCP Inspector - can run the same
lookups an investigator does.

    python -m services.agent.mcp_server

It speaks MCP over stdio: the client launches it as a subprocess. The tools are services/agent/tools.py's functions,
registered as they are, so their type hints are the schema and their docstrings the descriptions - one definition for
this server and for the investigation agent (AI-12). Nothing here may print to stdout, which is the protocol's channel.
"""

from mcp.server import MCPServer

from services.agent import tools

mcp = MCPServer("finsight-investigation")

for tool in (tools.transaction_lookup, tools.customer_lookup, tools.risk_lookup, tools.policy_search):
    mcp.tool()(tool)


if __name__ == "__main__":
    mcp.run()
