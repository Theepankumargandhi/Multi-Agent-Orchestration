"""Start CiteRight's MCP server over stdio: python run_mcp.py

MCP clients start servers from any directory, so this loads the repository's .env and works from
the repository root before the agent package reads its settings (as run_service.py does).
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from agent.citeright_mcp import server  # noqa: E402

if __name__ == "__main__":
    server.run(transport="stdio")
