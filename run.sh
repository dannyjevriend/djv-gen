#!/bin/sh
# Launch the Draw Things MCP server (stdio). Uses the shared venv and adds the
# `mcp` package to it on first run.
set -eu

# Keep the package clean: no .pyc files. Renders go to <project>/generated,
# resolved from the active Bionic project; set DRAWTHINGS_OUTPUT_DIR to
# override that with a fixed folder.
export PYTHONDONTWRITEBYTECODE=1

DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
VENV=${DRAWTHINGS_VENV_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/djv-tools-gen/venv}

[ -f "$DIR/gen.py" ] || { echo '{"ok": false, "error": "gen.py is missing from the package"}' >&2; exit 1; }
[ -x "$VENV/bin/python" ] || "$DIR/install.sh" >&2

if ! "$VENV/bin/python" -c 'from mcp.server.fastmcp import FastMCP' >/dev/null 2>&1; then
    UV=$(command -v uv || echo "$HOME/.local/bin/uv")
    "$UV" pip install --quiet --python "$VENV/bin/python" 'mcp>=1.2,<2' >&2
fi

exec "$VENV/bin/python" "$DIR/server.py" "$@"
