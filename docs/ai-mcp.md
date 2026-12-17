# AI Workflow & External MCP Server

BelfrySCAD supports two complementary AI workflows:

1. **External MCP Server** — connect external coding agents (`pi`, Claude Code, Codex, Antigravity, etc.) directly to a live BelfrySCAD session over localhost HTTP.
2. **Built-in AI Chat Pane** — an in-app assistant powered by a sandboxed Python CAD scratchpad (`run_python`), subprocess preview evaluation (`cad.preview_scad`), turn-by-turn Diff/Rewind, and Compact/Queue/Steer controls.

Both share the same live geometry, viewport, and non-destructive review primitives.

---

## Enabling the External MCP Server

1. Open **Preferences → AI**.
2. Enable **External MCP server** and choose a port (default `41234`).
3. BelfrySCAD binds strictly to `127.0.0.1:<port>` (never exposed to the network) and serves JSON-RPC 2.0 MCP over HTTP at:

```text
http://127.0.0.1:41234/mcp
```

### Client Configuration Examples

**Claude Code (`~/.claude.json` or `.mcp.json`):**
```json
{
  "mcpServers": {
    "belfryscad": {
      "type": "http",
      "url": "http://127.0.0.1:41234/mcp"
    }
  }
}
```

**`pi` agent (`~/.pi/agent/mcp.json`):**
```json
{
  "mcpServers": {
    "belfryscad": {
      "url": "http://127.0.0.1:41234/mcp"
    }
  }
}
```

**Antigravity / Codex / other Streamable-HTTP MCP clients:**
Point the MCP server URL to `http://127.0.0.1:41234/mcp` (JSON-over-POST; `GET /mcp` returns `405` to indicate non-SSE request/response mode).

---

## `[AI]` Preview Tabs & Non-Destructive Review

When an external agent edits or creates a `.scad` script via `push_preview_tab`:

- **Original files and tabs are untouched:** BelfrySCAD opens or updates a linked `[AI] <filename>` preview tab without writing to disk or mutating your vanilla tab.
- **Inline diff gutter:** Changed, added, and deleted lines are highlighted inline against the linked vanilla tab.
- **Revision stepper (`◀ Rev N/M ▶`):** Each push appends a revision so you can step backward or forward through the AI's iterations before deciding.
- **Keep / Discard:**
  - **Keep** merges the preview into the original tab as a single normal undoable edit (or promotes a brand-new scratch script into a regular unsaved tab).
  - **Discard** closes the preview tab with no changes to your original tab.
- **Multi-file dependencies (`include` / `use`):** Enabling **Use Unsaved Buffers for include/use** lets a previewed parent assembly render against an unkept `[AI]` preview of a dependency without touching disk.

---

## External MCP Tool Reference

| Tool | Purpose |
|---|---|
| `list_open_scripts` | List open `.scad` tabs (`id`, `name`, `path`, `modified`, `active`, plus `ai_preview` target/revision metadata). |
| `read_open_script` | Read a live tab buffer (defaults to active tab; accepts `id` or `tab_id` and optional `start_line`/`end_line`). |
| `push_preview_tab` | Create or update an `[AI]` preview tab (`content` or exact `old_text`/`new_text`) and optionally render & wait. |
| `close_preview_tab` | Discard and close an `[AI]` preview tab by `tab_id` (refuses to close user tabs). |
| `render_tab` | Render an open tab (defaults to active) and wait for geometry summary + console output. |
| `view_viewport` | Capture an orthographic/isometric viewport PNG along with its spatial camera/axis/bbox caption. |
| `check_geometry` | Verify manifoldness / watertightness of the rendered solid(s). |
| `describe_geometry` | Volume, surface area, bounding box, and body breakdown of the last render. |
| `read_console` | Console output (`ECHO:`, warnings, errors) from the last render. |
| `list_parameters` | List Customizer parameters, types, groups, and constraints (defaults to active tab). |
| `evaluate_expression` | Evaluate an OpenSCAD expression in the context of an open tab. |
| `list_project_files` / `read_project_file` | Read sibling `.scad` files in the active project folder (for sandboxed agents). |
| `list_library_files` / `read_library_file` / `search_library` / `bosl2_docs` | Inspect installed OpenSCAD libraries and BOSL2 documentation. |
| `list_crash_backups` / `read_crash_backup` | List and read crash-backup `.scad` files from BelfrySCAD's backups directory without filesystem shell access. |

---

## Crash Recovery via MCP

Whenever a modified tab (including an `[AI]` preview tab) is rendered, BelfrySCAD writes a crash backup to its platform backups folder (on Linux, `~/.local/share/BelfrySCAD/backups/`). `[AI]` preview tabs are saved as `ai-<target>-backup-XXXXXXXX.scad` and cleaned up automatically on normal tab close.

If the system or app crashes before you click **Keep** or **Save**:
1. Reopen BelfrySCAD.
2. Ask your connected AI agent to recover the lost tabs — even a completely sandboxed agent can call `list_crash_backups` → `read_crash_backup` → `push_preview_tab` to restore the exact last-rendered preview tabs for review.

---

## Recommended `AGENTS.md` / `CLAUDE.md` Snippet

External agents with shell/file access sometimes default to writing `.scad` files directly on disk unless told otherwise. Adding a short rule to your CAD repo's `AGENTS.md` or `CLAUDE.md` keeps them on the preview-tab workflow:

```markdown
## BelfrySCAD MCP Workflow
- When BelfrySCAD MCP is connected, always call `list_open_scripts` first to confirm the active tab and any `[AI]` preview tabs.
- Push all `.scad` edits via `push_preview_tab` instead of editing `.scad` files directly on disk.
- After rendering, inspect `check_geometry` and `view_viewport` (multiple angles when geometry is non-trivial) before handing back.
```

---

## Built-in AI Chat Pane Highlights

- **Sandboxed Python CAD scratchpad (`run_python`):** Instead of dozens of sequential JSON tool calls, the built-in model runs persistent Python (`math`, `numpy`, `cad.*`) to solve clearances numerically, batch edits, render synchronously (`cad.render()`), inspect meshes (`cad.mesh()`), and capture multiple `cad.view(...)` angles in one turn.
- **Subprocess preview evaluation (`cad.preview_scad`):** Evaluates candidate snippets or synthetic multi-file workspaces in an isolated worker subprocess (`ai_eval_worker.py`) so C++ geometry/CSG segfaults cannot crash the GUI.
- **Session controls:** Model selector in the chat header, inline collapsible thinking traces, turn-by-turn Diff/Rewind, Compact, Queue/Steer, OpenSCAD compatibility toggle, and rolling JSONL session logs in `~/.local/share/BelfrySCAD/ai_logs/` (with base64 image blobs omitted).
