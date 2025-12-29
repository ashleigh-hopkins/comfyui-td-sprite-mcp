# ComfyUI MCP Server Installation

This ComfyUI MCP server has been successfully installed and configured for Claude Code.

## Configuration

The server is configured in `~/.claude.json` with the following settings:

```json
{
  "comfyui": {
    "command": "/Users/ashhopkins/.claude/mcp-servers/comfyui/venv/bin/python",
    "args": [
      "/Users/ashhopkins/.claude/mcp-servers/comfyui/server_stdio.py"
    ],
    "env": {
      "COMFYUI_URL": "http://192.168.1.129:8188"
    }
  }
}
```

## ComfyUI Server

Make sure your ComfyUI instance is running at `http://192.168.1.129:8188`.

To start ComfyUI (if you have it installed locally):
```bash
cd <ComfyUI_directory>
python main.py --port 8188
```

## Usage in Claude

Once both Claude Code and ComfyUI are running, you can use the MCP server:

1. The server will automatically connect when you start Claude Code
2. You can use the `generate_image` tool to create images
3. Example prompt: "Generate an image of a sunset over mountains"

## Available Tool

### generate_image
Generate an image using ComfyUI.

**Parameters:**
- `prompt` (string, required): Text description of the image to generate
- `width` (int, optional): Image width in pixels (default: 512)
- `height` (int, optional): Image height in pixels (default: 512)
- `workflow_id` (string, optional): ComfyUI workflow to use (default: basic_api_test)
- `model` (string, optional): Model checkpoint to use

**Returns:**
- Dictionary with `image_url` (on success) or `error` (on failure)

## Logs

Server logs are written to `/tmp/comfyui-mcp-server.log`

To view logs:
```bash
tail -f /tmp/comfyui-mcp-server.log
```

## Troubleshooting

1. **Connection refused**: Make sure ComfyUI is running at the configured URL
2. **Missing dependencies**: Reinstall with:
   ```bash
   cd ~/.claude/mcp-servers/comfyui
   source venv/bin/activate
   pip install requests websockets fastmcp
   ```
3. **Workflow not found**: Make sure your workflow file exists in the `workflows/` directory

## Updating the Server URL

To change the ComfyUI server address, edit `~/.claude.json` and update the `COMFYUI_URL` environment variable.
