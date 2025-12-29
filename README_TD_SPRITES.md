# Tower Defense Sprite Generation - ComfyUI MCP Server

MCP server for generating pixel art tower defense game sprites with automatic background removal.

## Features

- 🎮 **Character Sprites**: Generate tower defense units with ControlNet for consistent overhead angles
- 🏞️ **Terrain Assets**: Generate map tiles and environmental objects
- 🎬 **Animation Frames**: img2img workflow for generating animation variations
- 🖼️ **Automatic Background Removal**: Built-in rembg integration for transparent sprites
- 🎯 **Pixel Art Style**: Uses Pixel Art LoRA for authentic retro game aesthetics

## Workflows

### 1. td_sprite_flexible
Generate character sprites with overhead tower defense perspective.

**Features:**
- ControlNet with monkey reference for overhead angle
- Pixel Art LoRA (0.8 strength)
- Automatic background removal
- Transparent PNG output

**Parameters:**
- `prompt`: Character description
- `seed`: For reproducible results
- `negative_suffix`: Additional negative prompts
- `remove_background`: Default true

**Example:**
```python
generate_image(
    prompt="white cat ice mage with crystal staff, blue robe",
    seed=123456,
    workflow_id="td_sprite_flexible"
)
```

### 2. td_terrain
Generate map terrain features and environmental objects.

**Features:**
- No ControlNet (free-form generation)
- Pixel Art LoRA (0.9 strength)
- Optimized for terrain/objects
- Transparent backgrounds

**Example:**
```python
generate_image(
    prompt="large oak tree with green foliage",
    seed=789012,
    workflow_id="td_terrain"
)
```

### 3. td_animate
Generate animation frame variations from source sprite.

**Features:**
- img2img with 0.65 denoise
- Maintains character consistency
- Action pose variations
- Requires source_image parameter

**Example:**
```python
generate_image(
    prompt="cat warrior attacking with sword raised",
    source_image="/path/to/base_sprite.png",
    seed=456789,
    workflow_id="td_animate"
)
```

## Installation

### 1. Install MCP Server

```bash
cd ~/.claude/mcp-servers/comfyui
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Install Dependencies

```bash
pip install rembg pillow onnxruntime requests mcp
```

### 3. Configure MCP

Add to your MCP settings:
```json
{
  "mcpServers": {
    "comfyui": {
      "command": "python",
      "args": ["-m", "server_stdio"],
      "cwd": "/Users/ashhopkins/.claude/mcp-servers/comfyui",
      "env": {
        "COMFYUI_URL": "http://192.168.1.129:8188"
      }
    }
  }
}
```

## ComfyUI Server Setup

### Required Models

1. **Base Model**: SDXL Base 1.0
   - Path: `/basedir/models/checkpoints/sd_xl_base_1.0.safetensors`

2. **Pixel Art LoRA**: 
   - Path: `/basedir/models/loras/pixel_art_xl_lora.safetensors`
   - Download: https://civitai.com/models/120096/pixel-art-xl

3. **ControlNet**:
   - Path: `/basedir/models/controlnet/controlnet-canny-sdxl.safetensors`
   - Download: https://huggingface.co/diffusers/controlnet-canny-sdxl-1.0

4. **Reference Image**:
   - Path: `/basedir/input/image copy 2.png`
   - Overhead monkey sprite from Bloons TD6

### Custom Nodes

Install in ComfyUI:
```bash
cd /workspace/ComfyUI/custom_nodes
git clone https://github.com/cubiq/ComfyUI_IPAdapter_plus.git
git clone https://github.com/Fannovel16/comfyui_controlnet_aux.git
```

## Docker Setup (Unraid)

### Container Configuration

```yaml
Container Name: ComfyUI-Nvidia-Docker
Image: ai-dock/comfyui:latest
Network: bridge
Port: 8188 -> 8188

Volumes:
- /mnt/user/appdata/comfyui-nvidia:/workspace
- /mnt/user/appdata/comfyui-nvidia/basedir:/basedir

Environment:
- NVIDIA_VISIBLE_DEVICES=all
```

### Restart Command
```bash
docker restart ComfyUI-Nvidia-Docker
```

## Usage Tips

### Character Consistency

Use the same seed across generations for similar-looking characters:

```python
# Generate idle pose
generate_image(prompt="cat warrior idle", seed=123456)

# Generate attack pose (similar character)
generate_image(prompt="cat warrior attacking", seed=123456)
```

### Background Removal

Background removal is automatic. To disable:
```python
generate_image(
    prompt="...",
    remove_background=False
)
```

### Sprite Rotation

For 8-directional sprites, use the rotation script:
```bash
python rotate_sprite.py input.png output_prefix
```

Generates: `output_prefix_0.png`, `output_prefix_45.png`, etc.

## Troubleshooting

### "rembg not available"
```bash
cd ~/.claude/mcp-servers/comfyui
source venv/bin/activate
pip install rembg onnxruntime
```

### "Connection refused"
Check ComfyUI server is running:
```bash
curl http://192.168.1.129:8188/
```

### JSON trailing comma errors
Check workflow files for trailing commas before closing braces.

## File Structure

```
~/.claude/mcp-servers/comfyui/
├── server_stdio.py          # MCP server entry point
├── comfyui_client.py        # ComfyUI API client
├── workflows/
│   ├── td_sprite_flexible.json
│   ├── td_terrain.json
│   └── td_animate.json
├── venv/                    # Python virtual environment
└── README_TD_SPRITES.md     # This file
```

## Credits

- ComfyUI: https://github.com/comfyanonymous/ComfyUI
- SDXL: Stability AI
- rembg: https://github.com/danielgatis/rembg
- MCP Protocol: Anthropic

## License

MIT License - See LICENSE file
