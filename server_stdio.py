import asyncio
import json
import logging
import sys
from mcp.server.fastmcp import FastMCP
from comfyui_client import ComfyUIClient

# Configure logging to file instead of stdout (to avoid interfering with stdio)
logging.basicConfig(
    level=logging.INFO,
    filename='/tmp/comfyui-mcp-server.log',
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("ComfyUI_MCP_Server")

# Initialize FastMCP server
mcp = FastMCP("ComfyUI_MCP_Server")

# Global ComfyUI client - configurable via environment variable
import os
comfyui_url = os.getenv("COMFYUI_URL", "http://192.168.1.129:8188")
comfyui_client = ComfyUIClient(comfyui_url)

@mcp.tool()
def generate_image(
    prompt: str,
    width: int = 512,
    height: int = 512,
    workflow_id: str = "basic_api_test",
    model: str = None,
    positive_suffix: str = "",
    negative_suffix: str = "",
    seed: int = None,
    remove_background: bool = True,
    source_image: str = None,
    cfg: float = None,
    steps: int = None,
    controlnet_strength: float = None,
    lora_strength: float = None
) -> dict:
    """
    Generate an image using ComfyUI.
    
    Args:
        prompt: Text description of the image to generate
        width: Image width in pixels (default: 512)
        height: Image height in pixels (default: 512)
        workflow_id: ComfyUI workflow to use (default: basic_api_test)
        model: Model checkpoint to use (optional)
        positive_suffix: Additional positive prompt keywords (optional)
        negative_suffix: Additional negative prompt keywords (optional)
        seed: Random seed for reproducible generation (optional)
        remove_background: Apply AI-powered background removal (default: True)
        source_image: Path to source image for img2img/animation (optional)
        cfg: CFG scale for prompt adherence (default: 7.0-7.5, higher=more strict)
        steps: Sampling steps (default: 25, more=refined)
        controlnet_strength: ControlNet influence 0-1 (default: 0.5, lower=more freedom)
        lora_strength: LoRA strength 0-1 (default: 0.8-0.9)
    
    Returns:
        Dictionary with image_url or error message
    """
    logger.info(f"Generating image with prompt: {prompt}, seed: {seed}")
    try:
        image_url = comfyui_client.generate_image(
            prompt=prompt,
            width=width,
            height=height,
            workflow_id=workflow_id,
            model=model,
            positive_suffix=positive_suffix,
            negative_suffix=negative_suffix,
            seed=seed,
            remove_background=remove_background,
            source_image=source_image,
            cfg=cfg,
            steps=steps,
            controlnet_strength=controlnet_strength,
            lora_strength=lora_strength
        )
        logger.info(f"Generated image URL: {image_url}")
        return {"image_url": image_url, "success": True}
    except Exception as e:
        logger.error(f"Error generating image: {e}", exc_info=True)
        return {"error": str(e), "success": False}

@mcp.tool()
def generate_audio(
    prompt: str,
    duration: float = 15.0,
    model_size: str = "small",
    workflow_id: str = "musicgen_basic"
) -> dict:
    """
    Generate music/audio using MusicGen in ComfyUI.
    
    Args:
        prompt: Text description of the music to generate (e.g., "upbeat cat theme game music")
        duration: Length of audio in seconds (default: 15.0)
        model_size: MusicGen model size - "small", "medium", or "large" (default: "small")
        workflow_id: ComfyUI workflow to use (default: musicgen_basic)
    
    Returns:
        Dictionary with audio_url or error message
    """
    logger.info(f"Generating audio with prompt: {prompt}, duration: {duration}s, model: {model_size}")
    try:
        audio_url = comfyui_client.generate_audio(
            prompt=prompt,
            duration=duration,
            model_size=model_size,
            workflow_id=workflow_id
        )
        logger.info(f"Generated audio URL: {audio_url}")
        return {"audio_url": audio_url, "success": True}
    except Exception as e:
        logger.error(f"Error generating audio: {e}", exc_info=True)
        return {"error": str(e), "success": False}

@mcp.tool()
def generate_audio_long(
    prompt: str,
    total_duration: float = 60.0,
    segment_duration: float = 30.0,
    model_size: str = "medium"
) -> dict:
    """
    Generate longer music/audio (60+ seconds) by chaining multiple MusicGen generations with audio conditioning.
    
    Args:
        prompt: Text description of the music to generate
        total_duration: Total desired length in seconds (default: 60.0, can be higher)
        segment_duration: Length of each segment in seconds (default: 30.0)
        model_size: MusicGen model size - "small", "medium", or "large" (default: "medium")
    
    Returns:
        Dictionary with audio_url for the final chained audio or error message
    """
    logger.info(f"Generating long audio: {total_duration}s total, {segment_duration}s segments, model: {model_size}")
    logger.info(f"Prompt: {prompt}")
    try:
        audio_url = comfyui_client.generate_audio_long(
            prompt=prompt,
            total_duration=total_duration,
            segment_duration=segment_duration,
            model_size=model_size
        )
        logger.info(f"Generated long audio URL: {audio_url}")
        return {"audio_url": audio_url, "success": True}
    except Exception as e:
        logger.error(f"Error generating long audio: {e}", exc_info=True)
        return {"error": str(e), "success": False}

@mcp.tool()
def generate_sfx(
    prompt: str,
    duration: float = 5.0,
    num_inference_steps: int = 100
) -> dict:
    """
    Generate sound effects using Stable Audio Open in ComfyUI.
    
    Args:
        prompt: Text description of the sound effect (e.g., "cat meowing", "explosion", "whoosh")
        duration: Length of audio in seconds (default: 5.0, max: 47)
        num_inference_steps: Number of diffusion steps, higher = better quality (default: 100)
    
    Returns:
        Dictionary with audio_url for the generated sound effect or error message
    """
    logger.info(f"Generating SFX with Stable Audio: {duration}s, steps: {num_inference_steps}, prompt: {prompt}")
    try:
        audio_url = comfyui_client.generate_sfx(
            prompt=prompt,
            duration=duration,
            num_inference_steps=num_inference_steps
        )
        logger.info(f"Generated SFX URL: {audio_url}")
        return {"audio_url": audio_url, "success": True}
    except Exception as e:
        logger.error(f"Error generating SFX: {e}", exc_info=True)
        return {"error": str(e), "success": False}

if __name__ == "__main__":
    logger.info(f"Starting ComfyUI MCP Server (stdio mode) connecting to {comfyui_url}")
    # Run the FastMCP server with stdio transport
    mcp.run()
