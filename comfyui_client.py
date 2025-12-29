import requests
import json
import time
import logging
import os
import io
import tempfile
from PIL import Image
try:
    from rembg import remove as rembg_remove
    REMBG_AVAILABLE = True
except ImportError:
    REMBG_AVAILABLE = False
    logging.warning("rembg not available - background removal will be skipped")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ComfyUIClient")

DEFAULT_MAPPING = {
    "prompt": ("6", "text"),
    "width": ("5", "width"),
    "height": ("5", "height"),
    "model": ("4", "ckpt_name")
}

class ComfyUIClient:
    def __init__(self, base_url):
        self.base_url = base_url
        self.available_models = self._get_available_models()

    def _get_available_models(self):
        """Fetch list of available checkpoint models from ComfyUI"""
        try:
            response = requests.get(f"{self.base_url}/object_info/CheckpointLoaderSimple")
            if response.status_code != 200:
                logger.warning("Failed to fetch model list; using default handling")
                return []
            data = response.json()
            models = data["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0]
            logger.info(f"Available models: {models}")
            return models
        except Exception as e:
            logger.warning(f"Error fetching models: {e}")
            return []

    def generate_image(self, prompt, width, height, workflow_id="basic_api_test", model=None, positive_suffix="", negative_suffix="", seed=None, remove_background=False, source_image=None, cfg=None, steps=None, controlnet_strength=None, lora_strength=None):
        try:
            import os
            script_dir = os.path.dirname(os.path.abspath(__file__))
            workflow_file = os.path.join(script_dir, f"workflows/{workflow_id}.json")
            with open(workflow_file, "r") as f:
                workflow = json.load(f)

            logger.info(f"generate_image called with seed={seed}, source_image={source_image}")
            params = {"prompt": prompt, "width": width, "height": height}
            
            # If source_image provided, upload it first
            if source_image:
                logger.info(f"Uploading source image: {source_image}")
                try:
                    with open(source_image, 'rb') as f:
                        files = {'image': (os.path.basename(source_image), f, 'image/png')}
                        upload_response = requests.post(f"{self.base_url}/upload/image", files=files)
                        upload_response.raise_for_status()
                        uploaded_filename = upload_response.json()["name"]
                        logger.info(f"Source image uploaded as: {uploaded_filename}")
                        # Update workflow to use this image
                        params["source_image"] = uploaded_filename
                except Exception as e:
                    raise Exception(f"Failed to upload source image: {e}")
            if model:
                # Validate or correct model name
                if model.endswith("'"):  # Strip accidental quote
                    model = model.rstrip("'")
                    logger.info(f"Corrected model name: {model}")
                if self.available_models and model not in self.available_models:
                    raise Exception(f"Model '{model}' not in available models: {self.available_models}")
                params["model"] = model
            if seed is not None:
                params["seed"] = seed
                logger.info(f"Added seed {seed} to params")

            # First, find the KSampler node to identify positive/negative connections
            ksampler_node = next((nid for nid, n in workflow.items() if n.get("class_type") == "KSampler"), None)
            positive_node_id = None
            negative_node_id = None
            if ksampler_node:
                # Get the node IDs for positive and negative prompts from KSampler inputs
                if "positive" in workflow[ksampler_node]["inputs"]:
                    positive_input = workflow[ksampler_node]["inputs"]["positive"]
                    if isinstance(positive_input, list) and len(positive_input) > 0:
                        positive_node_id = positive_input[0]
                if "negative" in workflow[ksampler_node]["inputs"]:
                    negative_input = workflow[ksampler_node]["inputs"]["negative"]
                    if isinstance(negative_input, list) and len(negative_input) > 0:
                        negative_node_id = negative_input[0]
            
            # Now replace USER_PROMPT placeholder and apply suffixes
            for node_id, node_data in workflow.items():
                if "inputs" in node_data and node_data.get("class_type") == "CLIPTextEncode":
                    for input_key, input_value in node_data["inputs"].items():
                        if isinstance(input_value, str):
                            if "USER_PROMPT" in input_value:
                                # Replace USER_PROMPT and add positive_suffix if provided
                                new_value = input_value.replace("USER_PROMPT", prompt)
                                if positive_suffix:
                                    new_value = f"{new_value}, {positive_suffix}"
                                workflow[node_id]["inputs"][input_key] = new_value
                                logger.info(f"Replaced USER_PROMPT in node {node_id}")
                            elif node_id == negative_node_id and negative_suffix:
                                # This is the negative prompt node
                                workflow[node_id]["inputs"][input_key] = f"{input_value}, {negative_suffix}"
                                logger.info(f"Added negative_suffix to node {node_id}")
            
            # Apply advanced parameters to KSampler if provided
            ksampler_node = next((nid for nid, n in workflow.items() if n.get("class_type") == "KSampler"), None)
            if ksampler_node:
                if seed is not None:
                    workflow[ksampler_node]["inputs"]["seed"] = seed
                    logger.info(f"Set seed {seed} on KSampler")
                if cfg is not None:
                    workflow[ksampler_node]["inputs"]["cfg"] = cfg
                    logger.info(f"Set cfg {cfg} on KSampler")
                if steps is not None:
                    workflow[ksampler_node]["inputs"]["steps"] = steps
                    logger.info(f"Set steps {steps} on KSampler")
            
            # Apply controlnet_strength if provided
            if controlnet_strength is not None:
                controlnet_apply_node = next((nid for nid, n in workflow.items() if n.get("class_type") == "ControlNetApplyAdvanced"), None)
                if controlnet_apply_node:
                    workflow[controlnet_apply_node]["inputs"]["strength"] = controlnet_strength
                    logger.info(f"Set ControlNet strength {controlnet_strength}")
            
            # Apply lora_strength if provided  
            if lora_strength is not None:
                lora_node = next((nid for nid, n in workflow.items() if n.get("class_type") == "LoraLoader"), None)
                if lora_node:
                    workflow[lora_node]["inputs"]["strength_model"] = lora_strength
                    workflow[lora_node]["inputs"]["strength_clip"] = lora_strength
                    logger.info(f"Set LoRA strength {lora_strength}")
            
            # Apply source_image to LoadImage node if provided
            if source_image and "source_image" in params:
                load_image_node = next((nid for nid, n in workflow.items() if n.get("class_type") == "LoadImage"), None)
                if load_image_node:
                    workflow[load_image_node]["inputs"]["image"] = params["source_image"]
                    logger.info(f"Set source image {params['source_image']} on LoadImage node {load_image_node}")
            
            # Then apply default mappings for width/height/model (skip if node doesn't exist)
            for param_key, value in params.items():
                if param_key in DEFAULT_MAPPING:
                    node_id, input_key = DEFAULT_MAPPING[param_key]
                    if node_id in workflow:
                        workflow[node_id]["inputs"][input_key] = value
                        logger.info(f"Set {param_key}={value} on node {node_id}")
                    else:
                        logger.info(f"Skipping {param_key} - node {node_id} not in workflow")

            logger.info(f"Submitting workflow {workflow_id} to ComfyUI...")
            response = requests.post(f"{self.base_url}/prompt", json={"prompt": workflow})
            if response.status_code != 200:
                raise Exception(f"Failed to queue workflow: {response.status_code} - {response.text}")

            prompt_id = response.json()["prompt_id"]
            logger.info(f"Queued workflow with prompt_id: {prompt_id}")

            max_attempts = 600  # 10 minutes
            for _ in range(max_attempts):
                history = requests.get(f"{self.base_url}/history/{prompt_id}").json()
                if history.get(prompt_id):
                    outputs = history[prompt_id]["outputs"]
                    logger.info("Workflow outputs: %s", json.dumps(outputs, indent=2))
                    image_node = next((nid for nid, out in outputs.items() if "images" in out), None)
                    if not image_node:
                        raise Exception(f"No output node with images found: {outputs}")
                    image_filename = outputs[image_node]["images"][0]["filename"]
                    image_url = f"{self.base_url}/view?filename={image_filename}&subfolder=&type=output"
                    logger.info(f"Generated image URL: {image_url}")
                    
                    # Apply background removal if requested
                    if remove_background and REMBG_AVAILABLE:
                        logger.info("Applying background removal...")
                        try:
                            # Download the image
                            img_response = requests.get(image_url)
                            img_response.raise_for_status()
                            
                            # Load as PIL Image
                            input_img = Image.open(io.BytesIO(img_response.content))
                            
                            # Remove background
                            output_img = rembg_remove(input_img)
                            
                            # Save back with _nobg suffix
                            nobg_filename = image_filename.replace('.png', '_nobg.png')
                            
                            # Upload back to ComfyUI (save to temp and upload)
                            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                                output_img.save(tmp.name)
                                tmp_path = tmp.name
                            
                            # Upload via ComfyUI API
                            with open(tmp_path, 'rb') as f:
                                files = {'image': (nobg_filename, f, 'image/png')}
                                upload_response = requests.post(f"{self.base_url}/upload/image", files=files)
                                upload_response.raise_for_status()
                            
                            os.unlink(tmp_path)
                            
                            nobg_url = f"{self.base_url}/view?filename={nobg_filename}&subfolder=&type=input"
                            logger.info(f"Background removed image URL: {nobg_url}")
                            return nobg_url
                        except Exception as e:
                            logger.error(f"Background removal failed: {e}")
                            logger.info("Returning original image")
                            return image_url
                    
                    return image_url
                time.sleep(1)
            raise Exception(f"Workflow {prompt_id} didn't complete within {max_attempts} seconds")

        except FileNotFoundError:
            raise Exception(f"Workflow file '{workflow_file}' not found")
        except KeyError as e:
            raise Exception(f"Workflow error - invalid node or input: {e}")
        except requests.RequestException as e:
            raise Exception(f"ComfyUI API error: {e}")

    def generate_audio(self, prompt, duration=15.0, model_size="small", workflow_id="musicgen_basic"):
        """Generate audio using MusicGen
        
        Args:
            prompt: Text description of the music to generate
            duration: Length of audio in seconds (default: 15.0)
            model_size: MusicGen model size - "small", "medium", or "large" (default: "small")
            workflow_id: ComfyUI workflow to use (default: musicgen_basic)
            
        Returns:
            URL to the generated audio file
        """
        try:
            import os
            script_dir = os.path.dirname(os.path.abspath(__file__))
            workflow_file = os.path.join(script_dir, f"workflows/{workflow_id}.json")
            with open(workflow_file, "r") as f:
                workflow = json.load(f)

            # Update the MusicGen node (node "1" in our workflow)
            if "1" not in workflow:
                raise Exception(f"MusicGen node not found in workflow {workflow_id}")
            
            workflow["1"]["inputs"]["prompt"] = prompt
            workflow["1"]["inputs"]["duration"] = duration
            workflow["1"]["inputs"]["model_size"] = model_size

            logger.info(f"Submitting audio workflow {workflow_id} to ComfyUI...")
            response = requests.post(f"{self.base_url}/prompt", json={"prompt": workflow})
            if response.status_code != 200:
                raise Exception(f"Failed to queue workflow: {response.status_code} - {response.text}")

            prompt_id = response.json()["prompt_id"]
            logger.info(f"Queued audio workflow with prompt_id: {prompt_id}")

            # Wait for completion (audio generation takes longer than images)
            max_attempts = 120  # 2 minutes max wait
            for _ in range(max_attempts):
                history = requests.get(f"{self.base_url}/history/{prompt_id}").json()
                if history.get(prompt_id):
                    outputs = history[prompt_id]["outputs"]
                    logger.info("Audio workflow outputs: %s", json.dumps(outputs, indent=2))
                    
                    # Check if workflow completed successfully
                    if not outputs:
                        # Workflow completed but outputs are empty (SaveAudioStandalone issue)
                        # Try to find the most recent audio file by timestamp
                        status = history[prompt_id].get("status", {})
                        import requests as req
                        import time as time_module
                        try:
                            # Get the completion timestamp from status messages
                            completion_time = None
                            for msg in status.get("messages", []):
                                if msg[0] == "execution_success":
                                    completion_time = msg[1]["timestamp"] // 1000  # Convert ms to seconds
                                    break
                            
                            if not completion_time:
                                completion_time = int(time_module.time())
                            
                            # Try a range of timestamps around completion time
                            for t in range(completion_time + 5, completion_time - 30, -1):
                                filename = f"musicgen_output_{t}.wav"
                                audio_url = f"{self.base_url}/view?filename={filename}&subfolder=audio&type=output"
                                test_response = req.head(audio_url)
                                if test_response.status_code == 200:
                                    logger.info(f"Found audio file: {audio_url}")
                                    return audio_url
                            raise Exception(f"Audio file not found near timestamp {completion_time}")
                        except Exception as e:
                            logger.error(f"Error finding audio file: {e}")
                            raise Exception(f"Workflow completed but could not locate audio file: {e}")
                    
                    # Find the SaveAudioStandalone output node
                    audio_node = next((nid for nid, out in outputs.items() if "text" in out), None)
                    if audio_node:
                        # The filepath is in the text output
                        filepath = outputs[audio_node]["text"][0]
                        # Extract just the filename from the full path
                        import os
                        filename = os.path.basename(filepath)
                        # ComfyUI serves output files at /view endpoint
                        audio_url = f"{self.base_url}/view?filename={filename}&subfolder=audio&type=output"
                        logger.info(f"Generated audio URL: {audio_url}")
                        return audio_url
                    else:
                        raise Exception(f"No audio output node found in outputs: {outputs}")
                time.sleep(1)
            raise Exception(f"Audio workflow {prompt_id} didn't complete within {max_attempts} seconds")

        except FileNotFoundError:
            raise Exception(f"Workflow file '{workflow_file}' not found")
        except KeyError as e:
            raise Exception(f"Workflow error - invalid node or input: {e}")
        except requests.RequestException as e:
            raise Exception(f"ComfyUI API error: {e}")

    def generate_audio_long(self, prompt, total_duration=60.0, segment_duration=30.0, model_size="medium", workflow_id="musicgen_chain"):
        """Generate longer audio by chaining multiple generations with conditioning
        
        Args:
            prompt: Text description of the music to generate
            total_duration: Total desired length in seconds (default: 60.0)
            segment_duration: Length of each segment in seconds (default: 30.0)
            model_size: MusicGen model size (default: "medium")
            workflow_id: ComfyUI workflow to use (default: musicgen_chain)
            
        Returns:
            URL to the generated audio file
        """
        try:
            import os
            script_dir = os.path.dirname(os.path.abspath(__file__))
            workflow_file = os.path.join(script_dir, f"workflows/{workflow_id}.json")
            with open(workflow_file, "r") as f:
                workflow = json.load(f)

            # Calculate number of segments needed
            num_segments = int(total_duration / segment_duration)
            if num_segments < 2:
                num_segments = 2

            # Update all segment nodes with the prompt and parameters
            for i in range(1, num_segments + 1):
                node_id = str(i)
                if node_id in workflow:
                    workflow[node_id]["inputs"]["prompt"] = prompt
                    workflow[node_id]["inputs"]["duration"] = segment_duration
                    workflow[node_id]["inputs"]["model_size"] = model_size
                    workflow[node_id]["inputs"]["seed"] = 42 + i

            logger.info(f"Submitting chained audio workflow {workflow_id} ({num_segments} segments)...")
            response = requests.post(f"{self.base_url}/prompt", json={"prompt": workflow})
            if response.status_code != 200:
                raise Exception(f"Failed to queue workflow: {response.status_code} - {response.text}")

            prompt_id = response.json()["prompt_id"]
            logger.info(f"Queued chained audio workflow with prompt_id: {prompt_id}")

            # Wait for completion (longer wait for chained generation)
            max_attempts = 240  # 4 minutes max wait
            for _ in range(max_attempts):
                history = requests.get(f"{self.base_url}/history/{prompt_id}").json()
                if history.get(prompt_id):
                    outputs = history[prompt_id]["outputs"]
                    logger.info("Chained audio workflow outputs: %s", json.dumps(outputs, indent=2))
                    
                    if not outputs:
                        status = history[prompt_id].get("status", {})
                        import requests as req
                        import time as time_module
                        try:
                            completion_time = None
                            for msg in status.get("messages", []):
                                if msg[0] == "execution_success":
                                    completion_time = msg[1]["timestamp"] // 1000
                                    break
                            
                            if not completion_time:
                                completion_time = int(time_module.time())
                            
                            for t in range(completion_time + 5, completion_time - 30, -1):
                                filename = f"musicgen_chained_{t}.wav"
                                audio_url = f"{self.base_url}/view?filename={filename}&subfolder=audio&type=output"
                                test_response = req.head(audio_url)
                                if test_response.status_code == 200:
                                    logger.info(f"Found chained audio file: {audio_url}")
                                    return audio_url
                            raise Exception(f"Chained audio file not found near timestamp {completion_time}")
                        except Exception as e:
                            logger.error(f"Error finding chained audio file: {e}")
                            raise Exception(f"Workflow completed but could not locate audio file: {e}")
                    
                    # Find the SaveAudioStandalone output node
                    audio_node = next((nid for nid, out in outputs.items() if "text" in out), None)
                    if audio_node:
                        filepath = outputs[audio_node]["text"][0]
                        import os
                        filename = os.path.basename(filepath)
                        audio_url = f"{self.base_url}/view?filename={filename}&subfolder=audio&type=output"
                        logger.info(f"Generated chained audio URL: {audio_url}")
                        return audio_url
                    else:
                        raise Exception(f"No audio output node found in outputs: {outputs}")
                time.sleep(1)
            raise Exception(f"Chained audio workflow {prompt_id} didn't complete within {max_attempts} seconds")

        except FileNotFoundError:
            raise Exception(f"Workflow file '{workflow_file}' not found")
        except KeyError as e:
            raise Exception(f"Workflow error - invalid node or input: {e}")
        except requests.RequestException as e:
            raise Exception(f"ComfyUI API error: {e}")

    def generate_sfx(self, prompt, duration=5.0, num_inference_steps=100, workflow_id="stableaudio_sfx"):
        """Generate sound effects using Stable Audio Open
        
        Args:
            prompt: Text description of the sound effect to generate
            duration: Length of audio in seconds (default: 5.0, max: 47)
            num_inference_steps: Number of diffusion steps (default: 100)
            workflow_id: ComfyUI workflow to use (default: stableaudio_sfx)
            
        Returns:
            URL to the generated audio file
        """
        try:
            import os
            script_dir = os.path.dirname(os.path.abspath(__file__))
            workflow_file = os.path.join(script_dir, f"workflows/{workflow_id}.json")
            with open(workflow_file, "r") as f:
                workflow = json.load(f)

            # Update the Stable Audio node (node "1" in our workflow)
            if "1" not in workflow:
                raise Exception(f"Stable Audio node not found in workflow {workflow_id}")
            
            workflow["1"]["inputs"]["prompt"] = prompt
            workflow["1"]["inputs"]["duration"] = float(duration)
            workflow["1"]["inputs"]["num_inference_steps"] = num_inference_steps

            logger.info(f"Submitting SFX workflow {workflow_id} to ComfyUI...")
            response = requests.post(f"{self.base_url}/prompt", json={"prompt": workflow})
            if response.status_code != 200:
                raise Exception(f"Failed to queue workflow: {response.status_code} - {response.text}")

            prompt_id = response.json()["prompt_id"]
            logger.info(f"Queued SFX workflow with prompt_id: {prompt_id}")

            # Wait for completion (diffusion takes time)
            max_attempts = 180  # 3 minutes max wait
            for _ in range(max_attempts):
                history = requests.get(f"{self.base_url}/history/{prompt_id}").json()
                if history.get(prompt_id):
                    outputs = history[prompt_id]["outputs"]
                    logger.info("SFX workflow outputs: %s", json.dumps(outputs, indent=2))
                    
                    # Check for saved audio files
                    if not outputs:
                        status = history[prompt_id].get("status", {})
                        import requests as req
                        import time as time_module
                        try:
                            completion_time = None
                            for msg in status.get("messages", []):
                                if msg[0] == "execution_success":
                                    completion_time = msg[1]["timestamp"] // 1000
                                    break
                            
                            if not completion_time:
                                completion_time = int(time_module.time())
                            
                            for t in range(completion_time + 5, completion_time - 30, -1):
                                filename = f"stableaudio_sfx_{t}.wav"
                                audio_url = f"{self.base_url}/view?filename={filename}&subfolder=audio&type=output"
                                test_response = req.head(audio_url)
                                if test_response.status_code == 200:
                                    logger.info(f"Found SFX file: {audio_url}")
                                    return audio_url
                            raise Exception(f"SFX file not found near timestamp {completion_time}")
                        except Exception as e:
                            logger.error(f"Error finding SFX file: {e}")
                            raise Exception(f"Workflow completed but could not locate SFX file: {e}")
                    
                    # Find the SaveAudio output node
                    audio_node = next((nid for nid, out in outputs.items() if "audio" in out), None)
                    if audio_node:
                        audio_info = outputs[audio_node]["audio"][0]
                        filename = audio_info["filename"]
                        subfolder = audio_info.get("subfolder", "")
                        audio_url = f"{self.base_url}/view?filename={filename}&subfolder={subfolder}&type=output"
                        logger.info(f"Generated SFX URL: {audio_url}")
                        return audio_url
                    else:
                        raise Exception(f"No audio output node found in outputs: {outputs}")
                time.sleep(1)
            raise Exception(f"SFX workflow {prompt_id} didn't complete within {max_attempts} seconds")

        except FileNotFoundError:
            raise Exception(f"Workflow file '{workflow_file}' not found")
        except KeyError as e:
            raise Exception(f"Workflow error - invalid node or input: {e}")
        except requests.RequestException as e:
            raise Exception(f"ComfyUI API error: {e}")
