import os
import sys
import folder_paths

ROOT_PATH = os.path.join(folder_paths.get_folder_paths("custom_nodes")[0], "ComfyUI-MegaTTS3")
MODULE_F5_TTS_PATH = os.path.join(ROOT_PATH, "tts")

sys.path.append(ROOT_PATH)
sys.path.append(MODULE_F5_TTS_PATH)

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
