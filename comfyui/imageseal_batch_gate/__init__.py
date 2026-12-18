"""Drop-in ComfyUI custom_nodes wrapper for ImagesealBatchGate.

Copy or symlink this folder into `ComfyUI/custom_nodes/imageseal_batch_gate` after running `pip install imageseal`.
"""

from imageseal.comfyui_node import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
