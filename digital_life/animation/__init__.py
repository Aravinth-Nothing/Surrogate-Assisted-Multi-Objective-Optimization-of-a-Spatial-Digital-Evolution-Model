"""
Animation subsystem for spatial evolutionary simulations.

Provides lightweight frame capture, rendering, and MP4 export.
Fully decoupled from core simulation logic.
"""

from .capture import start_spatial_capture, record_frame
from .animate import animate_spatial_history
from .draw import draw_frame

__all__ = [
    "start_spatial_capture",
    "record_frame",
    "animate_spatial_history",
    "draw_frame",
]
