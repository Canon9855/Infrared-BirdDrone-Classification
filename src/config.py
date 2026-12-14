"""Classification-only adapter for the original LAT WindowAssets roots."""
import os
from pathlib import Path
from types import SimpleNamespace

_input = Path(os.environ.get('SIVP_LAT_ROOT', 'local_inputs/LAT'))
video_config = SimpleNamespace(
    bird_root=os.environ.get('SIVP_LAT_BIRD_FRAMES', str(_input / 'birdpicture')),
    drone_root=os.environ.get('SIVP_LAT_DRONE_FRAMES', str(_input / 'dronepicture')),
)
