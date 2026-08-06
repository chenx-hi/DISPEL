from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch


def save_checkpoint(filepath: str, **payload: Dict[str, Any]) -> None:
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, filepath)


def load_checkpoint(filepath: str, map_location: Optional[Union[str, torch.device]] = None) -> Dict[str, Any]:
    if not Path(filepath).exists():
        raise FileNotFoundError(filepath)
    if map_location is None:
        map_location = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.load(filepath, map_location=map_location, weights_only=False)
