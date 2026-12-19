"""Compatibility shim. The canonical module moved to
src/fv_perception/fv_perception/plate_localizer.py (its ROS package home,
per the planned repo layout). Desk tools keep importing it from here.
"""

import importlib.util as _ilu
import sys as _sys
from pathlib import Path as _Path

_path = (_Path(__file__).resolve().parents[1]
         / "src" / "fv_perception" / "fv_perception" / "plate_localizer.py")
_spec = _ilu.spec_from_file_location("_fv_plate_localizer", _path)
_mod = _ilu.module_from_spec(_spec)
_sys.modules[_spec.name] = _mod  # dataclasses needs the module registered
_spec.loader.exec_module(_mod)

globals().update({_k: _v for _k, _v in vars(_mod).items()
                  if not _k.startswith("_")})
