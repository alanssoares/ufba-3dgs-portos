"""Fix rmbrualla/pycolmap on Windows.

It reads COLMAP's uint64 fields with struct format 'L', which is 8 bytes on
Linux but only 4 bytes on Windows. Replace 'L' with 'Q' (always 8 bytes)
inside every struct.pack/unpack format string.
Run with the venv's python: .venv\\Scripts\\python.exe tools\\patch_pycolmap_windows.py
"""

import pathlib
import re

import pycolmap

path = pathlib.Path(pycolmap.__file__).with_name("scene_manager.py")
src = path.read_text()
fixed = re.sub(
    r"(struct\.(?:un)?pack\(\s*')([^']*)'",
    lambda m: m.group(1) + m.group(2).replace("L", "Q") + "'",
    src,
)
if fixed != src:
    path.write_text(fixed)
    print(f"patched {path}")
else:
    print(f"already patched: {path}")
