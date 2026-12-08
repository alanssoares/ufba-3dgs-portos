"""Create <data_dir>/images_<factor>/ with images downscaled by `factor`.

gsplat's COLMAP parser expects this folder when --data_factor > 1.
Usage: python tools/downscale_images.py data/porto_0230-0400 4
"""

import sys
from pathlib import Path

from PIL import Image

data_dir, factor = Path(sys.argv[1]), int(sys.argv[2])
src, dst = data_dir / "images", data_dir / f"images_{factor}"
dst.mkdir(exist_ok=True)
for p in sorted(src.iterdir()):
    out = dst / p.name
    if out.exists():
        continue
    im = Image.open(p)
    w, h = im.size
    im.resize((round(w / factor), round(h / factor)), Image.LANCZOS).save(out, quality=95)
print(f"{len(list(dst.iterdir()))} images in {dst}")
