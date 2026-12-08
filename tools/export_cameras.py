"""Export the COLMAP camera poses, in gsplat's normalized frame, for the web viewer.

gsplat normalizes the scene with the ground on the XY plane and "up" along -Z.
The viewer rotates the splats +90 deg about X so that up becomes +Y (three.js
convention); we apply the same rotation here and convert each camera from
OpenCV (x right, y down, z forward) to three.js (x right, y up, looking down -z).

Usage (from repo root, PYTHONPATH must include third_party/gsplat/examples):
    python tools/export_cameras.py data/porto_0230-0400 4 viewer/cameras.json
"""

import json
import math
import sys

import numpy as np
from datasets.colmap import Parser

data_dir, factor, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
parser = Parser(data_dir, factor=factor, normalize=True, test_every=8)

rot_x90 = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
cv_to_gl = np.diag([1.0, -1.0, -1.0, 1.0])

K = next(iter(parser.Ks_dict.values()))
w, h = next(iter(parser.imsize_dict.values()))
fov_y = math.degrees(2 * math.atan(h / (2 * K[1, 1])))

cams = []
for name, c2w in zip(parser.image_names, parser.camtoworlds):
    m = rot_x90 @ c2w @ cv_to_gl
    # three.js Matrix4.fromArray expects column-major order
    cams.append({"name": name, "matrix": m.T.reshape(-1).round(6).tolist()})

with open(out, "w") as f:
    json.dump({"fov_y": round(fov_y, 3), "aspect": w / h, "cameras": cams}, f)
print(f"{len(cams)} cameras, fov_y={fov_y:.1f} deg -> {out}")

