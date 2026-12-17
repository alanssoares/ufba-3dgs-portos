"""Avalia um .ply do gsplat nas vistas de validação (mesmo split e métricas do simple_trainer).

Útil para modelos treinados em outra máquina (ex.: Colab), dos quais só se tem o .ply.

Uso (da raiz, com PYTHONPATH incluindo third_party/gsplat/examples):
    python tools/eval_ply.py data/carro 2 viewer/carro/carro_colab.ply [saida.png]
"""

import json
import os
import sys

import numpy as np
import torch
from datasets.colmap import Dataset, Parser
from gsplat import rasterization
from PIL import Image
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity


def load_ply(path, device):
    with open(path, "rb") as f:
        n, props = 0, []
        while (line := f.readline().decode().strip()) != "end_header":
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property float"):
                props.append(line.split()[-1])
        data = np.frombuffer(f.read(n * len(props) * 4), dtype="<f4").reshape(n, len(props))
    col = lambda prefix: [i for i, p in enumerate(props) if p.startswith(prefix)]
    t = lambda idx: torch.from_numpy(data[:, idx].copy()).to(device)
    sh0 = t(col("f_dc_"))[:, None, :]  # [N,1,3]
    rest = t(col("f_rest_"))
    shN = rest.reshape(n, 3, -1).permute(0, 2, 1)  # [N,K,3]
    return dict(
        means=t([props.index(c) for c in "xyz"]),
        quats=t(col("rot_")),
        scales=torch.exp(t(col("scale_"))),
        opacities=torch.sigmoid(t([props.index("opacity")])[:, 0]),
        colors=torch.cat([sh0, shN], 1),
    )


def main():
    data_dir, factor, ply = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    out_png = sys.argv[4] if len(sys.argv) > 4 else None
    dev = "cuda"
    parser = Parser(data_dir, factor=factor, normalize=True, test_every=8)
    valset = Dataset(parser, split=os.environ.get("SPLIT", "val"))  # SPLIT=train avalia as vistas de treino
    g = load_ply(ply, dev)
    sh_degree = int(np.sqrt(g["colors"].shape[1])) - 1
    psnr = PeakSignalNoiseRatio(data_range=1.0).to(dev)
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(dev)
    lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(dev)
    res, canvases = {"psnr": [], "ssim": [], "lpips": []}, []
    for i in range(len(valset)):
        d = valset[i]
        gt = d["image"].to(dev)[None] / 255.0
        h, w = gt.shape[1:3]
        viewmat = torch.linalg.inv(d["camtoworld"].to(dev))[None]
        img, _, _ = rasterization(
            g["means"], g["quats"], g["scales"], g["opacities"], g["colors"],
            viewmat, d["K"].to(dev)[None], w, h, sh_degree=sh_degree, packed=True,
        )
        img = img.clamp(0, 1)
        a, b = img.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2)
        res["psnr"].append(psnr(a, b).item())
        res["ssim"].append(ssim(a, b).item())
        res["lpips"].append(lpips(a, b).item())
        canvases.append(torch.cat([gt, img], 2)[0].cpu().numpy())
    out = {k: float(np.mean(v)) for k, v in res.items()}
    out["num_GS"] = int(g["means"].shape[0])
    out["val_images"] = len(valset)
    print(json.dumps(out))
    if out_png:
        Image.fromarray((np.concatenate(canvases, 0) * 255).astype(np.uint8)).save(out_png)


if __name__ == "__main__":
    main()
