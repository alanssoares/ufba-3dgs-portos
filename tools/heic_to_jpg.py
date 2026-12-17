"""Converte fotos HEIC (iPhone) em JPG para o COLMAP.

Uso: python tools/heic_to_jpg.py <pasta_heic> <pasta_saida> [fator]

Aplica a rotação do EXIF e reduz a resolução por um fator inteiro (padrão 2).
Requer pillow-heif (`uv pip install pillow-heif`).
"""
import sys
from pathlib import Path

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    factor = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in (".heic", ".heif"))
    for p in files:
        src_im = Image.open(p)
        exif = src_im.getexif()
        exif.get_ifd(0x8769)  # carrega o sub-IFD Exif (distância focal) para manter no JPG
        exif[0x0112] = 1  # a rotação já é aplicada nos pixels
        im = ImageOps.exif_transpose(src_im).convert("RGB")
        if factor > 1:
            im = im.reduce(factor)
        out = dst / (p.stem + ".jpg")
        im.save(out, quality=95, exif=exif.tobytes())
        print(f"{p.name} -> {out.name} {im.size}")


if __name__ == "__main__":
    main()
