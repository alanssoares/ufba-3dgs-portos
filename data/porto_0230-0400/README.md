# Dataset: porto_ufba.mp4, trecho 2:30–4:00

- Fonte: `porto_ufba.mp4` (1920x1080, 59,94 fps, 9:14 de duração)
- Amostragem: 2 fps → 180 frames extraídos, JPEG qualidade 2
- `input/`: 174 frames usados (frame_0001 a frame_0174, de 2:30 a ~3:57)
- `excluded_after_cut/`: frames 0175–0180, depois de um corte de cena em ~3:57,2 (outra tomada, com o navio em outra posição)

A pasta `input/` segue o layout esperado pelo `convert.py` do gaussian-splatting (COLMAP).

Comando usado:

```
ffmpeg -ss 00:02:30 -i porto_ufba.mp4 -t 90 -vf "fps=2" -q:v 2 data/porto_0230-0400/input/frame_%04d.jpg
```
