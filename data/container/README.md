# Dataset: container.mp4, vídeo inteiro

- Fonte: `container.mp4` (848x478, 30 fps, 52 s), feito com celular andando em volta de uma loja em contêiner
- Amostragem: 4 fps → 209 frames extraídos, JPEG qualidade 2
- `input/`: 205 frames usados
- `excluded_finger/`: frames 0194–0197, com o dedo na frente da lente
- No COLMAP (matching exaustivo), só os frames 0001–0169 entraram no modelo principal. A parede dos fundos, uma chapa lisa, não se conectou ao resto.

O H.264 traz metadados de cor "reservados", então foi preciso corrigi-los antes de extrair:

```
ffmpeg -i container.mp4 -an -c:v copy -bsf:v h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1 container_fixed.mp4
ffmpeg -i container_fixed.mp4 -vf "fps=4" -q:v 2 data/container/input/frame_%04d.jpg
```
