# Porto UFBA · 3D Gaussian Splatting

Este repositório reconstrói em 3D um porto de contêineres a partir de um vídeo de drone (`porto_ufba.mp4`), usando **3D Gaussian Splatting (3DGS)**. O resultado pode ser explorado no navegador, numa página HTML.

## O que é 3D Gaussian Splatting

O 3DGS ([Kerbl et al., SIGGRAPH 2023](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)) representa uma cena como milhões de gaussianas 3D. Cada gaussiana é uma "bolha" elipsoidal com posição, forma, opacidade e cor. A cor depende do ângulo de visão e é codificada por harmônicos esféricos.

O treinamento parte de fotos com poses de câmera conhecidas e de uma nuvem de pontos inicial, ambas vindas do COLMAP. A cada passo, as gaussianas são projetadas ("splatted") em cada vista por um rasterizador diferenciável e comparadas com a foto real. Depois disso, os parâmetros são ajustados por gradiente. Durante o processo, gaussianas são clonadas, divididas ou podadas para cobrir melhor a cena (*densificação adaptativa*).

Diferente do NeRF, que consulta uma rede neural por raio, o 3DGS renderiza por rasterização. Por isso, ele roda em tempo real, inclusive no navegador.

## Por que o gsplat

O [gsplat](https://github.com/nerfstudio-project/gsplat) é a biblioteca de 3DGS do projeto Nerfstudio. Ele foi usado no lugar da implementação original do INRIA por quatro motivos:

- **Memória:** a GPU desta máquina tem só 4 GB. O gsplat usa bem menos VRAM que a implementação original, sobretudo no modo `--packed`. Este treino usou cerca de 1,3 GB.
- **Instalação no Windows:** há *wheels* pré-compiladas para Windows (torch 2.4 + CUDA 12.4). Assim, não foi preciso compilar extensões CUDA.
- **Velocidade:** os kernels CUDA são otimizados e o treino é mais rápido que o original, com qualidade equivalente.
- **Recursos extras:** o gsplat traz estratégias de densificação (Default/MCMC), compressão, *anti-aliasing* e exportação direta para `.ply`.

## O que foi feito

1. **Recorte do vídeo e extração de frames.** O trecho de 2:30 a 4:00 foi amostrado a **2 fps** com ffmpeg. O vídeo de origem é 1080p a 59,94 fps, então frames vizinhos são quase idênticos. A 2 fps, sai cerca de 1 imagem a cada 0,5 s, o que mantém boa sobreposição entre vistas com um total de imagens típico para 3DGS (150 a 300). Havia um corte de cena em 3:57,2, então os 6 frames seguintes foram separados em `excluded_after_cut/`. Ficaram **174 frames** em `data/porto_0230-0400/input/`.
2. **Estrutura a partir do movimento (COLMAP 4.2.1).** O COLMAP extraiu features SIFT, fez o *matching* sequencial (próprio para vídeo) e rodou o *mapper* incremental. Todos os **174/174 frames** foram registrados, com **78 mil pontos 3D** e erro médio de reprojeção de **0,67 px**. No fim, as imagens foram corrigidas da distorção da lente (modelo PINHOLE).
3. **Treino com gsplat.** Foram **30.000 passos** em **1/4 da resolução** (474×265), com estratégia Default e SH de grau 3. Uma em cada 8 imagens (22 vistas) ficou de fora para validação. O treino levou cerca de 60 min e chegou a 2,0 GB de VRAM no pico.

   | Passo | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Gaussianas |
   |---|---|---|---|---|
   | 7.000 | 29,23 | 0,915 | 0,091 | 845 mil |
   | 30.000 | **30,76** | **0,931** | **0,056** | 1,23 milhão |
4. **Visualização web.** A página `viewer/index.html` usa [Spark](https://sparkjs.dev) (renderizador de splats para three.js) e carrega o `.ply` treinado. Ela começa na pose de câmera do primeiro frame do drone e permite navegar livremente ou percorrer as 174 vistas originais.

   ![Visualizador web com o modelo final](docs/viewer_preview.jpg)

### Limitações conhecidas

- O navio e os rebocadores **se movem** durante a atracação, mas o 3DGS assume cena estática. Por isso, eles podem aparecer borrados ou com "fantasmas". O cais e o pátio de contêineres saem nítidos.
- O céu e as regiões distantes geram *floaters*, gaussianas soltas no ar, um efeito comum em cenas abertas.
- Há uma marca d'água "LS" no canto inferior direito do vídeo, e ela pode aparecer como artefato.
- O treino em 1/4 da resolução foi uma escolha para caber na GPU de 4 GB. Com mais VRAM, dá para treinar em 1/2 ou em resolução cheia.

## Segunda cena: contêiner (`container.mp4`)

O mesmo pipeline foi aplicado a `container.mp4`, um vídeo de celular (848×478, 30 fps, 52 s) feito andando em volta de uma loja em contêiner verde.

1. **Frames.** O H.264 desse vídeo traz metadados de cor "reservados" e os filtros do ffmpeg recusam o arquivo. Antes, ele foi remuxado sem recodificar, só corrigindo esses metadados. Depois, foram extraídos frames a **4 fps** (o vídeo é curto e de baixa resolução), num total de 209. Quatro frames com o dedo na frente da lente foram separados em `data/container/excluded_finger/`, e restaram **205** em `data/container/input/`.

   ```powershell
   ffmpeg -i container.mp4 -an -c:v copy -bsf:v h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1 container_fixed.mp4
   ffmpeg -i container_fixed.mp4 -vf "fps=4" -q:v 2 data/container/input/frame_%04d.jpg
   ```
2. **COLMAP.** Com *matching* sequencial, o modelo se partiu em dois (156 frames). Com `exhaustive_matcher`, o modelo principal passou a ter **169 de 205 frames** (1 a 169), **24 mil pontos 3D** e erro de reprojeção de **0,77 px**. Os frames da parede dos fundos (170 a 209) são uma chapa verde lisa, quase sem textura, e formaram só modelos pequenos e desconectados. Por isso, essa face do contêiner fica de fora ou incompleta.
3. **Treino com gsplat.** Foram 30.000 passos em **resolução cheia** (824×465 depois da correção de distorção), com as mesmas opções do porto. O treino levou cerca de 78 min e usou 2,0 GB de VRAM no pico.

   | Passo | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Gaussianas |
   |---|---|---|---|---|
   | 7.000 | 26,82 | 0,851 | 0,152 | 753 mil |
   | 30.000 | **27,49** | **0,859** | **0,118** | 1,20 milhão |

4. **Visualização.** Abra http://localhost:8765/?scene=container. Os arquivos ficam em `viewer/container/` (`container.ply`, via Git LFS, e `cameras.json`).

   ![Renderizações do modelo do contêiner](docs/container_traj_preview.jpg)

```powershell
$env:PYTHONPATH = "$PWD\tools\shims;$PWD\third_party\gsplat\examples"
cd third_party\gsplat\examples
..\..\..\.venv\Scripts\python.exe simple_trainer.py default --data_dir ..\..\..\data\container --data_factor 1 --result_dir ..\..\..\results\container_f1 --disable_viewer --packed --save_ply
cd ..\..\..
Copy-Item results\container_f1\ply\point_cloud_29999.ply viewer\container\container.ply
.\.venv\Scripts\python.exe tools\export_cameras.py data\container 1 viewer\container\cameras.json
```

## Terceira cena: terminal de contêineres de Gdynia (dataset público)

Para ter um porto filmado com boa qualidade, usei o dataset público **UAV survey images – Gdynia Container Terminal, day light (MP1)**. São 129 fotos de drone de 4000×3000 (DJI Mavic Pro, câmera FC220), tiradas num voo em grade com a câmera apontada para baixo, a cerca de 58 m de altura.

> Burdziakowski, P. *UAV survey images and orthophotomap – Gdynia Container Terminal (day light, MP1)*. Gdańsk University of Technology, Most Wiedzy. DOI [10.34808/1761-3531](https://doi.org/10.34808/1761-3531). Licença **CC BY-NC** (uso não comercial, com atribuição).

O zip (1,2 GB) traz as 129 fotos e um `GCP.zip` com os pontos de controle em solo (`GCP.csv`, `gdynia.txt`, `rtkgdynia.txt`, `gdynia.dxf` e fotos dos alvos). Os pontos de controle não foram usados. O dataset fica fora do git (`data/gdynia_mp1/` está no `.gitignore`). Para baixar:

```powershell
curl.exe -L -o data\gdynia_mp1\gdynia_mp1_day.zip "https://mostwiedzy.pl/en/open-research-data/uav-survey-images-orthophotomap-gdynia-container-terminal-day-light-mp1,12090901531253654-0/download"
# extraia as fotos DJI_*.JPG para data\gdynia_mp1\input\
```

1. **COLMAP.** Usei câmera única (OPENCV) e *matching* exaustivo, tudo em CPU. Com 12 threads em resolução cheia, a extração de features travava (segfault), então ela rodou com 4 threads e imagens limitadas a 2000 px. Todas as **129/129 fotos** foram registradas, com **143 mil pontos 3D** e erro médio de reprojeção de **0,97 px**. O processo levou cerca de 2 h, das quais 1h34 só no *matching*.
2. **Treino com gsplat.** Treinei em **1/4 da resolução** (988×741 depois da correção de distorção). Com a estratégia Default, a cena passou de 2,7 milhões de gaussianas no passo 2.900 e estourou os 4 GB de VRAM. Por isso, troquei para a estratégia **MCMC** com teto de **1,5 milhão de gaussianas**. O treino de 30.000 passos levou **1h33** e chegou a **2,05 GB** de VRAM no pico.

   | Passo | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Gaussianas |
   |---|---|---|---|---|
   | 7.000 | 21,29 | 0,640 | 0,533 | 1,5 milhão |
   | 30.000 | **24,69** | **0,813** | **0,201** | 1,5 milhão |

   As métricas são menores que as do porto porque o voo é só de cima, com pouca sobreposição entre faixas. Além disso, a cena tem muita vegetação fina (árvores sem folhas), e nas bordas da área voada aparecem *floaters*. O pátio, as vias e o cais saem nítidos. Com mais VRAM, dá para aumentar o teto de gaussianas.

   ![Fotos reais e renders das vistas de validação](docs/gdynia_val_preview.jpg)

3. **Visualização.** Abra http://localhost:8765/?scene=gdynia. Os arquivos ficam em `viewer/gdynia/` (`gdynia.ply`, via Git LFS, e `cameras.json`).

```powershell
C:\colmap\COLMAP.bat feature_extractor --database_path data\gdynia_mp1\distorted\database.db --image_path data\gdynia_mp1\input --ImageReader.single_camera 1 --ImageReader.camera_model OPENCV --FeatureExtraction.use_gpu 0 --FeatureExtraction.max_image_size 2000 --FeatureExtraction.num_threads 4
C:\colmap\COLMAP.bat exhaustive_matcher --database_path data\gdynia_mp1\distorted\database.db --FeatureMatching.use_gpu 0
# mapper e image_undistorter como no passo 2 de "Como reproduzir"
.\.venv\Scripts\python.exe tools\downscale_images.py data\gdynia_mp1 4
$env:PYTHONPATH = "$PWD\tools\shims;$PWD\third_party\gsplat\examples"
cd third_party\gsplat\examples
..\..\..\.venv\Scripts\python.exe simple_trainer.py mcmc --strategy.cap-max 1500000 --data_dir ..\..\..\data\gdynia_mp1 --data_factor 4 --result_dir ..\..\..\results\gdynia_f4 --disable_viewer --packed --save_ply
cd ..\..\..
Copy-Item results\gdynia_f4\ply\point_cloud_29999.ply viewer\gdynia\gdynia.ply
.\.venv\Scripts\python.exe tools\export_cameras.py data\gdynia_mp1 4 viewer\gdynia\cameras.json
```

## Quarta e quinta cenas: dino e carro (poucas fotos de celular)

Duas cenas pequenas, fotografadas com iPhone (HEIC) em volta de brinquedos sobre uma mesa azul, para testar o 3DGS com **poucas imagens**. As fotos originais (HEIC) ficam em `Fotos 3DGS/`.

1. **Conversão.** O ffmpeg não monta a grade de *tiles* do HEIC, então `tools/heic_to_jpg.py` (com `pillow-heif`) converte as fotos para JPG em metade da resolução, aplica a rotação do EXIF e mantém a distância focal no EXIF.

   ```powershell
   uv pip install --python .venv\Scripts\python.exe pillow-heif
   .\.venv\Scripts\python.exe tools\heic_to_jpg.py "Fotos 3DGS\dino" data\dino\input 2
   .\.venv\Scripts\python.exe tools\heic_to_jpg.py "Fotos 3DGS\carro" data\carro\input 2
   ```
2. **COLMAP** (OPENCV, câmera única, *matching* exaustivo em CPU, como no Gdynia).
   - **Dino:** 21 fotos (1512×2016). Todas as **21/21** foram registradas, com **5,9 mil pontos 3D** e erro de reprojeção de **0,50 px**.
   - **Carro:** 9 fotos (2142×2856), tiradas a cerca de 45° uma da outra. O salto entre vistas é grande demais e só **4 de 9** registraram, com **65 pontos 3D**, mesmo afrouxando o *mapper* (`--Mapper.init_min_num_inliers 30 --Mapper.abs_pose_min_num_inliers 12 --Mapper.abs_pose_min_inlier_ratio 0.1 --Mapper.init_min_tri_angle 4`).
3. **Dino com gsplat.** Foram 30.000 passos em 1/2 da resolução (756×1012), com estratégia Default. A cada 8 fotos, uma ficou para validação (3 vistas). O treino levou **67 min** e usou cerca de 1 GB de VRAM.

   | Passo | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Gaussianas |
   |---|---|---|---|---|
   | 7.000 | **20,61** | **0,839** | **0,349** | 569 mil |
   | 30.000 | 18,34 | 0,794 | 0,438 | 678 mil |

   Com só 18 vistas de treino, o modelo **piora** depois do passo 7.000: ele passa a decorar as fotos de treino (*overfitting*) e as vistas de validação degradam. Numa das 3 vistas de validação, a câmera fica atrás de gaussianas da parede e o render sai branco. O dinossauro e a mesa saem nítidos, e as paredes e os móveis ao redor ficam borrados. Para poucas fotos, vale treinar menos passos (`--steps_scaler 0.25` a `0.33`).

   ![Fotos reais e renders das vistas de validação do dino](docs/dino_val_preview.jpg)

4. **Carro no Google Colab.** O carro foi treinado no Colab Pro com o notebook [`colab/treino_carro_colab.ipynb`](colab/treino_carro_colab.ipynb), em 1/2 da resolução, com `--steps_scaler 0.33` (~10 mil passos) e só **3 vistas de treino**. O resultado é ruim: as vistas de treino ficam nítidas, mas fora delas a cena vira borrões e *floaters*. Com 3 ou 4 vistas a ~45°, o 3DGS com COLMAP não tem informação suficiente. Para melhorar, o caminho é tirar mais fotos (30 a 40, a cada 10° a 15°) ou usar métodos para poucas vistas, como o InstantSplat (MASt3R) ou o FSGS.

   O notebook lê `colab/carro_colab.zip` (gerado a partir de `data/carro/images`, `images_2` e `sparse/0`) a partir do Google Drive. No Colab, foram necessárias três correções: criar `examples/datasets/__init__.py` (o pacote `datasets` do Hugging Face sobrepunha a pasta local), trocar o `fused-ssim` pelo shim em PyTorch e corrigir `np.uint64(-1)` no pycolmap para o NumPy 2. Com só 3 vistas de treino, também é preciso usar `--disable_video`, porque a trajetória do vídeo interpola as câmeras com spline cúbica.

5. **Visualização.** Abra http://localhost:8765/?scene=dino e http://localhost:8765/?scene=carro. Os arquivos ficam em `viewer/dino/` (`dino.ply` e `cameras.json`) e `viewer/carro/` (`carro_colab.ply` e `cameras.json`). Os `.ply` estão no Git LFS.

```powershell
$env:PYTHONPATH = "$PWD\tools\shims;$PWD\third_party\gsplat\examples"
cd third_party\gsplat\examples
..\..\..\.venv\Scripts\python.exe simple_trainer.py default --data_dir ..\..\..\data\dino --data_factor 2 --result_dir ..\..\..\results\dino_f2 --disable_viewer --packed --save_ply --save_steps 30000 --ply_steps 30000
cd ..\..\..
Copy-Item results\dino_f2\ply\point_cloud_29999.ply viewer\dino\dino.ply
.\.venv\Scripts\python.exe tools\export_cameras.py data\dino 2 viewer\dino\cameras.json
.\.venv\Scripts\python.exe tools\export_cameras.py data\carro 2 viewer\carro\cameras.json
```

## Análise crítica

O documento [`docs/analise_critica.md`](docs/analise_critica.md) discute o que as métricas medem em cada cena, a memorização nas cenas com poucas fotos (dino e carro), as fragilidades do processo e recomendações. Para avaliar um `.ply` treinado em outra máquina, use `tools/eval_ply.py` (mesmo split e métricas do `simple_trainer`; `SPLIT=train` avalia as vistas de treino).

## Modelos (.ply) e Git LFS

Os `.ply` do `viewer/` (de 39 MB a 354 MB) estão no repositório via **Git LFS**, porque passam do limite de 100 MB por arquivo do GitHub. Para baixá-los depois de clonar, rode `git lfs install` e `git lfs pull`.

## Máquina utilizada

| Componente | Especificação |
|---|---|
| CPU | Intel Core i5-12450H (12ª geração) |
| RAM | 16 GB |
| GPU | NVIDIA GeForce RTX 2050, 4 GB VRAM (driver 566.36, CUDA 12.7) |
| SO | Windows 11 Home |
| Software | ffmpeg, COLMAP 4.2.1, Python 3.10, PyTorch 2.4.1+cu124, gsplat 1.5.3, Spark 2.4 + three.js r180 |

Tempos aproximados: COLMAP em CPU levou cerca de 18 min (extração, matching e mapper), e o treino de 30k passos com gsplat levou cerca de 60 min.

## Estrutura do repositório

```
data/porto_0230-0400/
  input/               174 frames extraídos (entrada do COLMAP)
  excluded_after_cut/  frames depois do corte de cena (não usados)
  images/, images_4/   imagens sem distorção, em resolução cheia e em 1/4  (gerado, fora do git)
  sparse/0/            modelo COLMAP                                         (gerado, fora do git)
tools/
  shims/fused_ssim.py         SSIM em PyTorch puro (substitui a extensão CUDA fused-ssim)
  patch_pycolmap_windows.py   corrige a leitura dos .bin do COLMAP no Windows
  downscale_images.py         gera images_<fator>/ para o treino
  export_cameras.py           exporta as poses das câmeras para o visualizador
  heic_to_jpg.py              converte fotos HEIC do iPhone em JPG
  eval_ply.py                 avalia um .ply nas vistas de validação
colab/
  treino_carro_colab.ipynb    treino do carro no Google Colab
viewer/
  index.html           visualizador web (Spark + three.js)
  cameras.json         poses das 174 vistas do drone
  porto.ply            modelo treinado (Git LFS)
results/porto_f4/      checkpoints, .ply, métricas e log de treino (fora do git)
```

## Como reproduzir (Windows)

### 1. Frames

```powershell
ffmpeg -ss 00:02:30 -i porto_ufba.mp4 -t 90 -vf "fps=2" -q:v 2 data/porto_0230-0400/input/frame_%04d.jpg
```

### 2. COLMAP

O COLMAP fica instalado em `C:\colmap`. Ele roda em CPU porque o binário CUDA 4.2.1 trava com o driver 566. Com um driver mais novo, use `use_gpu 1`.

```powershell
$d = "data\porto_0230-0400"
C:\colmap\COLMAP.bat feature_extractor --database_path $d\distorted\database.db --image_path $d\input --ImageReader.single_camera 1 --ImageReader.camera_model OPENCV --FeatureExtraction.use_gpu 0
C:\colmap\COLMAP.bat sequential_matcher --database_path $d\distorted\database.db --SequentialMatching.overlap 15 --FeatureMatching.use_gpu 0
C:\colmap\COLMAP.bat mapper --database_path $d\distorted\database.db --image_path $d\input --output_path $d\distorted\sparse
C:\colmap\COLMAP.bat image_undistorter --image_path $d\input --input_path $d\distorted\sparse\0 --output_path $d --output_type COLMAP
# depois mova os .bin de $d\sparse para $d\sparse\0
```

### 3. Ambiente Python

```powershell
uv venv .venv --python 3.10
$env:VIRTUAL_ENV = (Resolve-Path .venv).Path
uv pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
uv pip install gsplat==1.5.3 --find-links https://docs.gsplat.studio/whl/gsplat/
uv pip install packaging "setuptools<70"
git clone --depth 1 --branch v1.5.3 https://github.com/nerfstudio-project/gsplat.git third_party\gsplat
# instale third_party\gsplat\examples\requirements.txt, exceto fused-ssim e fused-bilagrid
.\.venv\Scripts\python.exe tools\patch_pycolmap_windows.py
.\.venv\Scripts\python.exe tools\downscale_images.py data\porto_0230-0400 4
```

A extensão `fused-ssim` exigiria um nvcc 12.x, e esta máquina tem CUDA 13.3. Por isso, `tools/shims/fused_ssim.py` faz o mesmo cálculo em PyTorch puro.

### 4. Treino

```powershell
$env:PYTHONPATH = "$PWD\tools\shims;$PWD\third_party\gsplat\examples"
cd third_party\gsplat\examples
..\..\..\.venv\Scripts\python.exe simple_trainer.py default --data_dir ..\..\..\data\porto_0230-0400 --data_factor 4 --result_dir ..\..\..\results\porto_f4 --disable_viewer --packed --save_ply
```

### 5. Visualizador web

```powershell
Copy-Item results\porto_f4\ply\point_cloud_29999.ply viewer\porto.ply
$env:PYTHONPATH = "$PWD\third_party\gsplat\examples"; .\.venv\Scripts\python.exe tools\export_cameras.py data\porto_0230-0400 4 viewer\cameras.json
.\.venv\Scripts\python.exe -m http.server 8765 --directory viewer
```

Abra http://localhost:8765. Os controles são estes:

- O menu **Modelo** troca a cena (porto, contêiner, Gdynia, dino, carro). Também dá para abrir direto com `?scene=container`, `?scene=gdynia`, `?scene=dino` ou `?scene=carro`, e `?url=outro.ply` troca só o arquivo de splats.
- O menu **Controle** escolhe entre dois modos:
  - **Órbita** (padrão no contêiner, no dino e no carro): arrastar gira em volta do objeto, com o eixo vertical da cena, então arrastar na horizontal dá a volta nele. O botão direito (ou Shift+arrastar) desloca, a roda dá zoom na direção do cursor e o duplo clique escolhe um novo centro de órbita. "Girar sozinho" liga a rotação automática.
  - **Voo** (padrão no porto e no Gdynia): arrastar olha em volta, WASD move, Q/E faz rolagem e Shift acelera. Nas cenas de drone, girar em volta de um ponto leva a câmera para regiões que o voo não cobriu, cheias de *floaters*.
- ◀ ▶ percorrem as vistas originais (fotos ou frames).
- O centro de órbita é o ponto mais próximo dos eixos ópticos de todas as câmeras, ou seja, o objeto fotografado. O "para cima" vem da média das câmeras, porque a normalização do gsplat pode inverter o eixo vertical. `tools/export_cameras.py` também exporta a profundidade mediana dos pontos COLMAP de cada foto, usada como distância de órbita nas cenas de voo.

