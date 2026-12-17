# Análise crítica dos resultados de 3DGS

Este documento avalia as cinco reconstruções do repositório: porto, contêiner, Gdynia, dino e carro. Todas usam o mesmo pipeline (COLMAP + gsplat 1.5.3, estratégia Default ou MCMC) numa RTX 2050 de 4 GB, exceto o carro, treinado no Google Colab. O objetivo é entender o que as métricas dizem e o que elas escondem, e o que muda quando há poucas fotos.

## 1. Resumo

| Cena | Fonte | Imagens registradas | Resolução de treino | Passos | Gaussianas | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Tempo |
|---|---|---|---|---|---|---|---|---|---|
| Porto | vídeo de drone, 2 fps | 174/174 | 474×265 (1/4) | 30k | 1,23 mi | **30,76** | **0,931** | **0,056** | 60 min |
| Contêiner | vídeo de celular, 4 fps | 169/205 | 824×465 (cheia) | 30k | 1,20 mi | 27,49 | 0,859 | 0,118 | 78 min |
| Gdynia | 129 fotos de drone (nadir) | 129/129 | 988×741 (1/4) | 30k (MCMC) | 1,50 mi (teto) | 24,69 | 0,813 | 0,201 | 93 min |
| Dino | 21 fotos de celular | 21/21 | 756×1012 (1/2) | 30k | 678 mil | 18,34 | 0,794 | 0,438 | 67 min |
| Dino (passo 7k) | idem | idem | idem | 7k | 569 mil | 20,61 | 0,839 | 0,349 | ~16 min |
| Carro | 9 fotos de celular | **4/9** | 992×1305 (1/2) | ~10k (Colab) | 164 mil | **7,82** | 0,643 | **0,826** | Colab |

As métricas são das vistas de validação, uma a cada 8 imagens, que ficam fora do treino. As do carro foram medidas a partir do `.ply` do Colab com `tools/eval_ply.py`, que reproduz o split e as métricas do `simple_trainer`. O script foi conferido no dino e dá os mesmos 18,34 dB do treino.

## 2. O que as métricas não dizem

**PSNR não é comparável entre cenas.** O conjunto de validação muda de uma cena para outra, e isso pesa mais que a qualidade do modelo:

- **Porto (30,8 dB):** os frames de validação vêm de um vídeo amostrado a 2 fps, e cada um fica a meio segundo dos vizinhos de treino. A tarefa é quase *interpolar* entre vistas muito parecidas. O número alto mede isso, não a qualidade da cena vista de um ângulo novo. Os *floaters* no céu e os navios borrados (objetos que se movem) quase não pesam na média.
- **Contêiner (27,5 dB):** a situação é parecida (vídeo a 4 fps), só que de perto e com câmera na mão, o que traz desfoque de movimento. Além disso, a parede de trás nunca entrou no modelo.
- **Gdynia (24,7 dB):** é a validação mais honesta das três grandes. As fotos de um voo em grade têm pouca sobreposição lateral, e a foto de validação é de fato uma vista nova. A vegetação fina (árvores sem folhas) é o pior caso para o 3DGS.
- **Dino e carro:** com 3 vistas de validação no dino e **1** no carro, a variância é enorme. Uma única vista ruim derruba a média. É o que acontece no dino, onde uma das três câmeras de validação fica atrás das gaussianas da parede e o render sai branco.

**Falta uma métrica geométrica.** PSNR, SSIM e LPIPS medem só a aparência nas poses das fotos. Uma cena com geometria errada mas cores certas nessas poses tira nota alta. Nenhuma das cenas tem referência 3D (o Gdynia tem pontos de controle em solo, que não foram usados). Com eles, daria para medir o erro de posição em metros.

## 3. Poucas imagens: dino e carro

A comparação entre as vistas de treino e as de validação mostra o problema de forma direta:

| Cena | Vistas de treino | PSNR no treino | PSNR na validação | Diferença |
|---|---|---|---|---|
| Dino | 18 | 40,8 dB | 18,3 dB | 22,5 dB |
| Carro | 3 | 40,0 dB | 7,8 dB | 32,2 dB |

Nas duas cenas, o modelo reproduz as fotos de treino quase perfeitamente (40 dB), mas falha em qualquer vista nova. Isso é **memorização**: com poucas restrições, o 3DGS encontra uma solução que "pinta" cada foto com gaussianas na frente da câmera, sem acertar a geometria real. O otimizador não sabe que paredes são planas nem que um objeto tem um lado de trás.

**Carro.** O problema começa antes do treino. As 9 fotos foram tiradas a ~45° umas das outras, e o SIFT do COLMAP não acha correspondências suficientes entre vistas tão diferentes. Só 4 fotos foram registradas, com **65 pontos 3D** (o dino teve 5,9 mil), e uma delas foi para validação. Sobraram 3 vistas de treino quase sem nuvem inicial. Na vista de validação, o render é uma névoa de gaussianas esticadas (PSNR 7,8 dB, LPIPS 0,83, praticamente o máximo). No visualizador, o caminhão aparece nítido nas 3 poses de treino e se desfaz assim que a câmera sai delas.

![Carro: foto de validação (esquerda) e render (direita)](carro_val_preview.jpg)

**Dino.** As 21 fotos se registraram bem, e o objeto central sai convincente. Mesmo assim, há dois sinais de que 21 fotos ainda é pouco:

1. **O treino mais longo piorou o modelo.** Do passo 7k para o 30k, o PSNR caiu de 20,6 para 18,3 dB e o LPIPS subiu de 0,35 para 0,44. Os 30 mil passos (o padrão do artigo, pensado para 100 a 300 imagens) servem para refinar detalhes. Com 18 vistas, esses passos extras só ajustam o modelo às fotos de treino. O checkpoint de 7k é objetivamente melhor.
2. **O fundo não é reconstruído.** As paredes e os móveis aparecem em poucas fotos, de ângulos ruins, e viram borrões. O dinossauro, presente em todas as fotos, é a única parte bem restrita.

**Conclusão sobre poucas imagens:** o 3DGS com COLMAP precisa de **sobreposição**, não só de quantidade. Para um objeto, o mínimo prático é algo como 30 a 50 fotos, com ~10° a 15° entre elas e duas alturas de câmera. Abaixo disso, há dois caminhos:

- trocar o COLMAP por estimadores de pose e geometria aprendidos, como o MASt3R/DUSt3R usado no InstantSplat, que provavelmente registraria as 9 fotos do carro;
- usar métodos com regularização para poucas vistas, como FSGS, DNGaussian ou CoR-GS, que acrescentam profundidade monocular ou consistência entre modelos.

Nenhum dos dois foi testado aqui.

## 4. Fragilidades do processo

- **Hiperparâmetros fixos.** Todas as cenas usaram 30 mil passos e o cronograma padrão, sem ajuste. O dino mostra que isso não é neutro. O certo seria escolher o número de passos pela validação (*early stopping*), ou ao menos escalar com `--steps_scaler` pelo número de imagens.
- **Resolução imposta pela GPU.** O porto e o Gdynia foram treinados em 1/4 da resolução, e o Gdynia precisou de um teto de 1,5 milhão de gaussianas (MCMC) para caber em 4 GB. As métricas são de imagens pequenas: em resolução cheia, os números seriam outros e provavelmente menores.
- **Uma única execução por cena.** Não há repetição com sementes diferentes, então não dá para separar a variação real do ruído. Diferenças de 0,5 dB entre configurações não devem ser interpretadas.
- **Substituto do `fused-ssim`.** A perda usa um SSIM em PyTorch puro, equivalente na matemática mas mais lento, o que alonga os treinos. Os tempos da tabela não são representativos do gsplat em Linux.
- **Cenas não estáticas.** No porto, o navio e os rebocadores se movem. O 3DGS assume cena estática, então essas regiões são média de várias posições. Não houve máscara para excluí-las.
- **Ambiente do Colab.** O notebook exigiu três correções (pacote `datasets`, `fused-ssim`, NumPy 2) e roda com versões de PyTorch e CUDA diferentes das do PC. O carro, por isso, não é diretamente comparável às outras cenas em tempo.

## 5. Recomendações

1. **Captura:** para objetos, tirar 30 a 50 fotos em órbita completa, a cada 10° a 15°, com duas alturas, foco travado e sem desfoque de movimento. Com vídeo, 2 a 4 fps com movimento lento.
2. **Treino:** escalar os passos pelo número de imagens e avaliar em vários checkpoints. Para menos de ~50 imagens, começar por `--steps_scaler 0.25`.
3. **Validação:** usar mais vistas de validação e vistas mais distantes das de treino (por exemplo, um trecho separado da trajetória, em vez de 1 a cada 8 frames). Registrar o PSNR de treino junto, para medir o *overfitting*.
4. **GPU maior (Colab Pro):** retreinar o porto e o Gdynia em resolução cheia e sem o teto de gaussianas, para saber quanto da qualidade se perdeu pela limitação de 4 GB.
5. **Poucas fotos:** se o objetivo for reconstruir com poucas imagens, testar o InstantSplat ou o FSGS no carro e no dino e comparar com os números deste documento.
