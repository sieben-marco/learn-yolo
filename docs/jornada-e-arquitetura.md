# Jornada, Arquitetura e Conceitos (`learn-yolo`)

Este documento registra tudo o que foi construído nas **7 etapas** do projeto e serve como guia de consulta rápida para futuras iterações.

---

## Resumo das 7 Etapas Executadas

### Etapa 1 — Conceitos Fundamentais
- **Segmentação de instâncias (`yolo11s-seg`):** além da caixa delimitadora (*bounding box*), o modelo prediz uma máscara binária e um polígono para cada poste individual.
- **Como o YOLO11-seg funciona na saída:** para `imgsz=640` e 1 classe (`poste`), o modelo exportado possui duas saídas:
  - `(1, 37, 8400)` → `4` coordenadas de caixa + `1` classe + `32` coeficientes de máscara em `8400` âncoras.
  - `(1, 32, 160, 160)` → `32` mapas de protótipo de máscara em resolução `1/4` (`640 ÷ 4 = 160`).
- **Escolha da variante `s`:** entrega boa capacidade para estruturas finas mantendo rapidez e folga nos 24 GB de memória unificada do M4.

### Etapa 2 — Estrutura de Diretórios
Separamos dados brutos (`raw_images/`), dataset pronto no padrão Ultralytics (`datasets/postes/{images,labels}/{train,val}`), código executável (`scripts/`) e saídas de inferência (`outputs/`).
- A Ultralytics encontra o `.txt` de cada imagem trocando `images` por `labels` e a extensão por `.txt`.
- Optamos inicialmente por `train` + `val` (80%/20%), deixando `test` como opcional para quando o dataset crescer.

### Etapa 3 — Ambiente Isolado com `uv` e MPS
- Python fixado em **3.12** via `uv python pin 3.12` (antes do `uv init`) para garantir compatibilidade com PyTorch, Ultralytics e `coremltools`.
- Dependências gerenciadas exclusivamente em `pyproject.toml` / `uv.lock` / `.venv/` (sem `pip`, sem `conda`, sem `sudo`).
- Variável `PYTORCH_ENABLE_MPS_FALLBACK=1` isolada em `.env` e carregada com `uv run --env-file .env`.
- Script [`scripts/check_mps.py`](../scripts/check_mps.py) validou PyTorch + multiplicação matricial em `mps:0`.

### Etapa 4 — Preparação do Dataset e `data.yaml`
- **Formato de polígono normalizado (`.txt`):** uma linha por poste no padrão:
  ```text
  class_id x1 y1 x2 y2 x3 y3 ... xn yn
  ```
  com coordenadas divididas pela largura e altura da imagem (`0.0` a `1.0`), permanecendo válidas em qualquer `imgsz`.
- **Divisão `train` vs `val`:** *data augmentation* aplicada apenas no `train`; `val` preservado exclusivamente com imagens reais originais para medição honesta.
- **`datasets/postes/data.yaml`:** escrito manualmente com caminho absoluto em `path:` para evitar conflitos com o diretório global da Ultralytics.

### Etapa 5 — Treinamento no Apple M4 ([`scripts/train.py`](../scripts/train.py))
Parâmetros-chave ajustados para o M4 e dataset enxuto:
- **`model = YOLO("yolo11s-seg.pt")`:** *transfer learning* a partir dos pesos COCO (~19,7 MB, baixados automaticamente).
- **`imgsz=640`:** ponto de partida rápido; `1024` é recomendado em etapas futuras para postes finos/distantes (com `batch=4`).
- **`batch=8` e `nbs=8`:** garante atualização de pesos a cada lote (sem acumulação excessiva em datasets pequenos).
- **`amp=False`:** força precisão `float32` no MPS, evitando explosão numérica observada com `fp16`.
- **`workers=0`:** evita overhead de `spawn` do multiprocessamento no macOS em datasets pequenos (subir para `2`–`4` quando houver centenas de fotos).
- **`epochs=80` e `patience=40`:** dá fôlego real para convergência com *early stopping* de segurança.

**Métricas acompanhadas:**
- `box_loss` / `seg_loss`: erros de caixa e máscara no treino/validação (quanto menores, melhor).
- `mAP50(M)`: precisão média da máscara com IoU ≥ 50%.
- `mAP50-95(M)`: média rigorosa de IoU 50% até 95% (mede aderência do contorno fino).
- `best.pt` (melhor época de validação) vs. `last.pt` (última época), ambos salvos com otimizador removido (~20,5 MB).

### Etapa 6 — Validação e Exportação ([`scripts/validate_and_export.py`](../scripts/validate_and_export.py))
- **Gráficos de validação (`runs/segment/val_postes_v3/`):**
  - `confusion_matrix.png`: cruza verdade (`True`) × predição (`Predicted`) para visualizar TP, FP e FN.
  - `MaskPR_curve.png`: equilíbrio *Precision* × *Recall* da máscara conforme o limiar de confiança; a área sob a curva é o `mAP50(M)`.
  - `val_batch0_labels.jpg` vs. `val_batch0_pred.jpg`: inspeção visual essencial (foi ela que revelou o bug de orientação EXIF!).
- **Exportação a partir do `best.pt`:**
  - **ONNX (`best.onnx`, 38,7 MB):** formato aberto e portável para servidores/Linux/Windows/C++/ONNX Runtime.
  - **CoreML (`best.mlpackage`, 38,7 MB):** formato nativo Apple otimizado para Neural Engine e GPU no macOS/iOS.

### Etapa 7 — Pós-processamento e Inferência ([`scripts/predict.py`](../scripts/predict.py))
- **`conf`:** confiança mínima para aceitar um poste (na análise visual, subir de `0.25` para `0.50` eliminou 100% dos falsos positivos em galhos/troncos sem perder acertos).
- **`iou` (NMS):** controla eliminação de detecções duplicadas sobrepostas no mesmo poste (`0.45`).
- **`retina_masks=True`:** devolve máscaras na resolução original da imagem para medições reais.
- **Manipulação de `results[0].masks`:**
  - `masks.data`: tensor binário `(N, H, W)` usado para calcular área real em pixels (`mask.sum()`) e % da imagem.
  - `masks.xy`: polígonos em pixels reais usados com `cv2.contourArea` (e prontos para cálculos geométricos como inclinação).
  - `masks.xyn`: polígonos normalizados `0..1` no formato YOLO (úteis para pré-anotação assistida).

---

## Próximos Passos Recomendados para Evoluir o Modelo

1. **Aumentar diversidade de fotos originais:** coletar 100–300+ imagens reais distintas (especialmente postes parcialmente encobertos por árvores/arbustos e ângulos variados).
2. **Adicionar imagens negativas (*background*):** incluir ~5%–10% de fotos contendo apenas árvores, troncos e placas (com `.txt` vazio) para reduzir falsos positivos.
3. **Treinar em alta resolução (`imgsz=1024`, `batch=4`):** amplia a grade interna de máscara de `160×160` para `256×256` (ou `256×144` em retrato), melhorando drasticamente postes finos e distantes.
4. **Testar inferência com `best.mlpackage` / `best.onnx`:** comparar latência e fidelidade das máscaras em relação ao `.pt`.
