# learn-yolo — Segmentação de Instâncias de Postes com YOLO11s-seg

Projeto prático de aprendizado ponta a ponta para **treinamento, validação, exportação e pós-processamento** de um modelo **YOLO11s-seg** (Ultralytics) voltado à **segmentação de instâncias de postes de energia elétrica**, executado localmente em **Apple Silicon (M4)** com aceleração via **MPS** e gerenciamento de ambiente com **`uv`**.

## Por que Segmentação de Instâncias (`yolo11s-seg`)?

- **Detecção (*Bounding Box*) vs. Segmentação (`-seg`):** postes de energia são estruturas altas, finas e frequentemente inclinadas pela perspectiva. Uma *bounding box* retangular captura muito fundo (céu, árvores, fios), enquanto a segmentação de instâncias gera uma **máscara pixel a pixel e um polígono** para cada poste individualmente — permitindo medir área real, isolar a silhueta e calcular inclinação.
- **Por que a variante `s` (*small*) no MacBook M4 (24 GB):** oferece o melhor equilíbrio entre precisão em contornos estreitos (~10M de parâmetros) e uso confortável da memória unificada do M4 durante treinos `-seg`.

## Stack e Ambiente

- **Hardware / SO:** MacBook Apple Silicon M4 (24 GB RAM, macOS), execução estritamente em *user-space*
- **Python & Pacotes:** Python `3.12` gerenciado exclusivamente com [`uv`](https://docs.astral.sh/uv/)
- **Aceleração:** PyTorch `device="mps"` com `PYTORCH_ENABLE_MPS_FALLBACK=1`
- **Principais bibliotecas:** `ultralytics`, `opencv-python`, `pillow`, `pyyaml`, `matplotlib`, `onnx`, `onnxruntime`, `onnxslim`, `coremltools`, `numpy<=2.3.5`

## Estrutura do Projeto

```text
learn-yolo/
├── .env.example                 # Template de variáveis de ambiente (copie para .env)
├── .python-version              # Versão fixada do Python (3.12)
├── pyproject.toml               # Dependências e metadados gerenciados pelo uv
├── uv.lock                      # Lockfile reprodutível
├── datasets/
│   └── postes/
│       ├── data.example.yaml    # Template de caminhos e classes (copie para data.yaml)
│       ├── images/{train,val}/  # Imagens do dataset (ignoradas no Git)
│       └── labels/{train,val}/  # Polígonos YOLO normalizados .txt (ignorados no Git)
├── raw_images/                  # Fotos originais intactas (ignoradas no Git)
├── scripts/
│   ├── check_mps.py             # Verifica Python, PyTorch, Ultralytics e GPU MPS
│   ├── train.py                 # Treinamento do yolo11s-seg no M4
│   ├── validate_and_export.py   # Validação do best.pt e exportação ONNX + CoreML
│   └── predict.py               # Inferência (conf/iou/retina_masks) e extração de áreas/polígonos
├── runs/                        # Logs, gráficos e pesos .pt/.onnx/.mlpackage (ignorado no Git)
├── outputs/                     # Imagens renderizadas da inferência (ignorado no Git)
└── docs/
    ├── jornada-e-arquitetura.md # Passo a passo detalhado das 7 etapas e conceitos
    ├── erros-e-correcoes.md     # Registro dos problemas reais encontrados e soluções
    └── rodando-no-linux-fedora.md # Guia para Linux / Fedora 45 (AMD Ryzen 5 5625U + Vega 7)
```

## Como Reproduzir

### 1. Configurar ambiente e variáveis
```zsh
cp .env.example .env
uv sync
uv run --env-file .env python scripts/check_mps.py
```

### 2. Preparar o dataset
1. Coloque suas imagens anotadas em formato **YOLO Segmentation** (polígonos normalizados) em `datasets/postes/images/{train,val}` e `datasets/postes/labels/{train,val}`.
   - Caso exporte pelo Roboflow, certifique-se de ativar o pré-processamento **Auto-Orient**.
2. Copie o template do dataset e ajuste o campo `path:` com o caminho absoluto da pasta `datasets/postes` na sua máquina:
   ```zsh
   cp datasets/postes/data.example.yaml datasets/postes/data.yaml
   ```

### 3. Treinar o modelo
```zsh
uv run --env-file .env python scripts/train.py
```

### 4. Validar e exportar (`ONNX` e `CoreML`)
```zsh
uv run --env-file .env python scripts/validate_and_export.py
```

### 5. Rodar inferência e pós-processamento
```zsh
uv run --env-file .env python scripts/predict.py
```

> **Usando Linux / Fedora (ex.: AMD Ryzen 5 5625U com Radeon Vega 7)?** Veja o guia dedicado em [Rodando no Linux / Fedora](docs/rodando-no-linux-fedora.md) para rodar em CPU com `device` automático, `workers=4`, inferência rápida via `best.onnx` e adaptação da exportação CoreML.

## Evolução dos Experimentos

| Experimento | Configuração / Mudança | Box mAP50 | Box mAP50-95 | Mask mAP50 | Mask mAP50-95 | Observação |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`postes_v1`** | `imgsz=640`, `batch=8`, `nbs=64`, `amp=True`, `patience=20` (19 fotos) | `0.0330` | `0.0069` | `0.0000` | `0.0000` | Parou na época 21; `val/seg_loss` explodiu para `3.76e+06` (`amp` no MPS + poucas atualizações de peso) |
| **`postes_v2`** | `amp=False`, `nbs=8`, `epochs=80`, `patience=40` (19 fotos) | `0.1020` | `0.0601` | `0.0013` | `0.0003` | Treino estável, mas validação visual revelou fotos deitadas com polígonos em pé (bug de EXIF) |
| **`postes_v3`** | Reexportação com **Auto-Orient** + *data augmentation* no `train` (~100 fotos; 5 originais no `val`) | **`0.1818`** | **`0.0972`** | **`0.1436`** | **`0.0861`** | Salto de **+100×** em `Mask mAP50` e **+260×** em `Mask mAP50-95`; exportado com sucesso para `ONNX` e `CoreML` |

## Documentação Detalhada

- [Jornada, Arquitetura e Conceitos](docs/jornada-e-arquitetura.md) — resumo das 7 etapas, parâmetros para Apple Silicon, leitura de gráficos e manipulação de `results[0].masks`.
- [Erros Encontrados e Correções](docs/erros-e-correcoes.md) — diagnóstico completo de cada erro real ocorrido durante o projeto (caminhos, MPS/AMP, NumPy/CoreML, EXIF e falsos positivos).
- [Rodando no Linux (Fedora 45 + Ryzen 5 5625U)](docs/rodando-no-linux-fedora.md) — adaptações para CPU x86_64, ONNX Runtime, `workers=4` e restrição de CoreML no Linux.
