# Rodando no Linux (Fedora 45 + AMD Ryzen 5 5625U / Radeon Vega 7)

Guia prático para clonar e executar o `learn-yolo` em máquinas Linux x86_64 sem GPU NVIDIA — em especial no **Fedora 45 com AMD Ryzen 5 5625U (6 núcleos / 12 threads Zen 3) e GPU integrada Radeon Vega 7 (`gfx90c`)**.

---

## 1. Sobre a GPU Integrada Radeon Vega 7 (`gfx90c`)

- **`mps`** é exclusivo de chips Apple Silicon (macOS) e **`cuda`** é exclusivo de GPUs NVIDIA.
- **ROCm (AMD):** a iGPU Vega 7 (`gfx90c`) **não possui suporte oficial do PyTorch ROCm**. Forçar `HSA_OVERRIDE_GFX_VERSION` em GPUs Vega integradas no Linux costuma provocar instabilidade ou travamentos de driver durante treinos `-seg`.
- **Estratégia recomendada nesse hardware (CPU Zen 3):**
  - **Inferência (`predict.py`):** roda muito bem na CPU — principalmente carregando o modelo exportado **`best.onnx`** (o ONNX Runtime usa instruções AVX2 do Ryzen e costuma ser **2× a 4× mais rápido** que o `.pt` na CPU).
  - **Treinamento (`train.py`):** funciona normalmente em `device="cpu"`, porém é significativamente mais lento que no MacBook M4 (~5× a 15× por época). Um fluxo muito produtivo é **treinar no M4** e copiar o `best.pt` / `best.onnx` para rodar **inferência no Fedora** (ou usar `yolo11n-seg.pt` quando quiser treinar direto na CPU).

---

## 2. Instalação e Setup no Fedora 45 com `uv`

```bash
git clone <url-do-repositorio>
cd learn-yolo

# Copie o template do dataset e ajuste o caminho absoluto para o Linux
# Exemplo: path: /home/<seu-usuario>/dev/learn-yolo/datasets/postes
cp datasets/postes/data.example.yaml datasets/postes/data.yaml

# Instala o Python 3.12 (user-space) e todas as dependências do uv.lock
uv sync
```

> **Nota sobre `.env`:** a variável `PYTORCH_ENABLE_MPS_FALLBACK=1` só tem efeito no macOS (MPS). No Fedora você pode rodar `uv run python scripts/...` diretamente, sem precisar da flag `--env-file .env`.

---

## 3. Adaptações nos Scripts para Rodar em CPU (Multiplataforma)

### A) Detecção automática de `device` (`cuda` → `mps` → `cpu`)
Nos scripts `scripts/train.py`, `scripts/validate_and_export.py` e `scripts/predict.py`, troque `device="mps"` por:

```python
import torch

device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
```
Assim o mesmo código funciona automaticamente no **Mac M4 (`mps`)**, no **Fedora (`cpu`)** e em máquinas com **NVIDIA (`cuda`)**.

### B) Treinamento na CPU ([`scripts/train.py`](../scripts/train.py))
- Use `device=device` (que resolverá para `"cpu"` no Fedora).
- Suba **`workers=4`**: diferente do macOS, o Linux usa `fork` no multiprocessamento, que é rápido e aproveita bem os 6 núcleos / 12 threads do Ryzen 5 5625U.
- Se quiser treinos mais rápidos na CPU, considere trocar `"yolo11s-seg.pt"` por **`"yolo11n-seg.pt"`** (variante *nano*).

### C) Validação e Exportação ([`scripts/validate_and_export.py`](../scripts/validate_and_export.py))
- **CoreML** só executa em hardware Apple (macOS/iOS). Proteja a etapa de exportação CoreML para rodar apenas no macOS:

```python
import sys

if sys.platform == "darwin":
    print("\n=== 3. Exportando para CoreML ===")
    coreml_path = model.export(format="coreml", imgsz=640)
    print(f"CoreML salvo em: {coreml_path}")
```

- No Linux, priorize a exportação para **`onnx`** (já configurada) ou **`openvino`** (excelente desempenho em CPUs x86_64).

### D) Inferência acelerada na CPU ([`scripts/predict.py`](../scripts/predict.py))
Para máxima velocidade no Ryzen 5 5625U, carregue diretamente o modelo **ONNX** no lugar do `.pt`:

```python
model = YOLO("runs/segment/postes_v3/weights/best.onnx", task="segment")
```
E passe `device="cpu"` (ou `device=device`) dentro de `model.predict(...)`.

---

## 4. Possíveis Pegadinhas no Fedora e Como Resolver

1. **`coremltools` no `uv sync`:**
   - Caso o `uv sync` apresente erro de compatibilidade ao instalar `coremltools` no Fedora, restrinja a dependência apenas ao macOS no `pyproject.toml`:
     ```toml
     "coremltools>=9.0; sys_platform == 'darwin'",
     ```
     e execute `uv lock && uv sync`.
2. **Tamanho do download do PyTorch no Linux:**
   - O pacote padrão `torch` do PyPI para Linux inclui bibliotecas CUDA (~2–3 GB), mas faz fallback automático para CPU sem nenhum problema.
3. **Erro de `libGL.so.1` ao importar `cv2` (ambientes *headless* / servidor):**
   - No Fedora Desktop o `opencv-python` costuma funcionar direto. Caso rode em terminal/container sem bibliotecas gráficas e ocorra erro de `libGL.so.1`, troque `opencv-python` por `opencv-python-headless` via `uv remove opencv-python && uv add opencv-python-headless`.
