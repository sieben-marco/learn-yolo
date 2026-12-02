# Erros Encontrados e Correções

Durante a construção do projeto, encontramos e diagnosticamos **6 problemas reais** comuns em projetos de Visão Computacional com Ultralytics, Roboflow, `uv` e Apple Silicon (MPS). Este registro documenta o sintoma, a causa raiz e a solução de cada um.

---

## 1. Caminho do Dataset (`data.yaml` do Roboflow + `settings.json` global + typo)

- **Sintoma:**
  - O `data.yaml` exportado pelo Roboflow continha caminhos relativos quebrados (`../train/images`) e referenciava `test: ../test/images` (pasta inexistente).
  - Ao rodar o treino, ocorreu `FileNotFoundError: missing path '/User/<seu-usuario>/dev/learn-yolo/datasets/postes/images/val'`, e a Ultralytics informou que seu `datasets_dir` global apontava para outro projeto (`/Users/<seu-usuario>/dev/<outro-projeto>/datasets`).
- **Causa raiz:**
  1. A Ultralytics armazena um `datasets_dir` global em `~/Library/Application Support/Ultralytics/settings.json` baseado na primeira pasta onde foi importada; caminhos relativos em `path:` são resolvidos a partir dele.
  2. Havia um erro de digitação (`/User/` sem o `s`) no `data.yaml`.
- **Correção:**
  - Escrevemos nosso próprio `datasets/postes/data.yaml` sem a chave `test:` e com o **caminho absoluto** correto:
    ```yaml
    path: /Users/<seu-usuario>/dev/learn-yolo/datasets/postes
    ```
  - Assim o projeto funciona de forma totalmente independente sem precisar alterar o `settings.json` global (evitando quebrar outros projetos na mesma máquina).

---

## 2. Pastas Duplicadas (`runs/segment/runs/segment/...` e `val_postes_v2-2`)

- **Sintoma:**
  - Na primeira tentativa de treino, o log exibiu `save_dir=.../runs/segment/runs/segment/postes_v1`.
  - Ao reexecutar a validação, foi criada uma pasta extra `runs/segment/val_postes_v2-2`.
- **Causa raiz:**
  1. Na Ultralytics `8.4`, a tarefa de segmentação já usa `runs/segment/` como prefixo padrão; passar `project="runs/segment"` duplicou o caminho.
  2. Por padrão `exist_ok=False`, fazendo a biblioteca incrementar o sufixo (`-2`, `-3`) para evitar sobrescrever experimentos anteriores.
- **Correção:**
  - Removemos `project="runs/segment"` do `scripts/train.py` (mantendo apenas `name="..."`).
  - Adicionamos `exist_ok=True` no `model.val(...)` em `scripts/validate_and_export.py` e apagamos a pasta duplicada `val_postes_v2-2`.

---

## 3. Treino `postes_v1` Zerado (`Mask mAP50 = 0`) e Explosão de `val/seg_loss`

- **Sintoma:**
  - O `postes_v1` interrompeu na época 21 por *EarlyStopping* com melhor época sendo a época 1 e `Mask mAP50 = 0.000`.
  - Inspecionando `runs/segment/postes_v1/results.csv`, notamos dois sinais críticos:
    1. Pares de épocas consecutivas (2–3, 18–19, 20–21) apresentavam métricas de validação **idênticas**.
    2. Enquanto `train/seg_loss` caía normalmente (`6.10 → 4.65`), `val/seg_loss` explodiu para **`3.767.410`** na época 17.
- **Causa raiz:**
  1. **`nbs=64` com `batch=8` em 19 imagens:** a acumulação de gradiente (`64 ÷ 8 = 8` lotes) fazia os pesos serem atualizados apenas **1 vez a cada ~3 épocas** (~7 passos em 21 épocas!).
  2. **`amp=True` (`fp16`) no MPS:** instabilidade numérica de precisão mista no Apple Silicon combinada com estatísticas de *BatchNorm* quase congeladas.
- **Correção (`postes_v2`):**
  - Configuramos `amp=False` (FP32 estável no MPS), `nbs=8` (atualização de pesos em todo lote), `epochs=80` e `patience=40`. O treino passou a rodar as 80 épocas de forma estável, sem explosão de perda.

---

## 4. Erro na Exportação para CoreML (`numpy >= 2.4` + Re-sync do `uv`)

- **Sintoma:**
  - A exportação ONNX funcionou, mas a exportação CoreML falhou com:
    ```text
    TypeError: only 0-dimensional arrays can be converted to Python scalars
    ```
  - Logo acima do erro, a Ultralytics tinha tentado rodar AutoUpdate (`numpy==2.5.5 → 2.3.5`) exibindo `WARNING: Restart runtime or rerun command for updates to take effect`.
- **Causa raiz:**
  1. O `coremltools 9.0` falha com `numpy >= 2.4` ao converter arrays 1-D de 1 elemento via `int(x.val)`.
  2. Como o processo Python já estava com `numpy 2.5.5` carregado na RAM, o downgrade em disco não teve efeito naquela execução — e qualquer novo `uv run` reverteria `.venv` de volta para `numpy==2.5.5` segundo o `uv.lock`.
- **Correção:**
  - Fixamos explicitamente as dependências de exportação no projeto via `uv`:
    ```zsh
    uv add "numpy<=2.3.5" onnxruntime onnxslim
    ```
  - Após isso, tanto `best.onnx` (0,8 s) quanto `best.mlpackage` (1,2 s) exportaram sem erros e sem AutoUpdate em tempo de execução.

---

## 5. Fotos Deitadas com Polígonos em Pé (Bug de EXIF Orientation)

- **Sintoma:**
  - Mesmo após estabilizar o treino no `postes_v2`, `Mask mAP50` continuava em `0.0013`.
  - Ao inspecionar visualmente `runs/segment/val_postes_v2/val_batch0_labels.jpg`, descobrimos que **as imagens estavam deitadas (horizontal), enquanto os polígonos do gabarito estavam em pé (vertical)**!
  - A verificação com Pillow confirmou: todas as fotos estavam em `(4624, 2604)` com `EXIF Orientation: None`.
- **Causa raiz:**
  - Fotos tiradas em modo retrato no celular gravam os pixels deitados com uma tag EXIF de rotação. A primeira exportação do Roboflow removeu o EXIF sem girar os pixels porque o passo **Auto-Orient** não estava aplicado.
- **Correção (`postes_v3`):**
  - Geramos nova versão no Roboflow com **Auto-Orient** ativado (exportando todas as imagens fisicamente em pé em `(1153, 2048)`), limpamos as imagens antigas e os arquivos `.cache`, e treinamos `postes_v3`.
  - **Impacto:** `Mask Precision` saltou de `0.00267` → **`0.475`**, `Mask mAP50` de `0.0013` → **`0.1436`** (**+100×**) e `Mask mAP50-95` de `0.0003` → **`0.0861`** (**+260×**).

---

## 6. Falsos Positivos em Árvores/Troncos e Postes Distantes na Inferência

- **Sintoma:**
  - Na inferência inicial com `conf=0.25`, o modelo acertou os postes principais (`conf` entre `0.51` e `0.74`), mas marcou um galho (`conf=0.29`) e um tronco na borda da imagem (`conf=0.45`) como postes, além de não detectar postes distantes ou fortemente encobertos por vegetação.
  - Também notamos um erro de indentação no bloco de salvamento (`cv2.imwrite`) do `scripts/predict.py`.
- **Causa raiz:**
  1. Com limiar `conf=0.25` e apenas 19 fotos base no treino, estruturas verticais escuras próximas a árvores geravam detecções de baixa confiança.
  2. Com `imgsz=640`, fotos verticais `1153×2048` são redimensionadas para `640×384` (grade de máscara interna de apenas `160×96` pixels), fazendo postes ao fundo terem poucos pixels de largura.
- **Correção / Próxima ação:**
  - Elevamos `conf=0.50` na inferência (eliminando 100% dos falsos positivos nas imagens de validação sem perder nenhum acerto).
  - Para ganhos estruturais futuros: expandir o conjunto com fotos reais variadas, adicionar imagens negativas (só árvores/troncos com `.txt` vazio) e testar `imgsz=1024`.
