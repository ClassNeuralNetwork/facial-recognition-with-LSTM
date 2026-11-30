# Reconhecimento de Emoções em Vídeo com Landmarks Faciais e Redes BiLSTM

Projeto desenvolvido para a disciplina de **Redes Neurais Artificiais** (Unidade 3 — Redes Neurais Recorrentes), na **Universidade Federal Rural do Semi-Árido (UFERSA)**, Campus Pau dos Ferros, RN.

## Autores

- **Carlos Gabriel Ferreira** — `carlos.ferreira@alunos.ufersa.edu.br`
- **Pedro Henrique Andrade da Conceição** — `pedro.conceicao@alunos.ufersa.edu.br`

---

## Sobre o projeto

Este trabalho propõe o reconhecimento de **oito emoções** em vídeos da base **RAVDESS** utilizando sequências temporais de *landmarks* faciais extraídos pelo **MediaPipe Face Landmarker**, **sem fornecer os pixels das imagens à rede neural**:

- Neutro, Calmo, Feliz, Triste, Irritado, Medo, Nojo e Surpreso.

Em vez de aplicar uma CNN diretamente sobre os quadros de vídeo, cada quadro (redimensionado para `256×256×3 = 196.608` valores) é convertido em **478 pontos 3D** $(x, y, z)$ da face (468 da malha facial + 10 das íris), gerando **1.434 atributos por quadro** — uma redução de dimensionalidade de aproximadamente **137 vezes**. Com 10 quadros amostrados por vídeo, cada amostra passa a ser representada por uma sequência temporal de dimensão `10 × 1434`, permitindo o treinamento completo em **CPU**.

Para validar empiricamente a escolha arquitetural, implementamos e comparamos duas arquiteturas recorrentes sob o mesmo protocolo experimental:
- **LSTM unidirecional** (*baseline*);
- **BiLSTM** (selecionada como arquitetura final pelo melhor desempenho na validação).

Principais resultados da **BiLSTM** no conjunto de teste (491 vídeos):
- **Acurácia:** **75,4%** (370 acertos em 491 vídeos)
- **F1-score macro:** **0,73** | **F1-score ponderado:** **0,75**
- **Emoção mais bem reconhecida:** Feliz (F1 = **0,92**)
- **Maior desafio:** Surpreso (F1 = **0,45**), devido à confusão com Medo

---

## Estrutura do repositório

```text
.
├── ravdess_landmarks.npz   # Sequências extraídas: X (2452, 10, 1434), y, groups (atores) e paths
├── BiLSTM/                 # Notebook e modelo treinado (.keras) da arquitetura BiLSTM (modelo final)
├── LSTM/                   # Notebook e modelo treinado (.keras) da arquitetura LSTM unidirecional (baseline)
└── README.md               # Documentação, configurações e registro dos experimentos
```

---

## Base de dados (RAVDESS)

A base **RAVDESS** (*Ryerson Audio-Visual Database of Emotional Speech and Song*) reúne gravações de **24 atores profissionais** (12 homens e 12 mulheres) falando e cantando frases fixas nas 8 emoções, com rótulos codificados no próprio nome do arquivo.

- **Filtragem de duplicatas:** dos **4.904 vídeos `.mp4`** encontrados, foram mantidos apenas os da modalidade `01` (audiovisual), descartando a modalidade `02` (somente vídeo) por possuir quadros idênticos, o que causaria vazamento entre treino e teste. Restaram **2.452 vídeos** (1.440 de fala e 1.012 de canto).
- **Divisão estratificada por emoção (`random_state=42`):**
  - **Treino:** 1.568 vídeos (64%)
  - **Validação:** 393 vídeos (16%)
  - **Teste:** 491 vídeos (20%)
- **Desbalanceamento e pesos de classe:** calculados no conjunto de treino com $w_c = N / (K \cdot N_c)$ (`compute_class_weight("balanced")`):

| Emoção | Total de vídeos | Peso de classe (treino) |
|---|---:|---:|
| Neutro *(sem intensidade forte)* | 188 | 1,63 |
| Calmo | 376 | 0,81 |
| Feliz | 376 | 0,81 |
| Triste | 376 | 0,81 |
| Irritado | 376 | 0,82 |
| Medo | 376 | 0,81 |
| Nojo *(ausente no canto)* | 192 | 1,61 |
| Surpreso *(ausente no canto)* | 192 | 1,61 |
| **Total** | **2.452** | — |

---

## Metodologia e pipeline

1. **Amostragem temporal:** seleção uniforme de **10 quadros** por vídeo (`np.linspace`), cobrindo início (*onset*), ápice (*apex*) e término (*offset*) da expressão.
2. **Extração de landmarks:** cada quadro é convertido para RGB, redimensionado para `256×256` e processado pelo *MediaPipe Face Landmarker* (`float16`, `RunningMode.IMAGE`, `num_faces=1`), retornando 478 pontos $(x, y, z)$.
3. **Normalização geométrica:** para tornar a representação invariante à posição e à distância da câmera:
   - centralização na ponta do nariz (ponto `1`, indexado a partir de 0);
   - divisão pela distância euclidiana 2D no plano $(x, y)$ entre os cantos externos dos olhos (pontos `33` e `263`).
   - Quadros sem face detectada recebem vetor nulo; vídeos com mais de 80% de quadros vazios seriam descartados (nenhum vídeo atingiu esse limite).
4. **Padronização:** `StandardScaler` ajustado **exclusivamente no conjunto de treino** e aplicado na validação e no teste, evitando vazamento de dados (*data leakage*).
5. **Classificação temporal:** treinamento das arquiteturas **LSTM** e **BiLSTM** com pesos de classe.

---

## Arquiteturas implementadas

### Arquitetura final — BiLSTM (`1.776.232` parâmetros | `6,78 MB`)

| Camada | Saída | Parâmetros |
|---|---|---:|
| Entrada | `10 × 1434` | 0 |
| `Bidirectional(LSTM(128, return_sequences=True))` | `10 × 256` | 1.600.512 |
| `LayerNormalization` + `Dropout(0.3)` | `10 × 256` | 512 |
| `Bidirectional(LSTM(64))` | `128` | 164.352 |
| `LayerNormalization` + `Dropout(0.3)` | `128` | 256 |
| `Dense(64, ReLU, L2=0.001)` + `Dropout(0.4)` | `64` | 8.256 |
| `Dense(32, ReLU, L2=0.001)` + `Dropout(0.3)` | `32` | 2.080 |
| `Dense(8, Softmax)` | `8` | 264 |
| **Total** | — | **1.776.232** |

### Arquitetura *baseline* — LSTM unidirecional (`856.552` parâmetros | `3,27 MB`)

Mesma pilha de camadas, regularizações e hiperparâmetros, substituindo `Bidirectional(LSTM(128))` e `Bidirectional(LSTM(64))` por `LSTM(128)` e `LSTM(64)` unidirecionais.

---

## Registro dos experimentos e configurações

- **Ambiente de execução:** Google Colab (CPU — sem GPU)
- **Versões:** TensorFlow `2.21.0`, MediaPipe `0.10.35`, OpenCV `5.0.0`, Scikit-learn
- **Função de perda:** `sparse_categorical_crossentropy` (com `class_weight="balanced"`)
- **Otimizador:** Adam (`learning_rate=3e-4`, `clipnorm=1.0`)
- **Tamanho do lote (*batch size*):** `32` | **Limite de épocas:** `100`
- **Callbacks (monitorando `val_loss`):**
  - `ReduceLROnPlateau(factor=0.5, patience=4, min_lr=1e-6)`
  - `EarlyStopping(patience=12, restore_best_weights=True)`
  - `ModelCheckpoint("melhor_modelo.keras", save_best_only=True)`

---

## Resultados e métricas

### 1. Comparação: LSTM unidirecional vs. BiLSTM

A seleção da arquitetura final foi feita pelo desempenho no **conjunto de validação** (sem tocar no teste), confirmando-se em seguida no conjunto de teste:

| Métrica | LSTM (1 sentido) | BiLSTM (2 sentidos) |
|---|---:|---:|
| Parâmetros | 856.552 (3,27 MB) | 1.776.232 (6,78 MB) |
| Época de parada / Melhor época | 62 / 50 | 65 / 53 |
| Acurácia (treino) | 0,944 (94,4%) | 0,977 (97,7%) |
| Acurácia (validação) | 0,728 (72,8%) | **0,763 (76,3%)** |
| Perda (validação) | 0,978 | **0,941** |
| Acurácia (teste) | 0,711 (71,1%) | **0,754 (75,4%)** |
| Perda (teste) | 1,004 | 1,004 |
| **F1-score macro (teste)** | 0,69 | **0,73** |
| F1-score ponderado (teste) | 0,71 | **0,75** |

### 2. Métricas por emoção no conjunto de teste — BiLSTM (491 vídeos)

| Emoção | Precisão | Revocação | F1-score | Suporte |
|---|---:|---:|---:|---:|
| Neutro | 0,74 | 0,84 | 0,79 | 38 |
| Calmo | 0,79 | 0,81 | 0,80 | 75 |
| **Feliz** | **0,90** | **0,93** | **0,92** | 75 |
| Triste | 0,73 | 0,64 | 0,68 | 75 |
| Irritado | 0,76 | 0,83 | 0,79 | 75 |
| Medo | 0,78 | 0,69 | 0,73 | 75 |
| Nojo | 0,68 | 0,72 | 0,70 | 39 |
| **Surpreso** | **0,46** | **0,44** | **0,45** | 39 |
| **Macro avg** | **0,73** | **0,74** | **0,73** | **491** |
| **Weighted avg** | **0,75** | **0,75** | **0,75** | **491** |

**Principais padrões de confusão observados na matriz de confusão:**
- **Medo ↔ Surpreso:** 10 vídeos de medo previstos como surpresa e 7 no sentido inverso (ambas apresentam olhos arregalados e sobrancelhas elevadas);
- **Triste → Irritado:** 9 casos (ambas envolvem contração das sobrancelhas);
- **Calmo ↔ Neutro:** 6 e 4 casos (expressões de baixa intensidade).

### 3. Comparação com o trabalho de referência

| Aspecto | Attrah (2025) | Este trabalho |
|---|---|---|
| Base | FER2013 (imagens estáticas) | RAVDESS (vídeos) |
| Entrada | 27 *blendshapes* | 478 landmarks × 3 (10 quadros) |
| Arquitetura | 4 × LSTM | 2 × BiLSTM |
| Classes | 3 | 8 |
| Pesos de classe | Não | Sim |
| Épocas | 5.000 | 65 (melhor: 53) |
| Acurácia (teste) | 0,72 | **0,75** |
| F1-score (teste) | 0,63 | **0,73 (macro)** |

> *Nota: as bases são distintas (FER2013 in the wild vs. RAVDESS em estúdio), portanto a comparação é contextual e não direta.*

---

## Como executar

### 1. Instalar dependências

```bash
pip install mediapipe==0.10.35 opencv-python-headless tensorflow scikit-learn pandas numpy matplotlib seaborn tqdm kaggle requests
```

### 2. Executar o treinamento e avaliação

1. Abra o notebook desejado (`BiLSTM/` ou `LSTM/`) no **Google Colab**, **Jupyter Notebook** ou **VS Code**.
2. **Para pular a extração de vídeo** (etapa mais demorada): carregue diretamente o arquivo `ravdess_landmarks.npz` já disponibilizado neste repositório com `np.load("ravdess_landmarks.npz")` e execute a partir das células de divisão, padronização (`StandardScaler`) e treinamento.
3. **Para reproduzir do zero:** execute todas as células sequencialmente (o notebook faz o download da base RAVDESS, baixa `face_landmarker.task` e extrai os landmarks automaticamente).

### 3. Carregar os modelos treinados (`.keras`)

```python
import tensorflow as tf

model = tf.keras.models.load_model("BiLSTM/lstm_emocoes_ravdess.keras")
model.summary()
```

> **Importante para inferência em novos vídeos:** antes de chamar `model.predict(...)`, a sequência normalizada `(10, 1434)` deve passar pelo mesmo `StandardScaler` ajustado nos dados de treino do notebook.

---

## Limitações e trabalhos futuros

- **Dependência do ator:** a divisão foi estratificada por emoção, e não por ator; como o vetor `groups` (IDs dos 24 atores) já está salvo no `.npz`, o próximo passo natural é avaliar com `GroupShuffleSplit` ou validação *leave-one-actor-out*.
- **Ambiente controlado:** a RAVDESS contém gravações em estúdio com rosto frontal e boa iluminação.
- **Sobreajuste:** mais de 90% dos parâmetros da BiLSTM estão na primeira camada devido aos 1.434 atributos de entrada; como trabalhos futuros propõe-se selecionar apenas landmarks de boca, olhos e sobrancelhas (ou *blendshapes*), adicionar atenção temporal, testar mais quadros por vídeo e combinar o áudio em uma arquitetura multimodal.

---
