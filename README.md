# Reconhecimento de Emoções em Vídeo com Landmarks Faciais e Redes BiLSTM

Projeto desenvolvido para a disciplina de Redes Neurais.

## Autores

- Carlos Gabriel Ferreira
- Pedro Henrique Andrade da Conceição

## Sobre o projeto

Este trabalho reconhece oito emoções em vídeos da base **RAVDESS** utilizando landmarks faciais extraídos pelo **MediaPipe**:

- neutro
- calmo
- feliz
- triste
- irritado
- medo
- nojo
- surpreso

Em vez de fornecer os pixels dos vídeos à rede neural, o sistema usa 478 pontos faciais tridimensionais por quadro. A partir de 10 quadros por vídeo, são criadas sequências temporais com 1434 valores por quadro.

Os resultados obtidos com a rede **BiLSTM** foram:

- Acurácia no conjunto de teste: **75,4%**
- F1-score macro: **0,73**
- Emoção mais bem reconhecida: feliz

## Estrutura do projeto

- `ravdess_landmarks.npz`: sequências de landmarks utilizadas no treinamento.
- `BiLSTM/`: notebook e modelo da arquitetura BiLSTM.
- `LSTM/`: notebook e modelo da arquitetura LSTM unidirecional usada como comparação.

## Método

1. Seleção uniforme de 10 quadros de cada vídeo.
2. Extração de 478 landmarks faciais com MediaPipe.
3. Normalização da posição e da escala do rosto.
4. Formação das sequências temporais.
5. Classificação das emoções com redes LSTM e BiLSTM.

## Como executar

Abra os notebooks com Jupyter Notebook, Google Colab ou VS Code. Execute primeiro os passos de preparação dos dados e, em seguida, o treinamento ou a avaliação do modelo correspondente.

Os arquivos `.keras` já contêm os modelos treinados e podem ser utilizados para carregar as arquiteturas após a execução dos notebooks.
