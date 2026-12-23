# Reconhecimento de Libras

Protótipo para coletar sinais estáticos de uma mão com OpenCV e MediaPipe Tasks. O classificador próprio será treinado posteriormente.

## Preparação

Use Python 3.12 e instale as dependências no ambiente virtual.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

O modelo `models/gesture_recognizer.task` precisa estar disponível. O código usa os landmarks retornados pelo modelo e ignora suas classificações prontas.

## Coleta

```powershell
.\.venv\Scripts\python.exe app/data_collection.py --label A
```

Mostre uma mão e pressione Espaço para salvar. Pressione Esc para sair. Repita com outros nomes de sinais. Use `--camera 1` para outra webcam e `--output caminho.csv` para outro arquivo.

Os exemplos são acrescentados a `dataset/static/landmarks.csv`. Cada linha contém `label` e 63 valores na ordem `x_0,y_0,z_0,...,x_20,y_20,z_20`. A normalização subtrai as coordenadas do pulso e divide pela distância entre o pulso e a base do dedo médio. A orientação e a lateralidade são preservadas. Os dados são coordenadas relativas do MediaPipe, sem unidade física.

Varie a posição da mão, a distância e a iluminação durante a coleta. Inclua diferentes sinalizantes quando possível. Na avaliação futura, separe os dados por sinalizante ou sessão para reduzir a semelhança entre treino e teste.

Para visualizar os landmarks sem salvar exemplos, execute `app/camera.py` com o Python do ambiente virtual.

## Testes

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Os testes cobrem a normalização e a gravação do CSV. A webcam precisa ser verificada no computador com acesso à câmera.

## Treinamento

Depois de coletar exemplos de pelo menos dois sinais, execute

```powershell
.\.venv\Scripts\python.exe app/train_model.py
```

O treinamento usa um SVM com padronização das características. Por padrão, reserva aproximadamente 20% dos exemplos de cada classe para teste, com semente 42. Cada classe precisa ter pelo menos dois exemplos. Após a avaliação, o modelo final é ajustado com todos os exemplos.

O arquivo `models/libras_static.joblib` contém o pipeline em `model`, a ordem das características em `feature_columns` e as classes em `classes`. As métricas da avaliação ficam em `models/libras_static.metrics.json`, incluindo acurácia, relatório por classe e matriz de confusão. A ordem das classes no relatório define as linhas e colunas da matriz.

Para escolher outros caminhos ou parâmetros

```powershell
.\.venv\Scripts\python.exe app/train_model.py --data dataset/static/landmarks.csv --model models/libras_static.joblib --test-fraction 0.2 --seed 42
```

A divisão atual é aleatória por exemplo. Como capturas da mesma sessão podem ser muito semelhantes, a acurácia pode superestimar o desempenho com novos sinalizantes. Para avaliar a generalização, mantenha sessões ou sinalizantes separados entre treino e teste em uma etapa posterior.

Os testes incluem treinamento e leitura de um modelo com dados sintéticos temporários.

## Importação de imagens de `train` e `test`

Organize as imagens em `dataset/train/<classe>/` e `dataset/test/<classe>/`. Para extrair os landmarks com o modelo `models/hand_landmarker.task`, execute

```powershell
.\.venv\Scripts\python.exe app/import_images.py
```

A conversão grava `dataset/landmarks/train.csv` e `test.csv`. Os relatórios `*.counts.json` mostram quantas imagens foram salvas ou descartadas por classe. Imagens sem uma única mão detectada são descartadas. A execução completa pode demorar.

Para experimentar com até 10 imagens por classe, use um destino separado

```powershell
.\.venv\Scripts\python.exe app/import_images.py --limit 10 --output dataset/preview_landmarks
```

Arquivos existentes só são substituídos com `--overwrite`. Confira os relatórios antes de treinar. Se uma classe inteira não for detectada, revise as imagens e a extração.

Para treinar usando a divisão original e manter o teste fora do ajuste do modelo

```powershell
.\.venv\Scripts\python.exe app/train_model.py --data dataset/landmarks/train.csv --test-data dataset/landmarks/test.csv --model models/libras_dataset.joblib
```

O modelo `.h5` existente não é usado nessa conversão. O treinamento SVM pode consumir bastante memória e tempo com todas as imagens.

## Reconhecimento em tempo real

Com `models/libras_dataset.joblib` treinado, execute

```powershell
.\.venv\Scripts\python.exe app/realtime.py
```

Mostre uma mão à webcam. A letra aparece após votos suficientes em previsões recentes. Pressione Esc para sair. Para outra câmera, use `--camera 1`.

É possível ajustar a estabilização

```powershell
.\.venv\Scripts\python.exe app/realtime.py --window 7 --votes 5 --interval-ms 100 --min-margin 0.2
```

`--min-margin` usa a diferença entre escores do SVM para filtrar previsões ambíguas. Esse valor não representa uma probabilidade. A ausência de mão, múltiplas mãos ou uma previsão rejeitada limpam o histórico. O modelo pode classificar poses desconhecidas como letras conhecidas, portanto o filtro precisa ser validado com exemplos reais da webcam.
