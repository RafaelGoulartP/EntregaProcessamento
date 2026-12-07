# sklearn (pacote `scikit-learn`)

Biblioteca de **aprendizado de máquina clássico**. Aqui fornece o classificador, a padronização das características
e as métricas.

| Item | Tipo | O que faz | Recebe | Devolve | Onde |
|---|---|---|---|---|---|
| `sklearn.linear_model.LogisticRegression` | classe | classificador linear multiclasse que estima a probabilidade de cada classe; `C` é o inverso da regularização | `C`, `max_iter=3000`, `random_state=42` | objeto modelo | `train_eval.py` |
| `sklearn.preprocessing.StandardScaler` | classe | padroniza cada característica (média 0, desvio 1) usando média e desvio **do treino** | — | objeto transformador | `train_eval.py` |
| `sklearn.pipeline.make_pipeline(*passos)` | função | encadeia passos (`StandardScaler` → `LogisticRegression`) num único objeto | os passos | `Pipeline` | `train_eval.py` |
| `sklearn.pipeline.Pipeline` | classe | o tipo do objeto acima; usado nas anotações de tipo | — | — | `train_eval.py` |
| `sklearn.metrics.f1_score(reais, previstos, labels, average)` | função | F1 = média harmônica de precisão e revocação; `average="macro"` tira a média simples das classes, `average=None` devolve o F1 de cada uma | rótulos reais e previstos | `float` ou vetor | `train_eval.py` |
| `sklearn.metrics.accuracy_score(reais, previstos)` | função | fração de acertos | rótulos | `float` | `train_eval.py` |
| `sklearn.metrics.confusion_matrix(reais, previstos, labels)` | função | matriz 9×9: linha = classe real, coluna = classe prevista | rótulos e ordem das classes | `ndarray` de inteiros | `train_eval.py` |

## Métodos e atributos do `Pipeline` treinado

| Item | O que faz | Onde |
|---|---|---|
| `.fit(X, y)` | ajusta scaler e classificador com as características `X` e os rótulos `y` | `train_eval.py` |
| `.predict(X)` | devolve a classe prevista de cada linha | `train_eval.py` |
| `.predict_proba(X)` | devolve a probabilidade de cada classe por linha; a confiança do CSV é a maior delas | `train_eval.py` |
| `.classes_` | nomes das classes, na ordem das colunas de `predict_proba` | `train_eval.py` |
