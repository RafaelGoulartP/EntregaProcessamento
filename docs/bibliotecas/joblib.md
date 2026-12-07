# joblib

Biblioteca (instalada junto com o scikit-learn) para **gravar e ler objetos Python em disco**. Aqui guarda o modelo
treinado de cada configuração, para a avaliação de robustez reutilizar **exatamente** o modelo escolhido na validação,
sem retreinar.

| Item | Tipo | O que faz | Recebe | Devolve | Onde |
|---|---|---|---|---|---|
| `joblib.dump(objeto, caminho)` | função | grava o objeto em arquivo (`.joblib`) | objeto (o `Pipeline` treinado) e caminho | lista de arquivos gravados | `train_eval.py` |
| `joblib.load(caminho)` | função | lê o objeto de volta | caminho | o objeto (o `Pipeline` treinado) | `robustness_eval.py` |

Os `.joblib` ficam em `results/ablation/` e não vão para o git nem para o zip (ver `.gitignore`).
Só devem ser carregados se foram gerados pelo próprio projeto, porque `joblib.load` executa código ao ler arquivos.
