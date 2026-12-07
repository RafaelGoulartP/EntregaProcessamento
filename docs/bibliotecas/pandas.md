# pandas

Biblioteca de **tabelas**. Aqui lê os manifestos CSV, filtra linhas por classe, agrupa, conta e grava os CSVs de saída.

## Objetos e funções

| Item | Tipo | O que faz | Recebe | Devolve | Onde |
|---|---|---|---|---|---|
| `pd.DataFrame` | classe | tabela com colunas nomeadas; é o tipo dos manifestos e dos resultados | dicionário ou lista de dicionários | `DataFrame` | todos os módulos |
| `pd.Series` | classe | uma coluna (ou linha) de uma tabela | — | — | `data.py`, `explore.py`, `error_analysis.py` |
| `pd.read_csv(caminho, dtype)` | função | lê um CSV como tabela; `dtype=str` mantém `image_id` como texto | caminho | `DataFrame` | `data.py`, `error_analysis.py`, `robustness_eval.py`, `empacotar_entrega.py` |
| `pd.crosstab(a, b)` | função | conta quantas vezes cada par (valor de `a`, valor de `b`) aparece; aqui, classe real × prevista | duas colunas | `DataFrame` de contagens | `error_analysis.py` |

## Métodos de `DataFrame` e `Series`

| Método | O que faz | Onde |
|---|---|---|
| `tabela["coluna"]` | seleciona uma coluna | todos |
| `tabela[condição]` | filtra linhas por uma condição booleana | `explore.py`, `figures.py`, `error_analysis.py` |
| `.iloc[pos]` | acesso por **posição** | `explore.py`, `figures.py`, `perturbations.py`, `error_analysis.py` |
| `.loc[...]` | acesso por **rótulo** (ou por máscara booleana) | `figures.py`, `error_analysis.py` |
| `.iterrows()` | percorre as linhas devolvendo `(índice, linha)` | `explore.py`, `perturbations.py`, `robustness_eval.py` |
| `.value_counts()` | conta quantas vezes cada valor aparece | `data.py`, `explore.py` |
| `.reindex(lista)` | reordena (ou completa) o índice segundo a lista | `explore.py` |
| `.groupby("col")` + `.sample(n, random_state)` / `.mean()` | agrupa por valor e sorteia `n` por grupo (seed fixa) ou tira a média | `explore.py`, `perturbations.py` |
| `.set_index("col")` | usa uma coluna como índice | `figures.py` |
| `.to_numpy()` | converte em array numpy | `train_eval.py`, `robustness_eval.py`, `error_analysis.py`, `explore.py`, `figures.py` |
| `.to_dict(...)` | converte em dicionário/lista de dicionários (para JSON) | `explore.py`, `robustness_eval.py` |
| `.round(n)` | arredonda os valores | `explore.py`, `robustness_eval.py`, `train_eval.py`, `error_analysis.py` |
| `.to_csv(destino, index=False, encoding="utf-8")` | grava em CSV, sem a coluna de índice (exigência do enunciado) | `train_eval.py`, `explore.py`, `robustness_eval.py`, `error_analysis.py` |
| `Series.mean()`, `.between(a, b)` | média (de booleanos = proporção) e teste de intervalo | `error_analysis.py`, `empacotar_entrega.py` |
