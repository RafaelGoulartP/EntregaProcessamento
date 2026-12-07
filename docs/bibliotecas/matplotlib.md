# matplotlib

Biblioteca de **gráficos**. Aqui desenha todas as figuras do relatório e as grava em PNG, sem abrir janelas.

## Módulo e funções

| Item | Tipo | O que faz | Recebe | Devolve | Onde |
|---|---|---|---|---|---|
| `matplotlib.use("Agg")` | função | escolhe o *backend* `Agg`, que desenha direto em arquivo (sem janela); precisa vir antes de importar `pyplot` | nome do backend | `None` | `explore.py`, `figures.py` |
| `matplotlib.pyplot` (`plt`) | módulo | interface para criar figuras e gráficos | — | — | `explore.py`, `figures.py` |
| `plt.subplots(linhas, colunas, figsize)` | função | cria uma figura com uma grade de eixos | tamanho da grade e da figura | `(Figure, Axes ou array de Axes)` | `explore.py`, `figures.py` |
| `plt.close(fig)` | função | libera a memória de uma figura já salva | figura | `None` | `explore.py`, `figures.py` |

## Métodos de `Figure`

| Método | O que faz |
|---|---|
| `.tight_layout()` | ajusta as margens para nada se sobrepor |
| `.savefig(destino, dpi)` | grava a figura em arquivo (aqui, PNG a 150 dpi) |
| `.suptitle(texto)` | título geral da figura |
| `.colorbar(imagem, ax=...)` | adiciona a barra de cores com a legenda da escala |

## Métodos de `Axes` (cada gráfico individual)

| Método | O que faz | Onde |
|---|---|---|
| `.imshow(matriz_ou_imagem)` | mostra um array como imagem ou como mapa de cor | `explore.py`, `figures.py` |
| `.bar(x, alturas)` | barras verticais | `explore.py`, `figures.py` |
| `.plot(x, y)` | linha | `explore.py` |
| `.text(x, y, texto)` | escreve um texto (as contagens dentro das células das matrizes) | `figures.py` |
| `.set_title(texto)` | título do gráfico | `explore.py`, `figures.py` |
| `.set_xticks(posições, rótulos)` / `.set_yticks(...)` | posições e rótulos dos eixos (ou `[]` para escondê-los) | `explore.py`, `figures.py` |
| `.set_xlabel(texto)` | nome do eixo horizontal | `figures.py` |
| `.set_ylabel(texto)` | nome do eixo vertical (ou rótulo de linha numa grade) | `explore.py`, `figures.py` |
| `.legend()` | legenda das linhas ou barras | `explore.py`, `figures.py` |
| `.axis("off")` | esconde eixos e bordas | `figures.py` |
