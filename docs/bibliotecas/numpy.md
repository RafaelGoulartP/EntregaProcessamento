# numpy

Biblioteca de **arrays numéricos**. Aqui, toda imagem é um array: `uint8` de formato `(altura, largura, 3)` (canais R, G, B)
e todo conjunto de características é um array `float64` de formato `(n_imagens, 57)`. Versão fixada: ver `requirements.txt`.

## Tipos e atributos

| Item | Tipo | Para que serve | Onde é usado |
|---|---|---|---|
| `np.ndarray` | classe | o array n-dimensional; é o tipo de imagens, vetores e matrizes do projeto | todos os módulos (anotações de tipo) |
| `.shape` | atributo | tupla com as dimensões do array, ex.: `(224, 224, 3)` | `explore.py`, `perturbations.py` |
| `.dtype` | atributo | tipo numérico dos elementos | `explore.py`, `perturbations.py` |
| `np.uint8` | tipo numérico | inteiro de 0 a 255 sem sinal; formato das imagens | `perturbations.py`, `preprocess.py`, `figures.py` |
| `np.int16` | tipo numérico | inteiro com sinal; evita "dar a volta" ao subtrair imagens `uint8` | `figures.py` |
| `np.float64` | tipo numérico | decimal de 64 bits; usado nas contas intermediárias | `perturbations.py`, `features.py`, `preprocess.py`, `explore.py` |

## Funções

| Função | O que faz | Recebe | Devolve | Onde |
|---|---|---|---|---|
| `np.random.default_rng(seed)` | cria um gerador aleatório **reprodutível**: mesma seed, mesma sequência | `seed` (int) | `Generator` | `perturbations.py`, `explore.py`, `robustness_eval.py`, `error_analysis.py` |
| `np.array(lista)` | converte uma lista em array | lista de números | `ndarray` | `features.py`, `train_eval.py`, `robustness_eval.py` |
| `np.array_equal(a, b)` | diz se dois arrays são idênticos (formato e valores) | dois arrays | `bool` | `perturbations.py`, `robustness_eval.py`, `error_analysis.py` |
| `np.clip(a, mín, máx)` | limita cada valor ao intervalo `[mín, máx]` | array e limites | array | `perturbations.py`, `preprocess.py`, `figures.py` |
| `np.rint(a)` | arredonda para o inteiro mais próximo | array | array `float` | `perturbations.py`, `preprocess.py` |
| `np.percentile(a, q)` | valor abaixo do qual cai `q`% dos elementos | array e lista de porcentagens | `float`(s) | `preprocess.py`, `robustness_eval.py` |
| `np.hypot(x, y)` | `sqrt(x² + y²)` elemento a elemento; aqui, a magnitude do gradiente | dois arrays | array | `features.py` |
| `np.concatenate(lista)` | junta vetores 1D num só | lista de arrays | array 1D | `features.py` |
| `np.vstack(lista)` | empilha vetores 1D como linhas de uma matriz | lista de arrays | array 2D | `features.py`, `figures.py` |
| `np.save(arquivo, a)` / `np.load(arquivo)` | grava / lê um array em disco (`.npy`) | caminho (e array) | `None` / array | `features.py` (cache) |
| `np.mean(a, axis)` | média, opcionalmente ao longo de um eixo | array | array/`float` | `explore.py` |
| `np.maximum(a, b)` | máximo elemento a elemento; usado para evitar divisão por zero | dois arrays/valores | array | `figures.py`, `robustness_eval.py` |
| `np.flatnonzero(máscara)` | posições onde a máscara é verdadeira | array booleano | array de índices | `robustness_eval.py`, `error_analysis.py` |
| `np.bincount(x, minlength)` | conta quantas vezes cada inteiro aparece; usado para montar a matriz de confusão | array de inteiros | array de contagens | `robustness_eval.py` |
| `np.where(cond, a, b)` | escolhe `a` onde `cond` é verdadeira e `b` no resto | condição e dois arrays | array | `robustness_eval.py` |
| `np.diag(matriz)` | diagonal de uma matriz (os acertos, numa matriz de confusão) | matriz 2D | vetor | `robustness_eval.py` |
| `np.arange(n)` | sequência `0, 1, …, n-1` | `n` | array | `figures.py`, `robustness_eval.py` |
| `np.linspace(a, b, n)` | `n` valores igualmente espaçados entre `a` e `b` | limites e `n` | array | `explore.py` |
| `np.abs(a)` | valor absoluto | array | array | `figures.py` |
| `np.sort(a)` | ordena | array | array | `error_analysis.py` |
| `np.empty(n)` / `np.empty_like(a)` | cria array sem inicializar, com o tamanho ou o formato de `a` | tamanho/array | array | `robustness_eval.py`, `preprocess.py` |

## Métodos de `ndarray`

| Método | O que faz | Onde |
|---|---|---|
| `.astype(tipo)` | converte o tipo numérico | `perturbations.py`, `preprocess.py`, `features.py` |
| `.reshape(...)` | reorganiza: `(-1, 3)` vira uma lista de pixels com 3 canais; também monta a matriz de confusão | `features.py`, `explore.py`, `robustness_eval.py` |
| `.flatten()` | achata em 1D | `features.py`, `explore.py`, `figures.py` |
| `.mean()`, `.std()`, `.var()`, `.sum()`, `.max()` | média, desvio padrão, variância, soma e máximo (com `axis` para escolher o eixo) | `features.py`, `explore.py`, `train_eval.py` |
| `.argmax(axis=1)` | posição do maior valor em cada linha (a classe mais provável) | `train_eval.py` |
| `.tolist()` | converte em listas do Python (para gravar em JSON) | `train_eval.py` |

## Gerador aleatório (`np.random.Generator`)

| Método | O que faz | Recebe | Devolve | Onde |
|---|---|---|---|---|
| `.choice(a, size, replace)` | sorteia elementos (ou posições) | conjunto, quantidade, com/sem reposição | array | `explore.py`, `error_analysis.py` |
| `.integers(baixo, alto, size)` | sorteia inteiros; base do bootstrap | limites e formato | array | `robustness_eval.py` |
| `.normal(média, desvio, size)` | sorteia de uma distribuição normal; é o ruído gaussiano | parâmetros e formato | array | `perturbations.py` |
