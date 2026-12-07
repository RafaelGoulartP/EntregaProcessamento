# PathoShift Mini Challenge — classificação de tecido colorretal (H&E) e robustez

Trabalho final de Processamento de Imagens (Prof. Bruno José Dembogurski).
Grupo: Rafael Goulart, João Pedro Martinelli e José Pedro da Silva Basto.

O projeto classifica tiles histopatológicos H&E de 224×224 em 9 classes (ADI, BACK, DEB, LYM, MUC,
MUS, NORM, STR, TUM) e mede se um pré-processamento de restauração (filtro de mediana e alargamento
de contraste) reduz a queda de F1-macro quando as imagens são degradadas por brilho/contraste,
compressão JPEG, desfoque gaussiano e ruído gaussiano.

São dados públicos e anonimizados, e o resultado é experimental: não houve validação clínica e nada
aqui serve para diagnóstico.

## 1. Requisitos

| Item | Versão |
|---|---|
| Python | 3.11 |
| Node.js | 18 ou superior, só para rodar o avaliador oficial |
| Hardware | 4 núcleos de CPU, 8 GiB de RAM, 3 GiB livres em disco; não usa GPU |
| Bibliotecas | versões fixas em [requirements.txt](requirements.txt) |

## 2. Instalação

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## 3. Dados

As imagens não vêm neste pacote: são 11.250 arquivos TIFF, cerca de 1,6 GiB. Para rodar o
experimento, baixe o dataset (link abaixo) e descompacte onde quiser. A pasta que você indicar
precisa conter dentro dela a pasta `NCT-CRC-HE-100K-NONORM/`, porque os `image_path` dos manifestos
são relativos a esse ponto. Indique essa pasta com `--raiz-imagens` em todos os comandos da seção 4.
Sem o argumento, o código procura uma pasta chamada `PathoShift-CRC-images` dentro da raiz do
projeto. Os manifestos, ao contrário das imagens, já estão aqui, em `PathoShift-CRC-kit/manifests/`
(`--manifestos` muda o local).

Origem: subconjunto do NCT-CRC-HE-100K-NONORM, de Kather, Halama e Marx (2018), publicado no Zenodo
em <https://doi.org/10.5281/zenodo.1214456>. Usamos as 11.250 imagens listadas em `train.csv` (9.000)
e `validation.csv` (2.250). O `robustness.csv` não traz imagens novas: ele descreve as perturbações a
aplicar nas imagens de validação.

## 4. Como executar

Os comandos rodam da raiz do projeto, nesta ordem. Todos aceitam `--raiz-imagens CAMINHO`, e todos
precisam dele se as imagens não estiverem no local padrão da seção 3. O primeiro comando é o teste
mais rápido de que o caminho está certo: ele confere se as 11.250 imagens estão onde você disse.

```bash
python -m src.data --raiz-imagens CAMINHO/DAS/IMAGENS    # 1. confere contagens, classes e imagens
python -m src.explore            # 2. análise inicial (gera figuras e tabelas)
python -m src.perturbations      # 3. verifica as 4 perturbações (formato e determinismo)
python -m src.figures            #    figuras de perturbações e de pré-processamento
python -m src.train_eval         # 4-5. ablação, escolha de C e da configuração final (na validação)
python -m src.robustness_eval    # 6. robustez, queda de F1 com bootstrap e os CSVs finais
python -m src.error_analysis     # 7. grades de acertos/erros e mapas por perturbação
```

A primeira execução completa leva cerca de 6 min numa CPU de 16 núcleos lógicos. Da segunda em
diante, um cache de características reduz esse tempo para cerca de 1,5 min, e esse cache se invalida
sozinho quando o código que gera as características muda. Para rodar uma configuração só:
`python -m src.train_eval --config none` (as opções são `none`, `median`, `stretch`, `median+stretch`).

Se o `src.data` terminar com `11250 imagens ausentes`, o `--raiz-imagens` está apontando para o lugar
errado: a pasta indicada tem de conter `NCT-CRC-HE-100K-NONORM/`, e não ser ela mesma essa pasta.

A execução cria uma pasta `results/` com tudo o que ela produz: figuras, tabelas, cache, modelos e os
dois CSVs de predição. Essa pasta não faz parte deste pacote, porque os CSVs e as métricas que ela
gerou já estão aqui prontos, na raiz. Para conferi-los com o avaliador oficial, sem rodar o pipeline:

```bash
node PathoShift-CRC-kit/evaluate_pathoshift_crc.mjs --manifest PathoShift-CRC-kit/manifests/validation.csv --predictions predictions_validation.csv --output metrics_validation.json
node PathoShift-CRC-kit/evaluate_pathoshift_crc.mjs --manifest PathoShift-CRC-kit/manifests/robustness.csv --predictions predictions_robustness.csv --output metrics_robustness.json
```

Esses dois comandos reescrevem `metrics_validation.json` e `metrics_robustness.json` com o mesmo
conteúdo que já está no pacote, porque foram eles que geraram esses arquivos.

Depois de uma execução completa, `python -m src.empacotar_entrega` remonta este pacote: código,
README, requirements, kit, relatório, PDF, os dois CSVs e as duas métricas, sem imagens e sem
modelos treinados.

## 5. Configuração principal

| Parâmetro | Valor |
|---|---|
| Seed | 42, em tudo que é aleatório: sorteio de exemplos, bootstrap e `LogisticRegression`. A seed de cada perturbação não é nossa: vem da coluna `seed` do `robustness.csv` |
| Características (57) | histograma HSV (16 bins por canal, normalizado), média e desvio de cada canal HSV, média e desvio da magnitude do Sobel, variância do Laplaciano (em cinza) |
| Classificador | `StandardScaler` + `LogisticRegression` (`max_iter=3000`) |
| Escolha de `C` | maior F1-macro na validação, na grade de 10⁻³ a 10⁵ |
| Pré-processamento | `none`, `median` (mediana 3×3), `stretch` (percentis 1 e 99 de cada canal RGB para 0 e 255), `median+stretch` |
| Configuração final | `median` com C = 10, escolhida pelo F1-macro na validação, antes de olhar a robustez |

Cada execução grava, junto dos resultados, a seed, as versões das bibliotecas, o hardware, a data e o
hash do commit, no campo `ambiente` dos arquivos de resultado que ela cria.

## 6. Resultados

| Configuração | C | F1-macro (validação) | F1-macro (robustez) | Queda |
|---|---|---|---|---|
| none (baseline) | 100 | 0,8783 | 0,5013 | 0,377 |
| median (final) | 10 | 0,8834 | 0,5840 | 0,299 |
| stretch | 10 | 0,8711 | 0,5487 | 0,322 |
| median+stretch | 10⁴ | 0,8634 | 0,6117 | 0,252 |

A validação tem 2.250 imagens limpas e a robustez as mesmas 2.250 imagens perturbadas, então a queda
compara imagens iguais. O pré-processamento reduz a queda total: ele funciona bem contra ruído e
desfoque, ajuda pouco contra brilho/contraste e piora o caso JPEG. A configuração mais robusta,
`median+stretch`, não foi a escolhida, porque escolher por ela significaria usar o `robustness.csv`
para seleção, o que o enunciado proíbe. A queda por perturbação, o F1 por classe, os intervalos de
confiança e as matrizes de confusão estão no [relatorio.pdf](relatorio.pdf). As métricas oficiais da
configuração final estão em `metrics_validation.json` e `metrics_robustness.json`.

Tempos medidos (CPU AMD, 16 threads lógicas, Windows 11, sem GPU): treino do modelo final 0,6 s,
extração de características do treino 27 s, inferência completa 7 s na validação e 10 s na robustez,
contra o limite de 10 min por manifesto.

## 7. Detalhes de implementação

O enunciado define as perturbações e seus parâmetros, mas não a forma exata de calculá-las. Fixamos:

- **Brilho/contraste:** em escala [0,1], `saída = clip(imagem × contraste + brilho, 0, 1)`.
- **Arredondamento:** brilho/contraste e ruído usam `np.rint` antes de voltar a `uint8`, em vez de truncar.
- **JPEG:** a imagem vai de RGB para BGR antes de `cv2.imencode` (qualidade 35) e volta depois de `cv2.imdecode`.
- **Desfoque:** `cv2.GaussianBlur` com `ksize=(0,0)` e `sigma=1,2`.
- **Ruído:** `np.random.default_rng(seed)`, normal(0, 12) e `clip` em [0,255].
- **Queda por perturbação:** compara as mesmas imagens, F1 da versão limpa contra F1 da perturbada, dentro das ~562 imagens de cada tipo.

## 8. Estrutura

```
README.md                    este arquivo
requirements.txt             versões fixas das bibliotecas
relatorio.pdf                relatório final
predictions_validation.csv   predições entregues na validação
predictions_robustness.csv   predições entregues na robustez
metrics_validation.json      métricas do avaliador oficial na validação
metrics_robustness.json      métricas do avaliador oficial na robustez
src/                 data, explore, perturbations, preprocess, features, train_eval,
                     robustness_eval, error_analysis, figures, registro, empacotar_entrega
docs/                codigo.md e bibliotecas/*.md (explicação do código), briefing_inicial.md
relatorio/           relatorio.tex (template SIBGRAPI), referencias.bib, figs/
PathoShift-CRC-kit/  manifestos e avaliador oficiais
```

A pasta `results/` não aparece acima porque ela não vem no pacote: quem rodar os comandos da seção 4
é que a cria.

## 9. Limitações

Os tiles não têm identificação de paciente, então a divisão treino/validação não é separada por
paciente e pode superestimar o desempenho. O F1 da validação é um pouco otimista, porque a mesma
validação serviu para escolher `C` e a configuração. As quatro perturbações são sintéticas e não
cobrem a variação real entre laboratórios. O relatório traz a análise completa.
