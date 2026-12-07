# Guia do código — PathoShift Mini Challenge

Este documento explica o projeto para quem for ler o código pela primeira vez. Para instalar e executar, veja o
[README](../README.md). Para o detalhe das bibliotecas usadas, veja [bibliotecas/](bibliotecas/).

## 1. A ideia em um parágrafo

Cada imagem (224×224 pixels, RGB) vira um vetor de **57 números** que resumem sua cor e sua textura
(`features.py`). Uma regressão logística (`train_eval.py`) aprende, só com as imagens de treino, a mapear esse vetor
para uma das 9 classes de tecido. Antes de calcular os 57 números, podemos aplicar um pré-processamento
(`preprocess.py`): filtro de mediana, alargamento de contraste, ambos ou nenhum. Comparamos as 4 opções na
validação, escolhemos uma e medimos o quanto ela perde quando as imagens são degradadas
(`perturbations.py`, `robustness_eval.py`).

## 2. Fluxo de dados

```
manifests/*.csv ──► data.py ──► imagem RGB (uint8, 224x224x3)
                                   │
              [só na robustez]     ▼
              perturbations.py  (brilho/contraste, JPEG, desfoque, ruído)
                                   │
                                   ▼
                             preprocess.py   (none | median | stretch | median+stretch)
                                   │
                                   ▼
                              features.py    ──► vetor de 57 números  ──► cache .npy
                                   │
                                   ▼
        train_eval.py:  StandardScaler + LogisticRegression  ──► predictions_*.csv + métricas
                                   │
                                   ▼
   robustness_eval.py / error_analysis.py / figures.py  ──► quedas de F1, grades, mapas
```

A ordem importa: **perturba → pré-processa → extrai características**. A perturbação simula o defeito que a imagem
já chegaria com; o pré-processamento é a tentativa do sistema de consertá-la.

## 3. Módulos

| Módulo | Responsabilidade | Etapa |
|---|---|---|
| `data.py` | caminhos, leitura de manifestos e de imagens, checagem de contagens e arquivos | 1 |
| `explore.py` | análise inicial: classes, dimensões, exemplos, histogramas de cor | 2 |
| `perturbations.py` | as 4 perturbações do `robustness.csv`, determinísticas | 3 |
| `preprocess.py` | as 4 configurações de pré-processamento | 5 |
| `features.py` | os 57 números por imagem e o cache em disco | 4 |
| `train_eval.py` | treino, escolha de `C`, métricas, CSVs de predição, avaliador oficial | 4–5 |
| `robustness_eval.py` | avaliação na robustez, queda de F1, bootstrap, CSVs finais | 6 |
| `error_analysis.py` | acertos e erros sorteados, mapas por perturbação, confusões | 7 |
| `figures.py` | todas as figuras do relatório | 2–7 |
| `registro.py` | seed, versões, hardware e commit gravados a cada execução | 4 |
| `empacotar_entrega.py` | monta o `.zip` da entrega | 8 |

### 3.1 `data.py`

| Função | Entrada | Saída |
|---|---|---|
| `configurar_caminhos(raiz_imagens, pasta_manifestos)` | `Path` ou `None` | `None`; troca `RAIZ_IMAGENS` e `PASTA_MANIFESTOS` |
| `ler_argumentos_caminhos(descricao)` | texto de ajuda | `Namespace` com `--raiz-imagens` e `--manifestos` já aplicados |
| `ler_manifesto(nome_arquivo)` | ex.: `"train.csv"` | `DataFrame` (tudo como texto) |
| `ler_imagem_rgb(caminho_relativo)` | `image_path` do manifesto | `ndarray uint8 (224,224,3)` em ordem **R,G,B** |
| `verificar_imagens(tabela)` | manifesto | lista de `image_id` cujo arquivo não existe |
| `verificar_contagens(tabelas)` / `verificar_classes(tabela, n)` | manifestos | `dict`/`bool` de conferência |

Constantes: `CLASSES` (ordem oficial das 9 classes), `RAIZ_IMAGENS`, `PASTA_MANIFESTOS`, `CONTAGEM_ESPERADA`.
O OpenCV lê em **BGR**; `ler_imagem_rgb` converte para RGB logo na leitura, e todo o resto do projeto assume RGB.

### 3.2 `perturbations.py`

| Função | O que faz |
|---|---|
| `brilho_contraste(imagem, brightness, contrast)` | `clip(img/255 × contrast + brightness, 0, 1)`, de volta a `uint8` |
| `compressao_jpeg(imagem, quality)` | codifica e decodifica em JPEG (qualidade 35 no desafio) |
| `desfoque_gaussiano(imagem, sigma)` | filtro gaussiano, janela calculada a partir de `sigma` |
| `ruido_gaussiano(imagem, stddev, seed)` | soma ruído normal(0, `stddev`) gerado a partir de `seed` |
| `aplicar_perturbacao(imagem, perturbacao, parametros, seed)` | despacha pelo nome (`brightness_contrast`, `jpeg`, `gaussian_blur`, `gaussian_noise`) |
| `perturbar_linha(linha)` | lê a imagem-fonte de uma linha do `robustness.csv` e aplica a perturbação dela |
| `ler_parametros(texto)` | `"brightness=0.15;contrast=1.20"` → `{"brightness": 0.15, "contrast": 1.2}` |
| `verificar_perturbacoes()` | confere formato, determinismo e que nada ficou igual ao original |

**Determinismo:** a mesma linha do manifesto gera sempre a mesma imagem, porque o ruído usa o gerador
`default_rng(seed)` com a seed da própria linha. Nada é sorteado fora disso.

### 3.3 `preprocess.py`

| Função | O que faz |
|---|---|
| `filtro_mediana(imagem)` | cada pixel vira a mediana da vizinhança 3×3, canal a canal |
| `alargar_contraste(imagem)` | em cada canal RGB, o percentil 1 vira 0 e o percentil 99 vira 255 (resto proporcional, com corte) |
| `aplicar_preprocessamento(imagem, configuracao)` | `none`, `median`, `stretch` ou `median+stretch` (mediana **antes** do alargamento) |

`alargar_contraste` protege o caso de canal quase constante (`percentil 99 ≤ percentil 1`): sem isso a divisão por
zero geraria `NaN`.

### 3.4 `features.py`

Vetor de **57** números, na ordem de `NOMES_CARACTERISTICAS`:

| Posição | Quantidade | Conteúdo |
|---|---|---|
| 0–47 | 48 | histograma HSV: 16 faixas × (H, S, V), cada canal normalizado para somar 1 |
| 48–53 | 6 | média e desvio padrão de H, S e V |
| 54–56 | 3 | média e desvio da magnitude do Sobel; variância do Laplaciano (em cinza) |

| Função | Entrada | Saída |
|---|---|---|
| `extrair_caracteristicas(imagem)` | `uint8 (H,W,3)` RGB | `float64 (57,)` |
| `extrair_matriz(imagens, configuracao)` | iterável de imagens | `(X (n,57), segundos)` |
| `carregar_ou_extrair(pasta_cache, nome, gerador, configuracao, recalcular)` | `gerador` só é chamado se faltar cache | `(X, segundos)` |
| `assinatura_do_codigo()` | — | 8 caracteres (hash) |

**Cache:** os `.npy` ficam em `results/cache/` com o hash do código no nome. Mudou `features.py`, `preprocess.py`,
`perturbations.py` ou `data.py` → o nome muda → o cache antigo deixa de ser usado sozinho.
**Regra de ouro:** `extrair_caracteristicas` só recebe o array de pixels. Nome de arquivo, caminho e `image_id` nunca
chegam até ela; é isso que impede o rótulo de vazar.

### 3.5 `train_eval.py`

| Função | O que faz |
|---|---|
| `criar_modelo(c)` | `StandardScaler` + `LogisticRegression(C=c)` num único `Pipeline` |
| `rodar_configuracao(configuracao, args, treino, validacao, pasta_cache)` | treina para cada `C` da grade, escolhe o de maior F1-macro na validação, grava modelo, predições, métricas e figura |
| `calcular_metricas(reais, previstos)` | F1-macro, acurácia, F1 por classe, matriz de confusão |
| `escrever_predicoes(tabela, modelo, X, destino)` | grava `image_id,predicted_label,confidence` (confiança = maior probabilidade) |
| `validar_com_avaliador(manifesto, predicoes, saida_json)` | roda `evaluate_pathoshift_crc.mjs` (Node) |
| `main()` | `--config all` (padrão) roda a ablação das 4 e grava `config_final.json`; ou uma só |

O `StandardScaler` fica **dentro** do `Pipeline` de propósito: ele é ajustado só com o treino e reaplicado igual na
validação e na robustez. Se fosse ajustado fora, a média e o desvio da validação "vazariam" para o treino.
A escolha de `C` e da configuração final usa **só a validação**; o `robustness.csv` nunca é lido aqui.

### 3.6 `robustness_eval.py`

| Função | O que faz |
|---|---|
| `main()` | carrega os modelos salvos, extrai características das imagens perturbadas, prediz, calcula quedas, grava tabelas, figuras e os CSVs finais |
| `quedas_bootstrap(...)` | repete 2.000 vezes: sorteia imagens com reposição e recalcula a queda de F1 de cada configuração (as mesmas imagens para todas) |
| `f1_macro_rapido(reais, previstos)` | F1-macro só com numpy (rápido o bastante para o bootstrap) |
| `intervalo(valores)` | percentis 2,5 e 97,5 → intervalo de 95% |

**Queda de F1** = F1-macro (validação) − F1-macro (robustez), **nas mesmas imagens**. Por perturbação, só as ~562 imagens
que a receberam. Para o total, as 2.250.

### 3.7 `error_analysis.py`, `figures.py`, `registro.py`, `empacotar_entrega.py`

- `error_analysis.py` sorteia (seed 42) 12 acertos e 12 erros, monta as grades, calcula a revocação por classe × perturbação,
  para onde vão as previsões e as maiores confusões.
- `figures.py` concentra todas as figuras: distribuição, exemplos, perturbações, pré-processamento, matriz de confusão,
  queda por perturbação, grade de acertos/erros, mapas por perturbação.
- `registro.py` devolve um `dict` com data, seed, hash do commit (e se há alterações não commitadas), Python, sistema,
  processador, versões das bibliotecas e origem dos dados; vai no campo `ambiente` de todo `resultado_*.json`.
- `empacotar_entrega.py` confere o formato dos dois CSVs e monta o `.zip` sem imagens.

## 4. Conceitos usados

| Conceito | Em uma frase |
|---|---|
| **HSV** | cor em três eixos: **H**ue (matiz, "qual cor"), **S**aturação (quão viva), **V**alor (quão clara); separa a cor do brilho |
| **Histograma** | quantos pixels caem em cada faixa de valores de um canal |
| **Sobel** | filtro que mede a intensidade das bordas (derivada espacial); detecta mudanças bruscas de intensidade |
| **Laplaciano** | segunda derivada; sua variância é uma medida de nitidez (imagem desfocada tem variância baixa) |
| **Filtro de mediana** | troca cada pixel pela mediana da vizinhança; remove ruído isolado sem borrar bordas como a média faz |
| **Percentil 1 e 99** | valores abaixo dos quais estão 1% e 99% dos pixels; ignora pixels extremos ao reescalar |
| **Regressão logística** | modelo linear que estima a probabilidade de cada classe |
| **`C`** | inverso da regularização: `C` pequeno restringe o modelo, `C` grande o solta |
| **F1-macro** | média simples do F1 (equilíbrio entre precisão e revocação) das 9 classes; todas pesam igual |
| **Bootstrap** | reamostrar as imagens com reposição muitas vezes para ver o quanto a métrica varia por acaso |
| **Clipping** | valores que passam de 255 ficam presos em 255 e a informação acima disso se perde |

## 5. Garantias de reprodutibilidade

- Seed 42 fixa; seed das perturbações vem do `robustness.csv`.
- Treino determinístico: mesmas características → mesmo modelo → mesmos CSVs (conferido ao refazer o pipeline do zero).
- Versões fixas em `requirements.txt`; cada resultado grava o ambiente em que foi gerado.
- Raiz das imagens e dos manifestos configuráveis por linha de comando.

## 6. Como adicionar uma configuração de pré-processamento

1. Escreva a função em `preprocess.py` (recebe `uint8 RGB`, devolve `uint8 RGB`).
2. Acrescente o nome em `CONFIGURACOES` e um ramo em `aplicar_preprocessamento`.
3. Rode `python -m src.train_eval`: a ablação passa a incluí-la e o cache é invalidado sozinho.
