EXTREMAMANTE IMPORTANETE: Dados externos, rótulos adicionais e modelos treinados especificamente no conjunto de robustez não são permitidos.

Em slides está referenciado todo o conteudo apresentado pela matéria, idealmente o projeto deve seguir os conceitos apresentados lá

Em caso de dúvida sobre a especificação, prevalece este enunciado e os arquivos distribuídos no pacote oficial: PathoShift-CRC-kit e PathoShift-CRC-images



Contexto:
# Contexto

Sou estudante e estou fazendo, em grupo, o trabalho final da disciplina de Processamento de Imagens (Prof. Bruno José Dembogurski). O nome do trabalho é "PathoShift Mini Challenge". **Prazo: entrega no Moodle em 07/12/2026 às 23h59**; a apresentação é em 08/12. Não existe etapa anterior: vamos fazer tudo do zero.

O enunciado completo está em `enunciado-processamento-imagens.md` (pasta do kit). Leia antes de começar.

## Como quero trabalhar com você

- Vamos **um passo de cada vez**. Ao terminar cada etapa, pare, me explique o que foi feito e espere meu OK.
- Quero **só a boa prática**, um jeito recomendado. Não me ofereça várias alternativas.
- **No código, comente cada uso de biblioteca que não é nativa do Python** (numpy, cv2, sklearn, pandas, matplotlib etc.). O comentário deve dizer se aquilo é objeto, função, classe ou método, e o que faz. Exemplo: `# cv2.medianBlur: função do OpenCV que aplica filtro de mediana`.
- Preciso conseguir explicar tudo na apresentação. Então explique os conceitos de forma simples.

## Tarefa

Classificar tiles histopatológicos H&E (224×224, TIFF) de tecido colorretal em 9 classes: ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, TUM. Depois, testar se um pré-processamento deixa o classificador mais robusto a degradações.

## Arquivos do kit

- `manifests/train.csv` → colunas `image_id,image_path,label,split`. São 9.000 imagens (1.000 por classe). **Usar só para treino.**
- `manifests/validation.csv` → mesmas colunas, 2.250 imagens (250 por classe). Serve para comparar métodos e escolher hiperparâmetros.
- `manifests/robustness.csv` → colunas `image_id,source_image_id,source_image_path,label,perturbation,parameters,seed`. Não traz imagens novas: descreve uma perturbação a aplicar em cada imagem de validação.
- `manifests/labels.csv` → `image_id,label,split`.
- `evaluate_pathoshift_crc.mjs` → avaliador local (Node 18+). Uso: `node evaluate_pathoshift_crc.mjs --manifest manifests/validation.csv --predictions predictions_validation.csv --output metrics_validation.json`
- Os caminhos `image_path` são relativos à raiz do pacote de imagens (ex.: `NCT-CRC-HE-100K-NONORM/ADI/ADI-AAAFLCLY.tif`). A raiz das imagens deve ser um parâmetro configurável (argumento de linha de comando).

## Perturbações do robustness.csv (são só estas 4, com parâmetros fixos)

| perturbation | parameters | quantidade |
|---|---|---|
| brightness_contrast | brightness=0.15;contrast=1.20 | 563 |
| jpeg | quality=35 | 563 |
| gaussian_blur | sigma=1.2 | 562 |
| gaussian_noise | stddev=12 | 562 |

Implemente de forma determinística, usando a `seed` de cada linha:
- **brightness_contrast**: em escala [0,1], `out = clip(img*contrast + brightness, 0, 1)`. Essa interpretação não está definida no enunciado, então registre no README e no relatório que foi a escolhida.
- **jpeg**: codificar e decodificar com `cv2.imencode` na qualidade indicada.
- **gaussian_blur**: `cv2.GaussianBlur` com `ksize=(0,0)` e o sigma indicado.
- **gaussian_noise**: `np.random.default_rng(seed)`, somar ruído normal com média 0 e o desvio indicado (escala 0–255), depois `clip` e conversão para uint8.

## Regras que NÃO podem ser quebradas

1. Treinar **somente** com `train.csv`.
2. Nunca usar `robustness.csv` para escolher hiperparâmetros nem para retreinar.
3. **Nunca usar `image_id`, nome de arquivo ou caminho para inferir o rótulo.** O `image_id` começa com o nome da classe, então as características devem vir só dos pixels.
4. Rodar em CPU, sem GPU. A inferência de cada manifesto deve levar menos de 10 min numa máquina com 4 núcleos e 8 GB de RAM.
5. Seed fixa (42) em tudo o que for aleatório.
6. Nenhum serviço externo de inferência. Nenhum dado externo.

## Plano (já decidido, seguir este)

Tudo ligado às aulas: Fundamentos (modelos de cor, histograma, curva de tom), Filtros no Espaço (Sobel, Laplaciano, Gaussiano), Restauração (modelo g = h*f + n, filtro de mediana) e Classificação.

**Baseline:** extrair características dos pixels e classificar com `StandardScaler` + `LogisticRegression` (sklearn):
- histograma em **HSV** (16 bins por canal, normalizado) + média e desvio de cada canal;
- textura em tons de cinza: média e desvio da magnitude do **Sobel**, e variância do **Laplaciano**.

Escolher o hiperparâmetro `C` só na validação. Guardar as características em cache (`.npy`) para não recalcular.

**Proposta (pré-processamento de restauração e padronização)**, aplicada igual em treino, validação e robustez, antes de extrair as características:
1. **filtro de mediana 3×3** (`cv2.medianBlur`), para reduzir ruído;
2. **alargamento de contraste** por canal RGB, levando os percentis 1 e 99 para 0–255, para anular mudanças de brilho e contraste.

**Ablação (4 configurações, mesmo protocolo):** `none` (baseline), `median`, `stretch`, `median+stretch`. A configuração final é escolhida **pelo F1-macro na validação**. Só depois ela é avaliada na robustez.

**Pergunta de investigação:** "Um pré-processamento de restauração (mediana + alargamento de contraste) reduz a queda de F1-macro sob degradações (brilho/contraste, JPEG, desfoque, ruído)?" Se o resultado for negativo, tudo bem; o enunciado aceita.

## Saídas obrigatórias

- `predictions_validation.csv` e `predictions_robustness.csv`: UTF-8, sem índice, colunas `image_id,predicted_label,confidence`. O `image_id` deve ser exatamente o do manifesto correspondente; `confidence` é o max de `predict_proba`, entre 0 e 1. Validar os dois com o avaliador `.mjs`.
- Para cada configuração: F1-macro, acurácia, F1 por classe e matriz de confusão, na validação e na robustez. Calcular também a **queda de F1-macro (validação → robustez)** no total e **por tipo de perturbação**.
- Figuras para o relatório: distribuição de classes, exemplos por classe, histogramas de cor por classe, exemplo de cada perturbação, matrizes de confusão, grade de acertos e erros (com a classe real e a prevista).
- Medir e registrar tempo de treino, tempo de inferência e hardware.

## Estrutura sugerida do projeto

```
src/
  data.py          # leitura dos manifestos e das imagens
  perturbations.py # as 4 perturbações do robustness.csv
  preprocess.py    # none / median / stretch / median+stretch
  features.py      # HSV + Sobel + Laplaciano
  train_eval.py    # treino, escolha de C, métricas, CSVs de predição
  figures.py       # figuras do relatório
  explore.py       # análise inicial dos dados
README.md
requirements.txt
results/           # métricas (json/csv) e figuras
```

## Ordem das etapas (pare e me explique ao fim de cada uma)

1. Conferir o ambiente, criar `requirements.txt` e checar se as 11.250 imagens dos manifestos existem.
2. Análise inicial: classes, dimensões, exemplos, cor.
3. Implementar e visualizar as perturbações.
4. Baseline: características, treino, métricas na validação.
5. Proposta + ablação, depois escolha da configuração final pela validação.
6. Avaliação na robustez, queda de F1 por perturbação, geração e validação dos CSVs.
7. Análise de erros (figuras).
8. README (dependências, comandos, seed, configuração) e esqueleto do relatório no template LaTeX SIBGRAPI. O relatório tem no máximo 6 páginas, com as seções: objetivo e hipótese; dados e partições; pré-processamento; baseline e proposta; protocolo; resultados; análise de erros; limitações (incluindo que não há separação por paciente e que isto não é validação clínica); e "AI-Assisted Engineering".

Comece pela etapa 1.


Critério	Pontos	Evidência esperada
Pipeline funcional e reprodutibilidade	2,5	Código executa, README é suficiente e CSVs seguem o contrato.
Processamento de imagens e justificativa	2,5	Transformação própria, motivação e comparação justa com baseline.
Protocolo e resultados quantitativos	2,0	F1-macro, métricas por classe, matriz de confusão e condições controladas.
Robustez, erros e limitações	2,0	Comparação validação–robustez, exemplos visuais e interpretação honesta.
Relatório e defesa individual	1,0	Relatório claro e capacidade de explicar decisões e resultados.