# PathoShift-CRC — manifestos oficiais

Os manifestos utilizam imagens do conjunto público `NCT-CRC-HE-100K-NONORM`, disponibilizado no [Zenodo](https://zenodo.org/records/1214456).

## Conteúdo

- `train.csv`: 9.000 imagens, 1.000 por classe.
- `validation.csv`: 2.250 imagens, 250 por classe.
- `labels.csv`: rótulos de treino e validação.
- `robustness.csv`: uma perturbação determinística por imagem de validação.

Os caminhos são relativos à raiz do pacote de imagens e preservam a estrutura original, por exemplo `NCT-CRC-HE-100K-NONORM/ADI/ADI-AAAFLCLY.tif`.

Embora o arquivo original tenha aproximadamente 100.000 tiles, use apenas os 11.250 caminhos listados em `train.csv` e `validation.csv`. Não selecione imagens adicionais. 

`robustness.csv` contém a imagem-fonte, o tipo de perturbação, os parâmetros e a seed. A execução do experimento deve aplicar a perturbação indicada a cada imagem-fonte.

O arquivo `../evaluate_pathoshift_crc.mjs` valida os CSVs de predição e calcula as métricas locais. Requer Node.js 18 ou superior.
