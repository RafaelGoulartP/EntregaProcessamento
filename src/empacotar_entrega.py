"""Monta o .zip da entrega no Moodle.

Conteudo (conforme o enunciado, secao 11.4): codigo, README, requirements.txt, relatorio em PDF e os dois
CSVs de predicao. NAO inclui imagens do dataset, ambiente virtual, caches nem modelos treinados.
"""

import zipfile
from pathlib import Path

# Biblioteca nao nativa: pandas, usado so para conferir o formato dos dois CSVs antes de empacotar.
import pandas as pd

from src.data import CLASSES, RAIZ_PROJETO

# Arquivo de saida (fica na raiz do projeto, ignorado pelo git).
ZIP_SAIDA: Path = RAIZ_PROJETO / "entrega_pathoshift.zip"

# Limite do enunciado para artefatos da entrega (500 MiB).
LIMITE_BYTES: int = 500 * 1024 * 1024

# Pastas inteiras incluidas (relativas a raiz do projeto) e arquivos soltos da raiz.
PASTAS: list[str] = ["src", "docs", "relatorio", "PathoShift-CRC-kit"]
ARQUIVOS_RAIZ: list[str] = ["README.md", "requirements.txt"]

# Partes de caminho que nunca entram no pacote (lixo de execucao ou arquivos auxiliares de LaTeX).
IGNORAR: set[str] = {"__pycache__", ".venv", ".git"}
EXTENSOES_IGNORADAS: set[str] = {".pyc", ".aux", ".log", ".out", ".toc", ".bbl", ".blg", ".synctex.gz"}


# conferir_csv: verifica o contrato de um CSV de predicoes (colunas, tamanho, classes e confianca).
# Entrada: caminho (Path, o CSV) e linhas_esperadas (int, tamanho do manifesto correspondente).
# Saida: None; levanta ValueError se algo estiver fora do contrato.
def conferir_csv(caminho: Path, linhas_esperadas: int) -> None:
    tabela: pd.DataFrame = pd.read_csv(caminho, dtype={"image_id": str})
    # Cada if abaixo separa um tipo de violacao do contrato. Importa conferir antes de empacotar porque
    # um CSV fora do formato seria rejeitado so depois da entrega, quando nao ha mais correcao.
    if list(tabela.columns) != ["image_id", "predicted_label", "confidence"]:
        raise ValueError(f"{caminho.name}: colunas fora do contrato: {list(tabela.columns)}")
    if len(tabela) != linhas_esperadas:
        raise ValueError(f"{caminho.name}: {len(tabela)} linhas, esperado {linhas_esperadas}")
    if not set(tabela["predicted_label"]) <= set(CLASSES):
        raise ValueError(f"{caminho.name}: ha rotulos que nao sao uma das 9 classes")
    if not tabela["confidence"].between(0.0, 1.0).all():
        raise ValueError(f"{caminho.name}: confidence fora de [0, 1]")


# arquivos_da_pasta: lista os arquivos de uma pasta, sem lixo.
# Entrada: pasta (Path). Saida: list[Path] de arquivos que devem entrar no zip.
def arquivos_da_pasta(pasta: Path) -> list[Path]:
    # Path.rglob: metodo que percorre a pasta e todas as subpastas.
    return [p for p in sorted(pasta.rglob("*"))
            if p.is_file() and not (set(p.parts) & IGNORAR) and p.suffix not in EXTENSOES_IGNORADAS]


# main: confere os CSVs e grava o zip. Entrada: nenhuma. Saida: None (imprime o resumo).
def main() -> None:
    final: Path = RAIZ_PROJETO / "results" / "final"
    conferir_csv(final / "predictions_validation.csv", 2250)
    conferir_csv(final / "predictions_robustness.csv", 2250)

    entradas: list[tuple[Path, str]] = []  # (arquivo no disco, caminho dentro do zip)
    for nome in ARQUIVOS_RAIZ:
        entradas.append((RAIZ_PROJETO / nome, nome))
    for pasta in PASTAS:
        for arquivo in arquivos_da_pasta(RAIZ_PROJETO / pasta):
            # O PDF entra uma unica vez, na raiz do zip (mais abaixo); aqui seria uma copia duplicada.
            if arquivo.name == "relatorio.pdf":
                continue
            entradas.append((arquivo, arquivo.relative_to(RAIZ_PROJETO).as_posix()))
    # Os dois CSVs e as metricas oficiais ficam na RAIZ do zip, como pede o enunciado.
    for nome in ("predictions_validation.csv", "predictions_robustness.csv", "metrics_validation.json", "metrics_robustness.json"):
        entradas.append((final / nome, nome))

    pdf: Path = RAIZ_PROJETO / "relatorio" / "relatorio.pdf"
    if not pdf.exists():
        print("ATENCAO: relatorio/relatorio.pdf nao existe; compile o relatorio.tex e rode de novo antes de entregar.")
    else:
        entradas.append((pdf, "relatorio.pdf"))

    # zipfile.ZipFile: classe da biblioteca padrao que escreve um arquivo .zip; ZIP_DEFLATED comprime.
    with zipfile.ZipFile(ZIP_SAIDA, "w", compression=zipfile.ZIP_DEFLATED) as pacote:
        for arquivo, destino in entradas:
            pacote.write(arquivo, destino)
    tamanho: int = ZIP_SAIDA.stat().st_size
    # if tamanho > LIMITE: separa um pacote dentro do limite de um estourado. Importa porque o enunciado
    # proibe artefatos acima de 500 MiB (um zip assim indicaria que imagens ou modelos entraram por engano).
    if tamanho > LIMITE_BYTES:
        raise ValueError(f"zip com {tamanho / 2**20:.0f} MiB excede o limite de 500 MiB")
    print(f"{len(entradas)} arquivos, {tamanho / 2**20:.1f} MiB -> {ZIP_SAIDA}")


# Executa main() apenas quando chamado diretamente (python -m src.empacotar_entrega).
if __name__ == "__main__":
    main()
