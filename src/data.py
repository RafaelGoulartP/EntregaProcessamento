"""Leitura dos manifestos e verificacao das imagens do PathoShift-CRC.

Este modulo nao treina nem classifica nada. Na etapa 1 ele so confere se os
caminhos dos manifestos existem no disco e se a contagem bate com o enunciado.
"""

# Biblioteca padrao: pathlib.Path representa caminhos de forma independente do sistema operacional.
import argparse
from pathlib import Path

# Biblioteca nao nativa: OpenCV (cv2), usada para ler imagens do disco e converter canais de cor.
import cv2

# Biblioteca nao nativa: numpy, as imagens lidas sao arrays numpy.
import numpy as np

# Biblioteca nao nativa: pandas, usada para ler os CSVs dos manifestos como tabelas.
import pandas as pd

# Raiz do projeto: pasta que contem este arquivo (src/) e um nivel acima.
RAIZ_PROJETO: Path = Path(__file__).resolve().parent.parent

# Raiz das imagens: pasta cujos subcaminhos batem com a coluna image_path dos manifestos.
RAIZ_IMAGENS: Path = RAIZ_PROJETO / "PathoShift-CRC-images"

# Pasta do kit: onde ficam os manifestos (train.csv, validation.csv, ...).
PASTA_MANIFESTOS: Path = RAIZ_PROJETO / "PathoShift-CRC-kit" / "manifests"

# Contagens esperadas segundo o enunciado. Se nao baterem, algo esta errado no pacote.
CONTAGEM_ESPERADA: dict[str, int] = {"train": 9000, "validation": 2250}

# Classes do problema, na ordem oficial.
CLASSES: list[str] = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]


# configurar_caminhos: troca a raiz das imagens e/ou a pasta dos manifestos (vindas da linha de comando).
# Entrada: raiz_imagens (Path | None), pasta que contem NCT-CRC-HE-100K-NONORM/; pasta_manifestos
# (Path | None), pasta com train.csv, validation.csv e robustness.csv. None mantem o valor atual.
# Saida: None; altera as constantes do modulo, que as demais funcoes leem no momento da chamada.
def configurar_caminhos(raiz_imagens: Path | None = None, pasta_manifestos: Path | None = None) -> None:
    # global: palavra do Python que permite reatribuir variaveis do modulo dentro da funcao.
    global RAIZ_IMAGENS, PASTA_MANIFESTOS
    if raiz_imagens is not None:
        RAIZ_IMAGENS = raiz_imagens.resolve()
    if pasta_manifestos is not None:
        PASTA_MANIFESTOS = pasta_manifestos.resolve()


# ler_argumentos_caminhos: le da linha de comando a raiz das imagens e a pasta dos manifestos e ja
# aplica ambas com configurar_caminhos. Usada pelos scripts que so precisam desses dois argumentos.
# Entrada: descricao (str), texto de ajuda do script (aparece em --help).
# Saida: argparse.Namespace com os campos raiz_imagens e manifestos (Path ou None).
def ler_argumentos_caminhos(descricao: str) -> argparse.Namespace:
    # argparse.ArgumentParser: classe da biblioteca padrao que le argumentos da linha de comando.
    leitor = argparse.ArgumentParser(description=descricao)
    leitor.add_argument("--raiz-imagens", type=Path, default=None,
                        help="pasta que contem NCT-CRC-HE-100K-NONORM/ (padrao: PathoShift-CRC-images)")
    leitor.add_argument("--manifestos", type=Path, default=None,
                        help="pasta com train.csv, validation.csv e robustness.csv (padrao: PathoShift-CRC-kit/manifests)")
    args: argparse.Namespace = leitor.parse_args()
    configurar_caminhos(args.raiz_imagens, args.manifestos)
    return args


# ler_manifesto: le um CSV de manifesto (train.csv ou validation.csv) e devolve a tabela.
# Entrada: nome_arquivo (str), nome do CSV dentro de PASTA_MANIFESTOS, ex.: "train.csv".
# Saida: DataFrame com as colunas image_id, image_path, label, split.
def ler_manifesto(nome_arquivo: str) -> pd.DataFrame:
    # pd.read_csv: funcao do pandas que le um CSV e devolve um DataFrame (tabela).
    # dtype=str evita que image_id seja interpretado como numero.
    tabela: pd.DataFrame = pd.read_csv(PASTA_MANIFESTOS / nome_arquivo, dtype=str)
    return tabela


# ler_imagem_rgb: le uma imagem do disco e a devolve em ordem de canais RGB.
# Entrada: caminho_relativo (str), o image_path do manifesto, relativo a RAIZ_IMAGENS.
# Saida: np.ndarray uint8 de formato (altura, largura, 3) com canais R, G, B.
def ler_imagem_rgb(caminho_relativo: str) -> np.ndarray:
    # cv2.imread: funcao do OpenCV que le a imagem; devolve array BGR ou None se falhar.
    imagem_bgr: np.ndarray | None = cv2.imread(str(RAIZ_IMAGENS / caminho_relativo), cv2.IMREAD_COLOR)
    # if None: separa "arquivo ilegivel ou corrompido" de uma leitura correta. Importa porque o
    # OpenCV nao levanta erro, so devolve None; sem esta checagem o erro apareceria longe da causa.
    if imagem_bgr is None:
        raise RuntimeError(f"Nao foi possivel ler a imagem: {caminho_relativo}")
    # cv2.cvtColor: funcao do OpenCV que converte espaco de cor; BGR2RGB troca a ordem dos canais
    # porque o OpenCV usa BGR e o matplotlib espera RGB.
    imagem_rgb: np.ndarray = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2RGB)
    return imagem_rgb


# verificar_imagens: confere se cada image_path de um manifesto existe no disco.
# Entrada: tabela (pd.DataFrame), o manifesto ja lido, com a coluna image_path.
# Saida: lista (list[str]) com os image_id cujo arquivo nao foi encontrado; lista vazia = tudo ok.
def verificar_imagens(tabela: pd.DataFrame) -> list[str]:
    ausentes: list[str] = []
    # Percorre as linhas; o volume (11.250 arquivos) cabe tranquilo nesta verificacao.
    for image_id, image_path in zip(tabela["image_id"], tabela["image_path"]):
        # Path.exists: metodo da pathlib que devolve True se o arquivo existe.
        if not (RAIZ_IMAGENS / image_path).exists():
            ausentes.append(image_id)
    return ausentes


# verificar_contagens: compara o numero de linhas de cada manifesto com o enunciado.
# Entrada: tabelas (dict[str, pd.DataFrame]), manifestos indexados pelo nome ("train", "validation").
# Saida: dict[str, bool] dizendo, para cada manifesto, se a contagem bate com CONTAGEM_ESPERADA.
def verificar_contagens(tabelas: dict[str, pd.DataFrame]) -> dict[str, bool]:
    resultado: dict[str, bool] = {}
    for nome, tabela in tabelas.items():
        resultado[nome] = len(tabela) == CONTAGEM_ESPERADA[nome]
    return resultado


# verificar_classes: confere se as 9 classes aparecem com 1.000 (treino) ou 250 (validacao) imagens cada.
# Entrada: tabela (pd.DataFrame) com a coluna label, e tamanho_por_classe (int) esperado.
# Saida: bool, True se todas as 9 classes existem com exatamente esse tamanho.
def verificar_classes(tabela: pd.DataFrame, tamanho_por_classe: int) -> bool:
    # value_counts: metodo do pandas que conta quantas linhas tem cada valor da coluna.
    contagem: pd.Series = tabela["label"].value_counts()
    return all(contagem.get(classe, 0) == tamanho_por_classe for classe in CLASSES)


# main: executa a checagem completa da etapa 1 e imprime o resultado.
# Entrada: nenhuma.
# Saida: None; o resultado vai para a tela.
def main() -> None:
    ler_argumentos_caminhos("Etapa 1: confere manifestos e imagens do PathoShift-CRC")
    tabelas: dict[str, pd.DataFrame] = {
        "train": ler_manifesto("train.csv"),
        "validation": ler_manifesto("validation.csv"),
    }

    print("Contagem de linhas:")
    for nome, ok in verificar_contagens(tabelas).items():
        print(f"  {nome}: {len(tabelas[nome])} linhas -> {'OK' if ok else 'DIVERGE do enunciado'}")

    print("Classes balanceadas:")
    print(f"  train: {'OK' if verificar_classes(tabelas['train'], 1000) else 'DIVERGE'}")
    print(f"  validation: {'OK' if verificar_classes(tabelas['validation'], 250) else 'DIVERGE'}")

    print("Imagens no disco:")
    total_ausentes: int = 0
    for nome, tabela in tabelas.items():
        ausentes: list[str] = verificar_imagens(tabela)
        total_ausentes += len(ausentes)
        print(f"  {nome}: {len(tabela) - len(ausentes)}/{len(tabela)} encontradas")
        # Mostra so os primeiros 5 ausentes para nao poluir a tela caso haja muitos.
        for image_id in ausentes[:5]:
            print(f"    ausente: {image_id}")

    print("Resultado final:", "OK" if total_ausentes == 0 else f"{total_ausentes} imagens ausentes")


# Executa main() apenas quando o arquivo e chamado diretamente (python -m src.data).
# Se outro modulo importar daqui, nada roda sozinho.
if __name__ == "__main__":
    main()
