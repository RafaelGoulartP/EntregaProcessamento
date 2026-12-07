"""Etapa 2: analise inicial dos dados do PathoShift-CRC.

Gera, em results/explore/, as figuras e tabelas que respondem:
  1. As classes estao balanceadas?
  2. Todas as imagens tem o mesmo tamanho e tipo de pixel?
  3. Como sao as imagens de cada classe?
  4. As classes se distinguem pela cor? (justifica as caracteristicas do baseline)

Nada aqui treina modelo. Os rotulos vem apenas da coluna label do manifesto;
nenhuma informacao e tirada do nome do arquivo.
"""

# Biblioteca padrao: Counter conta ocorrencias de valores iguais; json grava dicionarios em texto.
import json
from collections import Counter
from pathlib import Path

# Biblioteca nao nativa: matplotlib. O modulo matplotlib e importado so para escolher o "backend".
import matplotlib

# matplotlib.use("Agg"): funcao que escolhe o backend "Agg", que desenha direto em arquivo,
# sem abrir janela. Deve vir antes de importar pyplot.
matplotlib.use("Agg")

# matplotlib.pyplot: modulo do matplotlib com a interface para criar figuras e graficos.
import matplotlib.pyplot as plt

# Biblioteca nao nativa: numpy, arrays numericos (as imagens sao arrays).
import numpy as np

# Biblioteca nao nativa: OpenCV (cv2), leitura de imagens e conversao de espaco de cor.
import cv2

# Biblioteca nao nativa: pandas, tabelas (DataFrame).
import pandas as pd

# Reaproveita as constantes e funcoes do modulo de dados da etapa 1.
from src.data import CLASSES, RAIZ_PROJETO, ler_argumentos_caminhos, ler_imagem_rgb, ler_manifesto

# Seed fixa do projeto: toda aleatoriedade precisa ser reproduzivel.
SEED: int = 42

# Quantas imagens por classe entram na analise de cor (amostra do treino).
N_AMOSTRA_COR: int = 100

# Quantos exemplos por classe aparecem na grade de exemplos.
N_EXEMPLOS: int = 5

# Pasta onde as figuras e tabelas desta etapa sao gravadas.
PASTA_SAIDA: Path = RAIZ_PROJETO / "results" / "explore"


# medir_dimensoes: le todas as imagens de um manifesto e conta formatos e tipos de pixel.
# Entrada: tabela (pd.DataFrame), manifesto com a coluna image_path.
# Saida: dict[str, int] mapeando "formato / dtype" para quantas imagens tem aquele perfil.
def medir_dimensoes(tabela: pd.DataFrame) -> dict[str, int]:
    perfis: Counter[str] = Counter()
    for caminho in tabela["image_path"]:
        imagem: np.ndarray = ler_imagem_rgb(caminho)
        # ndarray.shape e ndarray.dtype: atributos do numpy com o formato e o tipo numerico do array.
        perfis[f"{imagem.shape} / {imagem.dtype}"] += 1
    return dict(perfis)


# plotar_distribuicao: grafico de barras com o numero de imagens por classe em treino e validacao.
# Entrada: treino e validacao (pd.DataFrame), os manifestos; destino (Path), arquivo PNG de saida.
# Saida: None; grava a figura em disco.
def plotar_distribuicao(treino: pd.DataFrame, validacao: pd.DataFrame, destino: Path) -> None:
    # value_counts: metodo do pandas que conta linhas por valor; reindex fixa a ordem das classes.
    n_treino: pd.Series = treino["label"].value_counts().reindex(CLASSES)
    n_validacao: pd.Series = validacao["label"].value_counts().reindex(CLASSES)
    # plt.subplots: funcao que cria a figura (fig) e os eixos (eixos) onde se desenha.
    fig, eixos = plt.subplots(1, 2, figsize=(11, 3.6))
    for eixo, contagem, titulo in zip(eixos, (n_treino, n_validacao), ("Treino (9.000)", "Validacao (2.250)")):
        # Axes.bar: metodo do matplotlib que desenha barras verticais.
        eixo.bar(CLASSES, contagem.to_numpy())
        eixo.set_title(titulo)
        eixo.set_ylabel("imagens")
    fig.tight_layout()
    # Figure.savefig: metodo que grava a figura em arquivo; dpi controla a resolucao.
    fig.savefig(destino, dpi=150)
    # plt.close: libera a memoria da figura depois de salva.
    plt.close(fig)


# plotar_exemplos: grade com N_EXEMPLOS imagens sorteadas de cada classe (uma classe por linha).
# Entrada: tabela (pd.DataFrame), manifesto de treino; destino (Path), PNG de saida.
# Saida: None; grava a figura em disco.
def plotar_exemplos(tabela: pd.DataFrame, destino: Path) -> None:
    # np.random.default_rng: funcao do numpy que cria um gerador aleatorio reprodutivel pela seed.
    gerador: np.random.Generator = np.random.default_rng(SEED)
    fig, eixos = plt.subplots(len(CLASSES), N_EXEMPLOS, figsize=(N_EXEMPLOS * 1.7, len(CLASSES) * 1.7))
    for i, classe in enumerate(CLASSES):
        linhas: pd.DataFrame = tabela[tabela["label"] == classe]
        # Generator.choice: metodo do numpy que sorteia posicoes sem repeticao (replace=False).
        posicoes: np.ndarray = gerador.choice(len(linhas), size=N_EXEMPLOS, replace=False)
        for j, posicao in enumerate(posicoes):
            eixo = eixos[i, j]
            # Axes.imshow: metodo que mostra um array como imagem.
            eixo.imshow(ler_imagem_rgb(linhas.iloc[posicao]["image_path"]))
            eixo.set_xticks([])
            eixo.set_yticks([])
        # Axes.set_ylabel: rotulo da linha, com o nome da classe.
        eixos[i, 0].set_ylabel(classe, rotation=0, labelpad=22, fontsize=10)
    fig.tight_layout()
    fig.savefig(destino, dpi=150)
    plt.close(fig)


# amostrar_por_classe: sorteia n imagens de cada classe, de forma reprodutivel.
# Entrada: tabela (pd.DataFrame), manifesto; n (int), imagens por classe.
# Saida: pd.DataFrame com 9 * n linhas (as imagens sorteadas).
def amostrar_por_classe(tabela: pd.DataFrame, n: int) -> pd.DataFrame:
    # DataFrame.groupby + sample: agrupa por classe e sorteia n linhas de cada grupo;
    # random_state fixa a seed para o sorteio ser sempre o mesmo.
    amostra: pd.DataFrame = tabela.groupby("label", group_keys=False).sample(n=n, random_state=SEED)
    return amostra


# histograma_normalizado: histograma de um canal, dividido pela soma (vira distribuicao, soma 1).
# Entrada: imagem (np.ndarray uint8, H x W x 3), canal (int, 0 a 2), n_bins (int), limite (int,
# valor maximo do canal: 256 para RGB, 180 para o H do HSV no OpenCV).
# Saida: np.ndarray float de tamanho n_bins, com as proporcoes de pixels em cada faixa.
def histograma_normalizado(imagem: np.ndarray, canal: int, n_bins: int, limite: int) -> np.ndarray:
    # cv2.calcHist: funcao do OpenCV que conta quantos pixels caem em cada faixa de valores.
    contagem: np.ndarray = cv2.calcHist([imagem], [canal], None, [n_bins], [0, limite]).flatten()
    return contagem / contagem.sum()


# plotar_histogramas_cor: histograma medio por classe, em RGB e em HSV, e tabela de media/desvio.
# Entrada: tabela (pd.DataFrame), manifesto de treino; pasta (Path), onde gravar as saidas.
# Saida: pd.DataFrame com media e desvio de cada canal RGB por classe (tambem gravada em CSV).
def plotar_histogramas_cor(tabela: pd.DataFrame, pasta: Path) -> pd.DataFrame:
    amostra: pd.DataFrame = amostrar_por_classe(tabela, N_AMOSTRA_COR)
    # Espacos de cor analisados: nome, funcao de conversao (None = ja esta em RGB),
    # nomes dos canais, limite de cada canal.
    espacos: list[tuple[str, int | None, list[str], list[int]]] = [
        ("RGB", None, ["R", "G", "B"], [256, 256, 256]),
        ("HSV", cv2.COLOR_RGB2HSV, ["H", "S", "V"], [180, 256, 256]),
    ]
    linhas_estatisticas: list[dict[str, float | str]] = []
    N_BINS: int = 32

    # histogramas[espaco][classe] = lista de histogramas (um por imagem) de cada canal.
    histogramas: dict[str, dict[str, list[list[np.ndarray]]]] = {
        nome: {c: [[], [], []] for c in CLASSES} for nome, *_ in espacos
    }
    for _, linha in amostra.iterrows():
        classe: str = linha["label"]
        rgb: np.ndarray = ler_imagem_rgb(linha["image_path"])
        # ndarray.reshape(-1, 3): junta altura x largura numa lista de pixels com 3 canais.
        pixels: np.ndarray = rgb.reshape(-1, 3).astype(np.float64)
        # ndarray.mean e ndarray.std: media e desvio padrao ao longo dos pixels, por canal.
        medias: np.ndarray = pixels.mean(axis=0)
        desvios: np.ndarray = pixels.std(axis=0)
        linhas_estatisticas.append({
            "label": classe,
            "R_media": medias[0], "G_media": medias[1], "B_media": medias[2],
            "R_desvio": desvios[0], "G_desvio": desvios[1], "B_desvio": desvios[2],
        })
        for nome, conversao, _, limites in espacos:
            imagem: np.ndarray = rgb if conversao is None else cv2.cvtColor(rgb, conversao)
            for canal in range(3):
                histogramas[nome][classe][canal].append(
                    histograma_normalizado(imagem, canal, N_BINS, limites[canal]))

    for nome, _, canais, limites in espacos:
        fig, eixos = plt.subplots(3, 3, figsize=(11, 8), sharey=True)
        for eixo, classe in zip(eixos.flatten(), CLASSES):
            for canal, nome_canal in enumerate(canais):
                # np.mean(axis=0): media dos histogramas das 100 imagens da classe.
                media: np.ndarray = np.mean(histogramas[nome][classe][canal], axis=0)
                # Axes.plot: metodo que desenha uma linha; o eixo x vai de 0 ao limite do canal.
                eixo.plot(np.linspace(0, limites[canal], N_BINS), media, label=nome_canal)
            eixo.set_title(classe)
        eixos[0, 0].legend(fontsize=8)
        fig.suptitle(f"Histograma medio por classe - {nome} ({N_AMOSTRA_COR} imagens/classe, treino)")
        fig.tight_layout()
        fig.savefig(pasta / f"histogramas_{nome.lower()}.png", dpi=150)
        plt.close(fig)

    # pd.DataFrame(...).groupby(...).mean(): media das estatisticas de cada imagem, por classe.
    resumo: pd.DataFrame = pd.DataFrame(linhas_estatisticas).groupby("label").mean().reindex(CLASSES)
    # DataFrame.to_csv: metodo que grava a tabela em CSV.
    resumo.round(2).to_csv(pasta / "cor_por_classe.csv", encoding="utf-8")
    return resumo


# main: executa toda a analise inicial e grava os resultados.
# Entrada: nenhuma. Saida: None; imprime um resumo e grava arquivos em results/explore/.
def main() -> None:
    ler_argumentos_caminhos("Etapa 2: analise inicial dos dados")
    # Path.mkdir: metodo que cria a pasta; parents/exist_ok evitam erro se ela ja existir.
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    treino: pd.DataFrame = ler_manifesto("train.csv")
    validacao: pd.DataFrame = ler_manifesto("validation.csv")
    robustez: pd.DataFrame = ler_manifesto("robustness.csv")

    print("Dimensoes e tipo de pixel:")
    perfis: dict[str, dict[str, int]] = {
        "train": medir_dimensoes(treino),
        "validation": medir_dimensoes(validacao),
    }
    for nome, perfil in perfis.items():
        print(f"  {nome}: {perfil}")

    plotar_distribuicao(treino, validacao, PASTA_SAIDA / "distribuicao_classes.png")
    plotar_exemplos(treino, PASTA_SAIDA / "exemplos_por_classe.png")
    resumo: pd.DataFrame = plotar_histogramas_cor(treino, PASTA_SAIDA)

    perturbacoes: dict[str, int] = robustez["perturbation"].value_counts().to_dict()
    print("Perturbacoes no robustness.csv:", perturbacoes)
    print("Cor media por classe (RGB, 0-255):")
    print(resumo[["R_media", "G_media", "B_media"]].round(1).to_string())

    # json.dump: grava um dicionario em arquivo de texto JSON.
    with open(PASTA_SAIDA / "resumo.json", "w", encoding="utf-8") as arquivo:
        json.dump({"perfis_imagem": perfis, "perturbacoes": perturbacoes}, arquivo, indent=2, ensure_ascii=False)
    print(f"Arquivos gravados em {PASTA_SAIDA}")


# Executa main() apenas quando o arquivo e chamado diretamente (python -m src.explore).
if __name__ == "__main__":
    main()
