"""Figuras do relatorio. Nesta etapa: exemplo de cada perturbacao do robustness.csv.

As figuras das etapas seguintes (matrizes de confusao, grade de acertos e erros) entram aqui.
"""

from pathlib import Path

# Biblioteca nao nativa: matplotlib. matplotlib.use("Agg") escolhe o backend que desenha direto
# em arquivo, sem abrir janela; precisa vir antes de importar pyplot.
import matplotlib

matplotlib.use("Agg")

# matplotlib.pyplot: modulo do matplotlib com a interface para criar figuras e graficos.
import matplotlib.pyplot as plt

# Biblioteca nao nativa: OpenCV (cv2), usado aqui para calcular o PSNR.
import cv2

# Biblioteca nao nativa: numpy, arrays numericos.
import numpy as np

# Biblioteca nao nativa: pandas, tabela do robustness.csv.
import pandas as pd

from src.data import CLASSES, RAIZ_PROJETO, ler_argumentos_caminhos, ler_imagem_rgb
from src.perturbations import aplicar_perturbacao, ler_robustez, perturbar_linha
from src.preprocess import CONFIGURACOES, aplicar_preprocessamento

# Pasta onde as figuras desta etapa sao gravadas.
PASTA_SAIDA: Path = RAIZ_PROJETO / "results" / "perturbations"

# Ordem e nome legivel das perturbacoes na figura.
PERTURBACOES: dict[str, str] = {
    "brightness_contrast": "Brilho/contraste (b=0.15, c=1.20)",
    "jpeg": "JPEG (qualidade 35)",
    "gaussian_blur": "Desfoque gaussiano (sigma=1.2)",
    "gaussian_noise": "Ruido gaussiano (desvio=12)",
}

# Fator que multiplica a diferenca absoluta para ela ficar visivel na figura.
GANHO_DIFERENCA: int = 5

# Lado, em pixels, do recorte ampliado (a ampliacao deixa blocos de JPEG e ruido visiveis).
LADO_ZOOM: int = 48


# plotar_perturbacoes: figura com uma linha por perturbacao: original, perturbada, recorte
# ampliado e mapa de diferenca.
# Entrada: tabela (pd.DataFrame), o robustness.csv; destino (Path), PNG de saida; classe (str),
# classe da qual sai o exemplo de cada linha (so para escolher uma imagem com textura visivel).
# Saida: None; grava a figura em disco.
def plotar_perturbacoes(tabela: pd.DataFrame, destino: Path, classe: str = "TUM") -> None:
    fig, eixos = plt.subplots(len(PERTURBACOES), 4, figsize=(11, 11.5))
    inicio: int = (224 - LADO_ZOOM) // 2
    for i, (nome, titulo) in enumerate(PERTURBACOES.items()):
        # Seleciona a primeira linha do manifesto com essa perturbacao e essa classe.
        linha: pd.Series = tabela[(tabela["perturbation"] == nome) & (tabela["label"] == classe)].iloc[0]
        original: np.ndarray = ler_imagem_rgb(linha["source_image_path"])
        perturbada: np.ndarray = perturbar_linha(linha)
        # np.abs sobre int16: converte antes para nao dar volta de uint8 ao subtrair; depois
        # multiplica pelo ganho e limita a 255 para exibir.
        diferenca: np.ndarray = np.abs(original.astype(np.int16) - perturbada.astype(np.int16))
        mapa: np.ndarray = np.clip(diferenca * GANHO_DIFERENCA, 0, 255).astype(np.uint8)
        # cv2.PSNR: funcao do OpenCV que mede o quanto duas imagens diferem (em dB; menor = mais diferentes).
        psnr: float = float(cv2.PSNR(original, perturbada))
        recorte: np.ndarray = perturbada[inicio:inicio + LADO_ZOOM, inicio:inicio + LADO_ZOOM]
        paineis: list[tuple[np.ndarray, str]] = [
            (original, "original"),
            (perturbada, f"{titulo}\nPSNR {psnr:.1f} dB"),
            (recorte, f"recorte {LADO_ZOOM}x{LADO_ZOOM} ampliado"),
            (mapa, f"|diferenca| x{GANHO_DIFERENCA}"),
        ]
        for j, (painel, rotulo) in enumerate(paineis):
            eixo = eixos[i, j]
            # Axes.imshow: metodo que mostra um array como imagem; interpolation="nearest" mantem
            # os pixels como quadrados, sem suavizar a ampliacao.
            eixo.imshow(painel, interpolation="nearest")
            eixo.set_title(rotulo, fontsize=9)
            eixo.set_xticks([])
            eixo.set_yticks([])
    fig.tight_layout()
    # Figure.savefig: metodo que grava a figura em arquivo; plt.close libera a memoria.
    fig.savefig(destino, dpi=150)
    plt.close(fig)


# plotar_matriz_confusao: desenha a matriz de confusao com contagens e cor proporcional a taxa por linha.
# Entrada: matriz (np.ndarray int, 9 x 9; linha = classe real, coluna = classe prevista, ordem CLASSES),
# destino (Path, PNG de saida) e titulo (str).
# Saida: None; grava a figura em disco.
def plotar_matriz_confusao(matriz: np.ndarray, destino: Path, titulo: str) -> None:
    # Normaliza cada linha pela soma (taxa de acerto/erro por classe real); max(1) evita dividir por zero.
    taxas: np.ndarray = matriz / np.maximum(matriz.sum(axis=1, keepdims=True), 1)
    fig, eixo = plt.subplots(figsize=(7.2, 6.4))
    # Axes.imshow: metodo que mostra uma matriz como mapa de cor; vmin/vmax fixam a escala em 0-1.
    imagem = eixo.imshow(taxas, cmap="Blues", vmin=0.0, vmax=1.0)
    eixo.set_xticks(range(len(CLASSES)), CLASSES)
    eixo.set_yticks(range(len(CLASSES)), CLASSES)
    eixo.set_xlabel("classe prevista")
    eixo.set_ylabel("classe real")
    eixo.set_title(titulo)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            # Axes.text: metodo que escreve a contagem dentro da celula; branco em fundo escuro.
            eixo.text(j, i, str(int(matriz[i, j])), ha="center", va="center", fontsize=8,
                      color="white" if taxas[i, j] > 0.5 else "black")
    # Figure.colorbar: metodo que adiciona a barra de cores com a legenda da escala.
    fig.colorbar(imagem, ax=eixo, fraction=0.046, label="taxa por classe real")
    fig.tight_layout()
    fig.savefig(destino, dpi=150)
    plt.close(fig)


# plotar_queda_por_perturbacao: barras agrupadas com a queda de F1-macro por grupo e configuracao.
# Entrada: tabela (pd.DataFrame com colunas grupo, configuracao, queda, queda_ic95_baixo,
# queda_ic95_alto) e destino (Path, PNG de saida).
# Saida: None; grava a figura. As barras de erro sao o intervalo de 95% do bootstrap.
def plotar_queda_por_perturbacao(tabela: pd.DataFrame, destino: Path) -> None:
    grupos: list[str] = list(dict.fromkeys(tabela["grupo"]))
    configuracoes: list[str] = list(dict.fromkeys(tabela["configuracao"]))
    largura: float = 0.8 / len(configuracoes)
    fig, eixo = plt.subplots(figsize=(10, 4.6))
    for k, config in enumerate(configuracoes):
        parte: pd.DataFrame = tabela[tabela["configuracao"] == config].set_index("grupo").loc[grupos]
        posicoes: np.ndarray = np.arange(len(grupos)) + (k - (len(configuracoes) - 1) / 2) * largura
        erro: np.ndarray = np.vstack([parte["queda"] - parte["queda_ic95_baixo"], parte["queda_ic95_alto"] - parte["queda"]])
        # Axes.bar: metodo que desenha barras; yerr desenha as barras de erro (intervalo de 95%).
        eixo.bar(posicoes, parte["queda"], width=largura, yerr=erro, capsize=2, label=config)
    eixo.set_xticks(range(len(grupos)), grupos)
    eixo.set_ylabel("queda de F1-macro (validacao - robustez)")
    eixo.set_title("Queda de F1-macro por perturbacao (menor = mais robusto)")
    eixo.legend()
    fig.tight_layout()
    fig.savefig(destino, dpi=150)
    plt.close(fig)


# plotar_grade: grade de imagens, cada uma com a classe real, a prevista e a confianca no titulo.
# Entrada: blocos (list[tuple[np.ndarray, str, str, float]]: imagem RGB, classe real, classe prevista,
# confianca), n_colunas (int), destino (Path, PNG de saida) e titulo (str).
# Saida: None; grava a figura. Titulo verde = acerto; vermelho = erro.
def plotar_grade(blocos: list[tuple[np.ndarray, str, str, float]], n_colunas: int, destino: Path, titulo: str) -> None:
    n_linhas: int = -(-len(blocos) // n_colunas)  # divisao com arredondamento para cima
    fig, eixos = plt.subplots(n_linhas, n_colunas, figsize=(n_colunas * 1.9, n_linhas * 2.25), squeeze=False)
    for eixo in eixos.flatten():
        eixo.axis("off")
    for eixo, (imagem, real, prevista, confianca) in zip(eixos.flatten(), blocos):
        eixo.imshow(imagem)
        # Axes.set_title: titulo de cada celula, verde se acertou e vermelho se errou.
        eixo.set_title(f"real {real}\nprev {prevista} ({confianca:.2f})", fontsize=7,
                       color="green" if real == prevista else "red")
    fig.suptitle(titulo, fontsize=10)
    fig.tight_layout()
    fig.savefig(destino, dpi=150)
    plt.close(fig)


# plotar_mapas_perturbacao: dois mapas de calor lado a lado: revocacao por classe e perturbacao, e
# para onde as previsoes vao (porcentagem de previsoes de cada classe) em cada perturbacao.
# Entrada: revocacao e distribuicao (pd.DataFrame, 9 classes nas linhas, perturbacoes nas colunas,
# valores entre 0 e 1) e destino (Path, PNG de saida).
# Saida: None; grava a figura.
def plotar_mapas_perturbacao(revocacao: pd.DataFrame, distribuicao: pd.DataFrame, destino: Path) -> None:
    fig, eixos = plt.subplots(1, 2, figsize=(11, 4.6))
    for eixo, tabela, titulo in ((eixos[0], revocacao, "Revocacao (acerto) por classe real"),
                                 (eixos[1], distribuicao, "Para onde vao as previsoes (% por classe prevista)")):
        # Axes.imshow: mostra a tabela como mapa de cor (escala fixa de 0 a 1).
        imagem = eixo.imshow(tabela.to_numpy(), cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
        eixo.set_xticks(range(tabela.shape[1]), tabela.columns, rotation=20, fontsize=8)
        eixo.set_yticks(range(tabela.shape[0]), tabela.index)
        eixo.set_title(titulo, fontsize=10)
        for i in range(tabela.shape[0]):
            for j in range(tabela.shape[1]):
                valor: float = float(tabela.iat[i, j])
                eixo.text(j, i, f"{valor:.2f}", ha="center", va="center", fontsize=7,
                          color="white" if valor < 0.6 else "black")
        fig.colorbar(imagem, ax=eixo, fraction=0.046)
    fig.tight_layout()
    fig.savefig(destino, dpi=150)
    plt.close(fig)


# plotar_preprocessamento: mostra o efeito das 4 configuracoes em uma imagem limpa, uma com ruido e
# uma com brilho/contraste alterados (uma linha por situacao, uma coluna por configuracao).
# Entrada: imagem (np.ndarray uint8 RGB, a imagem limpa) e destino (Path, PNG de saida).
# Saida: None; grava a figura em disco.
def plotar_preprocessamento(imagem: np.ndarray, destino: Path) -> None:
    situacoes: list[tuple[str, np.ndarray]] = [
        ("limpa", imagem),
        ("com ruido (desvio 12)", aplicar_perturbacao(imagem, "gaussian_noise", "stddev=12", 42)),
        ("com brilho/contraste", aplicar_perturbacao(imagem, "brightness_contrast", "brightness=0.15;contrast=1.20", 42)),
    ]
    fig, eixos = plt.subplots(len(situacoes), len(CONFIGURACOES), figsize=(11, 8.4))
    for i, (nome_situacao, entrada) in enumerate(situacoes):
        for j, configuracao in enumerate(CONFIGURACOES):
            eixo = eixos[i, j]
            eixo.imshow(aplicar_preprocessamento(entrada, configuracao), interpolation="nearest")
            eixo.set_xticks([])
            eixo.set_yticks([])
            if i == 0:
                eixo.set_title(configuracao, fontsize=10)
        eixos[i, 0].set_ylabel(nome_situacao, fontsize=10)
    fig.tight_layout()
    fig.savefig(destino, dpi=150)
    plt.close(fig)


# main: gera as figuras das perturbacoes e do pre-processamento. Entrada: nenhuma. Saida: None.
def main() -> None:
    ler_argumentos_caminhos("Gera as figuras das perturbacoes e do pre-processamento")
    # Path.mkdir: metodo que cria a pasta; exist_ok evita erro se ela ja existir.
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    plotar_perturbacoes(ler_robustez(), PASTA_SAIDA / "exemplos_perturbacoes.png")
    print(f"Figura gravada em {PASTA_SAIDA / 'exemplos_perturbacoes.png'}")
    tabela: pd.DataFrame = ler_robustez()
    exemplo: pd.Series = tabela[tabela["label"] == "TUM"].iloc[0]
    plotar_preprocessamento(ler_imagem_rgb(exemplo["source_image_path"]), PASTA_SAIDA / "exemplos_preprocessamento.png")
    print(f"Figura gravada em {PASTA_SAIDA / 'exemplos_preprocessamento.png'}")


# Executa main() apenas quando chamado diretamente (python -m src.figures).
if __name__ == "__main__":
    main()
