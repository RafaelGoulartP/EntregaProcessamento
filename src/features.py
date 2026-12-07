"""Caracteristicas extraidas SOMENTE dos pixels (nada de nome de arquivo, caminho ou image_id).

Vetor de 57 valores por imagem:
  - 48 = histograma HSV, 16 faixas por canal (H, S, V), cada um normalizado para somar 1;
  -  6 = media e desvio padrao de cada canal HSV;
  -  3 = textura em tons de cinza: media e desvio da magnitude do Sobel e variancia do Laplaciano.
"""

import hashlib
import json
import time
from collections.abc import Callable, Iterable
from pathlib import Path

# Biblioteca nao nativa: OpenCV (cv2), conversao de cor e filtros (Sobel, Laplaciano).
import cv2

# Biblioteca nao nativa: numpy, arrays numericos.
import numpy as np

from src.preprocess import aplicar_preprocessamento

# Numero de faixas (bins) do histograma de cada canal HSV.
N_BINS: int = 16

# Valor maximo de cada canal HSV no OpenCV (uint8): H vai de 0 a 179, S e V de 0 a 255.
LIMITES_HSV: list[int] = [180, 256, 256]

# Nomes das 57 caracteristicas, na ordem em que aparecem no vetor.
NOMES_CARACTERISTICAS: list[str] = (
    [f"hist_{canal}_{i}" for canal in "HSV" for i in range(N_BINS)]
    + [f"{estat}_{canal}" for estat in ("media", "desvio") for canal in "HSV"]
    + ["sobel_media", "sobel_desvio", "laplaciano_var"]
)


# extrair_caracteristicas: calcula o vetor de 57 caracteristicas de uma imagem.
# Entrada: imagem (np.ndarray uint8, H x W x 3, RGB), ja pre-processada se for o caso.
# Saida: np.ndarray float64 de formato (57,), na ordem de NOMES_CARACTERISTICAS.
def extrair_caracteristicas(imagem: np.ndarray) -> np.ndarray:
    # cv2.cvtColor: funcao do OpenCV que converte o espaco de cor (aqui RGB -> HSV e RGB -> cinza).
    hsv: np.ndarray = cv2.cvtColor(imagem, cv2.COLOR_RGB2HSV)
    cinza: np.ndarray = cv2.cvtColor(imagem, cv2.COLOR_RGB2GRAY)

    histogramas: list[np.ndarray] = []
    for canal, limite in enumerate(LIMITES_HSV):
        # cv2.calcHist: funcao do OpenCV que conta quantos pixels caem em cada faixa de valores.
        contagem: np.ndarray = cv2.calcHist([hsv], [canal], None, [N_BINS], [0, limite]).flatten()
        # Divide pela soma: vira proporcao, independente do numero de pixels.
        histogramas.append(contagem / contagem.sum())

    # ndarray.reshape(-1, 3): junta altura x largura numa lista de pixels com 3 canais.
    pixels: np.ndarray = hsv.reshape(-1, 3).astype(np.float64)
    medias: np.ndarray = pixels.mean(axis=0)
    desvios: np.ndarray = pixels.std(axis=0)

    # cv2.Sobel: funcao do OpenCV que deriva a imagem (bordas); (1,0) = horizontal, (0,1) = vertical.
    # CV_64F: tipo float de 64 bits, necessario para guardar derivadas negativas.
    gx: np.ndarray = cv2.Sobel(cinza, cv2.CV_64F, 1, 0, ksize=3)
    gy: np.ndarray = cv2.Sobel(cinza, cv2.CV_64F, 0, 1, ksize=3)
    # np.hypot: funcao do numpy que calcula sqrt(gx^2 + gy^2), a magnitude do gradiente.
    magnitude: np.ndarray = np.hypot(gx, gy)
    # cv2.Laplacian: funcao do OpenCV que calcula a segunda derivada; sua variancia mede nitidez.
    laplaciano: np.ndarray = cv2.Laplacian(cinza, cv2.CV_64F)

    # np.concatenate: funcao do numpy que junta arrays 1D em um so vetor.
    return np.concatenate([
        *histogramas,
        medias,
        desvios,
        np.array([magnitude.mean(), magnitude.std(), laplaciano.var()]),
    ])


# extrair_matriz: extrai as caracteristicas de varias imagens, com pre-processamento.
# Entrada: imagens (Iterable[np.ndarray], cada uma uint8 RGB) e configuracao (str, ver preprocess.py).
# Saida: tupla (X, segundos): X e um np.ndarray float64 de formato (n_imagens, 57) e segundos
# (float) e o tempo gasto na extracao.
def extrair_matriz(imagens: Iterable[np.ndarray], configuracao: str) -> tuple[np.ndarray, float]:
    inicio: float = time.perf_counter()
    linhas: list[np.ndarray] = [
        extrair_caracteristicas(aplicar_preprocessamento(imagem, configuracao)) for imagem in imagens
    ]
    # np.vstack: funcao do numpy que empilha vetores 1D como linhas de uma matriz.
    return np.vstack(linhas), time.perf_counter() - inicio


# assinatura_do_codigo: identifica a versao do codigo que gera as caracteristicas.
# Entrada: nenhuma. Saida: str com 8 caracteres hexadecimais (hash de features.py, preprocess.py, perturbations.py e data.py).
# Importa porque o cache em .npy precisa ser invalidado sozinho quando o codigo muda.
def assinatura_do_codigo() -> str:
    pasta: Path = Path(__file__).resolve().parent
    conteudo: bytes = b"".join((pasta / nome).read_bytes() for nome in ("features.py", "preprocess.py", "perturbations.py", "data.py"))
    return hashlib.sha256(conteudo).hexdigest()[:8]


# carregar_ou_extrair: devolve as caracteristicas do cache (.npy) ou as calcula e grava.
# Entrada: pasta_cache (Path), onde ficam os arquivos; nome (str, ex.: "none_train"); gerador_imagens
# (callable sem argumentos que devolve as imagens; so e chamado se faltar cache); configuracao (str);
# recalcular (bool, True ignora o cache).
# Saida: tupla (X, segundos): matriz de caracteristicas e tempo de extracao (o original, mesmo se veio do cache).
def carregar_ou_extrair(pasta_cache: Path, nome: str, gerador_imagens: Callable[[], Iterable[np.ndarray]],
                        configuracao: str, recalcular: bool = False) -> tuple[np.ndarray, float]:
    pasta_cache.mkdir(parents=True, exist_ok=True)
    base: Path = pasta_cache / f"features_{nome}_{assinatura_do_codigo()}"
    arquivo_npy: Path = base.with_suffix(".npy")
    arquivo_meta: Path = base.with_suffix(".json")
    if arquivo_npy.exists() and arquivo_meta.exists() and not recalcular:
        # np.load: funcao do numpy que le um arquivo .npy.
        X: np.ndarray = np.load(arquivo_npy)
        segundos: float = json.loads(arquivo_meta.read_text(encoding="utf-8"))["segundos_extracao"]
        return X, segundos
    X, segundos = extrair_matriz(gerador_imagens(), configuracao)
    # np.save: funcao do numpy que grava o array em .npy.
    np.save(arquivo_npy, X)
    arquivo_meta.write_text(json.dumps({"segundos_extracao": segundos}), encoding="utf-8")
    return X, segundos
