"""Pre-processamento aplicado antes da extracao de caracteristicas.

Configuracoes (a mesma funcao e usada em treino, validacao e robustez):
  - "none":           imagem sem alteracao (baseline);
  - "median":         filtro de mediana 3x3, para reduzir ruido (modelo de restauracao g = h*f + n);
  - "stretch":        alargamento de contraste por canal RGB, percentis 1 e 99 levados para 0 e 255;
  - "median+stretch": primeiro a mediana, depois o alargamento.
"""

# Biblioteca nao nativa: OpenCV (cv2), usado para o filtro de mediana.
import cv2

# Biblioteca nao nativa: numpy, arrays numericos e percentis.
import numpy as np

# Configuracoes de pre-processamento, da mais simples para a mais completa (ordem usada na ablacao).
CONFIGURACOES: list[str] = ["none", "median", "stretch", "median+stretch"]

# Percentis que viram o preto (0) e o branco (255) no alargamento de contraste.
PERCENTIL_BAIXO: float = 1.0
PERCENTIL_ALTO: float = 99.0


# filtro_mediana: troca cada pixel pela mediana dos pixels da janela 3x3 ao redor, em cada canal.
# Entrada: imagem (np.ndarray uint8, H x W x 3, RGB).
# Saida: np.ndarray uint8 do mesmo formato, com menos ruido do tipo "sal e pimenta" e bordas preservadas.
def filtro_mediana(imagem: np.ndarray) -> np.ndarray:
    # cv2.medianBlur: funcao do OpenCV que aplica filtro de mediana; 3 e o lado da janela.
    return cv2.medianBlur(imagem, 3)


# alargar_contraste: reescala cada canal para que o percentil 1 vire 0 e o percentil 99 vire 255.
# Entrada: imagem (np.ndarray uint8, H x W x 3, RGB).
# Saida: np.ndarray uint8 do mesmo formato; valores abaixo do p1 ou acima do p99 ficam em 0 ou 255.
def alargar_contraste(imagem: np.ndarray) -> np.ndarray:
    saida: np.ndarray = np.empty_like(imagem)
    for canal in range(3):
        plano: np.ndarray = imagem[:, :, canal]
        # np.percentile: funcao do numpy que devolve o valor abaixo do qual cai a porcentagem dada
        # dos pixels; usar p1 e p99 (e nao min e max) evita que um unico pixel extremo decida a escala.
        baixo, alto = np.percentile(plano, [PERCENTIL_BAIXO, PERCENTIL_ALTO])
        # if alto <= baixo: separa um canal com contraste utilizavel de um canal quase constante
        # (ex.: fundo branco uniforme). Importa porque a divisao por zero geraria NaN e destruiria a imagem.
        if alto <= baixo:
            saida[:, :, canal] = plano
            continue
        escalado: np.ndarray = (plano.astype(np.float64) - baixo) / (alto - baixo) * 255.0
        # np.clip limita a [0, 255]; np.rint arredonda antes de voltar para uint8.
        saida[:, :, canal] = np.rint(np.clip(escalado, 0.0, 255.0)).astype(np.uint8)
    return saida


# aplicar_preprocessamento: aplica a configuracao escolhida a uma imagem.
# Entrada: imagem (np.ndarray uint8, H x W x 3, RGB) e configuracao (str, nome em CONFIGURACOES).
# Saida: np.ndarray uint8 do mesmo formato; em "none" e a propria imagem, sem copia.
def aplicar_preprocessamento(imagem: np.ndarray, configuracao: str) -> np.ndarray:
    if configuracao == "none":
        return imagem
    if configuracao == "median":
        return filtro_mediana(imagem)
    if configuracao == "stretch":
        return alargar_contraste(imagem)
    if configuracao == "median+stretch":
        return alargar_contraste(filtro_mediana(imagem))
    # raise ValueError: separa configuracoes conhecidas de um nome inesperado. Importa porque
    # cair em "none" por engano faria uma ablacao parecer igual ao baseline sem avisar.
    raise ValueError(f"Configuracao de pre-processamento desconhecida: {configuracao!r}")
