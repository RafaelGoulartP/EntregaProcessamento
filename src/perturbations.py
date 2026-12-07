"""Etapa 3: as 4 perturbacoes do robustness.csv, aplicadas de forma deterministica.

Cada perturbacao recebe uma imagem RGB uint8 (224x224x3) e devolve outra imagem RGB uint8
do mesmo formato. Os parametros e a seed vem da linha do robustness.csv; nada e sorteado
fora dela, entao rodar duas vezes gera exatamente a mesma imagem.

Interpretacao escolhida para brightness_contrast (o enunciado nao a define):
trabalhar em escala [0, 1] com  saida = clip(imagem * contrast + brightness, 0, 1).
"""

# Biblioteca nao nativa: OpenCV (cv2), usado para JPEG e desfoque gaussiano.
import cv2

# Biblioteca nao nativa: numpy, arrays numericos e gerador aleatorio.
import numpy as np

# Biblioteca nao nativa: pandas, tabela do robustness.csv.
import pandas as pd

from src.data import ler_argumentos_caminhos, ler_imagem_rgb, ler_manifesto


# ler_parametros: converte o texto da coluna parameters em um dicionario de numeros.
# Entrada: texto (str), no formato "chave=valor;chave=valor", ex.: "brightness=0.15;contrast=1.20".
# Saida: dict[str, float] mapeando cada chave ao seu valor numerico.
def ler_parametros(texto: str) -> dict[str, float]:
    parametros: dict[str, float] = {}
    for par in texto.split(";"):
        # if "=" not in par: separa um par bem formado ("chave=valor") de um texto quebrado.
        # Importa porque um parametro mal lido mudaria a perturbacao em silencio e invalidaria
        # a comparacao de robustez.
        if "=" not in par:
            raise ValueError(f"Parametro mal formado: {par!r} em {texto!r}")
        chave, valor = par.split("=", maxsplit=1)
        parametros[chave.strip()] = float(valor)
    return parametros


# brilho_contraste: muda brilho e contraste em escala [0, 1].
# Entrada: imagem (np.ndarray uint8, H x W x 3), brightness (float, soma aplicada, ex.: 0.15)
# e contrast (float, fator multiplicativo, ex.: 1.20).
# Saida: np.ndarray uint8 do mesmo formato, com saida = clip(imagem * contrast + brightness, 0, 1).
def brilho_contraste(imagem: np.ndarray, brightness: float, contrast: float) -> np.ndarray:
    # ndarray.astype: metodo do numpy que converte o tipo numerico; aqui uint8 vira float64
    # em [0, 1], porque a conta pode passar de 255 e estouraria o uint8.
    escala01: np.ndarray = imagem.astype(np.float64) / 255.0
    # np.clip: funcao do numpy que limita os valores ao intervalo [0, 1].
    saida: np.ndarray = np.clip(escala01 * contrast + brightness, 0.0, 1.0)
    # np.rint: funcao do numpy que arredonda para o inteiro mais proximo (evita truncar para baixo).
    return np.rint(saida * 255.0).astype(np.uint8)


# compressao_jpeg: comprime e descomprime a imagem em JPEG, gerando os artefatos de blocos.
# Entrada: imagem (np.ndarray uint8, H x W x 3, RGB) e quality (int, 0 a 100; menor = pior).
# Saida: np.ndarray uint8 do mesmo formato, RGB, ja degradada pela compressao.
def compressao_jpeg(imagem: np.ndarray, quality: int) -> np.ndarray:
    # cv2.cvtColor: funcao que converte espaco de cor; o OpenCV espera BGR para codificar JPEG.
    bgr: np.ndarray = cv2.cvtColor(imagem, cv2.COLOR_RGB2BGR)
    # cv2.imencode: funcao do OpenCV que codifica a imagem em memoria; devolve (sucesso, bytes).
    # cv2.IMWRITE_JPEG_QUALITY: constante do OpenCV que escolhe o parametro de qualidade.
    sucesso, bytes_jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    # if not sucesso: separa codificacao bem-sucedida de falha. Importa porque seguir adiante
    # com bytes vazios geraria uma imagem invalida sem aviso.
    if not sucesso:
        raise RuntimeError("cv2.imencode falhou ao codificar o JPEG")
    # cv2.imdecode: funcao do OpenCV que decodifica bytes de imagem de volta para um array.
    decodificada: np.ndarray = cv2.imdecode(bytes_jpeg, cv2.IMREAD_COLOR)
    return cv2.cvtColor(decodificada, cv2.COLOR_BGR2RGB)


# desfoque_gaussiano: suaviza a imagem com um filtro gaussiano (passa-baixas).
# Entrada: imagem (np.ndarray uint8, H x W x 3) e sigma (float, desvio padrao do filtro, em pixels).
# Saida: np.ndarray uint8 do mesmo formato, desfocado.
def desfoque_gaussiano(imagem: np.ndarray, sigma: float) -> np.ndarray:
    # cv2.GaussianBlur: funcao do OpenCV que aplica o filtro gaussiano. ksize=(0, 0) manda o
    # OpenCV calcular o tamanho da janela a partir do sigma, em vez de fixa-lo na mao.
    return cv2.GaussianBlur(imagem, ksize=(0, 0), sigmaX=sigma)


# ruido_gaussiano: soma ruido normal (media 0) a cada pixel e cada canal.
# Entrada: imagem (np.ndarray uint8, H x W x 3), stddev (float, desvio do ruido na escala 0-255)
# e seed (int, semente do gerador, vem da linha do robustness.csv).
# Saida: np.ndarray uint8 do mesmo formato, ruidoso. Mesma seed, mesma imagem: resultado identico.
def ruido_gaussiano(imagem: np.ndarray, stddev: float, seed: int) -> np.ndarray:
    # np.random.default_rng: funcao do numpy que cria um gerador aleatorio reprodutivel pela seed.
    gerador: np.random.Generator = np.random.default_rng(seed)
    # Generator.normal: metodo que sorteia valores de uma distribuicao normal (media, desvio, formato).
    ruido: np.ndarray = gerador.normal(0.0, stddev, size=imagem.shape)
    # clip limita a [0, 255] para nao estourar o uint8; rint arredonda antes da conversao.
    saida: np.ndarray = np.clip(imagem.astype(np.float64) + ruido, 0.0, 255.0)
    return np.rint(saida).astype(np.uint8)


# aplicar_perturbacao: escolhe e aplica a perturbacao descrita por uma linha do robustness.csv.
# Entrada: imagem (np.ndarray uint8, H x W x 3, a imagem-fonte original), perturbacao (str, uma de
# brightness_contrast / jpeg / gaussian_blur / gaussian_noise), parametros (str, coluna parameters)
# e seed (int, coluna seed).
# Saida: np.ndarray uint8 do mesmo formato, perturbado.
def aplicar_perturbacao(imagem: np.ndarray, perturbacao: str, parametros: str, seed: int) -> np.ndarray:
    valores: dict[str, float] = ler_parametros(parametros)
    if perturbacao == "brightness_contrast":
        return brilho_contraste(imagem, valores["brightness"], valores["contrast"])
    if perturbacao == "jpeg":
        return compressao_jpeg(imagem, int(valores["quality"]))
    if perturbacao == "gaussian_blur":
        return desfoque_gaussiano(imagem, valores["sigma"])
    if perturbacao == "gaussian_noise":
        return ruido_gaussiano(imagem, valores["stddev"], seed)
    # raise ValueError: separa perturbacoes conhecidas de um nome inesperado. Importa porque
    # ignorar uma perturbacao deixaria linhas do robustness.csv sem degradacao, inflando o resultado.
    raise ValueError(f"Perturbacao desconhecida: {perturbacao!r}")


# perturbar_linha: le a imagem-fonte de uma linha do robustness.csv e aplica a perturbacao dela.
# Entrada: linha (pd.Series), uma linha do robustness.csv (colunas source_image_path, perturbation,
# parameters, seed).
# Saida: np.ndarray uint8 RGB, a imagem perturbada correspondente a esse image_id.
def perturbar_linha(linha: pd.Series) -> np.ndarray:
    original: np.ndarray = ler_imagem_rgb(linha["source_image_path"])
    return aplicar_perturbacao(original, linha["perturbation"], linha["parameters"], int(linha["seed"]))


# ler_robustez: le o robustness.csv.
# Entrada: nenhuma. Saida: pd.DataFrame com as 2.250 linhas do manifesto de robustez.
def ler_robustez() -> pd.DataFrame:
    return ler_manifesto("robustness.csv")


# verificar_perturbacoes: aplica as 2.250 perturbacoes e confere formato, tipo e determinismo.
# Entrada: nenhuma. Saida: bool, True se todas as checagens passaram.
def verificar_perturbacoes() -> bool:
    tabela: pd.DataFrame = ler_robustez()
    formato_ok: bool = True
    iguais_ao_original: int = 0
    for _, linha in tabela.iterrows():
        resultado: np.ndarray = perturbar_linha(linha)
        # Confere que a saida mantem 224x224x3 uint8; outro formato quebraria a extracao de caracteristicas.
        if resultado.shape != (224, 224, 3) or resultado.dtype != np.uint8:
            formato_ok = False
        # np.array_equal: funcao do numpy que compara dois arrays elemento a elemento.
        if np.array_equal(resultado, ler_imagem_rgb(linha["source_image_path"])):
            iguais_ao_original += 1
    # Determinismo: duas execucoes da mesma linha precisam dar bytes identicos (testa 1 de cada tipo).
    deterministico: bool = True
    for _, grupo in tabela.groupby("perturbation"):
        linha = grupo.iloc[0]
        if not np.array_equal(perturbar_linha(linha), perturbar_linha(linha)):
            deterministico = False
    print(f"Formato 224x224x3 uint8 em todas: {formato_ok}")
    print(f"Imagens que ficaram identicas a original (esperado 0): {iguais_ao_original}")
    print(f"Determinismo (mesma linha, mesmo resultado): {deterministico}")
    return formato_ok and deterministico and iguais_ao_original == 0


# main: roda as verificacoes das perturbacoes. Entrada: nenhuma. Saida: None.
def main() -> None:
    ler_argumentos_caminhos("Etapa 3: verifica as 4 perturbacoes do robustness.csv")
    print("Resultado final:", "OK" if verificar_perturbacoes() else "FALHOU")


# Executa main() apenas quando chamado diretamente (python -m src.perturbations).
if __name__ == "__main__":
    main()
