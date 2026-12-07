# cv2 (OpenCV, pacote `opencv-python`)

Biblioteca de **visão computacional**. Aqui serve para ler imagens, converter espaços de cor, filtrar e
(de)comprimir em JPEG. Ela trabalha com canais em ordem **BGR**; o projeto converte para RGB na leitura
(`data.ler_imagem_rgb`) e de volta para BGR só na hora de codificar JPEG.

| Item | Tipo | O que faz | Recebe | Devolve | Onde |
|---|---|---|---|---|---|
| `cv2.imread(caminho, flag)` | função | lê uma imagem do disco | caminho e `cv2.IMREAD_COLOR` | array BGR, ou `None` se falhar | `data.py` |
| `cv2.cvtColor(img, código)` | função | converte o espaço de cor | imagem e um código `COLOR_*` | nova imagem | `data.py`, `features.py`, `perturbations.py`, `explore.py` |
| `cv2.COLOR_BGR2RGB`, `COLOR_RGB2BGR` | constantes | trocam a ordem dos canais | — | — | `data.py`, `perturbations.py` |
| `cv2.COLOR_RGB2HSV` | constante | RGB → HSV (H de 0 a 179; S e V de 0 a 255, em `uint8`) | — | — | `features.py`, `explore.py` |
| `cv2.COLOR_RGB2GRAY` | constante | RGB → tons de cinza | — | — | `features.py` |
| `cv2.calcHist([img], [canal], None, [bins], [0, limite])` | função | conta pixels por faixa de valores de um canal (histograma) | imagem, canal, nº de faixas, intervalo | array `(bins, 1)` | `features.py`, `explore.py` |
| `cv2.Sobel(img, tipo, dx, dy, ksize)` | função | derivada espacial: mede a força das bordas na horizontal `(1,0)` ou vertical `(0,1)` | imagem cinza, `cv2.CV_64F`, ordem das derivadas, tamanho da janela | gradiente (decimal, com sinal) | `features.py` |
| `cv2.Laplacian(img, tipo)` | função | segunda derivada; destaca bordas e detalhes finos | imagem cinza, `cv2.CV_64F` | imagem filtrada | `features.py` |
| `cv2.CV_64F` | constante | pede resultado em decimal de 64 bits (necessário para guardar derivadas negativas) | — | — | `features.py` |
| `cv2.medianBlur(img, k)` | função | filtro de mediana com janela `k × k` (`k` ímpar), em cada canal | imagem e `k=3` | imagem filtrada | `preprocess.py` |
| `cv2.GaussianBlur(img, ksize, sigmaX)` | função | filtro gaussiano; com `ksize=(0,0)` a janela é calculada a partir de `sigmaX` | imagem, `(0,0)`, `sigma` | imagem desfocada | `perturbations.py` |
| `cv2.imencode(ext, img, parâmetros)` | função | codifica a imagem em memória (aqui, JPEG) | `".jpg"`, imagem BGR, `[cv2.IMWRITE_JPEG_QUALITY, q]` | `(sucesso, bytes)` | `perturbations.py` |
| `cv2.IMWRITE_JPEG_QUALITY` | constante | escolhe o parâmetro de qualidade do JPEG (0–100; menor = mais compressão) | — | — | `perturbations.py` |
| `cv2.imdecode(bytes, flag)` | função | decodifica bytes de imagem de volta para um array | bytes e `cv2.IMREAD_COLOR` | array BGR | `perturbations.py` |
| `cv2.IMREAD_COLOR` | constante | pede leitura em 3 canais coloridos | — | — | `data.py`, `perturbations.py` |
| `cv2.PSNR(a, b)` | função | mede o quanto duas imagens diferem, em dB (menor = mais diferentes) | duas imagens | `float` | `figures.py` |
