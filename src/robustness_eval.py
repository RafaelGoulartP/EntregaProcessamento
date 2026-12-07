"""Etapa 6: avaliacao na robustez e queda de F1-macro (validacao -> robustez).

Regras respeitadas:
  - os modelos e os valores de C ja estavam fixados na validacao (etapa 5); aqui nada e re-treinado
    nem escolhido com o robustness.csv;
  - a configuracao final ja foi escolhida na validacao (results/ablation/config_final.json). As outras
    tres tambem sao avaliadas na robustez, mas so para RESPONDER a pergunta de investigacao,
    nunca para trocar a escolha;
  - as caracteristicas vem so dos pixels da imagem perturbada.

Como a "queda de F1" e calculada:  queda = F1-macro(validacao) - F1-macro(robustez), sobre as MESMAS
imagens. Para o total sao as 2.250 imagens; para cada perturbacao, so as ~562 imagens que receberam
aquela perturbacao (comparacao pareada: mesma imagem, limpa contra perturbada).
"""

import argparse
import json
import shutil
import time
from pathlib import Path

# Biblioteca nao nativa: joblib, le o modelo treinado salvo na etapa 5.
import joblib

# Biblioteca nao nativa: numpy, arrays numericos e gerador aleatorio do bootstrap.
import numpy as np

# Biblioteca nao nativa: pandas, tabelas.
import pandas as pd

import src.data as dados
from src.data import CLASSES, RAIZ_PROJETO, ler_manifesto
from src.features import carregar_ou_extrair
from src.figures import plotar_matriz_confusao, plotar_queda_por_perturbacao
from src.perturbations import ler_robustez, perturbar_linha
from src.preprocess import CONFIGURACOES
from src.registro import coletar_ambiente
from src.train_eval import SEED, calcular_metricas, escrever_predicoes, validar_com_avaliador

# Numero de reamostragens do bootstrap (para medir a incerteza da queda de F1).
N_BOOTSTRAP: int = 2000

# Nome dos grupos em que a queda e calculada: o total e cada tipo de perturbacao.
TIPOS: list[str] = ["brightness_contrast", "jpeg", "gaussian_blur", "gaussian_noise"]


# f1_macro_rapido: F1-macro calculado so com numpy, rapido o bastante para milhares de reamostragens.
# Entrada: reais e previstos (np.ndarray de int, indice da classe de 0 a 8 em CLASSES).
# Saida: float, a media simples do F1 das 9 classes (classe sem nenhuma amostra conta 0, como no sklearn).
def f1_macro_rapido(reais: np.ndarray, previstos: np.ndarray) -> float:
    n: int = len(CLASSES)
    # np.bincount: funcao do numpy que conta ocorrencias; o indice real*n+previsto monta a matriz de confusao.
    matriz: np.ndarray = np.bincount(reais * n + previstos, minlength=n * n).reshape(n, n)
    acertos: np.ndarray = np.diag(matriz)
    # F1 = 2*TP / (2*TP + FP + FN), por classe.
    denominador: np.ndarray = 2 * acertos + (matriz.sum(axis=0) - acertos) + (matriz.sum(axis=1) - acertos)
    f1: np.ndarray = np.where(denominador > 0, 2 * acertos / np.maximum(denominador, 1), 0.0)
    return float(f1.mean())


# codificar: converte nomes de classe em indices inteiros (posicao em CLASSES).
# Entrada: rotulos (np.ndarray de str). Saida: np.ndarray de int.
def codificar(rotulos: np.ndarray) -> np.ndarray:
    return np.array([CLASSES.index(r) for r in rotulos])


# intervalo: faixa que contem 95% dos valores reamostrados.
# Entrada: valores (np.ndarray de float). Saida: tupla (baixo, alto) = percentis 2,5 e 97,5.
def intervalo(valores: np.ndarray) -> tuple[float, float]:
    baixo, alto = np.percentile(valores, [2.5, 97.5])
    return float(baixo), float(alto)


# quedas_bootstrap: queda de F1-macro de cada configuracao em cada reamostragem das imagens.
# Entrada: reais_val/reais_rob (np.ndarray int, rotulos reais, mesma ordem); prev_val/prev_rob
# (dict[str, np.ndarray int], previsoes por configuracao, validacao e robustez); grupos
# (dict[str, np.ndarray int], posicoes das imagens de cada grupo).
# Saida: dict[str, dict[str, np.ndarray]]: quedas[grupo][configuracao] = vetor com N_BOOTSTRAP quedas.
# As MESMAS imagens reamostradas valem para todas as configuracoes, o que torna a comparacao entre
# elas pareada (e mais precisa do que comparar intervalos soltos).
def quedas_bootstrap(reais_val: np.ndarray, reais_rob: np.ndarray, prev_val: dict[str, np.ndarray],
                     prev_rob: dict[str, np.ndarray], grupos: dict[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
    # np.random.default_rng: gerador aleatorio reprodutivel pela seed fixa do projeto.
    gerador: np.random.Generator = np.random.default_rng(SEED)
    resultado: dict[str, dict[str, np.ndarray]] = {}
    for grupo, posicoes in grupos.items():
        # Generator.integers: sorteia, com reposicao, N_BOOTSTRAP conjuntos de imagens do grupo.
        sorteios: np.ndarray = gerador.integers(0, len(posicoes), size=(N_BOOTSTRAP, len(posicoes)))
        resultado[grupo] = {}
        for config in prev_val:
            quedas: np.ndarray = np.empty(N_BOOTSTRAP)
            for k in range(N_BOOTSTRAP):
                idx: np.ndarray = posicoes[sorteios[k]]
                quedas[k] = (f1_macro_rapido(reais_val[idx], prev_val[config][idx])
                             - f1_macro_rapido(reais_rob[idx], prev_rob[config][idx]))
            resultado[grupo][config] = quedas
    return resultado


# main: avalia as 4 configuracoes na robustez, calcula quedas, grava tabelas, figuras e os CSVs finais.
# Entrada: nenhuma (le a linha de comando). Saida: None.
def main() -> None:
    leitor = argparse.ArgumentParser(description="Avaliacao de robustez do PathoShift Mini Challenge")
    leitor.add_argument("--raiz-imagens", type=Path, default=None)
    leitor.add_argument("--manifestos", type=Path, default=None)
    leitor.add_argument("--ablacao", type=Path, default=RAIZ_PROJETO / "results" / "ablation",
                        help="pasta com os modelos e predicoes da validacao (saida da etapa 5)")
    leitor.add_argument("--saida", type=Path, default=RAIZ_PROJETO / "results" / "robustness")
    leitor.add_argument("--final", type=Path, default=RAIZ_PROJETO / "results" / "final",
                        help="pasta dos CSVs de entrega da configuracao final")
    leitor.add_argument("--recalcular", action="store_true")
    args = leitor.parse_args()

    dados.configurar_caminhos(args.raiz_imagens, args.manifestos)
    args.saida.mkdir(parents=True, exist_ok=True)
    args.final.mkdir(parents=True, exist_ok=True)
    pasta_cache: Path = RAIZ_PROJETO / "results" / "cache"

    validacao: pd.DataFrame = ler_manifesto("validation.csv")
    robustez: pd.DataFrame = ler_robustez()
    config_final: str = json.loads((args.ablacao / "config_final.json").read_text(encoding="utf-8"))["configuracao_final"]
    print(f"Configuracao final (escolhida na validacao): {config_final}")

    # Pareamento: cada linha da robustez aponta (source_image_path) para uma imagem da validacao.
    # O caminho serve so para ALINHAR as duas tabelas; o rotulo continua vindo da coluna label.
    posicao_na_validacao: dict[str, int] = {c: i for i, c in enumerate(validacao["image_path"])}
    # if ... not in: separa "toda fonte existe na validacao" de uma fonte desconhecida. Importa porque
    # a queda de F1 so faz sentido comparando a MESMA imagem limpa e perturbada.
    if not set(robustez["source_image_path"]) <= set(posicao_na_validacao):
        raise ValueError("robustness.csv referencia imagens que nao estao em validation.csv")
    pos_val: np.ndarray = np.array([posicao_na_validacao[c] for c in robustez["source_image_path"]])
    reais_rob_txt: np.ndarray = robustez["label"].to_numpy()
    # Confere que o rotulo da linha de robustez e o da imagem-fonte na validacao coincidem.
    if not np.array_equal(reais_rob_txt, validacao["label"].to_numpy()[pos_val]):
        raise ValueError("rotulos de robustness.csv divergem dos de validation.csv")
    reais_rob: np.ndarray = codificar(reais_rob_txt)

    grupos: dict[str, np.ndarray] = {"total": np.arange(len(robustez))}
    for tipo in TIPOS:
        grupos[tipo] = np.flatnonzero(robustez["perturbation"].to_numpy() == tipo)

    prev_val: dict[str, np.ndarray] = {}
    prev_rob: dict[str, np.ndarray] = {}
    metricas: dict[str, dict[str, object]] = {}
    tempos: dict[str, dict[str, float]] = {}
    for config in CONFIGURACOES:
        print(f"\n=== {config} ===")
        modelo = joblib.load(args.ablacao / f"modelo_{config}.joblib")
        # Predicoes da validacao ja gravadas na etapa 5, reordenadas para a ordem da robustez.
        pred_val_tabela: pd.DataFrame = pd.read_csv(args.ablacao / f"predictions_validation_{config}.csv", dtype={"image_id": str})
        if not np.array_equal(pred_val_tabela["image_id"].to_numpy(), validacao["image_id"].to_numpy()):
            raise ValueError(f"predicoes de validacao de {config} fora da ordem do manifesto")
        prev_val[config] = codificar(pred_val_tabela["predicted_label"].to_numpy()[pos_val])

        # Extrai as caracteristicas das imagens PERTURBADAS (perturba -> pre-processa -> caracteristicas).
        X_rob, t_extracao = carregar_ou_extrair(
            pasta_cache, f"{config}_robustness",
            lambda: (perturbar_linha(linha) for _, linha in robustez.iterrows()), config, args.recalcular)
        predicoes: Path = args.saida / f"predictions_robustness_{config}.csv"
        previstos, t_predict = escrever_predicoes(robustez, modelo, X_rob, predicoes)
        prev_rob[config] = codificar(previstos)
        metricas[config] = calcular_metricas(reais_rob_txt, previstos)
        tempos[config] = {"extracao_robustez": t_extracao, "predict_proba_robustez": t_predict,
                          "inferencia_robustez_total": t_extracao + t_predict}
        plotar_matriz_confusao(np.array(metricas[config]["matriz_confusao"]),
                               args.saida / f"matriz_confusao_robustez_{config}.png",
                               f"Matriz de confusao - robustez - {config}")
        ok, mensagem = validar_com_avaliador(dados.PASTA_MANIFESTOS / "robustness.csv", predicoes,
                                             args.saida / f"avaliador_robustness_{config}.json")
        print(f"F1-macro robustez = {metricas[config]['f1_macro']:.4f} | avaliador oficial: {'OK' if ok else 'FALHOU ' + mensagem[:200]}")

    # Quedas (estimativa pontual) e incerteza (bootstrap), por grupo e configuracao.
    reais_val: np.ndarray = reais_rob  # mesmas imagens, mesmos rotulos (conferido acima)
    boot = quedas_bootstrap(reais_val, reais_rob, prev_val, prev_rob, grupos)
    linhas: list[dict[str, object]] = []
    for grupo, posicoes in grupos.items():
        queda_none: float = f1_macro_rapido(reais_val[posicoes], prev_val["none"][posicoes]) - f1_macro_rapido(reais_rob[posicoes], prev_rob["none"][posicoes])
        for config in CONFIGURACOES:
            f1_val: float = f1_macro_rapido(reais_val[posicoes], prev_val[config][posicoes])
            f1_rob: float = f1_macro_rapido(reais_rob[posicoes], prev_rob[config][posicoes])
            queda: float = f1_val - f1_rob
            baixo, alto = intervalo(boot[grupo][config])
            d_baixo, d_alto = intervalo(boot[grupo][config] - boot[grupo]["none"])
            linhas.append({"grupo": grupo, "configuracao": config, "n_imagens": len(posicoes),
                           "f1_validacao": f1_val, "f1_robustez": f1_rob, "queda": queda,
                           "queda_ic95_baixo": baixo, "queda_ic95_alto": alto,
                           "queda_menos_queda_baseline": queda - queda_none,
                           "dif_ic95_baixo": d_baixo, "dif_ic95_alto": d_alto})
    tabela: pd.DataFrame = pd.DataFrame(linhas)
    tabela.round(4).to_csv(args.saida / "quedas_f1.csv", index=False, encoding="utf-8")
    plotar_queda_por_perturbacao(tabela, args.saida / "queda_f1_por_perturbacao.png")

    print("\n=== Queda de F1-macro (validacao - robustez); dif = queda - queda do baseline (negativa = ajudou) ===")
    resumo: pd.DataFrame = tabela[["grupo", "configuracao", "f1_validacao", "f1_robustez", "queda",
                                   "queda_menos_queda_baseline", "dif_ic95_baixo", "dif_ic95_alto"]]
    print(resumo.round(4).to_string(index=False))

    # Entregaveis da configuracao final: copia as predicoes ja geradas e valida com o avaliador oficial.
    shutil.copyfile(args.ablacao / f"predictions_validation_{config_final}.csv", args.final / "predictions_validation.csv")
    shutil.copyfile(args.saida / f"predictions_robustness_{config_final}.csv", args.final / "predictions_robustness.csv")
    ok_val, msg_val = validar_com_avaliador(dados.PASTA_MANIFESTOS / "validation.csv",
                                            args.final / "predictions_validation.csv", args.final / "metrics_validation.json")
    ok_rob, msg_rob = validar_com_avaliador(dados.PASTA_MANIFESTOS / "robustness.csv",
                                            args.final / "predictions_robustness.csv", args.final / "metrics_robustness.json")
    print(f"\nCSVs finais ({config_final}): validacao {'OK' if ok_val else 'FALHOU ' + msg_val[:200]} | "
          f"robustez {'OK' if ok_rob else 'FALHOU ' + msg_rob[:200]}")

    (args.saida / "resultado_robustez.json").write_text(json.dumps({
        "configuracao_final": config_final,
        "metricas_robustez": metricas,
        "tempos_s": tempos,
        "n_bootstrap": N_BOOTSTRAP,
        "quedas": tabela.round(6).to_dict(orient="records"),
        "ambiente": coletar_ambiente(SEED),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Resultados gravados em {args.saida} e {args.final}")


# Executa main() apenas quando chamado diretamente (python -m src.robustness_eval).
if __name__ == "__main__":
    main()
