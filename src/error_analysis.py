"""Etapa 7: analise de erros da configuracao final (validacao e robustez).

Usa as predicoes ja gravadas em results/final/. Nada e treinado nem escolhido aqui.
Os exemplos mostrados sao SORTEADOS com a seed 42 (nao escolhidos a dedo), para a grade ser
representativa. As imagens exibidas sao as que entram no modelo, antes do pre-processamento.
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

# Biblioteca nao nativa: numpy, arrays numericos e sorteio reprodutivel.
import numpy as np

# Biblioteca nao nativa: pandas, tabelas e contagens cruzadas.
import pandas as pd

import src.data as dados
from src.data import CLASSES, RAIZ_PROJETO, ler_imagem_rgb, ler_manifesto
from src.figures import plotar_grade, plotar_mapas_perturbacao
from src.perturbations import ler_robustez, perturbar_linha
from src.train_eval import SEED

# Quantos acertos e erros aparecem em cada grade.
N_EXEMPLOS: int = 12

# Perturbacoes, na ordem das colunas dos mapas.
TIPOS: list[str] = ["brightness_contrast", "jpeg", "gaussian_blur", "gaussian_noise"]


# maiores_confusoes: lista os pares (classe real -> classe prevista) com mais erros.
# Entrada: reais e previstos (pd.Series de str) e n (int, quantos pares devolver).
# Saida: list[dict[str, object]] com real, prevista e contagem, do par mais frequente ao menos.
def maiores_confusoes(reais: pd.Series, previstos: pd.Series, n: int = 6) -> list[dict[str, object]]:
    # pd.crosstab: funcao do pandas que conta quantas vezes cada par (real, prevista) aparece.
    cruzada: pd.DataFrame = pd.crosstab(reais, previstos)
    pares: list[dict[str, object]] = [
        {"real": r, "prevista": p, "contagem": int(cruzada.loc[r, p])}
        for r in cruzada.index for p in cruzada.columns if r != p and cruzada.loc[r, p] > 0
    ]
    return sorted(pares, key=lambda par: par["contagem"], reverse=True)[:n]


# resumo_confianca: compara a confianca do modelo quando acerta e quando erra.
# Entrada: tabela (pd.DataFrame com colunas real, predicted_label, confidence).
# Saida: dict[str, float]: confianca media nos acertos, nos erros, e % dos erros com confianca > 0,9.
def resumo_confianca(tabela: pd.DataFrame) -> dict[str, float]:
    acerto: pd.Series = tabela["real"] == tabela["predicted_label"]
    erros: pd.DataFrame = tabela[~acerto]
    return {
        "confianca_media_acertos": float(tabela.loc[acerto, "confidence"].mean()),
        "confianca_media_erros": float(erros["confidence"].mean()),
        "erros_com_confianca_acima_0.9_pct": float(100.0 * (erros["confidence"] > 0.9).mean()),
    }


# sortear_blocos: sorteia acertos e erros e monta os blocos da grade.
# Entrada: tabela (pd.DataFrame com real, predicted_label, confidence), carregar (callable que recebe a
# posicao da linha e devolve a imagem RGB), gerador (np.random.Generator) e n (int, de cada tipo).
# Saida: list[tuple[np.ndarray, str, str, float]]: n acertos seguidos de n erros.
def sortear_blocos(tabela: pd.DataFrame, carregar: Callable[[int], np.ndarray], gerador: np.random.Generator,
                   n: int = N_EXEMPLOS) -> list[tuple[np.ndarray, str, str, float]]:
    acerto: np.ndarray = (tabela["real"] == tabela["predicted_label"]).to_numpy()
    blocos: list[tuple[np.ndarray, str, str, float]] = []
    for mascara in (acerto, ~acerto):
        posicoes: np.ndarray = np.flatnonzero(mascara)
        # Generator.choice: sorteia posicoes sem repeticao (se houver menos que n, usa todas).
        escolhidas: np.ndarray = np.sort(gerador.choice(posicoes, size=min(n, len(posicoes)), replace=False))
        for pos in escolhidas:
            linha = tabela.iloc[pos]
            blocos.append((carregar(pos), linha["real"], linha["predicted_label"], float(linha["confidence"])))
    return blocos


# main: gera as grades, os mapas e o resumo numerico da analise de erros.
# Entrada: nenhuma (le a linha de comando). Saida: None.
def main() -> None:
    leitor = argparse.ArgumentParser(description="Analise de erros da configuracao final")
    leitor.add_argument("--raiz-imagens", type=Path, default=None)
    leitor.add_argument("--manifestos", type=Path, default=None)
    leitor.add_argument("--final", type=Path, default=RAIZ_PROJETO / "results" / "final")
    leitor.add_argument("--saida", type=Path, default=RAIZ_PROJETO / "results" / "errors")
    args = leitor.parse_args()
    dados.configurar_caminhos(args.raiz_imagens, args.manifestos)
    args.saida.mkdir(parents=True, exist_ok=True)

    validacao: pd.DataFrame = ler_manifesto("validation.csv")
    robustez: pd.DataFrame = ler_robustez()
    pred_val: pd.DataFrame = pd.read_csv(args.final / "predictions_validation.csv", dtype={"image_id": str})
    pred_rob: pd.DataFrame = pd.read_csv(args.final / "predictions_robustness.csv", dtype={"image_id": str})
    # Confere a ordem: as predicoes precisam estar na mesma ordem do manifesto para o pareamento valer.
    assert np.array_equal(pred_val["image_id"], validacao["image_id"]) and np.array_equal(pred_rob["image_id"], robustez["image_id"])
    # Rotulo real (so para avaliar) vem do manifesto, nunca do image_id.
    pred_val["real"] = validacao["label"].to_numpy()
    pred_rob["real"] = robustez["label"].to_numpy()
    pred_rob["perturbation"] = robustez["perturbation"].to_numpy()
    gerador: np.random.Generator = np.random.default_rng(SEED)

    # 1) Grade de acertos e erros na validacao.
    blocos_val = sortear_blocos(pred_val, lambda pos: ler_imagem_rgb(validacao.iloc[pos]["image_path"]), gerador)
    plotar_grade(blocos_val, 6, args.saida / "grade_validacao.png",
                 f"Validacao - {N_EXEMPLOS} acertos (linhas 1-2) e {N_EXEMPLOS} erros (linhas 3-4), sorteados")

    # 2) Grade de acertos e erros na robustez (imagem ja perturbada).
    blocos_rob = sortear_blocos(pred_rob, lambda pos: perturbar_linha(robustez.iloc[pos]), gerador)
    plotar_grade(blocos_rob, 6, args.saida / "grade_robustez.png",
                 f"Robustez - {N_EXEMPLOS} acertos e {N_EXEMPLOS} erros, sorteados (imagem perturbada)")

    # 3) Erros sorteados em cada tipo de perturbacao (6 por tipo).
    blocos_tipo: list[tuple[np.ndarray, str, str, float]] = []
    for tipo in TIPOS:
        erros_tipo: pd.DataFrame = pred_rob[(pred_rob["perturbation"] == tipo) & (pred_rob["real"] != pred_rob["predicted_label"])]
        escolhidas: np.ndarray = np.sort(gerador.choice(len(erros_tipo), size=6, replace=False))
        for k in escolhidas:
            linha = erros_tipo.iloc[k]
            pos: int = int(erros_tipo.index[k])
            blocos_tipo.append((perturbar_linha(robustez.iloc[pos]), linha["real"], linha["predicted_label"], float(linha["confidence"])))
    plotar_grade(blocos_tipo, 6, args.saida / "erros_por_perturbacao.png",
                 "Erros sorteados por perturbacao (linhas: brilho/contraste, JPEG, desfoque, ruido)")

    # 4) Mapas: revocacao por classe x perturbacao e destino das previsoes.
    acerto: pd.Series = pred_rob["real"] == pred_rob["predicted_label"]
    revocacao: pd.DataFrame = pd.DataFrame({
        tipo: [acerto[(pred_rob["perturbation"] == tipo) & (pred_rob["real"] == c)].mean() for c in CLASSES]
        for tipo in TIPOS}, index=CLASSES)
    distribuicao: pd.DataFrame = pd.DataFrame({
        tipo: [(pred_rob.loc[pred_rob["perturbation"] == tipo, "predicted_label"] == c).mean() for c in CLASSES]
        for tipo in TIPOS}, index=CLASSES)
    plotar_mapas_perturbacao(revocacao, distribuicao, args.saida / "mapas_perturbacao.png")
    revocacao.round(3).to_csv(args.saida / "revocacao_classe_perturbacao.csv", encoding="utf-8")
    distribuicao.round(3).to_csv(args.saida / "distribuicao_previsoes_perturbacao.csv", encoding="utf-8")

    # 5) Resumo numerico: maiores confusoes e confianca.
    resumo: dict[str, object] = {
        "validacao": {"maiores_confusoes": maiores_confusoes(pred_val["real"], pred_val["predicted_label"]),
                      "confianca": resumo_confianca(pred_val)},
        "robustez": {"maiores_confusoes": maiores_confusoes(pred_rob["real"], pred_rob["predicted_label"]),
                     "confianca": resumo_confianca(pred_rob)},
    }
    (args.saida / "resumo_erros.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(resumo, indent=1, ensure_ascii=False))
    print("\nRevocacao por classe x perturbacao:\n", revocacao.round(2).to_string())
    print("\nDestino das previsoes (%):\n", (distribuicao * 100).round(0).astype(int).to_string())


# Executa main() apenas quando chamado diretamente (python -m src.error_analysis).
if __name__ == "__main__":
    main()
