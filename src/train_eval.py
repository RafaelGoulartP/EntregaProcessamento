"""Etapa 4: treino do baseline e avaliacao na validacao.

Regras respeitadas:
  - treina SOMENTE com train.csv;
  - o hiperparametro C e escolhido SOMENTE pelo F1-macro na validacao;
  - robustness.csv nao e lido aqui (so entra na etapa 6, depois de a configuracao estar fixada);
  - as caracteristicas vem so dos pixels; os rotulos vem so da coluna label dos manifestos.
"""

import argparse
import json
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

# Biblioteca nao nativa: numpy, arrays numericos.
import numpy as np

# Biblioteca nao nativa: pandas, tabelas e escrita dos CSVs de predicao.
import pandas as pd

# Biblioteca nao nativa: joblib, grava e le objetos Python (aqui, o modelo treinado) em arquivo.
import joblib

# Biblioteca nao nativa: scikit-learn. LogisticRegression e StandardScaler sao classes; make_pipeline
# e funcao; as funcoes de sklearn.metrics calculam as metricas.
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

import src.data as dados
from src.data import CLASSES, RAIZ_PROJETO, ler_imagem_rgb, ler_manifesto
from src.features import carregar_ou_extrair
from src.preprocess import CONFIGURACOES
from src.figures import plotar_matriz_confusao
from src.registro import coletar_ambiente

# Seed fixa do projeto: usada em tudo que for aleatorio.
SEED: int = 42

# Valores de C testados (inverso da forca de regularizacao: menor C = modelo mais contido).
GRADE_C: list[float] = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0]


# imagens_do_manifesto: gera, uma a uma, as imagens listadas em um manifesto.
# Entrada: tabela (pd.DataFrame), manifesto com a coluna image_path.
# Saida: gerador (Iterator) de np.ndarray uint8 RGB, na ordem das linhas.
def imagens_do_manifesto(tabela: pd.DataFrame) -> Iterator[np.ndarray]:
    for caminho in tabela["image_path"]:
        yield ler_imagem_rgb(caminho)


# criar_modelo: monta o classificador do baseline.
# Entrada: c (float), valor de regularizacao da regressao logistica.
# Saida: Pipeline do sklearn: StandardScaler seguido de LogisticRegression.
def criar_modelo(c: float) -> Pipeline:
    # make_pipeline: funcao do sklearn que encadeia passos; o scaler e ajustado so no treino e
    # reaplicado igual em qualquer outro dado, sem "espiar" a validacao.
    # StandardScaler: classe do sklearn que padroniza cada caracteristica (media 0, desvio 1).
    # LogisticRegression: classe do sklearn que estima a probabilidade de cada classe (multinomial).
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000, random_state=SEED))


# calcular_metricas: calcula F1-macro, acuracia, F1 por classe e matriz de confusao.
# Entrada: reais e previstos (np.ndarray de str), rotulos verdadeiros e preditos.
# Saida: dict pronto para JSON; a matriz tem linhas = classe real e colunas = classe prevista (ordem CLASSES).
def calcular_metricas(reais: np.ndarray, previstos: np.ndarray) -> dict[str, object]:
    # f1_score(average="macro"): funcao que tira o F1 de cada classe e faz a media simples entre elas.
    # f1_score(average=None): devolve o F1 de cada classe, na ordem de labels.
    f1_classes: np.ndarray = f1_score(reais, previstos, labels=CLASSES, average=None)
    return {
        "f1_macro": float(f1_score(reais, previstos, labels=CLASSES, average="macro")),
        "acuracia": float(accuracy_score(reais, previstos)),
        "f1_por_classe": {classe: float(valor) for classe, valor in zip(CLASSES, f1_classes)},
        "matriz_confusao": confusion_matrix(reais, previstos, labels=CLASSES).tolist(),
    }


# escrever_predicoes: grava o CSV de predicoes no formato do enunciado.
# Entrada: tabela (pd.DataFrame, manifesto com image_id), modelo (Pipeline ja treinado), X (np.ndarray,
# caracteristicas na mesma ordem da tabela) e destino (Path).
# Saida: tupla (previstos, segundos): rotulos previstos (np.ndarray de str) e tempo gasto em predict_proba.
def escrever_predicoes(tabela: pd.DataFrame, modelo: Pipeline, X: np.ndarray, destino: Path) -> tuple[np.ndarray, float]:
    inicio: float = time.perf_counter()
    # predict_proba: metodo do pipeline que devolve a probabilidade de cada classe por imagem.
    probabilidades: np.ndarray = modelo.predict_proba(X)
    segundos: float = time.perf_counter() - inicio
    previstos: np.ndarray = modelo.classes_[probabilidades.argmax(axis=1)]
    saida: pd.DataFrame = pd.DataFrame({
        "image_id": tabela["image_id"].to_numpy(),
        "predicted_label": previstos,
        "confidence": probabilidades.max(axis=1),
    })
    # DataFrame.to_csv: grava em CSV; index=False tira o indice e UTF-8 e exigido pelo enunciado.
    saida.to_csv(destino, index=False, encoding="utf-8")
    return previstos, segundos


# validar_com_avaliador: roda o avaliador oficial (Node) sobre o CSV de predicoes.
# Entrada: manifesto (Path), predicoes (Path) e saida_json (Path).
# Saida: tupla (ok, texto): ok (bool) diz se o avaliador terminou sem erro; texto traz sua mensagem.
def validar_com_avaliador(manifesto: Path, predicoes: Path, saida_json: Path) -> tuple[bool, str]:
    avaliador: Path = dados.PASTA_MANIFESTOS.parent / "evaluate_pathoshift_crc.mjs"
    try:
        resultado = subprocess.run(
            ["node", str(avaliador), "--manifest", str(manifesto), "--predictions", str(predicoes),
             "--output", str(saida_json)],
            capture_output=True, text=True)
    # except OSError: separa "Node nao instalado" de "CSV recusado pelo avaliador". Importa porque
    # sao problemas diferentes: um e de ambiente, o outro e de contrato do arquivo.
    except OSError as erro:
        return False, f"Node.js indisponivel: {erro}"
    return resultado.returncode == 0, (resultado.stdout + resultado.stderr).strip()


# rodar_configuracao: treina e avalia UMA configuracao de pre-processamento, com o mesmo protocolo.
# Entrada: configuracao (str, ver preprocess.CONFIGURACOES), args (argparse.Namespace, com saida e
# recalcular), treino e validacao (pd.DataFrame, manifestos) e pasta_cache (Path).
# Saida: dict[str, object] com C escolhido, metricas, tempos e ambiente (tambem gravado em JSON).
def rodar_configuracao(configuracao: str, args: argparse.Namespace, treino: pd.DataFrame,
                       validacao: pd.DataFrame, pasta_cache: Path) -> dict[str, object]:
    print(f"\n=== Configuracao: {configuracao} ===")
    X_treino, t_feat_treino = carregar_ou_extrair(
        pasta_cache, f"{configuracao}_train", lambda: imagens_do_manifesto(treino), configuracao, args.recalcular)
    X_val, t_feat_val = carregar_ou_extrair(
        pasta_cache, f"{configuracao}_validation", lambda: imagens_do_manifesto(validacao), configuracao, args.recalcular)
    y_treino: np.ndarray = treino["label"].to_numpy()
    y_val: np.ndarray = validacao["label"].to_numpy()
    print(f"Caracteristicas: treino {X_treino.shape}, validacao {X_val.shape}")

    # Escolha de C: unica decisao tomada com a validacao. Em empate de F1, fica o menor C
    # (mais regularizado), porque o "for" so troca o melhor quando o F1 e estritamente maior.
    tabela_c: list[dict[str, float]] = []
    melhor_f1: float = -1.0
    melhor_c: float = GRADE_C[0]
    melhor_modelo: Pipeline | None = None
    melhor_treino_s: float = 0.0
    for c in GRADE_C:
        modelo: Pipeline = criar_modelo(c)
        inicio: float = time.perf_counter()
        modelo.fit(X_treino, y_treino)
        treino_s: float = time.perf_counter() - inicio
        f1: float = float(f1_score(y_val, modelo.predict(X_val), labels=CLASSES, average="macro"))
        tabela_c.append({"C": c, "f1_macro_validacao": f1, "segundos_treino": treino_s})
        print(f"  C={c:<8} F1-macro validacao = {f1:.4f}  (treino {treino_s:.1f}s)")
        if f1 > melhor_f1:
            melhor_f1, melhor_c, melhor_modelo, melhor_treino_s = f1, c, modelo, treino_s
    assert melhor_modelo is not None
    # Aviso se o melhor C estiver na borda da grade: o otimo pode estar fora dela.
    if melhor_c in (GRADE_C[0], GRADE_C[-1]):
        print(f"  ATENCAO: C={melhor_c} esta na borda da grade; considere estende-la.")
    print(f"C escolhido: {melhor_c}")

    # joblib.dump: funcao do joblib que grava o modelo em disco; a robustez reusa EXATAMENTE este modelo,
    # treinado so com train.csv e com o C escolhido na validacao.
    joblib.dump(melhor_modelo, args.saida / f"modelo_{configuracao}.joblib")

    predicoes: Path = args.saida / f"predictions_validation_{configuracao}.csv"
    previstos, predict_s = escrever_predicoes(validacao, melhor_modelo, X_val, predicoes)
    metricas: dict[str, object] = calcular_metricas(y_val, previstos)
    print(f"F1-macro = {metricas['f1_macro']:.4f} | acuracia = {metricas['acuracia']:.4f}")
    print("F1 por classe:", {k: round(v, 3) for k, v in metricas["f1_por_classe"].items()})

    plotar_matriz_confusao(np.array(metricas["matriz_confusao"]), args.saida / f"matriz_confusao_{configuracao}.png",
                           f"Matriz de confusao - validacao - {configuracao} (C={melhor_c})")

    ok, mensagem = validar_com_avaliador(dados.PASTA_MANIFESTOS / "validation.csv", predicoes,
                                         args.saida / f"avaliador_validation_{configuracao}.json")
    print("Avaliador oficial:", "OK" if ok else f"FALHOU | {mensagem[:300]}")

    registro: dict[str, object] = {
        "configuracao": configuracao,
        "classificador": "StandardScaler + LogisticRegression",
        "C_escolhido": melhor_c,
        "criterio_escolha_C": "maior F1-macro na validacao",
        "grade_C": tabela_c,
        "metricas_validacao": metricas,
        "tempos_s": {
            "extracao_treino": t_feat_treino, "extracao_validacao": t_feat_val,
            "treino_modelo_final": melhor_treino_s, "predict_proba_validacao": predict_s,
            "inferencia_validacao_total": t_feat_val + predict_s,
        },
        "avaliador_oficial_ok": ok,
        "ambiente": coletar_ambiente(SEED),
    }
    (args.saida / f"resultado_{configuracao}.json").write_text(
        json.dumps(registro, indent=2, ensure_ascii=False), encoding="utf-8")
    return registro


# main: roda uma configuracao (--config none) ou a ablacao completa (--config all) e, nesta,
# escolhe a configuracao final pelo F1-macro na validacao.
# Entrada: nenhuma (le a linha de comando). Saida: None.
def main() -> None:
    # argparse.ArgumentParser: classe da biblioteca padrao que le argumentos da linha de comando.
    leitor = argparse.ArgumentParser(description="Treina e avalia o PathoShift Mini Challenge (validacao)")
    leitor.add_argument("--raiz-imagens", type=Path, default=None,
                        help="pasta que contem NCT-CRC-HE-100K-NONORM/ (padrao: PathoShift-CRC-images)")
    leitor.add_argument("--manifestos", type=Path, default=None,
                        help="pasta com train.csv e validation.csv (padrao: PathoShift-CRC-kit/manifests)")
    leitor.add_argument("--config", default="all", choices=CONFIGURACOES + ["all"],
                        help="pre-processamento; 'all' roda a ablacao das 4 configuracoes (padrao)")
    leitor.add_argument("--saida", type=Path, default=RAIZ_PROJETO / "results" / "ablation")
    leitor.add_argument("--recalcular", action="store_true", help="ignora o cache de caracteristicas")
    args = leitor.parse_args()

    dados.configurar_caminhos(args.raiz_imagens, args.manifestos)
    args.saida.mkdir(parents=True, exist_ok=True)
    pasta_cache: Path = RAIZ_PROJETO / "results" / "cache"
    treino: pd.DataFrame = ler_manifesto("train.csv")
    validacao: pd.DataFrame = ler_manifesto("validation.csv")

    configuracoes: list[str] = CONFIGURACOES if args.config == "all" else [args.config]
    registros: dict[str, dict[str, object]] = {
        nome: rodar_configuracao(nome, args, treino, validacao, pasta_cache) for nome in configuracoes
    }
    if len(registros) == 1:
        print(f"\nResultados gravados em {args.saida}")
        return

    # Tabela comparativa: uma linha por configuracao, com F1-macro, acuracia, F1 por classe e C.
    linhas: list[dict[str, object]] = []
    for nome, registro in registros.items():
        m: dict[str, object] = registro["metricas_validacao"]
        linhas.append({"configuracao": nome, "C": registro["C_escolhido"], "f1_macro": m["f1_macro"],
                       "acuracia": m["acuracia"], **{f"f1_{k}": v for k, v in m["f1_por_classe"].items()}})
    comparacao: pd.DataFrame = pd.DataFrame(linhas)
    comparacao.round(4).to_csv(args.saida / "comparacao_validacao.csv", index=False, encoding="utf-8")
    print("\n=== Ablacao (validacao) ===")
    print(comparacao[["configuracao", "C", "f1_macro", "acuracia"]].round(4).to_string(index=False))

    # Escolha final: maior F1-macro na validacao. Em empate, vale a configuracao mais simples
    # (a primeira da lista), porque o "for" so troca quando o F1 e estritamente maior.
    final: str = CONFIGURACOES[0]
    for nome in CONFIGURACOES:
        if registros[nome]["metricas_validacao"]["f1_macro"] > registros[final]["metricas_validacao"]["f1_macro"]:
            final = nome
    escolha: dict[str, object] = {
        "configuracao_final": final,
        "C": registros[final]["C_escolhido"],
        "criterio": "maior F1-macro na validacao (robustness.csv nao foi usado)",
        "f1_macro_validacao": registros[final]["metricas_validacao"]["f1_macro"],
    }
    (args.saida / "config_final.json").write_text(json.dumps(escolha, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nConfiguracao final (pela validacao): {final}")
    print(f"Resultados gravados em {args.saida}")


# Executa main() apenas quando chamado diretamente (python -m src.train_eval).
if __name__ == "__main__":
    main()
