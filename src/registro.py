"""Registro automatico de ambiente e configuracao de cada execucao (reprodutibilidade)."""

import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version

from src.data import RAIZ_PROJETO

# Origem dos dados, exigida pela disciplina.
ORIGEM_DADOS: dict[str, str] = {
    "conjunto": "NCT-CRC-HE-100K-NONORM (subconjunto PathoShift-CRC, 11.250 imagens)",
    "fonte": "https://zenodo.org/records/1214456",
    "particoes": "manifests/train.csv (9.000), validation.csv (2.250); robustness.csv aplica perturbacoes a validation",
}

# Bibliotecas cujas versoes sao registradas.
BIBLIOTECAS: list[str] = ["numpy", "opencv-python", "pandas", "scikit-learn", "matplotlib", "pillow"]


# commit_git: devolve o hash do commit atual do repositorio.
# Entrada: nenhuma. Saida: str com o hash, ou "indisponivel" se o git nao responder.
def commit_git() -> str:
    try:
        # subprocess.run: funcao da biblioteca padrao que executa um comando externo e captura a saida.
        saida = subprocess.run(["git", "rev-parse", "HEAD"], cwd=RAIZ_PROJETO,
                               capture_output=True, text=True, check=True)
        return saida.stdout.strip()
    # except: separa "git ausente ou fora de um repositorio" de um hash valido. Importa porque o
    # registro de uma execucao nao deve falhar so por falta de git.
    except (OSError, subprocess.CalledProcessError):
        return "indisponivel"


# codigo_modificado: diz se ha alteracoes ainda nao commitadas em arquivos versionados.
# Entrada: nenhuma. Saida: bool; True significa que o hash de commit_git NAO descreve o codigo
# exatamente como foi executado. None-seguro: se o git falhar devolve True (nao da para garantir).
def codigo_modificado() -> bool:
    try:
        # --untracked-files=no: ignora arquivos novos nao versionados (ex.: results/), que nao mudam o codigo.
        saida = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=RAIZ_PROJETO,
                               capture_output=True, text=True, check=True)
        return bool(saida.stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return True


# coletar_ambiente: reune seed, versoes, hardware, data e commit da execucao.
# Entrada: seed (int, a semente usada). Saida: dict[str, object] pronto para gravar em JSON.
def coletar_ambiente(seed: int) -> dict[str, object]:
    return {
        "data_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "commit_git": commit_git(),
        "codigo_com_alteracoes_nao_commitadas": codigo_modificado(),
        "python": sys.version.split()[0],
        "sistema": platform.platform(),
        "processador": platform.processor(),
        "nucleos_logicos": os.cpu_count(),
        "bibliotecas": {nome: version(nome) for nome in BIBLIOTECAS},
        "origem_dados": ORIGEM_DADOS,
    }
