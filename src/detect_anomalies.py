#!/usr/bin/env python3
"""
detect_anomalies.py
===================
Detecta anomalias em logs de um sistema web/API usando Isolation Forest.

Uso (a partir da raiz do projeto):
    python src/detect_anomalies.py

Entrada : data/raw/logs.csv
Saída   : data/processed/logs_with_prediction.csv
          (colunas originais + features + anomaly_score + predicted_anomaly)

Fluxo
-----
1. Lê o CSV de logs.
2. Cria features de detecção (janelas de tempo por IP/usuário, país incomum,
   tempo de resposta anormal, admin_access de país incomum).
3. Treina um Isolation Forest (NÃO supervisionado: a coluna `is_anomaly`
   NÃO é usada no treino, apenas na avaliação final).
4. Gera `anomaly_score` e `predicted_anomaly`.
5. Compara com `is_anomaly` (Precision, Recall, F1) e salva o resultado.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

# ----------------------------------------------------------------------------
# Configuração
# ----------------------------------------------------------------------------
SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent   # raiz do projeto (pasta acima de src/)
INPUT_PATH = PROJECT_ROOT / "data" / "raw" / "logs.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "logs_with_prediction.csv"

# Janelas de tempo (em segundos) usadas nas features
FAILED_LOGIN_WINDOW_S = 10 * 60      # failed_login do mesmo IP: últimos 10 min
DOWNLOAD_WINDOW_S = 15 * 60          # file_download do mesmo usuário: últimos 15 min

# Um país é "incomum" se responde por menos de 0,5% de todos os eventos
RARE_COUNTRY_THRESHOLD = 0.005

# Um tempo de resposta é "muito alto" se passar de 3 desvios robustos da
# mediana da própria ação (em escala logarítmica)
SLOW_RESPONSE_Z = 3.0

# Fração esperada de anomalias (hiperparâmetro do Isolation Forest).
# Em produção, defina a partir de conhecimento do domínio / capacidade de triagem.
CONTAMINATION = 0.04

# Features que alimentam o modelo
FEATURE_COLUMNS = [
    "failed_login_ip_10m",
    "download_user_15m",
    "is_unusual_country",
    "response_time_z",
    "is_slow_response",
    "admin_unusual_country",
]


# ----------------------------------------------------------------------------
# 1. Leitura
# ----------------------------------------------------------------------------
def load_logs(path: Path) -> pd.DataFrame:
    """Lê o CSV e ordena cronologicamente (necessário para as janelas de tempo)."""
    if not path.exists():
        sys.exit(f"Arquivo não encontrado: {path}\n"
                 "Gere-o primeiro com:  python src/generate_logs.py")
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df.sort_values("timestamp", kind="stable").reset_index(drop=True)


# ----------------------------------------------------------------------------
# 2. Features
# ----------------------------------------------------------------------------
def count_events_in_window(
    df: pd.DataFrame, key_col: str, event_mask: pd.Series, window_s: int
) -> np.ndarray:
    """
    Para cada linha, conta quantos eventos (`event_mask` == True) com a mesma
    chave (`key_col`, ex.: IP ou user_id) ocorreram na janela
    [timestamp - window_s, timestamp]. A própria linha entra na contagem se
    for um evento.

    Usa busca binária (np.searchsorted) por grupo -> rápido mesmo com muitas linhas.
    Requer `df` ordenado por timestamp e com índice 0..n-1.
    """
    seconds = (df["timestamp"] - df["timestamp"].min()).dt.total_seconds().to_numpy()
    mask = event_mask.to_numpy()

    # Instantes (ordenados) dos eventos de interesse, agrupados por chave
    events = pd.DataFrame({"key": df.loc[mask, key_col].to_numpy(), "t": seconds[mask]})
    event_times = {key: np.sort(g["t"].to_numpy()) for key, g in events.groupby("key")}

    counts = np.zeros(len(df), dtype=int)
    for key, idx in df.groupby(key_col).indices.items():
        times = event_times.get(key)
        if times is None:
            continue
        t = seconds[idx]
        # eventos com instante <= t  menos  eventos com instante < t - janela
        counts[idx] = (np.searchsorted(times, t, side="right")
                       - np.searchsorted(times, t - window_s, side="left"))
    return counts


def robust_log_zscore(df: pd.DataFrame, value_col: str, group_col: str) -> pd.Series:
    """
    Z-score robusto (mediana/MAD) do log do valor, calculado por grupo.
    Mede "quantos desvios acima do normal para aquela ação" o tempo de resposta está.
    """
    log_value = np.log1p(df[value_col])
    median = log_value.groupby(df[group_col]).transform("median")
    mad = (log_value - median).abs().groupby(df[group_col]).transform("median") * 1.4826
    return (log_value - median) / mad.replace(0, np.nan).fillna(1.0)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona ao DataFrame as features de detecção (sem usar `is_anomaly`)."""
    df = df.copy()

    # (a) failed_login do mesmo IP nos últimos 10 minutos -> brute force
    df["failed_login_ip_10m"] = count_events_in_window(
        df, "ip_address", df["action"] == "failed_login", FAILED_LOGIN_WINDOW_S
    )

    # (b) file_download do mesmo usuário nos últimos 15 minutos -> exfiltração
    df["download_user_15m"] = count_events_in_window(
        df, "user_id", df["action"] == "file_download", DOWNLOAD_WINDOW_S
    )

    # (c) país incomum: pouco frequente no conjunto de dados
    country_share = df["country"].value_counts(normalize=True)
    rare_countries = set(country_share[country_share < RARE_COUNTRY_THRESHOLD].index)
    df["is_unusual_country"] = df["country"].isin(rare_countries).astype(int)

    # (d) tempo de resposta muito acima do normal (relativo à ação)
    df["response_time_z"] = robust_log_zscore(df, "response_time_ms", "action")
    df["is_slow_response"] = (df["response_time_z"] > SLOW_RESPONSE_Z).astype(int)

    # (e) admin_access vindo de país incomum
    df["admin_unusual_country"] = (
        (df["action"] == "admin_access") & (df["is_unusual_country"] == 1)
    ).astype(int)

    print(f"Países considerados incomuns: {sorted(rare_countries)}")
    return df


# ----------------------------------------------------------------------------
# 3-4. Modelo
# ----------------------------------------------------------------------------
def train_and_predict(df: pd.DataFrame) -> pd.DataFrame:
    """Treina o Isolation Forest e cria `anomaly_score` e `predicted_anomaly`."""
    X = df[FEATURE_COLUMNS]

    model = IsolationForest(
        n_estimators=300,
        contamination=CONTAMINATION,
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(X)

    # score_samples: valores MENORES = mais anômalo. Invertemos o sinal para que
    # MAIOR anomaly_score = mais anômalo (escala aproximada de 0 a 1).
    df["anomaly_score"] = -model.score_samples(X)

    # predict(): -1 = anomalia, 1 = normal  ->  convertemos para 1 / 0
    df["predicted_anomaly"] = (model.predict(X) == -1).astype(int)
    return df


# ----------------------------------------------------------------------------
# 5. Avaliação
# ----------------------------------------------------------------------------
def evaluate(df: pd.DataFrame) -> None:
    """Compara `predicted_anomaly` com o rótulo real `is_anomaly`."""
    y_true, y_pred = df["is_anomaly"], df["predicted_anomaly"]
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    print("\n=== Avaliação (Isolation Forest vs is_anomaly) ===")
    print(f"Anomalias reais:     {y_true.sum():>6,} ({y_true.mean():.2%})")
    print(f"Anomalias previstas: {y_pred.sum():>6,} ({y_pred.mean():.2%})")
    print(f"\nMatriz de confusão:  TP={tp:,}  FP={fp:,}  FN={fn:,}  TN={tn:,}")
    print(f"Precision: {precision_score(y_true, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_true, y_pred):.4f}")
    print(f"F1-score:  {f1_score(y_true, y_pred):.4f}")

    # Recall por tipo de ação, para ver onde o modelo mais erra
    by_action = (df[df["is_anomaly"] == 1]
                 .groupby("action")["predicted_anomaly"]
                 .agg(detectadas="sum", total="count"))
    by_action["recall"] = (by_action["detectadas"] / by_action["total"]).round(3)
    print("\nRecall por ação (apenas anomalias reais):")
    print(by_action.sort_values("total", ascending=False).to_string())


# ----------------------------------------------------------------------------
# 6. Pipeline principal
# ----------------------------------------------------------------------------
def main() -> None:
    df = load_logs(INPUT_PATH)
    print(f"Logs carregados: {len(df):,} linhas")

    df = build_features(df)
    df = train_and_predict(df)
    evaluate(df)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False, date_format="%Y-%m-%d %H:%M:%S")
    print(f"\nResultado salvo em: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
