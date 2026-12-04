#!/usr/bin/env python3
"""
generate_logs.py
================
Gera 50.000 linhas de logs sintéticos de um sistema web/API e salva em
`data/raw/logs.csv` (caminho relativo à pasta do script).

Colunas geradas
---------------
timestamp         datetime do evento (YYYY-MM-DD HH:MM:SS)
user_id           identificador do usuário (ex.: U00042)
ip_address        IPv4 de origem
action            login | logout | file_download | admin_access | api_call |
                  password_reset | failed_login
status_code       código HTTP
response_time_ms  tempo de resposta em milissegundos
device_type       desktop | mobile | tablet | api_client
country           código ISO do país de origem
is_anomaly        0 (normal) ou 1 (anomalia)

Estratégia
----------
1. Cria um "universo" de usuários, cada um com país de origem, dispositivo
   preferido e 2 IPs habituais (admins sempre no Brasil, por exemplo).
2. Gera tráfego NORMAL com padrões realistas (pico em horário comercial,
   tempos de resposta log-normais, status codes por ação).
3. Injeta ~4% de ANOMALIAS, de 4 tipos:
     - brute force / credential stuffing (rajadas de failed_login do mesmo IP)
     - admin_access vindo de país incomum (e/ou usuário sem privilégio)
     - response_time muito alto (lentidão/erros 5xx)
     - download em massa (possível exfiltração) de um mesmo usuário
4. Ordena por timestamp e salva o CSV.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Configuração geral
# ----------------------------------------------------------------------------
SEED = 42                      # reprodutibilidade
N_ROWS = 50_000                # total de linhas no CSV
ANOMALY_RATE = 0.04            # ~4% de anomalias (dentro da faixa de 3-5%)
N_USERS = 2_000                # usuários distintos
N_ADMINS = 40                  # quantos deles são administradores
START_DATE = pd.Timestamp("2025-01-01")
DAYS = 30                      # janela de tempo dos logs

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = BASE_DIR / "data" / "raw" / "logs.csv"

# ----------------------------------------------------------------------------
# Constantes de domínio
# ----------------------------------------------------------------------------
ACTIONS = [
    "api_call", "login", "logout", "file_download",
    "failed_login", "password_reset", "admin_access",
]
ACTION_WEIGHTS = [0.45, 0.17, 0.14, 0.12, 0.06, 0.04, 0.02]

# Países "comuns" (base de usuários) e suas probabilidades
COMMON_COUNTRIES = ["BR", "US", "DE", "GB", "FR", "PT", "CA", "AR", "IN", "JP"]
COUNTRY_WEIGHTS = [0.55, 0.15, 0.06, 0.05, 0.04, 0.04, 0.03, 0.03, 0.03, 0.02]

# Países raramente (ou nunca) vistos no tráfego legítimo
UNUSUAL_COUNTRIES = ["RU", "CN", "KP", "IR", "NG", "VN", "RO", "UA"]

# Primeiros octetos de IP por país (apenas para dar "cara" realista aos IPs)
IP_PREFIXES = {
    "BR": [177, 179, 187, 189, 200, 201],
    "US": [3, 13, 34, 52, 104, 172],
    "DE": [5, 46, 78, 85, 91],
    "GB": [2, 31, 81, 86, 90],
    "FR": [37, 62, 82, 88, 92],
    "PT": [78, 85, 94, 188, 195],
    "CA": [24, 70, 99, 142, 198],
    "AR": [168, 181, 186, 190, 200],
    "IN": [14, 27, 49, 103, 117],
    "JP": [27, 60, 126, 133, 210],
    "RU": [5, 31, 77, 95, 176],
    "CN": [36, 58, 111, 119, 223],
    "KP": [175, 210],
    "IR": [2, 5, 37, 78, 91],
    "NG": [41, 105, 154, 197],
    "VN": [14, 27, 113, 171],
    "RO": [5, 79, 86, 188],
    "UA": [31, 46, 91, 176],
}

HUMAN_DEVICES = ["desktop", "mobile", "tablet"]
HUMAN_DEVICE_WEIGHTS = [0.55, 0.40, 0.05]

# Status code (valores, probabilidades) por ação
STATUS_BY_ACTION = {
    "login":          ([200, 302, 500, 503], [0.90, 0.08, 0.01, 0.01]),
    "logout":         ([200, 204, 302],      [0.60, 0.30, 0.10]),
    "file_download":  ([200, 206, 403, 404, 500], [0.90, 0.03, 0.02, 0.04, 0.01]),
    "admin_access":   ([200, 403],           [0.95, 0.05]),
    "api_call":       ([200, 201, 204, 400, 404, 429, 500],
                       [0.68, 0.10, 0.05, 0.07, 0.05, 0.02, 0.03]),
    "password_reset": ([200, 202, 400, 404], [0.60, 0.30, 0.05, 0.05]),
    "failed_login":   ([401, 403, 429],      [0.90, 0.07, 0.03]),
}

# Tempo de resposta "normal": (mediana em ms, sigma da log-normal) por ação
RESPONSE_PARAMS = {
    "login":          (180, 0.45),
    "logout":         (60, 0.40),
    "file_download":  (900, 0.70),
    "admin_access":   (250, 0.50),
    "api_call":       (120, 0.60),
    "password_reset": (350, 0.50),
    "failed_login":   (150, 0.40),
}

# Peso de cada hora do dia (0-23): pico em horário comercial
HOUR_WEIGHTS = np.array(
    [1, 1, 1, 1, 1, 2, 4, 7, 10, 12, 12, 11,
     10, 11, 12, 12, 11, 9, 7, 6, 5, 4, 3, 2], dtype=float
)
# Anomalias de admin/exfiltração tendem a ocorrer de madrugada
NIGHT_WEIGHTS = np.array(
    [8, 9, 9, 9, 8, 6, 2, 1, 1, 1, 1, 1,
     1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 4, 6], dtype=float
)

COLUMNS = [
    "timestamp", "user_id", "ip_address", "action", "status_code",
    "response_time_ms", "device_type", "country", "is_anomaly",
]


# ----------------------------------------------------------------------------
# Funções utilitárias
# ----------------------------------------------------------------------------
def random_ip(rng: np.random.Generator, country: str) -> str:
    """Gera um IPv4 plausível para o país informado."""
    first = rng.choice(IP_PREFIXES[country])
    return f"{first}.{rng.integers(0, 256)}.{rng.integers(1, 255)}.{rng.integers(1, 255)}"


def random_ips(rng: np.random.Generator, countries) -> np.ndarray:
    """Versão em lote de `random_ip` (um IP por país informado)."""
    return np.array([random_ip(rng, c) for c in countries], dtype=object)


def random_offsets(rng: np.random.Generator, n: int, hour_weights: np.ndarray) -> np.ndarray:
    """Sorteia `n` instantes (em segundos desde START_DATE) seguindo um perfil horário."""
    day = rng.integers(0, DAYS, n)
    hour = rng.choice(24, size=n, p=hour_weights / hour_weights.sum())
    minute = rng.integers(0, 60, n)
    second = rng.integers(0, 60, n)
    return day * 86_400 + hour * 3_600 + minute * 60 + second


def to_timestamp(offsets: np.ndarray) -> pd.DatetimeIndex:
    """Converte deslocamentos em segundos para datetimes."""
    return START_DATE + pd.to_timedelta(offsets, unit="s")


def normal_response_time(rng: np.random.Generator, actions: np.ndarray) -> np.ndarray:
    """Tempo de resposta log-normal por ação, com cauda limitada a 4 s."""
    rt = np.empty(len(actions))
    for action, (median, sigma) in RESPONSE_PARAMS.items():
        mask = actions == action
        rt[mask] = median * np.exp(sigma * rng.standard_normal(mask.sum()))
    rt = np.maximum(rt, 10)
    # Evita acúmulo de valores exatamente no teto: re-sorteia os que passaram de 4 s
    too_slow = rt > 4_000
    rt[too_slow] = rng.uniform(2_000, 4_000, too_slow.sum())
    return rt.astype(int)


# ----------------------------------------------------------------------------
# Universo de usuários
# ----------------------------------------------------------------------------
def build_users(rng: np.random.Generator) -> pd.DataFrame:
    """Cria usuários com país de origem, dispositivo, IPs habituais e nível de atividade."""
    user_ids = np.array([f"U{i:05d}" for i in range(1, N_USERS + 1)])
    home_country = rng.choice(COMMON_COUNTRIES, size=N_USERS, p=COUNTRY_WEIGHTS)
    device = rng.choice(HUMAN_DEVICES, size=N_USERS, p=HUMAN_DEVICE_WEIGHTS)

    # Administradores: sempre no Brasil (sede da empresa) e usando desktop
    is_admin = np.zeros(N_USERS, dtype=bool)
    is_admin[rng.choice(N_USERS, N_ADMINS, replace=False)] = True
    home_country[is_admin] = "BR"
    device[is_admin] = "desktop"

    # Cada usuário tem 2 IPs habituais (ex.: casa e trabalho)
    ip_1 = random_ips(rng, home_country)
    ip_2 = random_ips(rng, home_country)

    # Alguns usuários são bem mais ativos que outros
    activity = rng.gamma(shape=1.5, scale=1.0, size=N_USERS)
    activity /= activity.sum()

    return pd.DataFrame({
        "user_id": user_ids, "home_country": home_country, "device": device,
        "is_admin": is_admin, "ip_1": ip_1, "ip_2": ip_2, "activity": activity,
    })


# ----------------------------------------------------------------------------
# Tráfego normal
# ----------------------------------------------------------------------------
def generate_normal_rows(rng: np.random.Generator, users: pd.DataFrame, n: int) -> pd.DataFrame:
    """Gera `n` eventos legítimos (is_anomaly = 0)."""
    action = rng.choice(ACTIONS, size=n, p=ACTION_WEIGHTS).astype(object)

    # Quem faz a ação: ponderado pela atividade; admin_access só para administradores
    uidx = rng.choice(len(users), size=n, p=users["activity"].values)
    is_admin_action = action == "admin_access"
    admin_idx = np.flatnonzero(users["is_admin"].values)
    uidx[is_admin_action] = rng.choice(admin_idx, size=is_admin_action.sum())

    # País/IP: normalmente o do usuário; ~3% viajando/usando VPN em outro país comum
    country = users["home_country"].values[uidx].copy()
    ip = np.where(rng.integers(0, 2, n) == 0,
                  users["ip_1"].values[uidx], users["ip_2"].values[uidx]).astype(object)
    travelling = (rng.random(n) < 0.03) & ~is_admin_action
    country[travelling] = rng.choice(COMMON_COUNTRIES, size=travelling.sum())
    ip[travelling] = random_ips(rng, country[travelling])

    # Dispositivo: preferido do usuário; chamadas de API muitas vezes vêm de clientes de API
    device = users["device"].values[uidx].astype(object)
    api_client = (action == "api_call") & (rng.random(n) < 0.5)
    device[api_client] = "api_client"

    # Status code por ação
    status = np.empty(n, dtype=int)
    for act, (codes, probs) in STATUS_BY_ACTION.items():
        mask = action == act
        status[mask] = rng.choice(codes, size=mask.sum(), p=probs)

    return pd.DataFrame({
        "timestamp": to_timestamp(random_offsets(rng, n, HOUR_WEIGHTS)),
        "user_id": users["user_id"].values[uidx],
        "ip_address": ip,
        "action": action,
        "status_code": status,
        "response_time_ms": normal_response_time(rng, action),
        "device_type": device,
        "country": country,
        "is_anomaly": 0,
    })


# ----------------------------------------------------------------------------
# Anomalias
# ----------------------------------------------------------------------------
def generate_brute_force(rng: np.random.Generator, users: pd.DataFrame, n: int) -> pd.DataFrame:
    """
    Rajadas de failed_login do MESMO IP em poucos minutos.
    Alguns ataques mirram vários usuários (credential stuffing) e alguns
    terminam em um login bem-sucedido (conta comprometida).
    """
    frames, remaining = [], n
    while remaining > 0:
        size = min(int(rng.integers(15, 45)), remaining)

        # Janela do ataque: 2 a 15 minutos
        start = int(rng.integers(0, DAYS * 86_400 - 3_600))
        window = int(rng.integers(120, 900))
        offsets = np.sort(start + rng.integers(0, window, size))

        # Atacante: IP de país incomum ou comum
        country = rng.choice(UNUSUAL_COUNTRIES + ["US", "BR", "DE"])
        ip = random_ip(rng, country)

        # Alvo(s)
        n_targets = int(rng.choice([1, 1, 3]))
        targets = users["user_id"].values[rng.choice(len(users), n_targets, replace=False)]

        action = np.full(size, "failed_login", dtype=object)
        status = rng.choice([401, 403, 429], size=size, p=[0.80, 0.05, 0.15])
        if size >= 5 and rng.random() < 0.30:     # 30% dos ataques "dão certo"
            action[-1], status[-1] = "login", 200

        frames.append(pd.DataFrame({
            "timestamp": to_timestamp(offsets),
            "user_id": rng.choice(targets, size=size),
            "ip_address": ip,
            "action": action,
            "status_code": status,
            "response_time_ms": np.maximum(rng.normal(150, 40, size), 30).astype(int),
            "device_type": rng.choice(["desktop", "api_client"], size=size, p=[0.3, 0.7]),
            "country": country,
            "is_anomaly": 1,
        }))
        remaining -= size
    return pd.concat(frames, ignore_index=True)


def generate_unusual_admin_access(rng: np.random.Generator, users: pd.DataFrame, n: int) -> pd.DataFrame:
    """
    admin_access vindo de país incomum, geralmente de madrugada.
    Metade usa contas de admin (possível sequestro); metade usa contas
    comuns tentando escalar privilégio (maioria recebe 403).
    """
    admin_idx = np.flatnonzero(users["is_admin"].values)
    regular_idx = np.flatnonzero(~users["is_admin"].values)

    from_regular = rng.random(n) < 0.5
    uidx = np.where(from_regular, rng.choice(regular_idx, n), rng.choice(admin_idx, n))
    country = rng.choice(UNUSUAL_COUNTRIES, size=n)

    status = np.where(
        from_regular,
        rng.choice([403, 200], size=n, p=[0.75, 0.25]),
        rng.choice([200, 403], size=n, p=[0.85, 0.15]),
    )
    median, sigma = RESPONSE_PARAMS["admin_access"]

    return pd.DataFrame({
        "timestamp": to_timestamp(random_offsets(rng, n, NIGHT_WEIGHTS)),
        "user_id": users["user_id"].values[uidx],
        "ip_address": random_ips(rng, country),
        "action": "admin_access",
        "status_code": status,
        "response_time_ms": (median * 1.3 * np.exp(sigma * rng.standard_normal(n))).astype(int),
        "device_type": rng.choice(["desktop", "api_client"], size=n, p=[0.6, 0.4]),
        "country": country,
        "is_anomaly": 1,
    })


def generate_slow_responses(rng: np.random.Generator, users: pd.DataFrame, n: int) -> pd.DataFrame:
    """Eventos aparentemente normais, mas com response_time muito alto (5-45 s) e erros 5xx."""
    df = generate_normal_rows(rng, users, n)
    df["response_time_ms"] = np.clip(
        rng.lognormal(mean=np.log(11_000), sigma=0.45, size=n), 5_000, 45_000
    ).astype(int)

    # Lentidão extrema costuma vir acompanhada de erros de servidor/gateway
    keep_status = df["action"].isin(["failed_login"]).values
    slow_status = rng.choice([200, 500, 502, 503, 504], size=n, p=[0.35, 0.20, 0.10, 0.15, 0.20])
    df["status_code"] = np.where(keep_status, df["status_code"].values, slow_status)
    df["is_anomaly"] = 1
    return df


def generate_mass_downloads(rng: np.random.Generator, users: pd.DataFrame, n: int) -> pd.DataFrame:
    """Um usuário baixa dezenas de arquivos em poucos minutos, geralmente de madrugada."""
    frames, remaining = [], n
    while remaining > 0:
        size = min(int(rng.integers(20, 60)), remaining)
        uidx = int(rng.integers(0, len(users)))

        start = int(random_offsets(rng, 1, NIGHT_WEIGHTS)[0])
        window = int(rng.integers(300, 1_200))
        offsets = np.sort(start + rng.integers(0, window, size))

        frames.append(pd.DataFrame({
            "timestamp": to_timestamp(offsets),
            "user_id": users["user_id"].values[uidx],
            "ip_address": users["ip_1"].values[uidx],
            "action": "file_download",
            "status_code": rng.choice([200, 206, 500], size=size, p=[0.93, 0.05, 0.02]),
            "response_time_ms": (1_800 * np.exp(0.5 * rng.standard_normal(size))).astype(int),
            "device_type": "desktop",
            "country": users["home_country"].values[uidx],
            "is_anomaly": 1,
        }))
        remaining -= size
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------
# Pipeline principal
# ----------------------------------------------------------------------------
def main() -> None:
    rng = np.random.default_rng(SEED)
    users = build_users(rng)

    # Quantas linhas de cada tipo de anomalia (somam exatamente n_anomalies)
    n_anomalies = round(N_ROWS * ANOMALY_RATE)
    n_brute = int(n_anomalies * 0.35)
    n_admin = int(n_anomalies * 0.25)
    n_slow = int(n_anomalies * 0.20)
    n_download = n_anomalies - n_brute - n_admin - n_slow

    anomalies = pd.concat([
        generate_brute_force(rng, users, n_brute),
        generate_unusual_admin_access(rng, users, n_admin),
        generate_slow_responses(rng, users, n_slow),
        generate_mass_downloads(rng, users, n_download),
    ], ignore_index=True)

    normal = generate_normal_rows(rng, users, N_ROWS - len(anomalies))

    # Junta tudo, ordena cronologicamente e garante a ordem das colunas
    df = (pd.concat([normal, anomalies], ignore_index=True)
            .sort_values("timestamp", kind="stable")
            .reset_index(drop=True)[COLUMNS])

    assert len(df) == N_ROWS, "Número de linhas inesperado"

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False, date_format="%Y-%m-%d %H:%M:%S")

    # Resumo no terminal
    print(f"Arquivo salvo em: {OUTPUT_PATH}")
    print(f"Linhas: {len(df):,} | Anomalias: {df['is_anomaly'].sum():,} "
          f"({df['is_anomaly'].mean():.2%})")
    print("\nAções (%):")
    print((df["action"].value_counts(normalize=True) * 100).round(1).to_string())


if __name__ == "__main__":
    main()
