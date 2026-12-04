# ThreatLens AI

Sistema de detecção de anomalias em logs de aplicação com Machine Learning e dashboard operacional no Power BI.

## Sobre o projeto

ThreatLens AI gera logs sintéticos realistas, extrai features de comportamento (janelas de tempo, país incomum, tempo de resposta anormal etc.) e usa Isolation Forest para detectar anomalias. O resultado é exportado e visualizado em um dashboard no Power BI.

**Resultados obtidos:**
- Precision: 92,6%
- Recall: 92,6%
- F1-Score: 92,6%
- Dataset: 50.000 eventos

## Tecnologias

- Python
- Pandas / NumPy
- scikit-learn (Isolation Forest)
- Power BI

## Estrutura
threatlens-ai/

├── data/

│   ├── raw/                  # logs gerados

│   └── processed/            # dados com predição

├── src/

│   ├── generate_logs.py

│   └── detect_anomalies.py

├── projeto.pbix              # dashboard Power BI

└── requirements.txt

## Como rodar

```bash
pip install -r requirements.txt
python src/generate_logs.py
python src/detect_anomalies.py

Depois abra o arquivo projeto.pbix no Power BI Desktop.

O que o projeto demonstra
Geração de dados sintéticos realistas
Feature engineering para detecção de anomalias
Modelo de Machine Learning não supervisionado
Pipeline completo de dados
Dashboard analítico no Power BI