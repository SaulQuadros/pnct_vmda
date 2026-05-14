---
title: pnct-app
sdk: docker
app_port: 7860
---

# PNCT Volumetria (Streamlit)

App em Python/Streamlit para análise de volumetria de tráfego PNCT a partir de CSV horário.

## Como rodar

1. Instale dependências:

```bash
pip install -r requirements.txt
```

2. Execute o app:

```bash
streamlit run app.py
```

## Observações

- O carregador detecta automaticamente a linha de cabeçalho começando por `Data;`.
- A agregação sempre parte do dado horário (bit semente) e soma para dia/semana/mês.
- Os agrupamentos comerciais leves/médios/pesados estão em `domain/pnct_groups.py` e devem ser validados com `03_prop_class.pdf`.

## Deploy Cloud Run (região configurável)

```bash
cd pnct
export PROJECT_ID="<PROJECT_ID>"
export REGION="<REGION>"   # ex.: us-central1, southamerica-east1
./deploy_cloud_run.sh
```

Para obter a URL publicada:

```bash
gcloud run services describe pnct --region "<REGION>" --format="value(status.url)"
```
