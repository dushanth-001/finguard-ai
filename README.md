# 🛡️ FinGuard AI: Loan Risk & Intelligent Financial Advisor

![CI](https://github.com/dushanth-001/finguard-ai/actions/workflows/ci.yml/badge.svg)

End-to-end banking AI system: predicts loan default, explains **why** with SHAP,
and guides rejected applicants using a RAG chatbot over bank policy documents.

🎥 **Demo video:** <https://youtu.be/c917mGYNPGg>

![Dashboard](docs/screenshots/dashboard_rejected.png)

## Problem
Defaulted loans cost banks far more than wrongly rejected customers.
FinGuard scores applicants, explains every decision, and monitors model health.
Details: [docs/business_problem.md](docs/business_problem.md)

## Architecture
```mermaid
flowchart LR
    UI[Streamlit Dashboard] -->|JWT| API[FastAPI]
    API --> M[XGBoost + SHAP]
    API --> A[LangChain Agent]
    A --> R[(ChromaDB: policy PDFs)]
    A --> M
    API --> DB[(PostgreSQL)]
    DB --> D[Drift Monitor: PSI]
    GH[GitHub Actions] -->|test, build, deploy| AZ[Azure Container Apps]
```

## Results
| Model | 5-fold CV ROC-AUC |
|---|---|
| Dummy baseline | <0.5> |
| Logistic Regression | <0.8549> |
| Random Forest | <0.862> |
| LightGBM | <0.8631> |
| **XGBoost (Optuna-tuned)** | **<0.8634>** |

- Test ROC-AUC: **<0.870>**, PR-AUC: **<0.422>**
- Threshold chosen by business cost (missed defaulter = 10x wrong rejection)
- Cost reduction vs approving everyone: **<51>%**

## Key features
- **Data engineering:** PostgreSQL + Pandas ETL; found dataset error codes (96/98) during EDA and fixed them
- **ML:** baseline, 5-model comparison with 5-fold CV, Optuna tuning, MLflow tracking
- **Explainable AI:** SHAP reasons per decision + global importance, error analysis
- **GenAI advisor:** RAG over policy PDFs (ChromaDB, MiniLM embeddings, Gemini)
- **Agent:** 3 tools: policy search, EMI calculator, what-if risk simulator
- **API:** FastAPI, Pydantic validation, JWT auth, bcrypt, request logging
- **MLOps:** pytest, Docker, GitHub Actions CI/CD, Azure Container Apps, PSI drift monitoring

## Tech stack
Python, PostgreSQL, Pandas, scikit-learn, XGBoost, LightGBM, Optuna, MLflow, SHAP,
LangChain, ChromaDB, Gemini, FastAPI, Streamlit, Docker, GitHub Actions, Azure

## Screenshots
| Chat agent | Drift monitoring |
|---|---|
| ![Chat](docs/screenshots/chat.png) | ![Drift](docs/screenshots/drift.png) |

## Run locally
```bash
git clone https://github.com/<dushanth-001>/finguard-ai.git
cd finguard-ai
# 1. Download cs-training.csv from Kaggle "Give Me Some Credit" into data/raw/
# 2. Create .env with DB_URL, JWT_SECRET, GOOGLE_API_KEY, LLM_MODEL
docker compose up -d db
pip install -r requirements.txt
python -m src.etl.etl
python -m src.models.tune
python -m src.models.train
python -m src.models.shap_global
python -m src.advisor.make_policies
python -m src.advisor.ingest
docker compose up --build        # API :8000, Dashboard :8501
```

## Project structure
```
src/etl         EDA + data pipeline
src/models      features, comparison, tuning, training, SHAP, error analysis
src/advisor     RAG + agent
src/api         FastAPI, JWT, schemas
src/dashboard   Streamlit UI
src/monitoring  drift detection (PSI)
tests/          pytest suite
```

## Limitations and next steps
- Median imputation was done before the train/test split; production should fit it inside a pipeline
- Policy PDFs are samples, not real bank documents
- Drift check is manual; production needs a scheduled job
- Secrets should move to Azure Key Vault, database to a private network
- Fairness: segment-wise recall checked; a full bias audit is future work
- Data is a public Kaggle dataset, not real bank data
