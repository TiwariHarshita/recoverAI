# RecoverAI

A backend that helps Razorpay merchants recover failed payments. It works out why a payment failed, scores the possible next steps, checks them against the merchant's rules, and picks one.

> **Status:** live webhooks currently create a case and diagnose it. Choosing and running an action works in the simulator and tests, and isn't connected to the webhook yet. A dashboard, case APIs and a LangGraph workflow are planned. All results below are simulated.

## How it works

```mermaid
flowchart LR
    A["Razorpay webhook"] --> B["Diagnose failure"]
    B --> C["List possible actions"]
    C --> D["Check merchant policy"]
    D --> E["Score with ML model"]
    E --> F["Execute, schedule or ask for approval"]
```

Possible actions include retrying now or later, sending a payment link, asking for a new payment method, sending a reminder, and escalating to a person.

## Results

200 simulated cases, 5 rollouts each:

| Policy | Share of at-risk amount recovered |
|---|---:|
| Fixed rules | 36.7% |
| CatBoost | 47.4% |
| Logistic regression | 50.8% |

Both models beat the fixed rules. The simpler logistic model did slightly better than CatBoost here, and the two have almost the same ROC AUC (0.67) on held-out data.

## Tech stack

Python, FastAPI, PostgreSQL, SQLAlchemy, CatBoost, scikit-learn, Razorpay Test APIs and webhooks, Docker

## Run it locally

```bash
git clone https://github.com/TiwariHarshita/recoverAI.git
cd recoverAI/backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env          # add your Razorpay TEST keys
docker compose -f docker-compose.postgres.yml up -d
uvicorn app.main:app --reload
```

## Run the tests

From the `backend` folder:

```bash
ruff check .            # code check
python -m pytest -n auto
```

The PostgreSQL locking tests are skipped unless `TEST_DATABASE_URL` points to a PostgreSQL database whose name ends in `_test`. Those tests delete every table in it. GitHub Actions runs all of this on every push.

## Project structure

```
backend/app/          API, domain logic, services, Razorpay integration
backend/simulator/    Synthetic merchants, customers and payment failures
backend/experiments/  Model training and policy evaluation
backend/artifacts/    Saved models and evaluation results
backend/tests/        Test suite
```
