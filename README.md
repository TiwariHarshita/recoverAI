# RecoverAI

A backend that helps Razorpay merchants recover failed payments. It works out why a payment failed, scores the possible next steps, checks them against the merchant's rules, and picks one.

[![Watch the demo video](docs/demo-cover.jpg)](https://cdn.jsdelivr.net/gh/TiwariHarshita/recoverAI@main/docs/demo.mp4)

**[Watch the 85-second demo](https://cdn.jsdelivr.net/gh/TiwariHarshita/recoverAI@main/docs/demo.mp4)** · **[Try it live](https://recoverai-mpdx.onrender.com)** (if it is asleep, the first visit can take a few minutes)

<sub>All payments and results in the video are simulated. Voice: AI-generated with [ElevenLabs](https://elevenlabs.io).</sub>

> **Status:** a signed Razorpay webhook opens a case, and the agent takes it from there: it plans, acts, follows up and stops. A dashboard shows every case and decision. It has only been tested with simulated customers and Razorpay test mode, so every result below is simulated.

## How it works

```mermaid
flowchart LR
    A["Razorpay webhook"] --> B["Diagnose failure"]
    B --> C["List possible actions"]
    C --> D["Plan up to 3 steps ahead,<br/>within the merchant's rules"]
    D --> E["Take the first step,<br/>or ask for approval"]
    E --> F{"Paid?"}
    F -- no --> C
    F -- yes --> G["Close the case"]
```

Possible actions include retrying now or later, sending a payment link, asking for a new payment method, sending a reminder, and handing the case to a person.

**The planner** checks every allowed order of up to three steps, with several waiting times between them, and works out the money to expect from each plan. It takes only the first step of the best plan, then plans again after the result. In technical terms it solves a small finite-horizon Markov decision process exactly. The chance of each step being paid comes from a CatBoost model trained on full case histories, so it knows what was already tried and how recently the customer was contacted.

**Hard limits** always come first: quiet hours, contact limits, do-not-contact requests, disputes, the merchant's recovery window, and a person's approval for large amounts. Every decision is written to an audit trail.

**Payment safety:**

- If a payment fails a risk check, the agent doesn't contact the customer. The case goes to a person.
- Before it creates any link, the agent asks Razorpay about the original payment, because a failed payment can still succeed days later. If it did, the agent stops asking for money.
- If Razorpay's reply is lost, the agent looks for the link by its reference, so it can use it or cancel it.

## Results

Share of the money at risk that was recovered, with the whole agent running on 1,000 simulated cases per customer type. Every method met the same cases:

| Method | Steady customers | Typical | Harsh |
|---|---:|---:|---:|
| One step at a time | 51.7% | 47.1% | 40.9% |
| Hand to a person last, wait 96 hours | 72.8% | 63.8% | 56.8% |
| **Planner** | **77.7%** | **72.5%** | **68.8%** |

Typical and harsh customers get tired of messages, pay slowly, or opt out. Approvals were given automatically. The customers' behaviour is an assumption, and the model learned from the same kind of simulated customers, so real results could differ.

Run the comparison again with `python -m experiments.compare_decisions`.

## Try the demo

It needs no database and no keys:

```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
RECOVERAI_DEMO=1 uvicorn app.main:app
```

Open http://localhost:8000, look at a case and its plan, then press **Advance 1 day** to watch payments arrive.

## Host the demo

[render.yaml](render.yaml) sets up the demo on Render's free plan. In Render, choose **New**, then **Blueprint**, and pick this repository. It uses simulated payments only and needs no keys.

The free plan stops the demo after 15 minutes without visitors, so the app visits its own `/health` page every 10 minutes to stay awake. After 30 minutes without visitors it goes back to day 7. If the demo does stop, the next visit can take two or three minutes.

## Tech stack

Python, FastAPI, PostgreSQL, SQLAlchemy, CatBoost, scikit-learn, Razorpay Test APIs and webhooks, Docker

## Run it locally

```bash
git clone https://github.com/TiwariHarshita/recoverAI.git
cd recoverAI/backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env          # add your Razorpay TEST keys and a RECOVERAI_API_KEY
set -a; source .env; set +a   # load the settings into this terminal
docker compose -f docker-compose.postgres.yml up -d
python -m app.db.init_db      # create the tables
uvicorn app.main:app --reload
```

In a second terminal, with the same settings loaded, start the worker that follows up on cases:

```bash
python -m app.worker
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
