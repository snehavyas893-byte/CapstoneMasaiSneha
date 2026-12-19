# Zomato Order Intelligence Platform

Capstone project on synthetic food-delivery data. No real Zomato data is used.

**Status:** All five parts (A to E) are built.

## Reproduce
Python 3.12. Run from the repository root.

```bash
pip install -r requirements.txt
python data/generate_data.py                              # orders.csv rows: 12400
PYTHONPATH=. python scripts/partA_clean_and_audit.py      # cleaned rows: 11960
PYTHONPATH=. python scripts/partB_eta.py                  # FINAL lasso: test RMSE 4.919
PYTHONPATH=. python scripts/partB_cancel.py               # threshold 0.10
PYTHONPATH=. python scripts/partB_neural.py               # recommend: logistic regression
PYTHONPATH=. python scripts/partC_intelligence.py         # RMSE global 1.1751 item-based 1.0055
PYTHONPATH=. python scripts/partD_triage.py               # triage accuracy for both prompts
PYTHONPATH=. python scripts/partD_build_index.py          # collection count 18
PYTHONPATH=. python scripts/partD_retrieval.py            # Hit@3 and MRR for four retrievers
PYTHONPATH=. python scripts/partD_rag.py                  # chosen similarity threshold
PYTHONPATH=. python scripts/partD_guardrails.py           # guardrail tables
PYTHONPATH=. python scripts/partD_eval.py                 # judge scores, human grading
PYTHONPATH=. python scripts/partE_verify.py               # API checks, gates, latency, git history
PYTHONPATH=. python scripts/partE_drift.py                # drift tables
PYTHONPATH=. python scripts/partE_responsible_ai.py       # fairness, privacy, model cards, oversight
PYTHONPATH=. python scripts/partE_docker_check.py         # Docker build and /health (or a stated alternative)
```

## Data dictionary: orders.csv (raw, deliberately dirty)

| column | meaning |
|---|---|
| order_id | order identifier |
| customer_id | joins to customers.csv |
| restaurant_id | joins to restaurants.csv |
| order_ts | order time, text in two formats (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM) |
| city | inconsistent case, stray spaces and the spelling "Bangalore" |
| items | number of items |
| order_value_inr | basket value in rupees, some stored as text such as INR 1,240 |
| distance_km | restaurant to customer distance |
| prep_time_min | kitchen preparation time |
| rider_load | orders already assigned to the rider |
| weather | clear, rain, heavy_rain or the text NA |
| payment_mode | upi, card, cod or wallet |
| promo_used | 0 or 1 |
| delivery_time_min | target of the ETA model |
| cancelled | 0 or 1, target of the cancellation model |
| refund_issued | 0 or 1, recorded after the order outcome |

## Other files in data/

- `restaurants.csv`: restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3).
- `customers.csv`: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share.
- `interactions.csv`: user_id, restaurant_id, rating (1 to 5); user_id is not customer_id.
- `tickets.csv`: ticket_id, text, category (six classes).
- `help_center.json`: 18 policy documents (doc_id, text).
- `golden_set.json`: 16 questions with expected_doc_id.
- `anomaly_truth.csv`: order_id of the 120 injected abnormal baskets.
- `train.csv`, `test.csv`: cleaned stratified split with is_value_outlier; missing values kept.
- `train_imputed.csv`, `test_imputed.csv`: filled with training medians and mode.

## Free-path choices (Part D)

The scripts try the free local models first and fall back automatically:

- Language model: Qwen/Qwen2.5-0.5B-Instruct on CPU, otherwise a deterministic keyword stub.
- Embeddings: all-MiniLM-L6-v2, otherwise TF-IDF with cosine similarity.
- Re-ranker: cross-encoder/ms-marco-MiniLM-L-6-v2, otherwise row (d) equals row (c).
- Vector store: ChromaDB, local and persisted in `chroma_store/` (not committed; rebuilt by `partD_build_index.py`).

Set `PARTD_BACKEND=stub` to force the stand-ins. Each report section states which path it used.

## Run the API

```bash
pip install -r requirements.txt
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open the /docs page on port 8000 of your own machine for the interactive endpoints. Run the checks with
`PYTHONPATH=. python tests/api_checks.py`. With Docker: `docker build -t zomato-api .` then
`docker run -p 8000:8000 zomato-api`. Free-path choices: the API checks use the deterministic stub for the
support assistant (`PARTD_BACKEND=stub`), and the Docker image does too.
