## Retraining trigger policy

Retraining is triggered when either condition holds:

1. **Drift:** the daily drift check (KS test p < 0.01 or PSI > 0.2 on the mean-pixel
   feature, comparing the latest 300 requests with the training reference) raises an
   alert on **3 consecutive days**. A single alert may be noise or a one-off batch,
   so we wait for persistence.
2. **Accuracy drop:** accuracy on freshly labelled production samples falls by
   **more than 5%** relative to the baseline of 97.7% (below about 92.8%).

Process: an alert is written to `logs/alerts.jsonl`; the on-call engineer confirms it,
retrains on recent data plus the original training set, must pass the regression test
(accuracy on the fixed 1000 images at least baseline minus 0.02) in CI, and only then
deploys the new model artifact.

Limitation: the drift check needs no labels, but the accuracy trigger does. Labels
arrive late in practice, so drift is the early-warning signal and accuracy is the
confirmation.

## Hidden technical debt

1. **Training/serving skew in preprocessing.** The scaling to [0, 1] and flattening to
   784 values is done in `train_model.py` and again, separately, in
   `app/preprocess.py`. Nothing enforces that the two stay identical, so a change in
   one silently breaks the model's inputs. Fix: one shared preprocessing module,
   imported by both, with a test that compares them.
2. **Unversioned model artifact and data dependencies.** `model.joblib` is identified
   only by its filename and is committed to Git. It is tied to an exact scikit-learn
   version (pinned in `requirements.txt`) and to a reference sample and test set that
   live beside it. There is no record of which data, code or hyperparameters produced
   it, so it cannot be reproduced or rolled back cleanly. Fix: a model registry or at
   least versioned names plus a metadata file recording the data hash, code commit and
   library versions.

## Load-test results

Locust, headless, 30 s per run, against a single uvicorn worker on the same laptop
(Locust and the server shared the machine). Latencies in milliseconds.

| Concurrency | p50 | p95 | p99 | Req/s | Failures |
|---|---|---|---|---|---|
| 1 | 1 | 1 | 3 | 1141 | 0 |
| 10 | 4 | 8 | 13 | 1948 | 0 |
| 50 | 21 | 40 | 57 | 2021 | 0 |
| 100 | 48 | 110 | 190 | 1648 | 0 |

**Analysis.** Throughput rises from about 1,140 req/s at 1 user to about 2,000 req/s
at 50 users, then falls to about 1,650 at 100 users. The service saturates near 50
users: it runs one worker process, so extra users only queue and add scheduling
overhead, which is why p99 grows from 57 ms to 190 ms between 50 and 100 users.

**Comparison with Lab 9 (offline).** To be filled in after Lab 9. Expected: offline
per-image inference is well below the c=1 online p50 of 1 ms, because the online
path adds HTTP handling, JSON parsing of 784 numbers, input validation, and a log
write per request.