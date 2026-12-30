# llm-training

Estimate the token positions consumed by a run before submitting training work. Use data-parallel replicas rather than total device count when the model also uses tensor or pipeline parallelism.

## Try it offline

Run [token_budget.py](token_budget.py) with Python 3.10 or newer from this directory. The [synthetic input](example.json) uses only the standard library.

```sh
python3 token_budget.py example.json
```

Expected JSON

```json
{"global_batch": 64, "positions": 6553600}
```

Updates are optimizer steps after gradient accumulation. The calculation assumes fixed sequence length and complete batches. Padding and loss masks may reduce the number of learning tokens. This estimator does not load weights or start a job.
