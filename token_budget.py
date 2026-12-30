"""Compute global batch size and training token positions."""

def run(micro_batch_size, replicas, accumulation, sequence_length, updates):
    for value in (micro_batch_size, replicas, accumulation, sequence_length, updates):
        if type(value) is not int or value <= 0:
            raise ValueError("batch dimensions and optimizer updates must be positive integers")
    batch = micro_batch_size * replicas * accumulation
    return {"global_batch": batch, "positions": batch * sequence_length * updates}


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="UTF-8 JSON file")
    args = parser.parse_args()
    try:
        record = json.loads(args.input.read_text(encoding="utf-8-sig"))
        if not isinstance(record, dict):
            raise ValueError("expected one JSON object")
        output = run(**record)
    except (ValueError, TypeError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(output, ensure_ascii=False, allow_nan=False))
