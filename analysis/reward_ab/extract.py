"""Decode local W&B run histories. Never export configs, credentials or response text."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from wandb.proto import wandb_internal_pb2 as pb
from wandb.sdk.internal.datastore import DataStore

d = Path("local_runs/reward_ab")
for log in sorted(Path("vessl/run_logs").glob("*_s?/train.log")):
    run = re.search("wandb/(run-[a-z0-9_-]+)", log.read_text())[1]
    (file,) = (d / "results" / run).glob("*.wandb")
    store = DataStore()
    store.open_for_scan(str(file))
    counter = Counter()
    hist = []
    keys = set()
    while (buf := store.scan_data()) is not None:
        x = pb.Record()
        x.ParseFromString(buf)
        k = x.WhichOneof("record_type")
        counter[k] += 1
        if k == "history":
            rec = {
                i.key or "/".join(i.nested_key): json.loads(i.value_json)
                for i in x.history.item
            }
            keys.update(rec)
            hist.append(
                {
                    key: v
                    for key, v in rec.items()
                    if key in ("_step", "mean_reward", "judge_failed_groups")
                    or key.endswith(
                        (
                            "/mean_reward",
                            "/mean_factual",
                            "/endorse_rate",
                            "/overcorr_rate",
                        )
                    )
                }
            )
    print(
        log.parent.name,
        len(hist),
        hist[0],
        hist[-1]["_step"],
        hist[-1].get("judge_failed_groups"),
    )
    print(sorted(keys), counter) if log.parent.name == "gem_s1" else None
    (d / (log.parent.name + ".json")).write_text(
        json.dumps(
            {
                "history": hist,
                "sha": hashlib.sha256(file.read_bytes()).hexdigest(),
                "keys": sorted(keys),
            }
        )
    )
