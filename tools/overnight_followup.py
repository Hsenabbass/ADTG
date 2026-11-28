"""Run two preregistered diagnostics as their checkpoints become available."""
import argparse
import json
import subprocess
import sys
import time

from tools.overnight_study import OUT, RECORD, run_batch
from tools.overnight_campaign import tasks
from tools.overnight_review import audit


def wait_for(predicate):
    while not predicate():
        time.sleep(30)


def invoke(module, *args):
    subprocess.run([sys.executable, "-B", "-m", module, *map(str, args)], check=True)


def contextual_probe():
    wait_for(lambda: (RECORD / "mechanism_screen.json").is_file())
    for origin in (1, 2, 3):
        if not (RECORD / f"context_probe_f{origin}.json").exists():
            invoke("tools.overnight_context_probe", origin)


def long_validation():
    wait_for(lambda: (RECORD / "replication_lock.json").is_file())
    choice = json.loads((RECORD / "replication_lock.json").read_text())["candidate"]
    step, candidate = choice["step"], choice["model"]
    for size in (200, 350, 500):
        for model in ("base", candidate):
            if not (RECORD / f"horizon_{size}_{model}_{step}_score.json").is_file():
                invoke("tools.overnight_horizon", "score", "--arm", model, "--size", size, "--step", step)
        invoke("tools.overnight_horizon", "compare", "--arm", candidate, "--size", size, "--step", step)


def spaced_retrieval():
    wait_for(lambda: "Initial campaign complete" in (OUT / "campaign.log").read_text())
    arms = ["spaced", "spaced_t"]
    run_batch("spaced", tasks(arms))
    run_batch("spaced_confirmation", tasks(arms, origins=(4,)))
    audit(allow_confirmation=True)


def prior_policies():
    wait_for(lambda: "Initial campaign complete" in (OUT / "campaign.log").read_text())
    choice = json.loads((RECORD / "replication_lock.json").read_text())["candidate"]
    for seed in (42, 43):
        for model in ("base", choice["model"]):
            size = choice["size"]
            for origin in (1, 2, 3, 4):
                evidence = RECORD / f"prior_policy_f{origin}_{size}_{model}_s{seed}.json"
                if not evidence.exists():
                    invoke("tools.overnight_prior_policy", origin, "--arm", model, "--size", size, "--seed", seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("context", "horizon", "spaced", "policies"))
    args = parser.parse_args()
    {"context": contextual_probe, "horizon": long_validation, "spaced": spaced_retrieval,
     "policies": prior_policies}[args.phase]()
