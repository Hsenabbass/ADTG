"""Check published M3 evidence, prepare a dataset, or reproduce Isolation Graph."""

import argparse
from hashlib import file_digest
import json
from math import isclose
from pathlib import Path
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks"
FINAL = ROOT / "Final-Benchmark"
PAIRED = ROOT / "R-Benchmark"
WEIGHTS = FINAL / "weights"
RUN = ROOT / "runs/m3-benchmark-v1"
DATASETS = ("cert", "atlas", "spedia")
SEEDS = (42, 43, 44)
METRIC_TOLERANCE = 0.001
ATLAS_DATA_REVISION = "aef861959a3351f9f5743ef96e4f49ba6c17b028"
ATLAS_LABEL_REVISION = "79ed2fa926d52ce48b0d2c65b68f56453cc653c1"


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify():
    digest = sha256(BENCH / "m3-benchmark-v1.json")
    paired = read(PAIRED / "results.json")
    final = read(FINAL / "results.json")
    ig = read(FINAL / "ig-r-on-results.json")
    checkpoints = read(WEIGHTS / "manifest.json")
    check(digest == paired["split_sha256"] == final["split_sha256"] == ig["manifest_sha256"],
          "Result files refer to different split manifests")
    check(paired["seeds"] == final["seeds"] == list(SEEDS), "Registered seeds differ")
    for key, filename in (("contract_sha256", "contract.json"),
                          ("selection_sha256", "selection-hashes.json")):
        got = sha256(Path(__file__).with_name(filename))
        check(paired[key] == final[key] == got, f"Frozen baseline {filename} differs")
    for path, expected in read(Path(__file__).with_name("contract.json"))["sources"].items():
        check(sha256(ROOT / path) == expected, f"{path}: frozen benchmark source differs")
    check(sha256(Path(__file__).with_name("ig-contract.json")) == ig["source_contract_sha256"],
          "Frozen Isolation Graph contract differs")

    for model, record in paired["models"].items():
        effects = []
        for name in DATASETS:
            rows = record["datasets"][name]["seeds"]
            off = final["models"][model]["datasets"][name]["seeds"]
            check([row["seed"] for row in rows] == list(SEEDS), f"{model}/{name}: incomplete pairs")
            for row, reused in zip(rows, off, strict=True):
                delta = row["r_on"]["auroc"] - row["r_off"]["auroc"]
                check(isclose(delta, row["delta_auroc"], abs_tol=1e-12), f"{model}/{name}: invalid delta")
                check(row["seed"] == reused["seed"] and row["r_off"]["score_sha256"] == reused["score_sha256"],
                      f"{model}/{name}: competitive R-off record differs")
                effects.append(delta)
        check(isclose(mean(effects), record["macro_delta_auroc"], abs_tol=1e-12), f"{model}: invalid mean effect")
        print(f"{model} mean paired R effect {100 * mean(effects):+.2f} pp")

    for model, record in final["models"].items():
        means = []
        for name in DATASETS:
            rows = record["datasets"][name]["seeds"]
            check([row["seed"] for row in rows] == list(SEEDS), f"{model}/{name}: incomplete results")
            means.append(mean(row["auroc"] for row in rows))
        check(isclose(mean(means), record["macro_auroc"], abs_tol=1e-12), f"{model}: invalid mean AUROC")
        print(f"{model} mean AUROC {100 * mean(means):.2f}%")

    for name in DATASETS:
        rows = final["models"]["Isolation Graph"]["datasets"][name]["seeds"]
        for original, published in zip(ig["datasets"][name]["seeds"], rows, strict=True):
            seed = published["seed"]
            entry = checkpoints[name][str(seed)]
            check(all(published.get(key) == value for key, value in original.items()),
                  f"Isolation Graph/{name}/{seed}: published results differ")
            check(entry["epoch"] == published["setting"], f"Isolation Graph/{name}/{seed}: wrong epoch")
            check(sha256(WEIGHTS / entry["path"]) == entry["sha256"], f"{entry['path']}: checkpoint differs")

    operating = read(FINAL / "operating-results.json")
    check(operating["manifest_sha256"] == digest, "Operating results use a different split manifest")
    caps = {(row["model"], row["seed"], row["daily_cap"]): row for row in operating["cert"]["cap_sweep"]}
    check(len(caps) == 54, "Missing CERT workload rows")
    for model, record in final["models"].items():
        for row in record["datasets"]["cert"]["seeds"]:
            cap = caps[model, row["seed"], 100]
            check((cap["alerts"], cap["labeled_hits"], cap["cases_reached"])
                  == (row["alerts"], row["alert_hits"], row["case_hits"]),
                  f"{model}/{row['seed']}: CERT cap record differs")
    print("Verified aggregate records, 100/day workload results, frozen contracts, and nine model checkpoints.")


def download(name):
    hashes = read(BENCH / "m3-benchmark-v1.json")["datasets"][name]["source_sha256"]
    if name == "spedia":
        filename = "logs_SPEDIA_annotated_en.csv"
        jobs = [(ROOT / "Data/SPEDIA/v2" / filename,
                 f"https://zenodo.org/records/15525713/files/{filename}?download=1", hashes["source"])]
    else:
        data = f"https://huggingface.co/datasets/pidsmaker/datasets/resolve/{ATLAS_DATA_REVISION}/atlasv2_edr"
        labels = (f"https://raw.githubusercontent.com/ubc-provenance/PIDSMaker/{ATLAS_LABEL_REVISION}"
                  "/ground_truth/orthrus/atlasv2_edr")
        jobs = []
        for filename, digest in hashes.items():
            source = f"{labels}/{Path(filename).name}" if filename.startswith("ground_truth/") else f"{data}/{filename}"
            jobs.append((ROOT / "Data/ATLASv2/EDR" / filename, source, digest))

    for path, url, expected in jobs:
        if path.exists():
            check(sha256(path) == expected, f"{path}: existing input differs from the frozen release")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temporary:
            staged = Path(temporary) / path.name
            subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "2",
                            "--output", str(staged), url], check=True)
            check(sha256(staged) == expected, f"{path.name}: downloaded file differs from the frozen release")
            staged.rename(path)
    print(f"{name}: verified all {len(jobs)} original input files.")


def prepare_dataset(name):
    from prepare_m3_benchmark import LOCAL, MANIFEST, prepare

    expected = read(MANIFEST)["datasets"][name]
    destination = LOCAL / name
    if not destination.exists():
        LOCAL.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=LOCAL) as temporary:
            staged = Path(temporary) / name
            observed = prepare(name, staged)
            check(json.dumps(observed, sort_keys=True) == json.dumps(expected, sort_keys=True),
                  f"{name}: source files or prepared data differ from the frozen manifest")
            staged.rename(destination)
    for filename, digest in expected["files"].items():
        check(sha256(destination / filename) == digest, f"{name}/{filename}: prepared file differs")
    print(f"{name}: prepared observation and annotation hashes match M3.")


def compare_metrics(actual, expected, label):
    for key, value in actual.items():
        if key in {"auroc", "average_precision"}:
            equal = isclose(value, expected[key], abs_tol=METRIC_TOLERANCE, rel_tol=0)
        else:
            equal = value == expected[key]
        check(equal, f"{label}: {key} was {value}, expected {expected[key]}")


def isolation_graph(name, seeds, refit):
    import numpy as np
    import torch
    from benchmark_data import evaluate, load, ranking
    from benchmark_ig import fit_prepared, prepare
    from benchmark_tuning import EPOCHS, select_setting
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dataset = load(name)
    record = read(FINAL / "ig-r-on-results.json")["datasets"][name]["seeds"]
    checkpoints = read(WEIGHTS / "manifest.json")[name]
    weight = read(FINAL / "benchmark.json")["cross_score_weight_on"][name]
    with threadpool_limits(1):
        print(f"{name}: building causal histories and training-only feature summaries", flush=True)
        prepared = prepare(dataset, True)
        for seed in seeds:
            expected = next(row for row in record if row["seed"] == seed)
            entry = checkpoints[str(seed)]
            source = WEIGHTS / entry["path"]
            epoch = expected["setting"]
            if not refit:
                check(sha256(source) == entry["sha256"] and entry["epoch"] == epoch,
                      f"{source.name}: checkpoint or epoch differs")
            output = ROOT / "runs/m3-review" / ("refit" if refit else "replay") / name / str(seed)
            output.mkdir(parents=True, exist_ok=True)
            print(f"{name}, seed {seed}: {'fitting' if refit else 'replaying'} Isolation Graph", flush=True)
            if refit:
                validation, _ = fit_prepared(dataset, True, seed, EPOCHS, False, weight, prepared, output)
                rankings = {setting: ranking(dataset, dataset.stop, dataset.test, values)[1]
                            for setting, values in validation.items()}
                labels, _ = ranking(dataset, dataset.stop, dataset.test, validation[EPOCHS[0]])
                decision = select_setting("Isolation Graph", labels, rankings)
                (output / "selection.json").write_text(json.dumps(decision, indent=2) + "\n")
                selected = decision["setting"]
                check(selected == epoch, f"{name}/{seed}: selected epoch {selected}, expected {epoch}")
            values, _ = fit_prepared(dataset, True, seed, (epoch,), True, weight, prepared,
                                     output if refit else source.parent)
            scores_path = output / "scores.npy"
            np.save(scores_path, values[epoch])
            result = evaluate(dataset, values[epoch])
            result_path = output / "result.json"
            result_path.write_text(json.dumps(result, indent=2) + "\n")
            compare_metrics(result, expected, f"Isolation Graph/{name}/{seed}")
            digest = "matches" if sha256(scores_path) == expected["score_sha256"] else "differs"
            print(f"AUROC {100 * result['auroc']:.2f}%, score digest {digest}. Aggregate metrics passed.")


def compare_baselines():
    paired = read(PAIRED / "results.json")["models"]
    final = read(FINAL / "results.json")["models"]
    pairs = read(RUN / "paired-results.json")
    competitive = read(RUN / "competitive-results.json")
    check(len(pairs) == 27 and len(competitive) == 54, "Unexpected number of replay records")
    for pair in pairs:
        rows = paired[pair["model"]]["datasets"][pair["dataset"]]["seeds"]
        expected = next(row for row in rows if row["seed"] == pair["seed"])
        for arm in ("r_off", "r_on"):
            check_run(pair[arm], expected[arm])
    for row in competitive:
        if row["model"] == "Isolation Graph":
            continue
        rows = final[row["model"]]["datasets"][row["dataset"]]["seeds"]
        expected = next(item for item in rows if item["seed"] == row["seed"])
        check_run(row, expected)
    print("Paired graph and competitive baseline results match the published summaries.")


def check_run(actual, expected):
    label = f"{actual['model']}/{actual['dataset']}/{actual['seed']}/{actual['arm']}"
    check(actual["setting"] == expected["setting"], f"{label}: selected setting differs")
    metadata = {"dataset", "model", "seed", "arm", "setting", "validation_auroc", "score_sha256"}
    compare_metrics({key: value for key, value in actual.items() if key not in metadata}, expected, label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Check published tables and weight digests without datasets or packages")
    commands.add_parser("compare", help="Compare completed shared-runner results with the published baseline metrics")
    fetch = commands.add_parser("download", help="Download and verify original ATLAS or SPEDIA input files")
    fetch.add_argument("dataset", choices=("atlas", "spedia"))
    for command in ("prepare", "replay", "refit"):
        sub = commands.add_parser(command)
        sub.add_argument("dataset", choices=DATASETS)
        if command != "prepare":
            sub.add_argument("--seed", choices=SEEDS, type=int, help="Use one seed. The default uses all three.")
    args = parser.parse_args()
    sys.path[:0] = [str(path) for path in (BENCH, FINAL, ROOT / "tools")]
    if args.command == "verify":
        verify()
    elif args.command == "compare":
        compare_baselines()
    elif args.command == "download":
        download(args.dataset)
    elif args.command == "prepare":
        prepare_dataset(args.dataset)
    else:
        isolation_graph(args.dataset, SEEDS if args.seed is None else (args.seed,), args.command == "refit")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
