"""Study adapter for the joint next-action and waiting-time challenger."""

from hashlib import sha256

import numpy as np
import torch

from src.models.next_action_time import NextActionTime, WIDTH


class NextActionTimeAdapter:
    deterministic = False
    checkpoint_suffix = ".pt"

    def normalize(self, candidate):
        if candidate["settings"] or candidate["variant"] != "standard":
            raise ValueError("Use the fixed next-action and timing specification")
        return {}

    def fit(self, job, frames, provenance, output, guard):
        model = NextActionTime(job["seed"], guard.check)
        model.bind(frames)
        model.replay._seek(len(frames["warmup"]))
        count = len(frames["train"])
        inputs = np.empty((count, WIDTH), dtype=np.float32)
        actions = np.empty(count, dtype=np.int64)
        gaps = np.empty(count, dtype=np.int64)
        for index, example in enumerate(model.examples(len(frames["warmup"]) + count)):
            if index % 512 == 0:
                guard.check()
            inputs[index], actions[index], gaps[index] = example
        x, a, g = map(torch.from_numpy, (inputs, actions, gaps))
        optimizer = torch.optim.AdamW(model.network.parameters(), lr=0.001, weight_decay=0.0001)
        checkpoints, epochs = {}, []
        for step in range(1, max(job["checkpoints"]) + 1):
            total = 0.0
            for start in range(0, count, 256):
                guard.check()
                block = slice(start, start + 256)
                loss = model.losses(x[block], a[block], g[block]).mean()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.network.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                total += loss.item() * len(x[block])
            epochs.append({"epoch": step, "targets": count, "mean_nll": total/count})
            if step in job["checkpoints"]:
                name = f"checkpoint_{step}.pt"
                torch.save({"weights": model.network.state_dict(), "step": step,
                            "provenance": provenance, "seed": job["seed"]}, output / name)
                guard.check_artifacts()
                checkpoints[str(step)] = name
        return {"checkpoints": checkpoints, "epochs": epochs, "first_pair_events": int((g < 0).sum())}

    def restore(self, job, path, frames, provenance, guard):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (checkpoint["provenance"], checkpoint["step"], checkpoint["seed"]) != (
                provenance, job["step"], job["seed"]):
            raise ValueError("Next-event checkpoint identity mismatch")
        model = NextActionTime(job["seed"], guard.check)
        model.network.load_state_dict(checkpoint["weights"])
        model.network.eval().requires_grad_(False)
        return model

    def bind(self, detector, job, frames):
        detector.bind(frames)

    def fitted_signature(self, detector):
        return sha256(b"".join(p.detach().numpy().tobytes() for p in detector.network.parameters())).hexdigest()
