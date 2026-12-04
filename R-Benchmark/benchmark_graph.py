"""Matched graph training and frozen chronological replay on M3 inputs."""
from types import MethodType, SimpleNamespace

import numpy as np
import torch
from models_r import create_model, prepare_r, training_loss, logits, PostuvanTGN
from m1_theia_graph import MillisecondHistory, pad_millisecond_sequences
from tgn_batch_memory import CompactTGN


class History(MillisecondHistory):
    def get_historical_neighbors(self, node_ids, node_interact_times, num_neighbors):
        return super().get_historical_neighbors(node_ids, node_interact_times, num_neighbors)


def scale_milliseconds(module, args, kwargs):
    if args:
        return (args[0] / 1000,), kwargs
    return args, {"timestamps": kwargs["timestamps"] / 1000}


def batches(clock, start, stop, *, keep_ties=True):
    while start < stop:
        end = min(start + 200, stop)
        if keep_ties and end < stop:
            end = int(clock.searchsorted(clock[end-1], side="right"))
        yield start, end
        start = end


def candidates(s, name, r_on, seed, settings, testing, checkpoint=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dropout = torch.Generator().manual_seed(seed + 1)
    end = s.end if testing else s.test
    clock = s.time[:end] - s.time[0]
    history = History(SimpleNamespace(time=clock, source=s.src[:end], target=s.dst[:end]))
    nodes = np.zeros((s.nodes, 1), np.float32)
    model = create_model(name, nodes, s.marks, history, tgn_type=CompactTGN)
    if name == "DyGFormer":
        model[0].pad_sequences = MethodType(pad_millisecond_sequences, model[0])
    if s.time_scale == 1000:
        model[0].time_encoder.register_forward_pre_hook(scale_milliseconds, with_kwargs=True)
    memory = model[0].memory_bank if isinstance(model[0], PostuvanTGN) else None
    # The ATLAS clock can contain tens of thousands of simultaneous events.
    # Stateless encoders read strictly earlier history, even across batch cuts.
    keep_ties = memory is not None or s.dataset != "atlas"
    params = {key: p for key, p in model.named_parameters() if p.requires_grad}
    opt = torch.optim.Adam(params.values(), lr=.001)
    plan = prepare_r(name, s.rel, s.src, s.dst, clock, s.marks, 0, s.stop, seed, r_on=r_on and not testing,
                     relation_names=s.index.names, node_types=s.native.node_types, time_scale=s.time_scale)
    eligible = np.unique(s.dst[:s.stop])
    types = s.native.node_types if s.dataset == "atlas" else np.zeros(s.nodes, dtype=np.int8)
    pools = {t: eligible[types[eligible] == t] for t in np.unique(types[eligible])}
    scores = {}
    epochs = settings if testing else range(1, max(settings)+1)
    for epoch in epochs:
        if memory is not None:
            memory.__init_memory_bank__()
        if testing:
            saved = torch.load(checkpoint/f"epoch-{epoch}.pt", weights_only=True)
            if params.keys() != saved.keys():
                raise ValueError("Checkpoint parameter names differ")
            with torch.no_grad():
                for key, value in params.items():
                    value.copy_(saved[key])
        else:
            model.train()
            accepted = 0
            for a,b in batches(clock, 0, s.stop, keep_ties=keep_ties):
                src, dst, times = s.src[a:b], s.dst[a:b], clock[a:b]
                context = model[0].edge_raw_features[torch.arange(a+1, b+1)]
                mode = rng.integers(3, size=b-a)
                neg_dst = dst.copy()
                for t in np.unique(types[dst]):
                    mask = (mode == 0) & (types[dst] == t)
                    neg_dst[mask] = rng.choice(pools[t], mask.sum())
                neg_time = np.where(mode == 2, rng.integers(0, times+1), times)
                neg_context = torch.where(torch.from_numpy(mode == 1)[:, None], context[rng.permutation(b-a)], context)
                loss, swaps = training_loss(model, name, plan, a, src, dst, times, context,
                                            (src, neg_dst, neg_time, neg_context), dropout)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                accepted += swaps
                if memory is not None:
                    model[0].detach_batch(src, dst)
            if plan is not None and accepted != int(plan.admitted.sum()):
                raise ValueError("R coverage differs from the frozen training plan")
            if epoch not in settings:
                continue
            torch.save({key: value.detach() for key, value in params.items()}, checkpoint/f"epoch-{epoch}.pt")
        model.eval()
        if memory is not None:
            memory.__init_memory_bank__()
        lo = s.test if testing else s.stop
        result = np.empty(end-lo)
        with torch.no_grad():
            for start, stop in ((0, s.stop), (s.stop, s.test), (s.test, end)):
                if stop <= lo and memory is None:
                    continue
                for a,b in batches(clock, start, stop, keep_ties=keep_ties):
                    ids = np.arange(a+1,b+1)
                    context = model[0].edge_raw_features[torch.from_numpy(ids)]
                    values = logits(model, s.src[a:b], s.dst[a:b], clock[a:b], context, edge_ids=ids)
                    if a >= lo:
                        result[a-lo:b-lo] = -values.numpy()
        scores[epoch] = result
    return scores, dict(accepted_training_swaps=int(plan.admitted.sum()) if plan is not None else 0)
