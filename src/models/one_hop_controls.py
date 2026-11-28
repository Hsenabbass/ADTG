"""Matched training inputs for the one-hop controls."""

from dataclasses import replace

from src.models.contrasts import Search
from src.models.one_hop import OneHopAlteration, RELATION_NAMES


SAME_RELATION_CONTROLS = ("same_support_r_on", "same_relation")
SHUFFLE_CONTROLS = ("shuffle_support_r_on", "shuffled")
TRAINING_CONTROLS = ("standard", *SAME_RELATION_CONTROLS, *SHUFFLE_CONTROLS)


def controlled_plan(sampler, plan, control):
    """Return the fit inputs and the attempted control paths for the audit."""
    if control == "standard" or plan.alteration.input is None:
        return plan, ()

    event, genuine, alteration, swap = plan.event, plan.genuine, plan.alteration, plan.swap
    own = RELATION_NAMES[event.relation]
    other = next(block.name for block in genuine.relations if block.name != own)
    if control in SAME_RELATION_CONTROLS:
        same = sampler.swap_history(event, genuine, own, epoch=plan.epoch, stream="same")
        audits = (("same", plan), ("same_donor", replace(plan, swap=same)))
        if swap.input is None or same.input is None:
            return replace(plan, swap=OneHopAlteration(None, Search("shared_auxiliary_miss"))), audits
        return (replace(plan, swap=same) if control == "same_relation" else plan), audits

    shuffled = sampler.swap_history(
        event, genuine, other, epoch=plan.epoch, stream="shuffle_positive",
        exclude=swap if swap.input is not None else None,
    )
    # An action-only contrast has the same anchor. Keep its other-history donor
    # identical to the positive donor so that the action is the sole alteration.
    if plan.family == "C" and shuffled.input is not None:
        mixed = replace(alteration.input, relations=shuffled.input.relations)
        mixed = sampler.replay.with_history_features(mixed, alteration.event, other, shuffled.donor_pair)
        shuffled_alteration = replace(shuffled, input=mixed)
    elif plan.family == "C":
        shuffled_alteration = shuffled
    else:
        shuffled_alteration = sampler.swap_history(
            alteration.event, alteration.input, other, epoch=plan.epoch, stream="shuffle_altered"
        )
    audits = (
        ("shuffle_positive", replace(plan, swap=shuffled)),
        ("shuffle_altered", replace(plan, event=alteration.event, genuine=alteration.input,
                                     swap=shuffled_alteration)),
    )
    if shuffled.input is None or shuffled_alteration.input is None:
        missed = OneHopAlteration(None, Search("common_support_miss"))
        return replace(plan, alteration=missed, swap=missed), audits
    if control == "shuffled":
        # The auxiliary negative uses the ordinary R donor. The distinct,
        # matched positive donor comes from the separate shuffle stream.
        plan = replace(plan, genuine=shuffled.input,
                       alteration=replace(alteration, input=shuffled_alteration.input))
    return plan, audits
