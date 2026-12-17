from argparse import Namespace

import numpy as np
import pytest

from moca4d.sampling import Schedule, feedback_mode


def config(**kw):
    return Namespace(
        **(
            dict(
                seed=42,
                recipe="paper",
                branch="observation",
                stage="pretrain",
                max_objects=None,
                batch_size=None,
                horizon=None,
                steps=None,
            )
            | kw
        )
    )


def row(dataset, objects=2, frames=24, recording="session"):
    return dict(
        dataset=dataset,
        objects=objects,
        frames=frames,
        features="features.pt",
        flow="flow.npz",
        split="train",
        recording=recording,
    )


def test_epoch_object_coverage_and_partial_batches():
    obs = Schedule([row("omni3d", 2, 2), row("omni3d", 3, 1)], config(batch_size=4))
    assert obs.step_size(0) == 4 and obs.step_size(1) == 3
    indices = [
        obs.sample(i, offset)[:2] for i in range(2) for offset in range(obs.step_size(i))
    ]
    assert len(set(indices)) == 7
    assert obs.sample(0, 0)[:2] == indices[0]
    large = Schedule([row("omni3d", 1_067_612, 1)], config())
    assert (large.steps, large.step_size(7413)) == (7414 * 8, 140)
    motion = Schedule(
        [row("movi-f", recording=str(i)) for i in range(5737)], config(branch="motion")
    )
    assert (motion.steps, motion.step_size(179)) == (180 * 25, 9)
    for phase, p in enumerate((0.0, 0.5, 0.75, 0.9, 1.0)):
        for step in (phase * 900, phase * 900 + 899):
            np.testing.assert_allclose(motion.dynamics(step), [23, p, 0.1])
    assert motion.ema_decay(0) == 0.0
    assert motion.ema_decay(1) == 0.5
    assert motion.ema_decay(99) == motion.ema_decay(100) == 0.99
    assert large.learning_rates(0) == (1e-5, 1e-5)
    assert large.learning_rates(999) == large.learning_rates(44483) == (1e-4, 1e-4)
    assert large.learning_rates(44484) == (1e-5, 1e-5)
    assert large.learning_rates(51898) == (1e-6, 1e-6)


@pytest.mark.parametrize(
    "branch,source,steps", [("motion", "movi-f", 5000), ("observation", "omni3d", 18535)]
)
def test_adaptation_mixture_and_resume(branch, source, steps):
    datasets = [source, "hot3d", "hoi4d", "av2", "vkitti2"]
    rows = [row(name) for name in datasets]
    cfg = config(stage="adapt", branch=branch, seed=None)
    plan = Schedule(rows, cfg)
    assert plan.steps == steps
    assert plan.seed == 20261104
    order = [plan.dataset(i) for i in range(steps)]
    if branch == "motion":
        assert order[:5] == ["movi-f", "hot3d", "movi-f", "movi-f", "av2"]
        assert [order.count(name) for name in datasets] == [2000, 1000, 600, 1000, 400]
        assert order[2500:3000] == order[3000:3500]
        assert plan.dynamics(0) == (23, 0.9, 0.1)
        assert plan.dynamics(1250) == (23, 1.0, 0.1)
        np.testing.assert_allclose(plan.learning_rates(4499), [3e-5, 5e-5])
        np.testing.assert_allclose(plan.learning_rates(4500), [3e-6, 5e-6])
    else:
        assert order[:5] == ["av2", "hot3d", "vkitti2", "omni3d", "hoi4d"]
        assert [order.count(name) for name in datasets] == [7414, 3707, 2224, 3707, 1483]
    new = Schedule(rows, cfg)
    assert plan.sample(4875, 0)[:2] == new.sample(4875, 0)[:2]
    assert plan.sample(4875, 0)[2].random() == new.sample(4875, 0)[2].random()


def test_train_split_and_required_labels():
    for bad in [row("adt"), dict(row("omni3d"), split="val")]:
        with pytest.raises(ValueError):
            Schedule([bad], config())
    entry = row("movi-f")
    del entry["flow"]
    with pytest.raises(ValueError, match="flow"):
        Schedule([entry], config(branch="motion"))
    with pytest.raises(ValueError, match="24 frames"):
        Schedule([row("movi-f", frames=7)], config(branch="motion"))


def test_track_mode_and_local_defaults():
    draws = [feedback_mode(42, 11, "abc", obj, 0.75) for obj in range(8)]
    assert draws == [True, True, True, True, False, False, False, True]
    assert not feedback_mode(42, 3, "abc", 5, 0.0)
    assert feedback_mode(42, 3, "abc", 5, 1.0)
    for branch in ("observation", "motion"):
        local = Schedule(
            [row("custom", frames=3)], config(recipe="local", branch=branch, seed=None)
        )
        assert local.seed == 42 and local.steps == local.batch == 1
        assert local.dynamics(0) == (8, 1.0, 0.1)
        assert local.feedback_key(0, "abc") is None
        assert local.ema_decay(0) == (0.999 if branch == "observation" else 0.99)
