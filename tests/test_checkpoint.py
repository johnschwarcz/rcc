"""A finished run, written down and read back.

The figures a run produced were drawn from numbers that existed only inside the
loop. If a checkpoint holds the weights alone, re-plotting means retraining — so
what is tested here is that a run comes back whole, and that redrawing from it
gives the same answer as the run that wrote it.
"""

import io
import math
import pickle
import sys
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from types import FrameType
import numpy as np
import pytest
import torch
from rcc import RCC, RCCConfig, Trainer, load_run, save_run

CFG = RCCConfig(
    n_vars=13, n_contexts=2, n_realizations=4, n_observations=3,
    embedding_dim=5, hidden_dim=16, seed=0, classifier_lr=1e-4, micro_batch=2,
)
N_EPISODES, N_STEPS = 6, 8


class Unloadable:
    """Pickles fine, but is no type ``torch.load(weights_only=True)`` rebuilds."""


@pytest.fixture
def trained(tmp_path):
    """A chain that has taken a step, so its optimizers hold real moments."""
    chain = RCC(CFG)
    trainer = Trainer(chain)
    generator = torch.Generator().manual_seed(0)
    step = trainer.step(
        observations=torch.rand(N_EPISODES, N_STEPS, CFG.n_observations,
                                generator=generator).round(),
        ctx_inds=torch.randint(0, CFG.n_vars, (N_EPISODES, CFG.n_contexts),
                               generator=generator),
        goal_ind=torch.zeros(N_EPISODES, dtype=torch.long),
        goal_val=torch.zeros(N_EPISODES, dtype=torch.long),
    )
    return chain, trainer, step, tmp_path / "run.pt"


def test_the_chain_comes_back_parameter_for_parameter(trained):
    chain, trainer, _, path = trained
    save_run(path, chain, trainer=trainer)
    restored = load_run(path).chain
    for name, tensor in chain.state_dict().items():
        assert torch.equal(restored.state_dict()[name], tensor), name


def test_the_config_comes_back_whole(trained):
    """Including the training fields: what the run was is part of what it produced."""
    chain, trainer, _, path = trained
    save_run(path, chain, trainer=trainer)
    assert load_run(path).chain.cfg == CFG


def test_what_the_loop_measured_comes_back(trained):
    """The point of the exercise — these numbers exist nowhere in the parameters."""
    chain, trainer, step, path = trained
    save_run(path, chain, trainer=trainer,
             perfs={"train": [0.1, 0.5], "ideal": [0.9, 0.9]},
             belief=step.belief, iterations=2)
    artifacts = load_run(path).artifacts
    assert artifacts["perfs"] == {"train": [0.1, 0.5], "ideal": [0.9, 0.9]}
    assert artifacts["iterations"] == 2
    assert torch.equal(artifacts["belief"], step.belief)


def test_numpy_scalars_come_back_as_python_numbers(trained):
    """``np.mean`` hands back one, and one used to leave the whole run unreadable."""
    chain, trainer, _, path = trained
    save_run(path, chain, trainer=trainer,
             accuracy=np.mean([0.25, 0.75]), iterations=np.int64(2), finished=np.bool_(True))
    artifacts = load_run(path).artifacts
    assert artifacts == {"accuracy": 0.5, "iterations": 2, "finished": True}
    assert [type(value) for value in artifacts.values()] == [float, int, bool]


def test_a_long_double_is_refused_by_name(trained):
    """NumPy's .item() hands a long double back as one on every platform, even where it is no wider than a
    double (Windows, macOS on arm64), and loading would refuse that."""
    chain, trainer, _, path = trained
    with pytest.raises(TypeError, match="'loss'"):
        save_run(path, chain, trainer=trainer, loss=np.longdouble(0.5))
    assert not path.exists()


def test_numpy_arrays_come_back_as_tensors(trained):
    chain, trainer, _, path = trained
    save_run(path, chain, trainer=trainer, curve=np.array([0.5, 0.25]), countdown=np.arange(3)[::-1])
    artifacts = load_run(path).artifacts
    assert artifacts["curve"].dtype == torch.float64
    assert artifacts["curve"].tolist() == [0.5, 0.25]
    assert artifacts["countdown"].tolist() == [2, 1, 0]


def test_a_named_tuple_comes_back_as_a_plain_tuple(trained):
    """rcc's own TrainingStep among them, which still unpacks as it says it does."""
    chain, trainer, step, path = trained
    save_run(path, chain, trainer=trainer, step=step)
    classifier_loss, generator_loss, accuracy, belief = load_run(path).artifacts["step"]
    assert (classifier_loss, generator_loss, accuracy) == tuple(step[:3])
    assert torch.equal(belief, step.belief)


def test_a_path_comes_back_as_a_string(trained, tmp_path):
    chain, trainer, _, path = trained
    save_run(path, chain, trainer=trainer, figures=tmp_path / "figures")
    assert load_run(path).artifacts["figures"] == str(tmp_path / "figures")


def test_conversion_reaches_inside_lists_tuples_and_dicts(trained, tmp_path):
    chain, trainer, _, path = trained
    save_run(path, chain, trainer=trainer,
             perfs={"train": [np.float64(0.5), np.float32(0.25)], "where": (tmp_path,)})
    assert load_run(path).artifacts["perfs"] == {"train": [0.5, 0.25], "where": (str(tmp_path),)}


def test_other_dicts_lists_and_tuples_come_back_plain_whatever_they_hold(trained):
    """Their classes are what loading refuses, so whether one saves cannot hang on its contents."""
    chain, trainer, _, path = trained
    scores = torch.tensor([[1.0, 3.0], [2.0, 0.0]])
    save_run(path, chain, trainer=trainer, floats=defaultdict(list, train=[0.5]),
             numpy_floats=defaultdict(list, train=[np.float64(0.5)]), best=scores.max(0))
    artifacts = load_run(path).artifacts
    assert type(artifacts["floats"]) is type(artifacts["numpy_floats"]) is dict
    assert artifacts["floats"] == artifacts["numpy_floats"] == {"train": [0.5]}
    assert type(artifacts["best"]) is tuple
    values, indices = artifacts["best"]
    assert torch.equal(values, scores.max(0).values) and torch.equal(indices, scores.max(0).indices)


def test_what_loads_back_as_itself_is_kept_as_itself(trained):
    """An OrderedDict, a Counter and a torch.Size, a state_dict with its _metadata among them."""
    chain, trainer, _, path = trained
    save_run(path, chain, trainer=trainer, weights=chain.state_dict(), shape=torch.Size([2, 3]),
             ordered=OrderedDict(train=np.float64(0.5)), counts=Counter(left=np.int64(2)))
    artifacts = load_run(path).artifacts
    assert type(artifacts["weights"]) is OrderedDict
    assert artifacts["weights"]._metadata == chain.state_dict()._metadata
    assert type(artifacts["shape"]) is torch.Size
    assert type(artifacts["ordered"]) is OrderedDict and artifacts["ordered"] == {"train": 0.5}
    assert type(artifacts["counts"]) is Counter and artifacts["counts"] == {"left": 2}


def test_conversion_reaches_inside_sets_on_a_torch_that_loads_them(trained, tmp_path):
    """torch 2.4.1 loads no set at all, so there one is refused by name."""
    chain, trainer, _, path = trained
    buffer = io.BytesIO()
    torch.save({1}, buffer)
    buffer.seek(0)
    try:
        torch.load(buffer, weights_only=True)
    except pickle.UnpicklingError:
        with pytest.raises(TypeError, match="'seen'"):
            save_run(path, chain, trainer=trainer, seen={np.int64(1), tmp_path})
        assert not path.exists()
    else:
        save_run(path, chain, trainer=trainer, seen={np.int64(1), tmp_path})
        assert load_run(path).artifacts["seen"] == {1, str(tmp_path)}


@pytest.mark.parametrize("artifact", [[1, Unloadable()], np.array(["a", "b"]), lambda: None],
                         ids=["an object of its own class", "an array of strings", "a lambda, which will not pickle"])
def test_what_loading_would_refuse_is_refused_by_name_before_anything_is_written(trained, artifact):
    """Better a TypeError now than a finished run that nothing can read back."""
    chain, trainer, _, path = trained
    save_run(path, chain, trainer=trainer, marker="first")
    original = path.read_bytes()
    with pytest.raises(TypeError, match="'marker'"):
        save_run(path, chain, trainer=trainer, marker=artifact)
    assert path.read_bytes() == original


def _contains_itself() -> list:
    history: list = [0.5]
    history.append(history)
    return history


def _nested(depth: int) -> list:
    value: list = []
    for _ in range(depth):
        value = [value]
    return value


@pytest.mark.parametrize("artifact", [_contains_itself(), _nested(sys.getrecursionlimit() + 100)],
                         ids=["a list that contains itself", "a list nested past the recursion limit"])
def test_what_cannot_be_converted_is_refused_by_name_before_anything_is_written(trained, artifact):
    """Not a bare RecursionError from deep inside the conversion."""
    chain, trainer, _, path = trained
    with pytest.raises(TypeError, match="'history'.*contains itself"):
        save_run(path, chain, trainer=trainer, history=artifact)
    assert not path.exists()


def _depth_of_the_stack() -> int:
    frame: FrameType | None = sys._getframe()
    depth = 0
    while frame is not None:
        frame, depth = frame.f_back, depth + 1
    return depth


def test_no_depth_of_nesting_gets_past_the_check_to_fail_in_the_save(trained, tmp_path):
    """Before Python 3.12, pickling spends the recursion limit too, so the check must nest the artifact
    as deep as the save does: one that only just passed it overflowed later, after the directory was made."""
    chain, _, _, _ = trained
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(_depth_of_the_stack() + 200)  # Low, so that every depth up to it is quick to try.
    try:
        for depth in range(1, 220):
            path = tmp_path / str(depth) / "run.pt"
            try:
                save_run(path, chain, history=_nested(depth))
            except TypeError:
                assert not path.parent.exists()
            else:
                assert path.exists()
    finally:
        sys.setrecursionlimit(limit)


@pytest.mark.parametrize("artifact", [
    "a path and its string", "the same, in a set",
    # NumPy 1.24 hashes the two alike, and warns while comparing them.
    pytest.param("a nanosecond datetime64 and its count",
                 marks=pytest.mark.filterwarnings("ignore:elementwise comparison failed:DeprecationWarning")),
    "two NaTs",
])
def test_keys_that_conversion_would_merge_are_refused_rather_than_merged(trained, tmp_path, artifact):
    """Two keys before conversion and one after: one entry would vanish. A path becomes its string, a
    nanosecond datetime64 its count, and NaT None (NaT is not equal to NaT, so two of them are two keys)."""
    chain, trainer, _, path = trained
    value = {
        "a path and its string": lambda: {tmp_path: 1, str(tmp_path): 2},
        "the same, in a set": lambda: {tmp_path, str(tmp_path)},
        "a nanosecond datetime64 and its count": lambda: {np.datetime64(5, "ns"): 1, 5: 2},
        "two NaTs": lambda: {np.datetime64("NaT", "ns"): 1, np.datetime64("NaT", "ns"): 2},
    }[artifact]()
    assert len(value) == 2
    with pytest.raises(TypeError, match="'where'.*one (key|item) once converted"):
        save_run(path, chain, trainer=trainer, where=value)
    assert not path.exists()


@pytest.mark.parametrize("perfs", [np.ma.masked_where([False, True], [0.5, -999.0]),
                                   [np.ma.array([0.5, 0.25], mask=[False, False])]],
                         ids=["a masked array", "one with nothing masked"])
def test_a_masked_value_is_refused_rather_than_saved_without_its_mask(trained, perfs):
    """Its masked entries would come back as ordinary numbers, and nothing would say so.
    Refused whatever the mask holds, even with nothing masked."""
    chain, trainer, _, path = trained
    with pytest.raises(TypeError, match="'perfs'.*mask"):
        save_run(path, chain, trainer=trainer, perfs=perfs)
    assert not path.exists()


def test_the_mean_of_nothing_comes_back_as_nan(trained):
    """Whether a reduction over a masked array gives np.ma.masked depends on its data (a mean gives it
    when every entry is masked), so refusing it would make whether a run saves depend on what is masked."""
    chain, trainer, _, path = trained
    means = [np.ma.masked_invalid([np.nan, np.nan]).mean(), np.ma.masked_invalid([np.nan, 1.0]).mean()]
    assert means[0] is np.ma.masked
    save_run(path, chain, trainer=trainer, perfs=means)
    perfs = load_run(path).artifacts["perfs"]
    assert math.isnan(perfs[0]) and perfs[1] == 1.0


@pytest.mark.parametrize("dtype", ["uint16", "uint32", "uint64"])
def test_an_unsigned_array_comes_back_or_is_refused_by_name(trained, dtype):
    """torch 2.4.1 makes a tensor of one, then cannot write it; later torch can."""
    chain, trainer, _, path = trained
    try:
        torch.save(torch.from_numpy(np.zeros(1, dtype=dtype)), io.BytesIO())
    except Exception:
        with pytest.raises(TypeError, match="'counts'"):
            save_run(path, chain, trainer=trainer, counts=np.array([1, 2], dtype=dtype))
        assert not path.exists()
    else:
        save_run(path, chain, trainer=trainer, counts=np.array([1, 2], dtype=dtype))
        assert load_run(path).artifacts["counts"].tolist() == [1, 2]


def test_running_out_of_memory_is_not_blamed_on_the_artifact(trained, monkeypatch):
    """Checking that an artifact loads back holds a copy of it in memory, which can run out."""
    chain, trainer, _, path = trained

    def out_of_memory(obj, f, *args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(torch, "save", out_of_memory)
    with pytest.raises(MemoryError):
        save_run(path, chain, trainer=trainer, marker="first")
    assert not path.exists()


def test_saving_needs_no_numpy(trained, monkeypatch, tmp_path):
    """rcc itself needs only torch, so neither does keeping a run."""
    monkeypatch.setitem(sys.modules, "numpy", None)  # Any import of it now fails.
    chain, trainer, _, path = trained
    save_run(path, chain, trainer=trainer, perfs=[0.5], figures=tmp_path)
    assert load_run(path).artifacts == {"perfs": [0.5], "figures": str(tmp_path)}


def test_a_reloaded_chain_predicts_exactly_what_it_predicted_before(trained):
    """Byte-identical figures on re-plot depend on this and nothing else."""
    chain, trainer, _, path = trained
    save_run(path, chain, trainer=trainer)
    inputs = (torch.rand(N_EPISODES, N_STEPS, CFG.n_observations).round(),
              torch.randint(0, CFG.n_vars, (N_EPISODES, CFG.n_contexts)))
    with torch.no_grad():
        before, _ = chain(*inputs)
        after, _ = load_run(path).chain(*inputs)
    assert torch.equal(before, after)


def predicted_rates(chain):
    """Stage 3 on pinned inputs, with its realization draws pinned too."""
    generator = torch.Generator().manual_seed(1)
    observations = torch.rand(N_EPISODES, N_STEPS, CFG.n_observations,
                              generator=generator).round()
    ctx_inds = torch.randint(0, CFG.n_vars, (N_EPISODES, CFG.n_contexts), generator=generator)
    with torch.no_grad():
        belief, interaction = chain(observations, ctx_inds)
        return chain.reconstruct(belief, interaction, torch.zeros(N_EPISODES, dtype=torch.long),
                                 generator=torch.Generator().manual_seed(2))


def test_a_new_run_comes_back_with_the_fixed_generator(trained):
    chain, trainer, _, path = trained
    save_run(path, chain, trainer=trainer)
    restored = load_run(path).chain
    assert restored.cfg.legacy_generator is False
    assert torch.equal(predicted_rates(restored), predicted_rates(chain))


def test_a_run_from_rcc_0_1_0_comes_back_with_the_generator_it_trained(tmp_path):
    """Its config predates ``legacy_generator``; its Generator is the legacy one."""
    chain = RCC(CFG.replace(legacy_generator=True))
    path = tmp_path / "old.pt"
    save_run(path, chain)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    del saved["cfg"]["legacy_generator"]  # as rcc 0.1.0 wrote it
    torch.save(saved, path)

    for restored in (load_run(path).chain, RCC.load(path)):
        assert restored.cfg == chain.cfg
        assert torch.equal(predicted_rates(restored), predicted_rates(chain))


def test_resuming_restores_the_optimizer_moments(trained):
    """Adam without its moments is not a resumed run, it is a cold restart."""
    chain, trainer, _, path = trained
    save_run(path, chain, trainer=trainer)
    resumed = load_run(path).trainer()
    assert resumed.inference.state_dict()["state"]
    assert (resumed.estimation.state_dict()["param_groups"][0]["lr"]
            == trainer.estimation.param_groups[0]["lr"])


def test_a_run_saved_without_a_trainer_still_loads(trained):
    """The chain is worth keeping even when the run that made it is over."""
    chain, _, _, path = trained
    save_run(path, chain, note="weights only")
    run = load_run(path)
    assert run.trainer_state is None
    assert run.trainer().inference.param_groups[0]["lr"] == CFG.classifier_lr


def test_the_trainer_it_hands_back_reads_the_saved_config(trained):
    chain, trainer, _, path = trained
    save_run(path, chain, trainer=trainer)
    resumed = load_run(path).trainer()
    assert resumed.micro_batch == CFG.micro_batch
    assert resumed.inference.param_groups[0]["lr"] == CFG.classifier_lr


def test_a_run_pinned_to_a_gpu_loads_on_a_machine_without_one(trained):
    """The case re-plotting exists for: figures trained on a gpu, redrawn on a
    laptop. The file is read onto the cpu whatever it was written from, so this has
    to need no argument from the caller."""
    chain, trainer, _, path = trained
    save_run(path, chain, trainer=trainer, marker="gpu run")
    # Rewrite the config as a gpu run would have left it, without needing a gpu.
    saved = torch.load(path, map_location="cpu", weights_only=True)
    saved["cfg"]["device"] = "cuda:0"
    torch.save(saved, path)

    if torch.cuda.is_available():
        assert load_run(path).chain.device.type == "cuda"
    else:
        with pytest.warns(RuntimeWarning, match="falling back to the cpu"):
            run = load_run(path)
        assert run.chain.device == torch.device("cpu")
        assert run.artifacts["marker"] == "gpu run"


def test_map_location_overrides_the_device_the_config_asked_for(trained):
    """A checkpoint made on a gpu is worth reading on a laptop."""
    chain, trainer, _, path = trained
    save_run(path, chain.to("cpu"), trainer=trainer)
    assert load_run(path, map_location="cpu").chain.device == torch.device("cpu")


def test_a_half_written_checkpoint_never_replaces_a_good_one(trained, tmp_path, monkeypatch):
    """The moment a long run is most likely to be interrupted is while it saves."""
    chain, trainer, _, path = trained
    save_run(path, chain, trainer=trainer, marker="first")
    original = path.read_bytes()

    save = torch.save

    def interrupted(obj, f, *args, **kwargs):
        if isinstance(f, io.BytesIO):  # save_run checking that an artifact loads back
            return save(obj, f, *args, **kwargs)
        Path(f).write_bytes(original[: len(original) // 2])
        raise KeyboardInterrupt

    monkeypatch.setattr(torch, "save", interrupted)
    with pytest.raises(KeyboardInterrupt):
        save_run(path, chain, trainer=trainer, marker="second")
    assert path.read_bytes() == original
    assert not list(tmp_path.glob("*.partial"))


def test_loading_creates_the_directory_it_is_asked_to_write_into(trained, tmp_path):
    chain, trainer, _, _ = trained
    nested = tmp_path / "runs" / "nested" / "run.pt"
    save_run(nested, chain, trainer=trainer)
    assert load_run(nested).chain.cfg == CFG
