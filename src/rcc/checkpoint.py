"""A finished run, on disk: the chain, its optimizers, and what it measured.
Everything saved goes through ``torch.load(..., weights_only=True)`` on the way back,
so everything must be tensors, numbers, strings, or lists, tuples and dicts of those.
:func:`save_run` turns NumPy values, paths, and other kinds of list, tuple and dict
(a named tuple, a defaultdict) into those. Before it writes anything, it refuses
whatever loading would still refuse, an artifact that contains itself or nests too
deeply to convert, keys that conversion would merge, and a masked array, which
would lose its mask. ``np.ma.masked``, what a reduction over only masked entries
returns, is saved as NaN.
"""
import io
import pickle
import sys
from collections import Counter, OrderedDict
from dataclasses import asdict
from pathlib import Path, PurePath
from typing import Any, NamedTuple
import torch
from .chain import RCC
from .training import Trainer

__all__ = ["Run", "load_run", "save_run"]


class Run(NamedTuple):
    """What :func:`load_run` gives back. Unpacks as chain, trainer_state, artifacts."""

    chain: RCC
    trainer_state: dict[str, Any] | None
    artifacts: dict[str, Any]

    def trainer(self, **overrides: Any) -> Trainer:
        """A Trainer on this run's chain, with its optimizer moments restored."""
        trainer = Trainer(self.chain, **overrides)
        if self.trainer_state is not None:
            trainer.load_state_dict(self.trainer_state)
        return trainer


def save_run(path: str | Path, chain: RCC, *, trainer: Trainer | None = None, **artifacts: Any) -> None:
    """Write a chain, optionally its optimizers, and whatever the run measured.
    Artifacts are converted on the way in, inside lists, tuples, dicts and sets too:
    NumPy scalars become Python numbers where ``.item()`` makes them one, NumPy
    arrays tensors, paths strings, named tuples plain tuples (``._asdict()`` one
    first to keep its field names), and any other subclass of list, tuple, dict or
    set, a ``defaultdict`` say, a plain one; an ``OrderedDict``, ``Counter`` or
    ``torch.Size`` loads back as itself, so is kept. Keys or set items that
    conversion would make one (a path and its string) are refused rather than
    merged. An artifact that contains itself or nests too deeply to convert, a
    masked array, which would lose its mask, and anything else :func:`load_run`
    could not read back raise ``TypeError``, naming the artifact, before anything
    is written. A masked array is refused whatever its mask holds, and
    ``np.ma.masked``, which a reduction such as ``.mean()`` returns when every entry
    is masked, is saved as NaN, as the mean of nothing: a reduction that saves when
    some of its entries are left saves when none are.
    """
    artifacts = {key: _loadable(key, value) for key, value in artifacts.items()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cfg": asdict(chain.cfg),
        "state": chain.state_dict(),
        "trainer": None if trainer is None else trainer.state_dict(),
        "artifacts": artifacts,
    }
    temporary = path.with_name(path.name + ".partial")
    try:
        torch.save(payload, temporary)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    temporary.replace(path)


def load_run(path: str | Path, map_location: str | None = None) -> Run:
    """Read back what :func:`save_run` wrote."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    chain = RCC.from_saved(saved, map_location)
    return Run(chain, saved.get("trainer"), saved.get("artifacts", {}))


def _loadable(key: str, value: Any) -> Any:
    """One artifact as :func:`_plain` leaves it, once it is sure to load back."""
    try:
        value = _plain(value)
    except TypeError as error:  # A masked array, merged keys, or a NumPy array of a dtype torch has no tensor for.
        raise TypeError(f"artifact {key!r} cannot be saved: {error}") from None
    except RecursionError:  # _plain recurses once per level of nesting.
        raise TypeError(
            f"artifact {key!r} cannot be saved: it contains itself, or nests too deeply to convert"
        ) from None
    buffer = io.BytesIO()
    try:  # Nested as the payload nests it: before Python 3.12, pickling spends the recursion limit too.
        torch.save({"artifacts": {key: value}}, buffer)
    except MemoryError:
        raise  # No fault of the artifact's.
    except Exception as error:  # It will not pickle, or this torch cannot write its dtype (uint32 in 2.4.1).
        raise TypeError(f"artifact {key!r} cannot be saved: torch.save fails on it: {error!r}") from error
    buffer.seek(0)
    try:
        torch.load(buffer, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as error:
        raise TypeError(
            f"artifact {key!r} cannot be saved: load_run reads with torch.load(weights_only=True), "
            f"which refuses it. Save tensors, numbers, strings, or lists, tuples and dicts of those."
        ) from error
    return value


def _plain(value: Any) -> Any:
    """``value`` with the types ``weights_only`` refuses swapped for plain ones."""
    numpy = sys.modules.get("numpy")  # Never imported here: rcc itself needs only torch.
    masked = sys.modules.get("numpy.ma")  # NumPy 2 loads it lazily, so only once a masked array is made.
    if masked is not None and isinstance(value, type(masked.masked)):  # np.ma.masked, the mean of nothing.
        return float("nan")
    if masked is not None and isinstance(value, masked.MaskedArray):
        raise TypeError("a masked array would lose its mask; save its .filled(...), or its .data and .mask")
    if numpy is not None and isinstance(value, numpy.ndarray):
        return torch.from_numpy(value.astype(value.dtype.newbyteorder("=")))  # A native-order copy.
    if numpy is not None and isinstance(value, numpy.generic):
        return value.item()
    if isinstance(value, PurePath):
        return str(value)
    if isinstance(value, dict):
        pairs = [(_plain(k), _plain(v)) for k, v in value.items()]
        if len({k for k, _ in pairs}) < len(pairs):  # A path and its string, say: one entry would silently go.
            raise TypeError("two of its keys are one key once converted (a path and its string, say)")
        if type(value) not in (dict, OrderedDict, Counter):  # A defaultdict, say, whose class loading refuses.
            return dict(pairs)
        if all(k is old_k and v is old_v for (k, v), (old_k, old_v) in zip(pairs, value.items(), strict=True)):
            return value  # Untouched, so a state_dict keeps its _metadata.
        return type(value)(dict(pairs))
    if isinstance(value, (list, tuple)):
        items = [_plain(item) for item in value]
        if type(value) in (list, tuple, torch.Size) and all(new is old for new, old in zip(items, value, strict=True)):
            return value  # Untouched, so a torch.Size stays one.
        return items if isinstance(value, list) else tuple(items)  # Also a named tuple, whose class loading refuses.
    if isinstance(value, set):
        members = {_plain(item) for item in value}  # A plain set, as loading may refuse a subclass.
        if len(members) < len(value):
            raise TypeError("two of its items are one item once converted (a path and its string, say)")
        return members
    return value
