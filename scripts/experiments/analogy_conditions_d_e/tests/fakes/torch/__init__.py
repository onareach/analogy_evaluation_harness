"""A tiny stand-in for torch, for tests only (tests/test_trainer_fake_backend.py).

It lets the real trainer code run from start to finish on a machine without
torch or a GPU: the control flow, counters, logs, checkpoints and restoration
are the real ones; the "model" is one small vector and the arithmetic is made
up.  It is put on PYTHONPATH only by that test, in a subprocess.  Never use it
for anything else.

Environment switches:  FAKE_CUDA=1 pretends a GPU is present (exercises the
GPU-only bookkeeping);  FAKE_NAN_AT_FORWARD=N makes the N-th training forward
pass return a non-finite loss.
"""
import copy
import math
import os
import pickle
import random as _random
from types import SimpleNamespace

__version__ = "0.0-fake"
_FAKE_CUDA = os.environ.get("FAKE_CUDA") == "1"
_rng = _random.Random(0)
_cuda_rng = _random.Random(1)
float32 = "float32"


class Tensor:
    def __init__(self, data):
        self.data = data

    @property
    def shape(self):
        d, out = self.data, []
        while isinstance(d, list):
            out.append(len(d))
            d = d[0] if d else None
        return tuple(out)

    def _flat(self):
        def walk(d):
            if isinstance(d, list):
                for x in d:
                    yield from walk(x)
            else:
                yield d
        return list(walk(self.data))

    def _map(self, fn):
        def walk(d):
            return [walk(x) for x in d] if isinstance(d, list) else fn(d)
        return Tensor(walk(self.data))

    def numel(self):
        return len(self._flat())

    def sum(self):
        return Tensor(sum(self._flat()))

    def item(self):
        return self.data

    def __int__(self):
        return int(self.data)

    def __float__(self):
        return float(self.data)

    def to(self, *args, **kwargs):
        return self

    def cpu(self):
        return self

    def detach(self):
        return self

    def clone(self):
        return Tensor(copy.deepcopy(self.data))

    def __eq__(self, other):
        return self._map(lambda x: x == other)

    def __ne__(self, other):
        return self._map(lambda x: x != other)

    __hash__ = None

    def __setitem__(self, mask, value):
        for row, mask_row in zip(self.data, mask.data):
            for j, flag in enumerate(mask_row):
                if flag:
                    row[j] = value


class Loss(Tensor):
    """A scalar loss that knows which parameter it came from and its gradient."""

    def __init__(self, value, parameter=None, grad=None):
        super().__init__(value)
        self._parameter, self._grad = parameter, grad

    def __truediv__(self, n):
        return Loss(self.data / n, self._parameter, [g / n for g in self._grad])

    def backward(self):
        self._parameter.grad = [a + b for a, b in zip(self._parameter.grad, self._grad)]


class Parameter:
    def __init__(self, values):
        self.data = list(values)
        self.grad = [0.0] * len(self.data)

    @property
    def shape(self):
        return (len(self.data),)

    def numel(self):
        return len(self.data)


class device:
    def __init__(self, name):
        self.type = str(name).split(":")[0]

    def __str__(self):
        return self.type


class no_grad:
    def __call__(self, fn):
        return fn

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def as_tensor(x):
    return x


def equal(a, b):
    return a.data == b.data


def isfinite(x):
    return Tensor(math.isfinite(float(x)))


def manual_seed(seed):
    _rng.seed(seed)
    _cuda_rng.seed(seed + 1)


def get_rng_state():
    return _rng.getstate()


def set_rng_state(state):
    _rng.setstate(state)


def save(obj, path):
    with open(path, "wb") as fh:
        pickle.dump(obj, fh)


def load(path, map_location=None, weights_only=False):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _clip_grad_norm_(parameters, max_norm):
    parameters = list(parameters)
    norm = math.sqrt(sum(g * g for p in parameters for g in p.grad))
    if math.isfinite(norm) and norm > max_norm:
        for p in parameters:
            p.grad = [g * max_norm / norm for g in p.grad]
    return Tensor(norm)


class _LambdaLR:
    """Like torch's: the learning rate of the next update is base_lr x fn(updates made)."""

    def __init__(self, optimizer, lr_lambda):
        self.optimizer, self.lr_lambda = optimizer, lr_lambda
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]
        for g in optimizer.param_groups:
            g["initial_lr"] = g["lr"]
        self.last_epoch = 0
        self._set()

    def _set(self):
        for g, base in zip(self.optimizer.param_groups, self.base_lrs):
            g["lr"] = base * self.lr_lambda(self.last_epoch)

    def step(self):
        self.last_epoch += 1
        self._set()

    def get_last_lr(self):
        return [g["lr"] for g in self.optimizer.param_groups]

    def state_dict(self):
        return {"last_epoch": self.last_epoch, "base_lrs": list(self.base_lrs), "lr_lambdas": [None]}

    def load_state_dict(self, state):          # as in torch: the rate itself comes back with the optimizer
        self.last_epoch = state["last_epoch"]
        self.base_lrs = list(state["base_lrs"])


nn = SimpleNamespace(utils=SimpleNamespace(clip_grad_norm_=_clip_grad_norm_))
optim = SimpleNamespace(lr_scheduler=SimpleNamespace(LambdaLR=_LambdaLR))
version = SimpleNamespace(cuda="fake" if _FAKE_CUDA else None)
_peak = {"mb": 1000}


def _max_memory_allocated():
    _peak["mb"] += 1
    return _peak["mb"] * 2**20


cuda = SimpleNamespace(
    is_available=lambda: _FAKE_CUDA,
    get_rng_state_all=lambda: [_cuda_rng.getstate()],
    set_rng_state_all=lambda states: _cuda_rng.setstate(states[0]),
    max_memory_allocated=_max_memory_allocated,
    reset_peak_memory_stats=lambda: None,
    empty_cache=lambda: None,
    get_device_properties=lambda index: SimpleNamespace(name="FakeGPU", total_memory=16 * 2**30),
    OutOfMemoryError=MemoryError,
)
