"""Synthetic task instances, data splits, and explicit RNG streams."""

import hashlib
import math
from dataclasses import dataclass, replace

import torch
from torch import Tensor

DTYPE = torch.float64
TRAIN_SIZES = (1000, 2000, 4000, 8000, 16000)
TASKS = ("t1a_poly", "t1b_smooth", "t2a_cubic", "t2b_sin", "t3_sub_sin")


@dataclass(frozen=True)
class Task:
    name: str
    d: int
    r: int
    primary_n: int
    val_n: int = 2000
    test_n: int = 10000
    norm_n: int = 100000
    max_n: int = TRAIN_SIZES[-1]
    noise_std: float = 0.1

    @property
    def has_latent(self) -> bool:
        return self.name.startswith(("t2", "t3"))

    @property
    def oracles(self) -> tuple[str, ...]:
        return (
            ("A-oracle",)
            if not self.has_latent
            else ("A-oracle", "B-oracle", "AB-oracle")
            if self.r
            else ("B-oracle",)
        )


TASK_TABLE = {
    name: Task(name, d, r, n)
    for name, (d, r, n) in zip(
        TASKS,
        ((30, 3, 4000), (30, 3, 4000), (20, 0, 4000), (20, 0, 4000), (40, 16, 8000)),
        strict=True,
    )
}


def smoke_task(task: Task) -> Task:
    return replace(
        task,
        d=6 if task.r else 4,
        r=min(task.r, 4),
        primary_n=64,
        max_n=64,
        val_n=32,
        test_n=64,
        norm_n=1024,
    )


def subrng(seed: int, name: str, *scope: int) -> torch.Generator:
    key = ":".join(map(str, (seed, name, *scope)))
    value = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "little")
    return torch.Generator().manual_seed(value)


def orthogonal(rows: int, cols: int, rng: torch.Generator) -> Tensor:
    q, r = torch.linalg.qr(torch.randn((rows, cols), dtype=DTYPE, generator=rng))
    return q * r.diagonal().sign()


@dataclass(frozen=True)
class Split:
    x: Tensor
    y: Tensor
    h: Tensor | None


@dataclass(frozen=True)
class Data:
    train: Split
    val: Split
    test: Split
    U: Tensor | None


def make_data(task: Task, n: int, seed: int) -> Data:
    if not 1 <= n <= task.max_n:
        raise ValueError(f"Invalid training size {n} for {task.name}")

    task_rng = subrng(seed, "task")
    U = orthogonal(task.d, task.r, task_rng).T if task.r else None
    Q = None
    if task.has_latent:
        m = task.r or task.d
        if m % 2:
            raise ValueError("A sign-balanced quadratic requires an even dimension")
        rotation = orthogonal(m, m, task_rng)
        pos, neg = rotation.split(m // 2, dim=1)
        Q = (pos @ pos.T - neg @ neg.T) / math.sqrt(2 * m)

    def target(x: Tensor) -> tuple[Tensor, Tensor | None]:
        z = x if U is None else x @ U.T
        if Q is not None:
            h = ((z @ Q) * z).sum(dim=1, keepdim=True)
            return (h.pow(3) if task.name == "t2a_cubic" else (1.5 * h).sin()), h
        z1, z2, z3 = z.split(1, dim=1)
        if task.name == "t1a_poly":
            return z1 * z2 + z2 * z3 + z3 * z1 + z1 * z2 * z3, None
        return (2 * z1).cos() + z2 * z3.relu(), None

    def inputs(size: int, rng: torch.Generator) -> Tensor:
        return torch.randn((size, task.d), dtype=DTYPE, generator=rng)

    y_norm, h_norm = target(inputs(task.norm_n, subrng(seed, "norm")))
    y_mean, y_std = y_norm.mean(), y_norm.std(correction=0)
    h_mean, h_std = (None, None) if h_norm is None else (h_norm.mean(), h_norm.std(correction=0))
    data_rng = subrng(seed, "data")
    x_train = inputs(task.max_n, data_rng)[:n]
    x_val = inputs(task.val_n, data_rng)
    x_test = inputs(task.test_n, data_rng)
    noise_train = torch.randn((task.max_n, 1), dtype=DTYPE, generator=data_rng)[:n]
    noise_val = torch.randn((task.val_n, 1), dtype=DTYPE, generator=data_rng)

    def split(x: Tensor, noise: Tensor | None = None) -> Split:
        y, h = target(x)
        y = (y - y_mean) / y_std
        if noise is not None:
            y += task.noise_std * noise
        return Split(x, y, None if h is None else (h - h_mean) / h_std)

    return Data(split(x_train, noise_train), split(x_val, noise_val), split(x_test), U)
