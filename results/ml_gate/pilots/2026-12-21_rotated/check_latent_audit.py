"""Check evaluator output against per-family linear probes."""

from math import isclose
from types import SimpleNamespace

import compose as c
import growth as g
import torch
from latent_audit import audit
from run_compose import FAMILIES, Teachers, u

from leenef.solvers import solve_decoders


def r2(calibration, test, y_calibration, y_test):
    mean = calibration.mean(0)
    scale = calibration.std(0, correction=0)
    scale = torch.where(scale > 0, scale, 1.0)
    bias = y_calibration.mean(0)
    decoder = solve_decoders((calibration - mean) / scale, y_calibration - bias, alpha=g.ALPHA)
    prediction = (test - mean) / scale @ decoder + bias
    errors = (prediction - y_test).square().sum(0)
    total = (y_test - y_test.mean(0)).square().sum(0)
    return float((1 - errors / total).mean())


def compare(models, teacher, calibration, test, cores):
    actual = audit(models, teacher, calibration, test, cores)
    assert len(actual) == len(FAMILIES) == 18
    assert actual[:10] == [{}] * 10
    for row, family in enumerate(FAMILIES[10:], start=10):
        case, link = family.split("_")
        column = slice(1, 3) if link == "pair" else slice(0, 1)
        x_cal = calibration @ teacher.rotation if case == "rotated" else calibration
        x_test = test @ teacher.rotation if case == "rotated" else test
        y_cal = (teacher.latents(x_cal) / teacher.scale)[:, column]
        y_test = (teacher.latents(x_test) / teacher.scale)[:, column]
        units = models["checkpoint"].bank.units[row]
        raw_cal = g.activities(units, calibration).T
        raw_test = g.activities(units, test).T
        expected = {"bank": r2(raw_cal, raw_test, y_cal, y_test)}
        for size in cores:
            signal = models[f"parts_{size}"].signal
            index = 0 if signal.center.size(0) == 1 else row
            center = signal.center[index].T
            scale = signal.scale[index].T
            weights = signal.weights[row]
            core_cal = raw_cal[:, :size]
            core_test = raw_test[:, :size]
            parts_cal = (core_cal - center) / scale @ weights
            parts_test = (core_test - center) / scale @ weights
            expected[f"core_{size}"] = r2(core_cal, core_test, y_cal, y_test)
            expected[f"parts_{size}"] = r2(parts_cal, parts_test, y_cal, y_test)
            expected[f"whole_{size}"] = r2(
                parts_cal.sum(1, keepdim=True), parts_test.sum(1, keepdim=True), y_cal, y_test
            )
        assert expected.keys() == actual[row].keys()
        for name, expected_score in expected.items():
            assert isclose(actual[row][name], expected_score, rel_tol=0, abs_tol=2e-10), (
                family,
                name,
                actual[row][name],
                expected_score,
            )
    return actual


class SyntheticTeacher:
    def __init__(self, calibration):
        self.rotation = torch.eye(3, dtype=calibration.dtype).roll(1, 0)
        self.scale = calibration.new_tensor([2.0, 3.0, 5.0])

    def latents(self, x):
        left, right = x[:, 0].square() + 3, x[:, 1].abs() - 2
        return torch.stack((left + right, left, right), dim=1)


def check_synthetic():
    seed = 17
    calibration = u.inputs(seed, "calibration", 4300)
    test = u.inputs(seed, "test", 4110) + calibration.new_tensor([0.3, 0.6, 0.9])
    teacher = SyntheticTeacher(calibration)
    base = calibration.new_tensor(
        [
            [1, 0, 0, 1, 0, 0],
            [0, 1, 0, 1, 0, 1],
            [0, 0, 1, 1, 0, 3],
            [0, 0, 1, 1, 0, 0],
        ]
    )
    units = base.repeat(9, 1)[: g.WIDTH].expand(len(FAMILIES), -1, -1).clone()
    units[-4:, :, :3] = units[-4:, :, :3] @ teacher.rotation.T
    models = {"checkpoint": SimpleNamespace(bank=SimpleNamespace(units=units))}
    centers = torch.ones_like(units[:, :, :1])
    scales = centers.mul(2)
    for size in (17, 4):
        weights = units.new_zeros(len(units), size, 4)
        weights[:, 0, 0] = 1
        weights[:, 1, 1] = -1
        # This task has an entirely absent decoded signal, with all four columns zero.
        weights[12] = 0
        models[f"parts_{size}"] = SimpleNamespace(
            signal=c.Signal(
                centers[:, :size], scales[:, :size], weights, units.new_zeros(18, 4, 4)
            )
        )

    combined = compare(models, teacher, calibration, test, (17, 4))
    for size in (17, 4):
        records = audit(models, teacher, calibration, test, (size,))
        for row, together in zip(records, combined, strict=True):
            assert all(
                isclose(value, together[name], abs_tol=1e-13) for name, value in row.items()
            )
    for j in (10, 11, 13, 14, 15, 16, 17):
        assert combined[j]["parts_4"] > 0.999999
        assert combined[j]["whole_4"] < combined[j]["parts_4"] - 0.1
    for size in (17, 4):
        assert combined[12][f"parts_{size}"] == combined[12][f"whole_{size}"] <= 0


def check_even_split():
    seed = 1416
    calibration = u.inputs(seed, "calibration", u.CAL)
    test = u.inputs(seed, "test", u.TEST)
    training = u.inputs(seed, "audit_test_training", c.PREFIX)
    population = u.neurons.Population(seed)
    teacher = Teachers(population, calibration)
    base = g.initial(population.parameters())[c.ORDER]
    raw = g.activities(base[None, : c.CORE], training)
    _, targets = c.s.labels(teacher.targets(training))
    signal = c.Signal.fit(raw, targets)
    models = {
        "checkpoint": SimpleNamespace(
            bank=SimpleNamespace(units=base.expand(len(FAMILIES), -1, -1))
        ),
        "parts_17": SimpleNamespace(signal=signal),
    }
    records = compare(models, teacher, calibration, test, (17,))
    for record in records[10:14]:
        assert record["core_17"] > 0.999999


if __name__ == "__main__":
    check_synthetic()
    check_even_split()
    print("Latent audit parity passed for synthetic and shared even-split representations.")
