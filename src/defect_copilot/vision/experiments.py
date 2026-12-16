"""Few-shot domain adaptation experiment (the thesis idea, made measurable).

Question: a model is trained on domain A (source). A new production line B (target) starts.
How well does it work on B if we show it only k normal images of B?

We compare three strategies for each k:
- "source_only"   : memory bank from A only (k is ignored)          -> how bad is the domain shift?
- "target_only"   : memory bank from the k target shots only         -> what do k images alone give?
- "source+shots"  : bank from A, plus the k target shots added in    -> the adaptation method
and report image AUROC on B's test set, repeated over several random seeds.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .data import Sample, take_shots, to_tensors
from .metrics import image_auroc
from .patchcore import PatchCore, PatchCoreConfig


@dataclass
class FewShotResult:
    strategy: str
    k: int
    seed: int
    auroc: float
    seconds: float


def run_few_shot(
    source_train: list[Sample],
    target_train: list[Sample],
    target_test: list[Sample],
    shots=(1, 2, 5, 10, 20),
    seeds=(0, 1, 2),
    config: PatchCoreConfig | None = None,
    device: str | None = None,
    max_source_images: int = 200,
) -> list[FewShotResult]:
    config = config or PatchCoreConfig()
    size = config.image_size
    test_x, test_y, _ = to_tensors(target_test, size)
    src = [s for s in source_train if s.label == 0][:max_source_images]
    src_x, _, _ = to_tensors(src, size)

    # The source bank is the same for every k and seed, so build it once.
    base = PatchCore(config, device=device).fit(src_x, source_name="source")
    base_bank = base.memory_bank.clone()

    results: list[FewShotResult] = []
    t = time.time()
    scores, _ = base.predict(test_x)
    results.append(FewShotResult("source_only", 0, 0, image_auroc(test_y, scores), time.time() - t))

    for seed in seeds:
        for k in shots:
            shot_x, _, _ = to_tensors(take_shots(target_train, k, seed), size)

            t = time.time()
            m = PatchCore(config, device=device)
            m.extractor = base.extractor  # reuse the loaded CNN (saves time and memory)
            m.fit(shot_x, source_name=f"target_{k}shots")
            s, _ = m.predict(test_x)
            results.append(FewShotResult("target_only", k, seed, image_auroc(test_y, s), time.time() - t))

            t = time.time()
            base.memory_bank = base_bank.clone()
            base.add_normal_shots(shot_x, source_name=f"target_{k}shots")
            s, _ = base.predict(test_x)
            results.append(FewShotResult("source+shots", k, seed, image_auroc(test_y, s), time.time() - t))
    base.memory_bank = base_bank
    return results


def summarize(results: list[FewShotResult]) -> dict[str, dict[int, tuple[float, float]]]:
    """-> {strategy: {k: (mean_auroc, std_auroc)}}"""
    table: dict[str, dict[int, list[float]]] = {}
    for r in results:
        table.setdefault(r.strategy, {}).setdefault(r.k, []).append(r.auroc)
    return {s: {k: (float(np.mean(v)), float(np.std(v))) for k, v in sorted(ks.items())} for s, ks in table.items()}


def plot_curve(summary, title: str, ax=None):
    import matplotlib.pyplot as plt

    ax = ax or plt.gca()
    for strategy, by_k in summary.items():
        if strategy == "source_only":
            ax.axhline(by_k[0][0], ls="--", color="gray", label="source only (no target images)")
            continue
        ks = list(by_k)
        mean = np.array([by_k[k][0] for k in ks])
        std = np.array([by_k[k][1] for k in ks])
        ax.plot(ks, mean, marker="o", label={"target_only": "target shots only", "source+shots": "source + target shots"}[strategy])
        ax.fill_between(ks, mean - std, mean + std, alpha=0.15)
    ax.set_xscale("log")
    ax.set_xticks([k for k in next(iter(v for s, v in summary.items() if s != "source_only"))])
    ax.get_xaxis().set_major_formatter(__import__("matplotlib").ticker.ScalarFormatter())
    ax.set_xlabel("normal target images shown (k)")
    ax.set_ylabel("image AUROC on target test set")
    ax.set_title(title)
    ax.set_ylim(0.4, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()
    return ax

