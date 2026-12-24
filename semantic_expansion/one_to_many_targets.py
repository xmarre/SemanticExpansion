"""Compare targets for self-distillation with several valid teachers per generic prompt.

A synthetic check with exact expressions and without learning. K concepts are points.
The teacher of concept k predicts the clean image m_k. The student does not see k:

random    k is drawn again for each supervised state of the student's own path.
          The best prediction is the prior mean of all concepts.
teacher   states are taken from the path of teacher k. The best prediction is the
          posterior mean of the concepts given the state.
coded     the student also receives a code that fixes k.

The result shows which target can keep several concepts. It is not evidence about a
trained image model.
"""

import argparse
import json

import numpy as np

KINDS = ("random", "teacher", "coded")


def sigmas(steps, mu):
    t = np.linspace(1, 0, steps + 1)[:-1]
    return np.append(np.exp(mu) / (np.exp(mu) + 1 / t - 1), 0.0)


def sample(kind, concepts, noise, code, schedule, prior):
    """Euler sampling with the optimal prediction for one kind of target."""
    if kind not in KINDS:
        raise ValueError(kind)
    x = noise.copy()
    for now, after in zip(schedule[:-1], schedule[1:]):
        if kind == "random":
            weight = np.tile(prior, (len(x), 1))
        elif kind == "coded":
            weight = np.eye(len(concepts))[code]
        else:
            distance = ((x[:, None] - (1 - now) * concepts[None]) ** 2).sum(-1)
            log = np.log(prior) - distance / (2 * now**2)
            weight = np.exp(log - log.max(1, keepdims=True))
            weight /= weight.sum(1, keepdims=True)
        clean = weight @ concepts
        x = clean + (after / now) * (x - clean)
    return x


def coverage(x, concepts, tolerance=0.1):
    """Share of samples at a concept, and the share of each concept."""
    distance = np.linalg.norm(x[:, None] - concepts[None], axis=-1) / np.linalg.norm(concepts, axis=1)
    hit = distance.min(1) < tolerance
    share = np.bincount(distance.argmin(1)[hit], minlength=len(concepts)) / len(x)
    return float(hit.mean()), share


def run(prior, radius, steps=8, mu=1.15, samples=4000, dims=64, seed=0):
    prior = np.asarray(prior, dtype=float)
    rng = np.random.default_rng(seed)
    concepts = rng.normal(size=(len(prior), dims))
    concepts *= radius / np.linalg.norm(concepts, axis=1, keepdims=True)
    noise = rng.normal(size=(samples, dims))
    code = rng.choice(len(prior), samples, p=prior)
    out = {}
    for kind in KINDS:
        hit, share = coverage(sample(kind, concepts, noise, code, sigmas(steps, mu), prior), concepts)
        out[kind] = {"at_a_concept": round(hit, 3), "share_per_concept": share.round(3).tolist()}
    return out


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    for prior in ([0.2] * 5, [0.8] + [0.05] * 4):
        for radius in (2.0, 5.0, 15.0):
            print(json.dumps({"prior": prior, "radius": radius, **run(prior, radius)}))
