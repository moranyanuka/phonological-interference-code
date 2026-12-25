"""Fits the language probe at every layer, plus leave-one-corpus-out fits.

Usage:
  python experiments/2_probe/02_fit.py --model powsm [--workers 8 --threads 4]

Arms: ``main`` trains on every train frame and is read on every test frame;
``loco_<corpus>`` drops every training frame of one corpus and is read on
that corpus's test frames. The unit is one CTC-aligned frame. ``prob`` is the
mean softmax probability on the true language, averaged within each language
and then over languages (chance 1/16); ``acc`` is the argmax share. Intervals
resample ``boot_key`` clusters (speakers; FLEURS voice clusters) within each
language. The main arm also refits on one random language per utterance
(``prob_random_label``) and scores frames whose phone is not diagnostic of a
language (top-language share under 0.5 over train frames,
``acc_uninformative``); ``selectivity`` is their difference.

Writes the probes to ``$PI_DATA/release/probes/<model>/<arm>/`` and per-arm
summaries to ``$PI_DATA/work/2_probe/fit_<model>/``.
"""

import argparse
import collections
import concurrent.futures
import multiprocessing
import pathlib
import random
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import paths
from phonint import probe
from phonint.data import ipapack

SECTION = "2_probe"
N_BOOT = 2000
CORPORA = ("commonvoice", "audiobook", "fleurs")
ARMS = ("main",) + tuple(f"loco_{c}" for c in CORPORA)
_G = {}


def acts_path(model):
    return paths.work(SECTION, f"acts_{model}.pt")


def fit_dir(model):
    return paths.work(SECTION, f"fit_{model}")


def boot_balanced(lang, keys, vals, n=N_BOOT, seed=probe.SEED):
    """Mean over languages of each language's mean, clusters resampled within.

    Returns:
      ``(point, lo, hi)``.
    """
    g = np.random.default_rng(seed)
    langs = sorted(set(lang.tolist()))
    draws, point = np.zeros(n), []
    for lg in langs:
        m = lang == lg
        uniq, inv = np.unique(keys[m], return_inverse=True)
        sums = np.bincount(inv, weights=vals[m])
        cnts = np.bincount(inv).astype(float)
        point.append(sums.sum() / cnts.sum())
        idx = g.integers(0, len(uniq), size=(n, len(uniq)))
        draws += sums[idx].sum(1) / cnts[idx].sum(1)
    draws = np.sort(draws / len(langs))
    lo, hi = draws[int(0.025 * n)], draws[int(0.975 * n)]
    return float(np.mean(point)), float(lo), float(hi)


def summarize(P, yi, lang, keys):
    correct = (P.argmax(1) == yi).astype(float)
    ptrue = P[np.arange(len(yi)), yi]
    out = {"n_frames": int(len(yi))}
    for name, v in (("prob", ptrue), ("acc", correct)):
        pt, lo, hi = boot_balanced(lang, keys, v)
        out[name] = pt
        out[f"{name}_ci_spk"] = [lo, hi]
    return out, ptrue.astype(np.float32), correct.astype(bool)


def run_layer(job):
    from threadpoolctl import threadpool_limits

    li, k, arm = job
    g = _G
    spec = g["arms"][arm]
    tr, te, classes = spec["tr"], spec["te"], spec["classes"]
    ci = {c: i for i, c in enumerate(classes)}
    X = np.asarray(g["X"][:, li, :], dtype=np.float32)
    with threadpool_limits(g["threads"]):
        Ztr, mu, sd = probe.standardize(X[tr])
        m = probe.fit(Ztr, g["lang"][tr])
        if list(m.classes_) != classes:
            raise SystemExit(f"{arm} L{k}: classes {m.classes_}")
        row = {"layer": k, "n_iter": int(np.max(m.n_iter_))}
        P = m.predict_proba((X[te] - mu) / sd)
        yi = np.array([ci[x] for x in g["lang"][te]])
        row["test"], ptrue, correct = summarize(
            P, yi, g["lang"][te], g["keys"][te]
        )
        if arm == "main":
            Zte = (X[te] - mu) / sd
            un = g["uninformative"][te]
            Pu = m.predict_proba(Zte[un])
            yu = np.array([ci[x] for x in g["lang"][te][un]])
            row["acc_uninformative"] = float((Pu.argmax(1) == yu).mean())
            mr = probe.fit(Ztr, g["y_rand"][tr])
            Pr = mr.predict_proba(Zte)
            ri = {c: i for i, c in enumerate(mr.classes_)}
            yr = np.array([ri[x] for x in g["y_rand"][te]])
            row["acc_random_label"] = float((Pr.argmax(1) == yr).mean())
            row["prob_random_label"] = float(Pr[np.arange(len(yr)), yr].mean())
            row["selectivity"] = (
                row["acc_uninformative"] - row["acc_random_label"]
            )
    return arm, k, row, probe.from_sklearn(m, mu, sd, k), ptrue, correct


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=ipapack.MODELS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--threads", type=int, default=4, help="BLAS threads per worker"
    )
    ap.add_argument(
        "--save-probes",
        action="store_true",
        help="replace the probes under $PI_DATA/release with this fit",
    )
    a = ap.parse_args()

    import torch

    man = ipapack.by_utt()
    d = torch.load(
        str(acts_path(a.model)),
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    meta, layers = d["meta"], list(d["layers"])
    utt = np.array([m["utt"] for m in meta])
    lang = np.array([man[u]["lang"] for u in utt])
    corpus = np.array([man[u]["corpus"] for u in utt])
    split = np.array([man[u]["split"] for u in utt])
    spk = np.array([man[u]["speaker"] or "" for u in utt])
    keys = np.array([man[u]["boot_key"] for u in utt])
    phone = np.array([m["phone"] or "" for m in meta])
    if any(m["lang"] != man[m["utt"]]["lang"] for m in meta):
        raise SystemExit("Activations disagree with the manifest on language.")
    both = set(spk[(split == "train") & (spk != "")]) & set(
        spk[(split == "test") & (spk != "")]
    )
    if both:
        raise SystemExit(f"{len(both)} speakers on both sides of the split.")
    print(f"{a.model}: {len(utt)} frames x {len(layers)} layers", flush=True)

    rng = random.Random(probe.SEED)
    classes = sorted(set(lang.tolist()))
    rand_of = {
        u: classes[rng.randrange(len(classes))]
        for u in sorted(set(utt.tolist()))
    }
    y_rand = np.array([rand_of[u] for u in utt])
    tr_main = np.where(split == "train")[0]
    per_type = collections.defaultdict(collections.Counter)
    for i in tr_main:
        per_type[phone[i]][lang[i]] += 1
    share = {
        p: c.most_common(1)[0][1] / sum(c.values()) for p, c in per_type.items()
    }
    uninformative = np.array([share.get(p, 0.0) < 0.5 for p in phone])

    arms = {
        "main": {
            "tr": tr_main,
            "te": np.where(split == "test")[0],
            "classes": classes,
        }
    }
    for c in CORPORA:
        tr = np.where((split == "train") & (corpus != c))[0]
        cl = sorted(set(lang[tr].tolist()))
        te = np.where((split == "test") & (corpus == c) & np.isin(lang, cl))[0]
        arms[f"loco_{c}"] = {"tr": tr, "te": te, "classes": cl}
    for arm, s in arms.items():
        print(
            f"  {arm:17s} train {len(s['tr'])}, test {len(s['te'])}, "
            f"{len(s['classes'])} classes"
        )

    _G.update(
        X=d["X"],
        lang=lang,
        keys=keys,
        uninformative=uninformative,
        y_rand=y_rand,
        arms=arms,
        threads=a.threads,
    )
    jobs = [(li, k, arm) for arm in arms for li, k in enumerate(layers)]
    rows = collections.defaultdict(dict)
    vals = collections.defaultdict(dict)
    ctx = multiprocessing.get_context("fork")
    with concurrent.futures.ProcessPoolExecutor(
        a.workers, mp_context=ctx
    ) as ex:
        for arm, k, row, pr, ptrue, correct in ex.map(run_layer, jobs):
            if a.save_probes:
                probe.save(
                    pr,
                    a.model,
                    arm,
                    n_train=int(len(arms[arm]["tr"])),
                    seed=probe.SEED,
                    c=probe.C,
                )
            rows[arm][k] = row
            vals[arm][k] = (ptrue, correct)
            print(
                f"  {arm:17s} L{k:<3d} prob {row['test']['prob']:.3f}",
                flush=True,
            )

    out = fit_dir(a.model)
    out.mkdir(parents=True, exist_ok=True)
    for arm, s in arms.items():
        te = s["te"]
        np.savez(
            out / f"{arm}_frames.npz",
            layers=np.array(layers),
            lang=lang[te],
            corpus=corpus[te],
            keys=keys[te],
            ptrue=np.stack([vals[arm][k][0] for k in layers]),
            correct=np.stack([vals[arm][k][1] for k in layers]),
        )
        tr = s["tr"]
        summ = {
            "model": a.model,
            "arm": arm,
            "classes": s["classes"],
            "chance": 1.0 / len(s["classes"]),
            "n_train_frames": int(len(tr)),
            "n_test_frames": int(len(te)),
            "n_train_utts": len(set(utt[tr].tolist())),
            "n_test_utts": len(set(utt[te].tolist())),
            "n_train_speakers": len(set(spk[tr].tolist()) - {""}),
            "n_test_speakers": len(set(spk[te].tolist()) - {""}),
            "layers": [rows[arm][k] for k in layers],
        }
        paths.write_json(out / f"{arm}.json", summ)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
