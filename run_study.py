#!/usr/bin/env python3

"""
Full workflow in one go, optionally repeated over many toys to study the bias of r:
  1. generate toy data (make_toys.py), with injected VH signal strength --r.
  2. build the rhalphalib model and render the combine datacards (build_model.py).
  3. text2workspace + combine MultiDimFit for r.
  4. collect r and its uncertainties, and summarise r and the pull (r - r_inj) / sigma_r.
     Same for the fitted TF coefficients, compared to the true TF in the same (Bernstein) basis.

Run after `cmsenv`, from this directory. Examples:
  python3 run_study.py # one toy (seed 42), keeps all files in output_study/toy_42
  python3 run_study.py --ntoys 200 --jobs 8 # bias study, summary in output_study/
  python3 run_study.py --ntoys 200 --jobs 8 --r 0 --outdir output_study_r0 # bias study with modified r
"""

import argparse
import multiprocessing
import os
import shutil
import subprocess
import tempfile
import numpy as np


COMBINE_OPTS = ["--setParameterRanges", "r=-5,5", "--cminDefaultMinimizerStrategy", "0"]


def run_one(seed, r_inj, tf_order, toydir, keep=False, plot=False):
    """Run the full chain for one toy; return a dict with the fit result."""
    
    import uproot
    import make_toys
    import build_model

    # initializations
    os.makedirs(toydir, exist_ok=True)
    result = dict(seed=seed, r=np.nan, r_lo=np.nan, r_hi=np.nan, ok=False,
                  tf_fit=np.full(tf_order + 1, np.nan), tf_err=np.full(tf_order + 1, np.nan),
                  tf_cov=np.full((tf_order + 1, tf_order + 1), np.nan), tf_true=make_toys.true_tf_bernstein(tf_order))
    if result["tf_true"] is None:
        result["tf_true"] = np.full(tf_order + 1, np.nan)

    # run the whole thing
    try:
        # 1. toy data
        rng = np.random.default_rng(seed)
        toys = make_toys.make_data(make_toys.make_templates(), rng, r=r_inj)
        if plot:
            make_toys.write_root(toys, os.path.join(toydir, "toys.root"))
            make_toys.plot(toys, os.path.join(toydir, "toys.png"))

        # 2. model
        edges = make_toys.MASS_BINS
        # remove QCD from templates, to mimic what would be passed in a realistic scenario
        templates = {region: {proc: (toys[region][proc], edges) for proc in ["data_obs", "vz", "vh"]}
                     for region in build_model.REGIONS}
        model, qcdeff = build_model.build_model(templates, tf_order)
        model.renderCombine(toydir)

        # 3. workspace and fit
        with open(os.path.join(toydir, "fit.log"), "w") as log:
            subprocess.run(["bash", "build.sh"], cwd=toydir, stdout=log, stderr=subprocess.STDOUT, check=True)
            subprocess.run(["combine", "-M", "MultiDimFit", "model_combined.root", "--algo", "singles",
                            "-n", ".toy", "--saveFitResult", *COMBINE_OPTS],
                           cwd=toydir, stdout=log, stderr=subprocess.STDOUT, check=True)

        # 4. read back r: first entry is the best fit, the next two the 68% interval edges
        with uproot.open(os.path.join(toydir, "higgsCombine.toy.MultiDimFit.mH120.root")) as f:
            r = f["limit"]["r"].array(library="np")
        if len(r) == 3:
            result.update(r=r[0], r_lo=r[0] - min(r[1:]), r_hi=max(r[1:]) - r[0], ok=True)

        # 5. read back the TF coefficients from the saved best fit. In the workspace the TF is
        #    qcdeff * Bernstein(tf_mass_par*), so multiply by qcdeff to compare with the truth.
        tf_fit, tf_err, tf_cov = read_tf(os.path.join(toydir, "multidimfit.toy.root"), tf_order)
        result.update(tf_fit=qcdeff * tf_fit, tf_err=qcdeff * tf_err, tf_cov=qcdeff**2 * tf_cov)
        if plot:
            plot_tf(result, os.path.join(toydir, "tf.png"))
            plot_r(result, r_inj, os.path.join(toydir, "r.png"))

    except Exception as e:
        # Print error but keep going with the other toys
        print(f"toy {seed} failed: {e}")
    finally:
        # Remove temporary files
        if not keep: shutil.rmtree(toydir, ignore_errors=True)
    return result


def read_tf(path, tf_order):
    """Return (values, errors, covariance) of the TF parameters from combine's saved fit result."""
    import ROOT
    f = ROOT.TFile.Open(path)
    fr = f.Get("fit_mdf")
    names = [f"tf_mass_par{k}" for k in range(tf_order + 1)]
    pars = fr.floatParsFinal()
    vals = np.array([pars.find(n).getVal() for n in names])
    errs = np.array([pars.find(n).getError() for n in names])
    cov = np.array([[fr.correlation(a, b) * ea * eb for b, eb in zip(names, errs)] for a, ea in zip(names, errs)])
    f.Close()
    return vals, errs, cov


def bernstein_basis(x, order):
    """Matrix B[i, k] = C(order, k) x_i^k (1-x_i)^(order-k)."""
    from math import comb
    x = np.asarray(x)[:, None]
    k = np.arange(order + 1)[None, :]
    return np.array([comb(order, kk) for kk in range(order + 1)])[None, :] * x**k * (1 - x)**(order - k)


def plot_tf(result, path):
    """
    Plot the fitted TF with its uncertainty band vs the true TF.
    """

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplhep as hep
    import make_toys
    hep.style.use("CMS")

    edges = make_toys.MASS_BINS
    m = np.linspace(edges[0], edges[-1], 300)
    B = bernstein_basis(make_toys.scaled_mass(m), len(result["tf_fit"]) - 1)
    fit = B @ result["tf_fit"]
    band = np.sqrt(np.einsum("ik,kl,il->i", B, result["tf_cov"], B))

    fig, ax = plt.subplots(figsize=(12, 9))
    ax.fill_between(m, fit - band, fit + band, color="#5790fc", alpha=0.35, lw=0, label=r"Fitted TF $\pm 1\sigma$")
    ax.plot(m, fit, color="#5790fc", lw=2)
    ax.plot(m, make_toys.transfer_function(m), color="black", lw=2, ls="--", label="True TF")
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0, None)
    ax.set_xlabel(r"$m$ [GeV]")
    ax.set_ylabel("Pass / fail")
    ax.set_title(f"Transfer function, toy {result['seed']}", loc="left", fontsize=22)
    ax.legend(fontsize=20, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(path.replace(".png", ".pdf"))
    print(f"Wrote {path}")


def plot_r(result, r_inj, path):
    """
    Plot fitted signal strength with its 68% interval vs the injected value.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplhep as hep
    hep.style.use("CMS")

    r, lo, hi = result["r"], result["r_lo"], result["r_hi"]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.axvline(r_inj, color="#e42536", lw=2, ls="--", label=f"Injected r = {r_inj:g}")
    ax.errorbar([r], [0], xerr=[[lo], [hi]], fmt="o", color="black", ms=10, lw=2, capsize=6,
                label=rf"Fitted r = ${r:.2f}^{{+{hi:.2f}}}_{{-{lo:.2f}}}$")
    half = max(r + hi - r_inj, r_inj - (r - lo), 0.5) * 1.3
    ax.set_xlim(r_inj - half, r_inj + half)
    ax.set_ylim(-1, 1.6)
    ax.set_yticks([])
    ax.set_xlabel("Signal strength r (VH)")
    ax.set_title(f"Signal strength, toy {result['seed']}", loc="left", fontsize=22)
    ax.legend(fontsize=20, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(path.replace(".png", ".pdf"))
    print(f"Wrote {path}")


def _run_one_star(args):
    return run_one(*args)


def summarise(results, r_inj, outdir):
    """
    Summarize results from running many iterations.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplhep as hep
    from scipy.stats import norm
    hep.style.use("CMS")

    good = [o for o in results if o["ok"]]
    print(f"\n{len(good)}/{len(results)} fits succeeded (injected r = {r_inj})")
    if not good:
        return
    res = {key: np.array([o[key] for o in good]) for key in ["r", "r_lo", "r_hi", "tf_fit", "tf_err", "tf_true"]}
    n = len(good)
    npar = res["tf_fit"].shape[1]

    # TF coefficients (absolute Bernstein coefficients of pass/fail vs scaled mass)
    tf_pull = (res["tf_fit"] - res["tf_true"]) / res["tf_err"]
    if n <= 10:
        print("  TF coefficients per toy (fit +- err vs truth, pull):")
        for o, pl in zip(good, tf_pull):
            cells = [f"{f:.5f}+-{e:.5f} vs {t:.5f} ({p:+.2f})" for f, e, t, p in zip(o["tf_fit"], o["tf_err"], o["tf_true"], pl)]
            print(f"    seed {o['seed']}: " + " | ".join(cells))
    if np.all(np.isnan(res["tf_true"])):
        print("  (fitted TF degree is lower than the true one: no exact truth to compare with)")
    elif n >= 2:
        for k in range(npar):
            print(f"  tf{k} : truth {res['tf_true'][0, k]:.5f}, mean fit {res['tf_fit'][:, k].mean():.5f}, "
                  f"pull mean {tf_pull[:, k].mean():.3f} +- {tf_pull[:, k].std(ddof=1) / np.sqrt(n):.3f}, "
                  f"std {tf_pull[:, k].std(ddof=1):.3f}")
    if n < 2:
        return

    # use the uncertainty on the side of the truth
    sigma = np.where(res["r"] < r_inj, res["r_hi"], res["r_lo"])
    pull = (res["r"] - r_inj) / sigma

    print(f"  r    : mean {res['r'].mean():.3f} +- {res['r'].std(ddof=1) / np.sqrt(n):.3f}, "
          f"std {res['r'].std(ddof=1):.3f}, median uncertainty {np.median(0.5 * (res['r_lo'] + res['r_hi'])):.3f}")
    print(f"  pull : mean {pull.mean():.3f} +- {pull.std(ddof=1) / np.sqrt(n):.3f}, "
          f"std {pull.std(ddof=1):.3f} +- {pull.std(ddof=1) / np.sqrt(2 * (n - 1)):.3f}")

    has_truth = not np.all(np.isnan(res["tf_true"]))
    ncol = max(2, npar)
    fig, axes = plt.subplots(2 if has_truth else 1, ncol, figsize=(10 * ncol, 18 if has_truth else 9), squeeze=False)
    for ax in axes[0, 2:]:
        ax.axis("off")
    ax = axes[0, 0]
    ax.hist(res["r"], bins=30, histtype="step", color="black", lw=2)
    ax.axvline(r_inj, color="#e42536", lw=2, ls="--", label=f"Injected r = {r_inj:g}")
    ax.set_xlabel("Fitted r")
    ax.set_ylabel("Toys")
    ax.set_title(f"mean {res['r'].mean():.3f}, std {res['r'].std(ddof=1):.3f}", loc="left", fontsize=22)
    ax.legend(fontsize=20)

    ax = axes[0, 1]
    counts, bins, _ = ax.hist(pull, bins=np.linspace(-4, 4, 33), histtype="step", color="black", lw=2, label="Toys")
    x = np.linspace(-4, 4, 200)
    width = bins[1] - bins[0]
    ax.plot(x, n * width * norm.pdf(x), color="#5790fc", lw=2, ls="--", label="Unit Gaussian")
    ax.set_xlabel(r"Pull $(r - r_{inj}) / \sigma_r$")
    ax.set_ylabel("Toys")
    ax.set_title(f"mean {pull.mean():.3f}, std {pull.std(ddof=1):.3f}", loc="left", fontsize=22)
    ax.legend(fontsize=20)

    # pulls of the TF coefficients
    if has_truth:
        for k in range(ncol):
            ax = axes[1, k]
            if k >= npar:
                ax.axis("off")
                continue
            pk = tf_pull[:, k]
            ax.hist(pk, bins=bins, histtype="step", color="black", lw=2, label="Toys")
            ax.plot(x, n * width * norm.pdf(x), color="#5790fc", lw=2, ls="--", label="Unit Gaussian")
            ax.set_xlabel(rf"TF coefficient {k} pull $(b_{k} - b_{k}^{{true}}) / \sigma$")
            ax.set_ylabel("Toys")
            ax.set_title(f"mean {pk.mean():.3f}, std {pk.std(ddof=1):.3f}", loc="left", fontsize=22)
            ax.legend(fontsize=20)

    fig.tight_layout()
    path = os.path.join(outdir, "bias.png")
    fig.savefig(path)
    fig.savefig(path.replace(".png", ".pdf"))
    print(f"Wrote {path}")


def main():

    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--ntoys", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42, help="seed of the first toy; toy i uses seed + i")
    parser.add_argument("--r", type=float, default=1.0, help="injected VH signal strength")
    parser.add_argument("--tf-order", type=int, default=2, help="Bernstein degree of the fitted TF")
    parser.add_argument("--jobs", type=int, default=1, help="number of toys to run in parallel")
    parser.add_argument("--outdir", default="output_study")
    parser.add_argument("--keep", action="store_true",
                        help="keep the per-toy datacards/workspaces/logs (always on for a single toy)")
    parser.add_argument("--workdir", default=None,
                        help="where per-toy files are made (default: outdir if kept, else a local temp dir)")
    args = parser.parse_args()

    # Initializations
    os.makedirs(args.outdir, exist_ok=True)
    keep = args.keep or args.ntoys == 1
    own_tmpdir = not keep and args.workdir is None
    workdir = args.workdir or (args.outdir if keep else tempfile.mkdtemp(prefix="rhalphabet_study_"))
    tasks = [(args.seed + i, args.r, args.tf_order, os.path.join(workdir, f"toy_{args.seed + i}"),
              keep, args.ntoys == 1) for i in range(args.ntoys)]

    # Case of multithreading
    if args.jobs > 1:
        with multiprocessing.get_context("spawn").Pool(args.jobs) as pool:
            out = []
            for i, res in enumerate(pool.imap_unordered(_run_one_star, tasks), 1):
                out.append(res)
                print(f"[{i}/{args.ntoys}] seed {res['seed']}: r = {res['r']:.3f} -{res['r_lo']:.3f}/+{res['r_hi']:.3f}",
                      flush=True)

    # Case of single threading
    else:
        out = []
        for i, task in enumerate(tasks, 1):
            res = run_one(*task)
            out.append(res)
            print(f"[{i}/{args.ntoys}] seed {res['seed']}: r = {res['r']:.3f} -{res['r_lo']:.3f}/+{res['r_hi']:.3f}",
                  flush=True)
    if own_tmpdir: shutil.rmtree(workdir, ignore_errors=True)

    # Gather outputs
    out = sorted(out, key=lambda o: o["seed"])
    npar = args.tf_order + 1
    header = ["seed", "r", "r_lo", "r_hi", "ok"]
    for k in range(npar):
        header += [f"tf{k}_fit", f"tf{k}_err", f"tf{k}_true"]
    rows = [[o["seed"], o["r"], o["r_lo"], o["r_hi"], int(o["ok"])]
            + [v for k in range(npar) for v in (o["tf_fit"][k], o["tf_err"][k], o["tf_true"][k])] for o in out]
    csv = os.path.join(args.outdir, "results.csv")
    np.savetxt(csv, np.array(rows, dtype=float), fmt="%.6g", delimiter=",", header=",".join(header))
    print(f"Wrote {csv}")
    summarise(out, args.r, args.outdir)


if __name__ == "__main__":
    main()
