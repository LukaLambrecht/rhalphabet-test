#!/usr/bin/env python3

"""
Generate simple toy data for a rhalphabet-style test.

Four regions:  {fail, pass} x {lowVmass, goodVmass}
Signal region: pass_goodVmass.

Each region holds a 1D histogram in mass with three processes:
  - QCD : smoothly falling distribution
  - VZ  : gaussian peak around 90 GeV
  - VH  : gaussian peak around 125 GeV

The QCD in the pass region is generated as the QCD in the fail region
times a transfer function TF(m), where TF is a 2nd degree polynomial
in the mass. The same TF is used in both V-mass regions to generate
the QCD histograms, which is exactly the assumption of the rhalphabet
method.

The data is generated as Poisson fluctuations around the sum of the
simulated contributions.

Outputs:
  toys.root: histograms <region>/<process> for process in {qcd, vz, vh, data_obs}
  toys.png / toys.pdf : plot of all four regions + the transfer function
"""

import argparse
import os

import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MASS_BINS = np.linspace(40.0, 200.0, 33)

REGIONS = ["fail_lowVmass", "pass_lowVmass", "fail_goodVmass", "pass_goodVmass"]

# QCD in the fail regions: norm * exp(-m / tau), with a soft turn-on at low mass
QCD_FAIL = {
    "lowVmass": dict(norm=200000.0, tau=35.0),
    "goodVmass": dict(norm=80000.0, tau=35.0),
}
QCD_TURNON = dict(m0=50.0, width=6.0)

# Pass/fail transfer function: TF(x) = c0 + c1*x + c2*x^2, x = (m - mmin)/(mmax - mmin)
TF_COEFFS = [0.005, 0.025, -0.015]

# Signal-like processes: total yield per region, gaussian mean and width
PROCESSES = {
    "vz": dict(mean=90.0, sigma=9.0, yields={
        "fail_lowVmass": 800.0, "pass_lowVmass": 60.0,
        "fail_goodVmass": 2500.0, "pass_goodVmass": 200.0,
    }),
    "vh": dict(mean=125.0, sigma=11.0, yields={
        "fail_lowVmass": 60.0, "pass_lowVmass": 15.0,
        "fail_goodVmass": 200.0, "pass_goodVmass": 50.0,
    }),
}

SEED = 42


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------
def scaled_mass(m):
    return (m - MASS_BINS[0]) / (MASS_BINS[-1] - MASS_BINS[0])


def transfer_function(m):
    x = scaled_mass(m)
    return np.polynomial.polynomial.polyval(x, TF_COEFFS)


def true_tf_bernstein(order):
    """
    True TF expressed as coefficients of a Bernstein polynomial in the
    scaled mass, i.e. TF(x) = sum_k b_k * C(order, k) x^k (1-x)^(order-k).
    Returns None if `order` is lower than the degree of the true TF (no exact representation).
    """
    from math import comb
    m = len(TF_COEFFS) - 1
    if order < m: return None
    return np.array([sum(comb(k, i) / comb(order, i) * TF_COEFFS[i] for i in range(min(k, m) + 1))
                     for k in range(order + 1)])


def integrate_bins(f, edges, nsub=20):
    """Integrate a density f over each bin (simple sub-sampled midpoint rule)."""
    out = np.empty(len(edges) - 1)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        xs = np.linspace(lo, hi, nsub + 1)
        mids = 0.5 * (xs[1:] + xs[:-1])
        out[i] = np.sum(f(mids)) * (hi - lo) / nsub
    return out


def qcd_density(norm, tau):
    def f(m):
        val = np.exp(-(m - MASS_BINS[0]) / tau)
        if QCD_TURNON["width"] > 0:
            val = val / (1.0 + np.exp(-(m - QCD_TURNON["m0"]) / QCD_TURNON["width"]))
        return val
    # normalise so the integral over the mass range equals the provided norm
    tot = integrate_bins(f, MASS_BINS).sum()
    return lambda m: norm * f(m) / tot


def gaussian_template(mean, sigma, total):
    from scipy.stats import norm
    cdf = norm.cdf(MASS_BINS, loc=mean, scale=sigma)
    shape = np.diff(cdf)
    return total * shape / shape.sum()


def make_templates():
    """
    Make all (simulated) templates.
    Returns a dict of the form {region: {process: expected bin contents}}.
    """
    templates = {}
    # loop over regions
    for region in REGIONS:
        tag, vreg = region.split("_")
        # make QCD template
        qcd_fail = qcd_density(**QCD_FAIL[vreg])
        if tag == "fail":
            # for fail regions: just integrate the density per mass bin
            qcd = integrate_bins(qcd_fail, MASS_BINS)
        else:
            # for pass regions: integrate the density * TF per mass bin
            qcd = integrate_bins(lambda m: qcd_fail(m) * transfer_function(m), MASS_BINS)
        templates[region] = {"qcd": qcd}
        # make templates for other processes
        for proc, cfg in PROCESSES.items():
            mu = cfg["mean"]
            sigma = cfg["sigma"]
            nevents = cfg["yields"][region]
            templates[region][proc] = gaussian_template(mu, sigma, nevents)
    return templates


def make_data(templates, rng, r=1.0):
    """
    Add data to the templates.
    The VH contribution to the data is scaled by the injected signal strength r.
    Note: the templates dict is modified in place (but also returned).
    """
    for region, procs in templates.items():
        total = procs["qcd"] + procs["vz"] + r * procs["vh"]
        procs["data_obs"] = rng.poisson(total).astype(float)
    return templates


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def write_root(templates, path):
    """
    Write templates to ROOT histograms.
    """
    import uproot
    with uproot.recreate(path) as f:
        for region, procs in templates.items():
            for proc, vals in procs.items():
                f[f"{region}/{proc}"] = (vals, MASS_BINS)
    print(f"Wrote output file {path}.")


# Settings for plotting
# QCD is drawn white: it is the generator truth only and is never used in the fit
COLORS = {"qcd": "white", "vz": "#f89c20", "vh": "#e42536"}
EDGES = {"qcd": "black", "vz": "white", "vh": "white"}
LABELS = {"qcd": "QCD (truth, not used in fit)", "vz": "VZ", "vh": "VH"}


def plot(templates, path):
    """
    Make a plot of the generated toy data.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplhep as hep
    hep.style.use("CMS")

    fig = plt.figure(figsize=(30, 18))
    gs = fig.add_gridspec(4, 3)

    # Typical plots of simulation and data in all regions
    layout = {
        "pass_lowVmass": fig.add_subplot(gs[0:2, 0]),
        "pass_goodVmass": fig.add_subplot(gs[0:2, 1]),
        "fail_lowVmass": fig.add_subplot(gs[2:4, 0]),
        "fail_goodVmass": fig.add_subplot(gs[2:4, 1]),
    }
    order = ["qcd", "vz", "vh"]
    for region, ax in layout.items():
        procs = templates[region]
        # stack by hand, so that each process can have its own edge colour
        bottom = np.zeros(len(MASS_BINS) - 1)
        for p in order:
            top = bottom + procs[p]
            ax.stairs(top, MASS_BINS, baseline=bottom, fill=True, facecolor=COLORS[p],
                      edgecolor=EDGES[p], linewidth=1.5 if p == "qcd" else 0.8, label=LABELS[p])
            bottom = top
        hep.histplot(procs["data_obs"], MASS_BINS, ax=ax, histtype="errorbar",
                     yerr=np.sqrt(procs["data_obs"]), color="black", label="Toy data")
        ax.set_xlim(MASS_BINS[0], MASS_BINS[-1])
        ax.set_ylim(0, None)
        ax.set_xlabel(r"$m$ [GeV]")
        ax.set_ylabel("Events / 5 GeV")
        title = region.replace("_", ", ")
        if region == "pass_goodVmass":
            title += " (SR)"
        ax.set_title(title, loc="left", fontsize=24)
        ax.legend(fontsize=20)

    # Transfer function and the realised pass/fail QCD ratio in both V-mass regions
    ax = fig.add_subplot(gs[1:3, 2])
    centers = 0.5 * (MASS_BINS[1:] + MASS_BINS[:-1])
    mfine = np.linspace(MASS_BINS[0], MASS_BINS[-1], 300)
    ax.plot(mfine, transfer_function(mfine), color="black", lw=2, label="True TF")
    for vreg, marker, col, ms in [("lowVmass", "o", "#5790fc", 16), ("goodVmass", "s", "#964a8b", 7)]:
        # truth-level check only: this ratio is not available in a real analysis
        ratio = templates[f"pass_{vreg}"]["qcd"] / templates[f"fail_{vreg}"]["qcd"]
        ax.plot(centers, ratio, marker, color=col, ms=ms, mfc="none" if vreg == "lowVmass" else col,
                mew=2, label=f"True QCD pass/fail, {vreg}")
    ax.set_xlabel(r"$m$ [GeV]")
    ax.set_ylabel("Pass / fail")
    ax.set_title("Transfer function", loc="left", fontsize=24)
    ax.set_xlim(MASS_BINS[0], MASS_BINS[-1])
    ax.set_ylim(0, None)
    ax.legend(fontsize=20, loc="lower right")

    fig.tight_layout()
    for ext in (".png", ".pdf"):
        fig.savefig(os.path.splitext(path)[0] + ext)
    print(f"Wrote {path}")


def print_yields(templates):
    print(f"{'region':<16}{'QCD':>9}{'VZ':>8}{'VH':>7}{'data':>9}")
    for region in REGIONS:
        p = templates[region]
        print(f"{region:<16}{p['qcd'].sum():>9.0f}{p['vz'].sum():>8.0f}"
              f"{p['vh'].sum():>7.0f}{p['data_obs'].sum():>9.0f}")


def main():

    # Read command line args
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="output_toys")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--r", type=float, default=1.0, help="injected VH signal strength in the toy data")
    args = parser.parse_args()

    # Initializations
    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # Make toy data
    templates = make_data(make_templates(), rng, r=args.r)

    # Write output
    print_yields(templates)
    write_root(templates, os.path.join(args.outdir, "toys.root"))
    plot(templates, os.path.join(args.outdir, "toys.png"))


if __name__ == "__main__":
    main()
