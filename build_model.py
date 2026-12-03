#!/usr/bin/env python3

"""
Build a rhalphalib model from the toys made by make_toys.py and render it as a combine
datacard + workspace, so that the QCD transfer function and the signal strength are fit
simultaneously.

The workspace has four channels (fail/pass x lowVmass/goodVmass). Each channel holds
the observed (toy) data, and the model for the expected yield per bin:
  fail_<V> : expected = QCD_fail_<V> + VZ + r * VH
             QCD_fail_<V> is a free parameter per bin (ParametericSample),
             initialised to data - (VZ + VH).
  pass_<V> : expected = QCD_pass_<V> + VZ + r * VH
             QCD_pass_<V> = TF(m) * QCD_fail_<V>  (TransferFactorSample)
  for V in {lowVmass, goodVmass}.
VZ and VH are the MC templates (TemplateSample), included in every channel.

TF(m) = eff * Bernstein polynomial of degree --tf-order in the scaled mass, with
floating coefficients. The same TF (same parameters) is used in both V-mass regions.
eff is a constant: the overall pass/fail ratio of data - (VZ + VH) in lowVmass,
so the Bernstein coefficients start around 1.

VH is the signal (combine POI r); VZ is a background with a normalisation uncertainty.
"""

import argparse
import numpy as np
import uproot
import rhalphalib as rl

rl.util.install_roofit_helpers()

REGIONS = ["fail_lowVmass", "pass_lowVmass", "fail_goodVmass", "pass_goodVmass"]
VREGIONS = ["lowVmass", "goodVmass"]
MC_PROCS = {"vz": rl.Sample.BACKGROUND, "vh": rl.Sample.SIGNAL}


def chname(region):
    """
    Parse region name into a channel name.
    rhalphalib forbids '_' in channel names: fail_lowVmass -> failLowVmass.
    """
    tag, vreg = region.split("_")
    return tag + vreg[0].upper() + vreg[1:]


def load_templates(path):
    """
    Load template histograms from file.
    Returns a dict of the form {region: {process: (values, edges)}}.
    """
    out = {}
    with uproot.open(path) as f:
        for region in REGIONS:
            out[region] = {}
            for proc in ["data_obs", *MC_PROCS]:
                vals, edges = f[f"{region}/{proc}"].to_numpy()
                out[region][proc] = (vals.astype(float), edges)
    return out


def build_model(templates, tf_order, name="rhalphabetToy"):
    """
    Build the model.
    """

    # initializations
    edges = templates[REGIONS[0]]["data_obs"][1]
    mass = rl.Observable("m", edges)
    centers = 0.5 * (edges[1:] + edges[:-1])
    mscaled = (centers - edges[0]) / (edges[-1] - edges[0])

    # initialize some dummy nuisances on the MC-driven processes
    lumi = rl.NuisanceParameter("lumi", "lnN")
    vz_norm = rl.NuisanceParameter("vz_norm", "lnN")

    # initialize model
    model = rl.Model(name)

    # add MC samples and observed data in all four channels.
    # note: MC samples excludes the QCD templates.
    for region in REGIONS:
        ch = rl.Channel(chname(region))
        model.addChannel(ch)
        for proc, stype in MC_PROCS.items():
            # get histogram
            vals, _ = templates[region][proc]
            # parse it into a sample object
            sample = rl.TemplateSample(f"{ch.name}_{proc}", stype, (vals, edges, mass.name))
            # add uncertainties
            sample.setParamEffect(lumi, 1.02)
            if proc == "vz": sample.setParamEffect(vz_norm, 1.10)
            # add to this channel
            ch.addSample(sample)
        # add observed data
        data, _ = templates[region]["data_obs"]
        ch.setObservation((data, edges, mass.name))

    def initial_qcd(region):
        # define initial QCD as data minus others
        ch = model[chname(region)]
        qcd = ch.getObservation().astype(float)
        for sample in ch:
            qcd -= sample.getExpectation(nominal=True)
        if np.any(qcd < 0):
            raise ValueError(f"Negative initial QCD estimate in {region}: {qcd}")
        return qcd

    # overall pass/fail normalisation, so that the Bernstein coefficients are O(1)
    qcdeff = initial_qcd("pass_lowVmass").sum() / initial_qcd("fail_lowVmass").sum()

    # define transfer function
    tf = rl.BasisPoly("tf", (tf_order,), ["mass"], basis="Bernstein", limits=(0, 10))
    tf_params = qcdeff * tf(mscaled)

    for vreg in VREGIONS:
        failCh = model[chname(f"fail_{vreg}")]
        passCh = model[chname(f"pass_{vreg}")]

        # QCD yields in the fail region: free per-bin parameters.
        # Parametrised as in the rhalphalib example:
        # qcdparam = 0 gives the initial estimate, and one unit moves the yield by about
        # sigmascale times its Poisson uncertainty.
        qcd0 = initial_qcd(f"fail_{vreg}")
        qcdparams = np.array([rl.IndependentParameter(f"qcdparam_{vreg}_bin{i}", 0) for i in range(mass.nbins)])
        sigmascale = 10.0
        scaled = qcd0 * (1 + 1.0 / np.maximum(1.0, np.sqrt(qcd0))) ** (qcdparams * sigmascale)
        fail_qcd = rl.ParametericSample(f"{failCh.name}_qcd", rl.Sample.BACKGROUND, mass, scaled)
        failCh.addSample(fail_qcd)

        # QCD yields in the pass region: parametrized as fail_qcd times transfer function.
        pass_qcd = rl.TransferFactorSample(f"{passCh.name}_qcd", rl.Sample.BACKGROUND, tf_params, fail_qcd)
        passCh.addSample(pass_qcd)

    return model, qcdeff


def main():

    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="output_toys/toys.root")
    parser.add_argument("--outdir", default="output_model")
    parser.add_argument("--tf-order", type=int, default=2)
    args = parser.parse_args()

    # Make model from templates
    templates = load_templates(args.input)
    model, qcdeff = build_model(templates, args.tf_order)

    # Write to workspace ready for Combine fit
    model.renderCombine(args.outdir)
    with open(f"{args.outdir}/qcdeff.txt", "w") as f: f.write(f"{qcdeff}\n")
    print(f"Rendered combine model in {args.outdir}.")


if __name__ == "__main__":
    main()
