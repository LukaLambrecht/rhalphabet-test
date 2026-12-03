#!/bin/bash

# Build the combine workspace from the rhalphalib model and run the simultaneous fit

set -e
MODELDIR=${1:-output_model}
cd "$MODELDIR"

# combineCards + text2workspace -> model_combined.root
bash build.sh

# Best fit and profiled uncertainty on r
combine -M MultiDimFit model_combined.root --algo singles -n .singles \
    --setParameterRanges r=-5,5 --cminDefaultMinimizerStrategy 0 \
    | tee multidimfit.log

# Pre-/post-fit shapes and fit results (fit_b, fit_s) for plotting / TF extraction
combine -M FitDiagnostics model_combined.root -n .diag \
    --setParameterRanges r=-5,5 --cminDefaultMinimizerStrategy 0 \
    --saveShapes --saveWithUncertainties --saveNormalizations \
    | tee fitdiagnostics.log

# Expected significance (Asimov, r=1) and observed significance of VH
combine -M Significance model_combined.root -t -1 --expectSignal 1 -n .expsig | tee significance_exp.log
combine -M Significance model_combined.root -n .obssig | tee significance_obs.log
