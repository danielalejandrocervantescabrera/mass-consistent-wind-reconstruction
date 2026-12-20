# Revision R2: Reproducibility materials

This directory contains numerical results, source code, evaluation
datasets and trained model checkpoints supporting the second revision
of the manuscript:

A mass-consistent neural variational reconstruction method
for three-dimensional wind fields.

## Additional experiments

- Independent stationary benchmark evaluation using 50,000 interior
  and 10,000 lower-boundary points.
- Parameter-matched ResNet and MLP comparison over ten paired seeds.
- Sasaki TSVD spatial refinement.
- Direct-continuity RBF baseline and noise robustness experiments
  with ten matched realizations per noise level.
- Hurricane Melissa sensitivity to spatial smoothing, vertical wind
  profiles, sampling density and divergence penalties.
- Spatial-block holdout before meteorological preprocessing.

## Results

The numerical results and evaluation summaries are archived under
`revision_R2/results/`.

The final noise robustness results are provided in:

- `proposed_noise_common_test_runs_n10.csv`
- `proposed_noise_common_test_mean_n10.csv`
- `continuity_rbf_smoothing_test_runs_n10.csv`
- `continuity_rbf_smoothing_test_mean_n10.csv`

## Evaluation

Run the experiment scripts from the `reproducibility_R2` directory
with the Python environment described in the main repository.

For the noise robustness comparison, the frozen evaluation scripts
are:

    python3 evaluate_proposed_noise_n10.py --outdir out_noise_proposed --device cuda:0
    python3 evaluate_rbf_noise_n10_frozen.py

The original training configurations and trained checkpoints are
provided. Training scripts should be run in a separate working
copy to avoid overwriting archived numerical results.

## Data and limitations

The original Hurricane Melissa input fields are provided in
`../melissa/data/raw/`.

Large derived training arrays (train_X.npy and train_Yuv.npy)
are not duplicated in this directory. They can be regenerated
using the documented preprocessing procedures.

The atmospheric reconstruction does not constitute independent
validation of vertical wind velocity. The sensitivity experiments
characterize its dependence on horizontal information and modeling
assumptions.

A complete clean-clone preprocessing and retraining run has not
been independently verified.
