# Implementation details

## Reservoir weights

The reservoir uses Gamma distributions with coefficient of variation 1 and shape parameter 1. PyTorch parameterises Gamma distributions by concentration and rate. The recurrent sampling rates for EE, EI, IE and II connections are 0.020, 0.025, 0.050 and 0.040, respectively, corresponding to unnormalised positive means of 50, 40, 20 and 25. The recurrent connection mask is applied, inhibitory presynaptic rows are negated, and each column is divided by its fan-in (clamped to at least one), with recurrent gain 1.0. The input weights are sampled with a rate of `mu_in / k`, masked and rescaled to target `mu_in` using the realised non-zero column mean and a numerical epsilon. See the [PyTorch Gamma documentation](https://docs.pytorch.org/docs/stable/distributions.html#gamma).

## ECG channel

Preprocessing uses the first recorded channel for each MIT-BIH recording. This is predominantly MLII; recording 114 has the lead order reversed, as described in the [database introduction](https://physionet.org/content/mitdb/1.0.0/mitdbdir/src/intro.tr).

## Recording-level partitioning

E0 and E1 use the conventional DS1/DS2 partition. E2 groups by recording identifier using stratified group cross-validation. Recordings 201 and 202 originate from the same subject but belong to different conventional partitions. In E2 their zero-based global fold identifiers are (0, 2), (7, 7) and (11, 11) across the three repetitions. Therefore, the conventional inter-patient protocol and the first E2 repetition are not strictly subject-disjoint for this individual. The original partitions are retained in the archived predictions and the experimental code. The legacy `patient` array and `patient_all.npy` contain recording identifiers, not unique subject identifiers.
