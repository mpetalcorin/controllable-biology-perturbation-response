# Model and data card

## Intended use
Research education, test-driven development and methodological comparison of predictive models on an artificial signed network.

## Data
All observations, node identifiers, sequences and graph weights are generated locally by a seeded simulator. The four-symbol sequences are artificial barcodes and are not nucleotide or amino-acid sequences. The observation labels are continuous expression proxies; no patient, organism, proprietary or sequencing data are included. The included model bundle contains only parameters and synthetic metadata. See the data audit for counts and hashes.

## Model
A shared-node neural encoder, artificial barcode convolution and three signed graph message-passing layers predict dimensionless changes. Three independently seeded instances form an ensemble. A deliberately informative but imperfect graph prior aids transfer to withheld intervention nodes. The comparison includes simpler baselines and a matched shuffled-graph control.

## Evaluation
Fixed donor partitions, reserved pair identities, target-identity holdouts, non-target observed and latent errors, donor-cluster uncertainty intervals, independent calibration, and per-seed sensitivity. Validation selects epochs. Test results are never used to train the reported models. Measurements are conditional on the single synthetic world and CPU environment. 

## Failure modes and exclusions
Model errors can arise from wrong or missing graph edges, unfamiliar interventions, context changes, noise, simulator assumptions and inadequate calibration. The nominal ridge baseline performs better than the graph ensemble on some metrics; the graph is not universally preferable. Conservative donor-level prediction intervals may be too wide to inform decisions. No extrapolation to real cells, actionable therapy, genetic design, safety, efficacy or production usage is supported.

## Use restrictions
The API accepts only abstract node integers, bounded proxy values and symbolic direction. No actual gene names, biological sequences, lab commands, clinical interventions, or production changes are supported. Estimates for unfamiliar patterns are explicitly marked for review. The software is for offline research demonstrations only; no experimental, clinical or physical decision should be made with it.

## Development provenance
AI-assisted implementation, reviewed through reproducible local execution, tests and documented measurements. The reference architecture is not evidence of prior deployed systems or independent employment achievements.
