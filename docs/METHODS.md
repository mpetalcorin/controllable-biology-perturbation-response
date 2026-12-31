# Methods and experimental protocol

## Question

Does a signed network prior help predict responses at non-intervened nodes when intervention identity was not observed during training? The study separates familiar intervention patterns, unseen pair identities and withheld intervention targets, with donor-like latent variation controlled across test regimes.

## Artificial dataset

The simulator contains 48 anonymous nodes in four modules and three mutually exclusive artificial contexts. Each receiver has four within-module and two cross-module parents. The signed interaction matrix A is row-scaled to an absolute sum of 0.88. Its orientation is receiver × sender. The prior retains most signs, randomly removes edges and adds false-positive edges. It is constructed independently of response observations but deliberately correlated with the simulator topology. Four-symbol artificial barcodes encode weak module information and are not biological sequences. No names, human measurements, genuine genomic or proteomic sequences, target identities or clinical records are used.

Within each independent donor group, a shared random baseline offset induces correlated observations. For baseline b, one-hot context c, module g and signed abstract intervention vector z:

    gate_i = 0.83 + 0.20*tanh(b_i) + 0.10*c[g_i mod 3]
    direct_i = z_i*gate_i
    d_0 = 0
    d_(t+1) = direct + 0.82*tanh(A*d_t + 0.14*b*d_t)*gate

Six iterations define the dimensionless latent response. Gaussian observation noise (SD 0.055) yields a noisy continuous expression proxy; baseline measurements also contain small noise. The latent response is solely an evaluation oracle, never a training target. These equations are deliberately stylised and are not a mechanistic biological law, causal estimate from observational data, single-cell sequencing simulator, or representation of real cells.

## Split protocol

Partition by donor identity before fitting. Use 36 donors for training, 10 for validation, 12 for calibration and 16 for test. All three test regimes use the same baseline measurements and context draws for the matched test donors. Each test regime independently selects intervention patterns. The nominal pool consists of 80 signed single-node patterns and 112 signed two-node patterns. Reserve 28 entire pair identities (112 sign combinations) and eight node identities (16 signed single-node patterns). No reserved pair identity occurs in training/validation/calibration or nominal evaluation; withheld nodes are never directly intervened on in those splits. Their baseline features and network relations remain observable: the target-holdout task is transductive across nodes, not an unseen-gene graph or newly sequenced organism.

The code asserts donor and intervention separation, unique sample identifiers, finite values and identical baseline measurements across the three test regimes. The audit reports hashes and counts. It does not prevent simulator-specific shared assumptions, and the test regimes are not independent replicates of real biological experiments.

## Models and evaluation

- Zero-response baseline: predicts zero for all nodes.
- Additive baseline: empirical mean response for each signed single intervention, added over pairs; returns zero for a missing intervention identity.
- Ridge: regularised linear multi-output model using baseline, context, intervention and baseline-intervention interaction.
- Dense: two hidden layers with GELU, trained by gradient descent.
- Shuffled graph: same signed-message architecture and seed as the single graph; a simultaneous row/column permutation preserves graph degree distributions but breaks node correspondence.
- Single graph: node features, artificial barcode convolution, module identifiers and shared signed positive/negative message transformations over the imperfect prior.
- Graph ensemble: mean of three independently seeded graph fits.

Each neural network is trained using an identical train/validation split, AdamW, gradient clipping, fixed minibatch seeds and a maximum of 30 epochs. Validation loss selects the best epoch; calibration/test observations never update parameters. Training uses noisy proxy responses and a twofold loss weight on non-intervened nodes. The single versus shuffled graph comparison uses the same architecture and training seed. Ensemble versus single model comparisons additionally vary the number of models; no claim of compute-matched superiority is made.

Non-target RMSE is the primary metric, excluding the directly intervened nodes so that simply echoing the input intervention cannot dominate the result. Report observed-proxy RMSE and latent-oracle RMSE separately; the latter is available only in simulation. Spearman correlation and direction agreement on non-target latent responses with absolute magnitude at least 0.07 are exploratory; the threshold is fixed and high direction accuracy is conditioned on simulator-selected large responses, not real-world predictive accuracy. Donor-cluster bootstrap 95% intervals (500 resamples, fixed seed) quantify sampling variation within one simulated graph, conditional on the trained model. They do not include uncertainty from network generation or model selection.

## Uncertainty

Use the ensemble standard deviation plus 0.055 as a positive scale. For each calibration donor, calculate the maximum absolute standardised residual across every observation and node. The finite-sample rank is ceil((n+1)*(1-alpha)); with 12 donors and alpha=0.10 it is the maximum calibration score. Prediction radius equals that quantile times the scale.

Report both entry coverage and the fraction of test donors for which every entry lies inside the interval. The latter reflects the calibration objective. The observed intervals are conservative and broad. A coverage guarantee would require exchangeability of future donor groups under the calibration regime; the changed intervention regimes need not satisfy it. No real-world interval coverage or safety claim is made.

## Execution, evidence and limitations

The reported experiment uses CPU and the checked-in version record. The service provides diagnostics on a versioned synthetic model bundle; it flags unseen patterns for review and is read-only. It has no actuator or lab integration. The static dashboard displays stored values, not new inference. The study addresses predictive response, not validated causal control, clinical utility, therapeutic target selection or sequence-function modelling on real data.

A meaningful next stage would require appropriately licensed experimental perturbation data, a documented preprocessing and donor/batch protocol, experimentally held-out intervention families, external validation, relevant sequence and network evidence, causal assumptions, reproducible environments, multiple simulator and model seeds, and domain review.
