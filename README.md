# Controllable Biology: Perturbation–Response Modelling

**Network-informed learning, generalisation, calibrated uncertainty and reproducible inference on an artificial cellular-response proxy**

An executable computational study of whether signed network structure improves prediction beyond directly perturbed nodes when intervention identities are withheld.

All data, nodes, barcodes and responses are synthetic and dimensionless. This is a methodological proof of concept, not a validated biological mechanism, experimental intervention design, therapeutic predictor or real-world control system.

## Scientific workflow

```mermaid
flowchart LR
    A[Artificial signed network] --> B[Matched baseline and response simulation]
    B --> C[Donor and intervention holdouts]
    C --> D[Baselines and neural models]
    D --> E[Validation-selected fits]
    E --> F[Independent donor calibration]
    F --> G[Three held-out evaluations]
    G --> H[Metrics, dashboard and read-only inference]
```

- **Data engineering:** 48 anonymous nodes, four modules, three artificial contexts, 74 distinct donor-like groups and 4,544 observations. Continuous noisy response proxies, not sequencing counts.
- **Predictive modelling:** zero, additive, ridge and dense baselines; signed graph-message model with artificial barcode features; shuffled-network negative control; independently seeded three-member ensemble.
- **Generalisation:** matched test donors and baseline observations across familiar patterns, unseen pairs and withheld intervention targets. Eight intervention-node identities and 28 pair identities are withheld.
- **Uncertainty:** donor-cluster bootstrap intervals, ensemble spread and donor-level conformal calibration.
- **Engineering:** versioned results, data hashes, automated tests, notebook, static interactive dashboard, typed read-only API, container recipe and continuous verification workflow.

## Empirical benchmark

Measured results from the checked-in 30-epoch CPU experiment. Lower root mean squared error (RMSE) is better. The latent response is known only in simulation and is never used as a training label.

### Latent non-target RMSE

| Model | Familiar | Unseen pairs | Unseen targets |
|---|---:|---:|---:|
| Zero response | 0.05260 | 0.05698 | 0.03858 |
| Additive | 0.02598 | 0.02903 | 0.03858 |
| Ridge | **0.01755** | **0.01973** | 0.03973 |
| Dense | 0.02908 | 0.04510 | 0.04775 |
| Shuffled graph | 0.05250 | 0.05724 | 0.03912 |
| Single graph | 0.02755 | 0.02914 | 0.02547 |
| Graph ensemble | 0.02723 | 0.02880 | **0.02481** |

![Measured non-target error by evaluation regime](results/generalisation.png)

The ensemble reduces latent non-target RMSE by approximately 37.6% relative to ridge on withheld intervention targets in this simulation. The corresponding reduction in observed-proxy non-target RMSE is approximately 11.4%. The single graph also outperforms its matched shuffled-network control in this regime. Ridge remains strongest on familiar and unseen-pair regimes; there is no universal neural-model advantage.

The donor-level intervals covered every test donor in this run but were wide (mean interval width approximately 0.84). Conservative coverage is not evidence of reliable prediction under distribution shift.

![Observed responses, graph predictions and wide intervals](results/response_example.png)

The experiment tests withheld interventions on an already-known artificial graph: withheld node features and network relations remain available, making this transductive rather than unseen-gene prediction. The prior is correlated with the simulator by construction. Results are conditional on one simulated network.

## Explore the results

| Resource | Contents |
|---|---|
| [Executed research notebook](notebooks/controllable_biology_perturbation_response.ipynb) | Audit, benchmarking, uncertainty and inference |
| [Interactive results dashboard](dashboard/index.html) | Download the HTML file and open locally; model comparisons and response traces |
| [Methods](docs/METHODS.md) | Simulator, split protocol, model design and limitations |
| [Model and data card](docs/MODEL_DATA_CARD.md) | Data provenance, intended uses and evaluation risks |
| [Engineering verification](docs/VERIFICATION.md) | Tests, deployment boundaries and validation gates |
| [Benchmark CSV](results/metrics.csv) | All 21 model/regime measurements and clustered confidence intervals |
| [Seed sensitivity](results/seed_sensitivity.csv) | Per-seed graph measurements |
| [Audit](results/data_audit.json) | Split counts, network summary and data hashes |
| [HTTP smoke results](results/service_smoke.json) | Executed API verification |

## Reproduce

Use Python 3.12 in an isolated environment. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m controllable.experiment --epochs 30 --threads 2 --output scratch/reproduction
```

The checked-in experiment includes model weights and measured artifacts. A new run writes to scratch/reproduction, leaving published evidence unchanged. Software and numerical environment differences can produce variation. For a fast integration check, use the same experiment command with --epochs 1 --threads 1 --output scratch/smoke --no-model. One-epoch results are not a scientific benchmark.

```bash
python -m pip install -r requirements-notebook.txt
jupyter lab notebooks/controllable_biology_perturbation_response.ipynb
python dashboard/build_dashboard.py
```

Open dashboard/index.html locally; it is self-contained and requires no external data. The dashboard displays stored evidence rather than new inference.

## Read-only inference

```bash
python -m controllable.service_smoke
uvicorn controllable.service:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs for the request schema. The API accepts 48 bounded artificial baseline values, an artificial context ID and one or two signed abstract node changes. Unseen intervention patterns return a review-required status alongside diagnostic estimates. Invalid inputs are rejected. The artifact is loaded using weights-only mode; no experimental measurements or external services are accessed.

The container recipe is provided for local packaging; it has not been built in the reporting environment. The API is a local demonstration, not a production deployment or laboratory interface.

## Repository organisation

```text
controllable/   Simulator, models, trainer, evaluation, experiment, API
tests/          Unit and integration assertions
notebooks/      Executable research narrative
dashboard/      Offline interactive reporting and builder
results/        Measured outputs, plots, audit and model state
docs/           Scientific protocol, governance and verification
Dockerfile      Local container build recipe
```

## Limitations and future validation

The original simulator deliberately simplifies cellular processes; there are no biological sequences, real perturbation targets, patient data, experimental assay results or confidential datasets. Future research on licensed experimental data would require a separate data contract, assay and batch QC, pre-registered holdouts, model-compute comparisons, external experimental evaluation, distribution-shift analysis and independent review.

The implementation and documentation were developed with AI assistance; the reported synthetic benchmark and local test artifacts were executed rather than fabricated.
