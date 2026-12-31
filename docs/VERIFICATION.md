# Engineering verification and handoff

| Concern | Implementation | Evidence |
|---|---|---|
| Repeatability | Seeded artificial data and training streams | Data hashes, deterministic tests |
| Leakage | Donor, pair identity and target split assertions | Data audit, split tests |
| Network orientation | Receiver × sender, signed normalised messages | Network tests, signed prior artifact |
| Model correctness | Tensor shapes, finite gradients | Unit tests |
| Numerical stability | Finite losses, gradient clipping | Training routine |
| Reproducibility | Fixed seed, held-out validation, per-seed results | Training statistics and history |
| Calibration | Maximum standardised residual per calibration donor | Calibration tests and coverage CSV |
| API | Typed schema, bounded input, explicit unseen-pattern status | Unit and HTTP smoke tests |
| Deployment patterns | Read-only API, container build recipe, automated verification | Service and workflow configuration |
| Handoff | Configuration, model/data card, results, notebook, dashboard | Repository artifacts |

The checked-in local tests and HTTP smoke results are actual execution evidence. The container file provides a reference build recipe; container execution is not locally validated. Continuous integration executes tests and a one-epoch experiment smoke check on a compatible CPU runner. A passing smoke check does not establish biological validity or production readiness.

## Governance gates for any future real-data study
Confirm data rights and consent, record dataset versions and split methodology, define metrics and acceptance thresholds before experimentation, test uncertainty under shift, document known failure modes, and require independent scientific and engineering review. Never treat this artificial model as a real biological control system.
