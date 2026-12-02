# 4Nets1Layer

4Nets1Layer coordinates computing workloads and EV charging under shared
distribution-grid and heat-delivery constraints. The repository contains the
core implementations and bounded reproduction inputs for the IEEE 33 and
IEEE 123 case studies.

## Implementation

| Location | Purpose |
| --- | --- |
| [Coupled model](src/four_nets_one_layer/coupled_dryrun_v5_1.py) and [scenario adapter](src/four_nets_one_layer/formal_scenario_adapter.py) | Compute service and migration, EV arrival and departure accounting, heat recovery and transport, branch flow, and the frozen deterministic scenario masks. |
| [Station response](src/four_nets_one_layer/behavior_operators.py) and [T24 price response](src/four_nets_one_layer/causal/transport.py) | Prior-weighted station selection under fixed generalized costs and price changes on the frozen road assignment. |
| [Causal control](src/four_nets_one_layer/causal/control.py), [service synthesis](src/four_nets_one_layer/causal/benchmark_synthesis.py), and [IEEE 123](src/four_nets_one_layer/causal/p123_solver.py) | Affine control on observed prefixes, shared EV cohort schedules, finite-support comparison methods, and separate AC checks. The phased feeder uses OpenDSS. |
| [Forecast](src/four_nets_one_layer/causal/forecast.py), [whole-window scores](src/four_nets_one_layer/causal/trajectory.py), and [risk](src/four_nets_one_layer/causal/risk_bounds.py) | Notice-time analog forecasts and the statistical routines used by the selected studies. |
| [Source provenance](docs/source-provenance.csv) | Source-file digests and the preparation applied to each copied or extracted component. |

The electricity service is measured at the PCC in MW. The heat service is
thermal power at the data-center heat-network connection in MWth. The T24
response uses a fixed road assignment. The included risk routines cover their
specified finite-support or loss definitions. Establish deployment and
action-conditional assumptions separately when applying them.

## Inputs

The bundled data include IEEE 33 and IEEE 123 benchmark inputs, H23 topology
and transport, Sioux Falls links and OD inputs, NHTS-derived charging groups,
and the **195 frozen TRAIN episodes** with computing, weather and EV inputs.
Separate 2018 and 2019 meteorological tables retain the original weather
coverage through calibration. Dataset origins, terms and representations are
listed in [the data notes](data/README.md).

The forecast role file divides the 195 TRAIN episodes into fitting and
internal calibration subsets. The source meteorology and compute trace have
separate chronologies. The joint episodes are constructed study inputs.

## Install and verify

Validated with Python 3.11.9 on Windows. From the repository root, create and
activate a virtual environment for your shell. For example, in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
fournets-check --data-root data
python -m pytest -q
```

The verification command checks the file digests, builds the input ledger
from the packaged TRAIN bank, and reads the network dimensions. The tests
cover station choice, cohort conservation, notice-time inputs, finite-sample
ranks and the model entry points. They use local inputs and smoke checks of the
two feeders.

Load an existing TRAIN episode with its saved identity and exact offered work:

```python
from four_nets_one_layer.causal.bank import Bank

bank = Bank("data")
episode = bank.inputs(0, bank.rows[0]["source_id"])
```

Use [configs](configs/) for the physical scale, coupling and behavior choices.
For experiment-scale campaigns, supply the relevant frozen configuration and
authorized event population. This snapshot supports model and input
reproduction on the included scope. Third-party materials retain the terms
noted with the data.
