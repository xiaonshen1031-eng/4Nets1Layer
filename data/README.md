# Data sources and use

`original` holds the four IEEE 123 files read by the network compiler
and the three normalized wind turbine curves.
`processed` holds model-ready tables, factual benchmark matrices and the
assembled training inputs. [Source provenance](../docs/source-provenance.csv)
records the frozen file digests before portable packaging. [MANIFEST.sha256](../MANIFEST.sha256)
records the actual repository bytes.

| Source | Representation in this repository | Upstream version and credit |
| --- | --- | --- |
| IEEE 33-bus distribution feeder | Numeric `bus`, `branch`, `gen` and `gencost` matrices in the units used by the original model parser. | Baran and Wu, [Power Delivery, 1989](https://doi.org/10.1109/61.25627). Source case [MATPOWER case33bw.m](https://github.com/MATPOWER/matpower/blob/2e0ef79a6c4526858ee923491d92781ad4507fb7/data/case33bw.m). MATPOWER's software license treats case data separately. |
| IEEE 123-bus feeder | Exact master, line codes, loads and regulators. The line-code filename follows the capitalization of the redirect. | [OpenDSS benchmark files](https://github.com/tshort/OpenDSS/tree/5005c668a72d20775f4c2d060feebb2866ba1d38/Distrib/IEEETestCases/123Bus). EPRI's [license notice](../third_party/OpenDSS-LICENSE.txt) is retained. |
| H23 radial district heating network | Adapted pipe topology and fixed-flow attenuation, transport delay and matched reference quantities. | [Energies 12(7), 1215](https://doi.org/10.3390/en12071215), CC BY 4.0. The heat transport registry is the study's adaptation of the benchmark. |
| Sioux Falls transportation network | Directed links, node and base OD tables, reference flows, and the study's OD-to-station mapping. | [TransportationNetworks](https://github.com/bstabler/TransportationNetworks/tree/d1639b4ef218c17928ba573e806ddf8ba5e7ae6d/SiouxFalls), after LeBlanc, Morlok and Pierskalla (1975). The upstream notice limits the data to academic research and requires source attribution. |
| 2022 NHTS | Calibration weekday timing and weighted distance summaries, with model-ready station/departure energy in the released episode bank. | [FHWA NextGen NHTS public-use 2022 CSV v2.1](https://nhts.ornl.gov/downloads). The study constructs charge cohorts from timing and energy. |
| Alibaba PAI GPU trace | Solver-ready offered and flexible compute work in the 195 TRAIN episodes, and TRAIN-derived normalization. | Weng et al., [NSDI 2022](https://www.usenix.org/conference/nsdi22/presentation/weng), [cluster-trace-gpu-v2020 at the recorded revision](https://github.com/alibaba/clusterdata/tree/0d0f3f1efdbf1add6a7bcc63676eafbd1eb11f71/cluster-trace-gpu-v2020). Obtain job/task archives from the source under its research terms. |
| NSRDB and WIND Toolkit | Separate 2018 and 2019 point meteorology tables and the derived renewable power in the TRAIN episodes. | NREL/NLR [NSRDB GOES CONUS PSM v4.0.0](https://developer.nlr.gov/docs/solar/nsrdb/nsrdb-GOES-conus-v4-0-0-download/) and [WTK-LED CONUS v2.0.0](https://developer.nlr.gov/docs/wind/wind-toolkit/wtk-conus-5min-v2-0-0-download/). Weather point 43.5446° N, 96.7311° W. Tables are at 15-minute UTC resolution. |
| Turbine curves | Normalized IEC-1/2/3 curves, with IEC-2 as the recorded nominal choice. | [NLR turbine-models](https://github.com/NatLabRockies/turbine-models/tree/e9e4ccc6a87f50c0c65d236154a2897e752c47c9) and its [license notice](../third_party/NLR-turbine-models-LICENSE.txt). |

The [upstream input index](upstream-inputs.csv) gives the recorded versions and
checksums for source retrieval and attribution. It lists the permitted source
coverage of the snapshot. Keep data attribution with any derived use.

## Episode bank

`processed/episodes/train/BANK.npz` preserves the frozen numerical arrays.
Companion `BANK.json` retains input identities, clocks, compute normalization,
feature scales and arrival/departure ledgers. Each episode has 28 physical
slots, plus one preceding released feature slot. `offered` and `flex` are in
GPU-equivalent hours. `wind` is in MW. EV cohort arrivals are in MWh and the
site baselines are in MW. The first feature of each episode is the completed
slot available before notice.

The four notice clocks are 00:00, 06:00, 12:00 and 18:00 UTC. The code uses only
fitting and calibration ordinals in the supplied TRAIN role file. The 2018
annual meteorological table also covers the original TUNE months. The 2019
table is the original meteorological CALIBRATION year. Sealed evaluation inputs
are outside this distribution.
