<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.png">
  <img alt="SNN Backdoor Benchmark" src="docs/assets/logo.png" width="560">
</picture>

**A reproducible benchmark for backdoor attacks and defenses on spiking neural networks with neuromorphic data.**

[![CI](https://github.com/GorkaAbad/SNN-Backdoor-Benchmark/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/GorkaAbad/SNN-Backdoor-Benchmark/actions/workflows/ci.yml)
[![Leaderboard](https://img.shields.io/badge/leaderboard-online-3559c7)](https://gorkaabad.github.io/SNN-Backdoor-Benchmark/)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20models-sbb--zoo-f5b800)](https://huggingface.co/sbb-zoo/checkpoints)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab)
![Status](https://img.shields.io/badge/status-stable-1f7a4d)
[![License: MIT](https://img.shields.io/badge/license-MIT-1f7a4d)](LICENSE)

[**Leaderboard**](https://gorkaabad.github.io/SNN-Backdoor-Benchmark/) ·
[**Quick start**](#quick-start) ·
[**Methods**](#methods) ·
[**Documentation**](#documentation) ·
[**Contributing**](docs/contributing.md)

</div>

---

Backdoor results on spiking neural networks are hard to compare, because each paper brings its own
training loop, data pipeline, network and SNN version of the defenses. **sbb** runs every attack
against every defense in one harness, under explicit threat models, and publishes each number with
its provenance and its verification status.

The [leaderboard](https://gorkaabad.github.io/SNN-Backdoor-Benchmark/) shows the attack and defense
matrix for any metric, the card of every method, Pareto fronts of the defenses, and exports all of
it as CSV. sbb 3.0.0 with benchmark 1.1.0 is the final release
([notes](docs/releases/3.0.0.md)).

## Quick start

sbb needs Python 3.11 and [uv](https://docs.astral.sh/uv/). It runs on CPUs and NVIDIA GPUs.

```bash
git clone https://github.com/GorkaAbad/SNN-Backdoor-Benchmark
cd SNN-Backdoor-Benchmark
uv sync
uv run sbb run benchmarks/smoke.yaml --site sites/examples/local-cpu.yaml   # seconds, synthetic data
uv run sbb plan benchmarks/v1.1.yaml                                       # every cell, N/A reasons
```

Run the lite track (N-MNIST, on a CPU) and build a leaderboard of your own results:

```bash
uv run sbb run benchmarks/v1.1.yaml --track lite --site sites/examples/local-cpu.yaml --out runs
uv run sbb site build --results runs --out _site
python -m http.server -d _site 8000
```

A run resumes where it stopped, since cells that already have a result are skipped. The models of
every published result are on the Hub ([sbb-zoo/checkpoints](https://huggingface.co/sbb-zoo/checkpoints)),
and `uv run sbb zoo pull 1.1.0` copies them into your cache, so defenses rerun on exactly those
models. [docs/sites.md](docs/sites.md) covers GPUs, Slurm clusters and the container image.

## Benchmark

Each cell is one attack against one defense on one dataset and seed, played as a security game in
which the attack and the defense see only what their threat model grants
([threat model](docs/threat-model.md)). Each cell reports clean accuracy, attack success rate,
robust accuracy, detection AUROC, spike rates and synaptic operations, over three seeds.

| Track | Datasets and networks | Hardware | Verification |
|---|---|---|---|
| lite | [N-MNIST](https://www.garrickorchard.com/datasets/n-mnist), `tiny_lif_cnn` | CPU | rerun on GitHub runners after merge |
| full | [DVS128 Gesture](https://research.ibm.com/interactive/dvsgesture/), [CIFAR10-DVS](https://figshare.com/articles/dataset/CIFAR10-DVS_New/4724671), the papers' networks | GPU | self-reported, spot checks by others ([verifying](docs/verifying.md)) |
| clean-label | all three datasets, SIG and Narcissus | GPU | as full |

## Methods

Each method is a plugin with a YAML card that declares its threat model. The leaderboard shows
every card with its paper, official code and SNN adaptation.

| Attack | Paper | Threat model |
|---|---|---|
| SIG\* (`sig`) | [Barni et al., ICIP 2019](https://arxiv.org/abs/1902.11237) | clean-label |
| TaCT\* (`tact`) | [Tang et al., USENIX Security 2021](https://arxiv.org/abs/1908.00686) | adaptive, against STRIP |
| Narcissus\* (`narcissus`) | [Zeng et al., CCS 2023](https://arxiv.org/abs/2204.05255) | clean-label |
| Adap-Blend\*, Adap-Patch\* (`adap_blend`, `adap_patch`) | [Qi et al., ICLR 2023](https://arxiv.org/abs/2205.13613) | adaptive, against activation clustering |
| Sneaky Spikes static, moving, smart (`sneaky_*`) | [Abad et al., NDSS 2024](https://arxiv.org/abs/2302.06279) | data poisoning |
| Sneaky Spikes dynamic (`sneaky_dynamic`) | [Abad et al., NDSS 2024](https://arxiv.org/abs/2302.06279) | training control |
| Static patch on raw events (`static_patch`) | variant of Sneaky Spikes | data poisoning |
| Flashy Backdoor (`flashy`) | [Riaño et al., 2024](https://arxiv.org/abs/2411.03022) | data poisoning |
| T-Backdoor rate, latency, jitter (`tbackdoor_*`) | [Miah et al., 2026](https://arxiv.org/abs/2609.30119) | data poisoning |
| Fine-tuning injection (`finetune_injection`) | baseline | supply chain |

\* An ANN attack ported to SNNs and event data. Published SNN attacks have a replication record
against their paper ([records](replications/)). Narcissus's noise alone reaches some attack success
rate, and on CIFAR10-DVS as much as the poisoned victims, so its card reports a control run without
poisoned samples.

| Defense | Paper | Stage |
|---|---|---|
| Fine-pruning (`fine_pruning`) | [Liu et al., RAID 2018](https://arxiv.org/abs/1805.12185) | post-training |
| Spectral signatures (`spectral_signatures`) | [Tran et al., NeurIPS 2018](https://arxiv.org/abs/1811.00636) | pre-training |
| Activation clustering (`activation_clustering`) | [Chen et al., 2018](https://arxiv.org/abs/1811.03728) | pre-training |
| STRIP, STRIP per time step (`strip`, `strip_per_step`) | [Gao et al., ACSAC 2019](https://arxiv.org/abs/1902.06531) | inference |
| NAD (`nad`) | [Li et al., ICLR 2021](https://arxiv.org/abs/2101.05930) | post-training |
| ABL (`abl`) | [Li et al., NeurIPS 2021](https://arxiv.org/abs/2110.11571) | in-training |
| ANP (`anp`) | [Wu and Wang, NeurIPS 2021](https://arxiv.org/abs/2110.14430) | post-training |
| CLP (`clp`) | [Zheng et al., ECCV 2022](https://arxiv.org/abs/2208.03111) | post-training |
| TMPBD, NDSBM (`tmpbd`, `ndsbm`) | [Li et al., 2025](https://arxiv.org/abs/2510.06629) | model detection, post-training |
| Fine-tuning, fewer time steps, threshold recalibration | baselines (`fine_tuning`, `fewer_steps`, `threshold_recalibration`) | post-training |

## Contributing

A new attack or defense is one Python file, one YAML card and one import line, with no change to
the core. The contract tests cover it automatically.

```bash
uv run sbb test --plugin <name>                                      # contract tests, synthetic data
uv run sbb run benchmarks/v1.1.yaml --attack <name> --site <profile>
uv run sbb bundle --plugin <name>                                    # manifest of your results
```

Then open a pull request. [docs/contributing.md](docs/contributing.md) walks through it, and
[docs/porting.md](docs/porting.md) covers porting a published method. Anyone can verify a published
cell with `sbb reproduce`.

## Documentation

| Document | Covers |
|---|---|
| [contributing.md](docs/contributing.md) | adding and running a method, pull requests |
| [verifying.md](docs/verifying.md) | statuses, tolerance, spot checks, submitting records |
| [threat-model.md](docs/threat-model.md) | the security game, attacker and defender views, metrics |
| [porting.md](docs/porting.md) | porting a published method, replication records |
| [sites.md](docs/sites.md) | workstations, Slurm clusters, Docker and Apptainer, the model zoo |
| [measurements.md](docs/measurements.md) | runtimes and determinism |
| [PLAN.md](docs/PLAN.md) | design and interfaces |
| [releases/](docs/releases/) | release notes |

## Citing

Please cite the papers of the methods you evaluate (linked above and in each card) and the
benchmark. GitHub's "Cite this repository" and the Zenodo DOI of each release come from
[CITATION.cff](CITATION.cff).

```bibtex
@misc{sbb2026,
  title        = {{SNN Backdoor Benchmark}: A Reproducible Benchmark for Backdoor Attacks and
                  Defenses on Spiking Neural Networks},
  author       = {Gorka Abad},
  year         = {2026},
  howpublished = {\url{https://github.com/GorkaAbad/SNN-Backdoor-Benchmark}}
}
```

## License

sbb is released under the [MIT License](LICENSE). Datasets keep their own licenses, and ported
methods state the license of their official code in their cards. sbb builds on
[SpikingJelly](https://github.com/fangwei123456/spikingjelly) and the official code of every ported
method, and its metrics follow [BackdoorBench](https://github.com/SCLBD/BackdoorBench) where they
apply to SNNs.
