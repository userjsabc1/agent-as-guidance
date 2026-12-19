# Baselines

Each adapter wraps one released generator and exposes `denoise_step(x, step) -> x_next` on numpy
arrays, plus the `layout` string describing the state. Upstream repos are cloned into `third_party/`
(git-ignored). Facts below were checked against the upstream repos/papers on 2026-12-19; "unverified"
means not found there.

| | HOIDiNi (arXiv 2506.15625) | CHOIS | InterGen | LINGO |
| --- | --- | --- | --- | --- |
| Task / data | human-object / GRAB (also OMOMO) | human-object / OMOMO | human-human / InterHuman | human-scene / LINGO |
| Repo | hoidini/HOIDiNi | lijiaman/chois_release | tr3e/InterGen | mileret/lingo-release |
| Sampler | DDIM, 8 steps (GRAB), 14 (OMOMO) | DDPM, 1000 steps, no few-step path | DDIM-50 (respacing configurable) | DDPM, 100 steps |
| Prediction | x0 | x0 | x0 | noise |
| Stages | 2-phase noise optimisation (DNO, 200–350 opt steps each, backprop through the chain); `1b_inference_only.yaml` samples without DNO | single model; reconstruction guidance in last 10 steps; sliding windows | single stage | autoregressive 16-frame windows + scheduler net + joints→SMPL-X net |
| State per frame | SMPL-X pose feats + object 6DoF + contact pairs (dim unverified); 15 prefix + 100 frames @ 20 fps | 220 (object 12 + human 204 + 4); 120-frame window | 262 × 2 persons; ≤300 frames | 28 joints × 3 = 84 |
| Checkpoint | 781 MB | 101 MB | 2.5 GB (+1.4 GB evaluator) | in `lingo_utils.zip` (3.0 GB bundle) |
| Data on disk | ~13 GB, one HF download (`Roey/hoidini`), ungated, body models included | 8 GB Drive + ~32 GB BPS features built on first run; SMPL-X licence-gated | 2.3 GB processed, Drive, no body models needed | 1.8 GB + scene meshes, Drive |
| Test set / official eval | 115 seqs, 1 generation each | subjects 16–17 (count unverified), 1 generation each, `replication_times=1` | 1,177 test lines; 20 replications + MModality ≈ 82k motions per full run | no eval code released; paper: 100 + 100 start/end pairs, rest unverified |
| Env pin | py3.11, torch 2.5.1+cu121, pytorch3d 0.7.8 | py3.8, torch 1.11+cu113, pytorch3d | py3.8, torch 1.13.1+cu117 | torch 1.13.1+cu117, Blender 3.6 for inputs |

Inference VRAM is not stated by any of the four repos.

## Fit with the method

- **InterGen** fits as is: single stage, DDIM-50, x0-prediction.
- **CHOIS**: 1000 agent calls per motion is not runnable; either intervene only in a late window or replace it.
- **HOIDiNi**: few steps, but its released quality comes from the two-phase DNO optimisation, which is not
  plain one-pass sampling. The comparison point has to be decided: no-DNO sampling vs. agent, or agent vs. DNO.
- **LINGO**: 100 steps × every 16-frame window, noise-prediction, and no official evaluator to run.
- For the x0-prediction models the adapter can hand the agent the predicted clean motion x̂0 at each step
  instead of the noisy x_t, which is readable from the first step on.

Other single-stage DDIM-50 generators with public weights (both human-human, InterHuman):
AIGC-Explorer/TIMotion (CVPR 2025), AliManjotho/coshmdm-code. No verified 2025–2026 human-scene candidate.
