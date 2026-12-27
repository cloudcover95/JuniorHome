# Google DeepMind robotics open-sourcing

Date: 2026-12-27. Source post: @gippp69 status 2136794493215002818.
Protocol: goldend-osai-omega/1. Rate 0.05. model_pull false.

## Claim

The post says DeepMind quietly open-sourced the entire robotics stack for $0: physics, humanoid models, datasets, and the Gemini Robotics SDK / brain.

## What is actually open

| Layer | Repo | License | Status |
|-------|------|---------|--------|
| Physics | google-deepmind/mujoco | Apache 2.0 (source since May 2022) | Open. ~19k stars. |
| Models | google-deepmind/mujoco_menagerie | Collection; per-model LICENSE | Open. Arms, dogs, humanoids. |
| Train / sim-to-real | google-deepmind/mujoco_playground | Apache 2.0 | Open. |
| GPU physics | google-deepmind/mujoco_warp | Public | Open. NVIDIA Warp. |
| Env authoring | google-deepmind/reaf-sim | Public | Open. |
| Dataset | google-deepmind/open_x_embodiment | Apache 2.0 | Open. Multi-lab real-robot trajectories. |
| RT-1 code | google-research/robotics_transformer | Apache 2.0 | Open. Checkpoints included. |
| RT-1-X | open_x_embodiment (JAX / TF) | Apache 2.0 | Open. Not Gemini. |
| Safety bench | google/asimov_agentic (HF) | Public dataset | Open. ASIMOV-Jailbreak. |
| Antigravity skills | GitHub (robotics plugins) | Apache 2.0 | Open skills. Not model weights. |

## What is not open

| Item | Status |
|------|--------|
| Gemini Robotics / 2 / 2.5 VLA weights | Partner / early-access. Not public weights. |
| Gemini Robotics On-Device weights | Not public. |
| Gemini Robotics ER 2 | Public preview via Gemini API / AI Studio. API, not weights. |
| Gemini 4 Argon / Hydrogen / Helium | Proprietary models. Helium used in Antigravity robotics plugins. |

Gemini Robotics 2.5 (2026-11-10): DeepMind reports 30–100% higher success than prior baseline, 20–30% faster, and 96% on a Mercedes-Benz kitting proof-of-concept with Apptronik Apollo 2. Rolling out to partners. No public weights or public action-model API announced as of this date.

## Correction

The physics engine, curated bodies, older RT-1 / RT-1-X checkpoints, and Open X-Embodiment are public. The current Gemini Robotics brain is not. The post conflates a multi-year open stack with a 2026 proprietary VLA.

## Relevance to JuniorCloud

Use the open physics and dataset layers for local envelopes. Do not pull Gemini Robotics weights. Trit scoring / filtering / compiling stays on the local I2_S path and the desktop tokens already in `ui/desktop.html`.
