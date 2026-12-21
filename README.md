# PixelQ

### Deep Q-learning from raw pixels on Atari Amidar: from a course baseline to a Rainbow-lite agent

**A PyTorch DQN agent for ALE Amidar, an honest analysis of why the first version barely learned, and a rebuilt agent with Double + Dueling networks, prioritized n-step replay and a standard evaluation protocol.**

[![CI](https://github.com/sinonlobo9/pixelq/actions/workflows/ci.yml/badge.svg)](https://github.com/sinonlobo9/pixelq/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## v1: what the original Colab run really shows

The first version (kept in [`notebooks/v1_original_colab_run.ipynb`](notebooks/v1_original_colab_run.ipynb), raw metrics in [`results/v1_colab/`](results/v1_colab/)) trained a Double DQN for 300 episodes, as the assignment required.

![v1 training](results/figures/v1_training.png)

| What I found | Why it matters |
|---|---|
| 300 episodes ≈ **190k agent steps**, while ε decayed over 300k–600k steps | ε was still **0.36–0.70** at the end, so the agent acted randomly in roughly half of its moves. The published DQN results used 50M agent steps. |
| Training and evaluation scores were **clipped rewards** (each point = 1) | They are not game scores and cannot be compared with published Amidar results |
| Two runs with **identical settings** averaged 4.26 and 5.80 | Seed-to-seed variation is as large as the differences between ablations, so the single-seed ablation rankings are not conclusive |
| The random baseline used a 1,000-step cap, the agent a 2,000-step cap | The comparison was not like-for-like |
| Replay held 10k transitions, each stored as two full frame stacks | About 8× more memory per transition than necessary |
| Episodes truncated at 2,000 steps were treated as terminal | Biases value targets at the cut-off |

The honest conclusion: v1 implements DQN correctly, but its budget was far too small for Amidar, and the experiment design could not separate the ablations from noise. The agent did learn something: the last 50 training episodes averaged 10–15 clipped points in three runs, against a random policy's ~1–2, and every ε-greedy learning curve was still rising when training stopped. (The Boltzmann run ignores ε; its curve is shown for completeness.)

## v2: what changed

| Component | v2 |
|---|---|
| Algorithm | Double DQN + **dueling** head + **prioritized replay** (α = 0.5, β annealed 0.4 → 1) + **3-step returns**: four of the six Rainbow components |
| Replay | **Frame-efficient buffer**: one 84×84 frame per step, stacks rebuilt from indices, so 500k transitions fit in about 3.5 GB. A test checks it returns exactly what a naive full-stack buffer would. |
| Preprocessing | Gymnasium `AtariPreprocessing`: frame skip 4 with max-pooling, up to 30 no-op starts, sticky actions (ALE v5), life loss as terminal for training only |
| Budget | 2M agent steps (8M frames), ε 1.0 → 0.01 over 250k steps |
| Evaluation | Full games, **raw game score**, ε = 0.05, separate seeds; best checkpoint chosen by evaluation |
| Engineering | Package with YAML configs, CLI, JSONL logs, **TensorBoard**, **resumable checkpoints** (model, target net, optimizer, RNG state, eval history) so a disconnected Colab session continues where it stopped, 20 tests (including real Amidar training and resume runs), CI |

### Baselines measured with the v2 protocol

| Policy | Raw game score (30 games) |
|---|---|
| Uniform random | 2.3 ± 3.4 |
| **Rainbow-lite, 2.0M steps** | **327.8 ± 76.8** |

Trained on a Colab GPU for 2,000,000 agent steps (8M frames), with resumable checkpoints so disconnects never lost progress. The final agent averages **327.8 points** over 30 full games with sticky actions, about 143× the random policy, compared with the v1 agent that was still mostly exploring after 190k steps. The v1-equivalent configuration has not been re-run at the same budget, so this improvement mixes the algorithm changes with the larger budget.

![Evaluation score during training](results/figures/rainbow_lite_eval.png)

Trained weights (`best.pt`) and a gameplay video of what the agent sees (84×84 grayscale frames) are attached to the [v1.0.0 release](../../releases).

For scale: the Nature DQN paper reported 739.5 on Amidar (random play: 5.8, human tester: 1,675.8) after 50M agent steps, under an easier protocol without sticky actions. Results under different protocols are not directly comparable (Machado et al., 2018).

## Quickstart

```bash
git clone https://github.com/sinonlobo9/pixelq.git
cd pixelq
pip install -e ".[dev]"          # ale-py ships the Atari ROMs

pytest -q                        # 20 tests, ~25 s on CPU
make smoke                       # 3k-step end-to-end run on CPU
make train                       # full run (GPU; several hours)
python -m pixelq.train --config configs/rainbow_lite.yaml --resume   # continue after a disconnect
tensorboard --logdir runs        # live curves
make eval                        # 30 full games + demo video
make random                      # random-policy baseline
make report-v1                   # regenerate the v1 analysis figure
```

## Project structure

```
src/pixelq/
  config.py        typed YAML config, ε schedule
  envs.py          training vs. evaluation wrappers
  networks.py      Nature CNN with optional dueling head
  replay.py        frame-efficient buffer, sum tree, prioritized n-step sampling
  agent.py         Double DQN update with importance weights
  train.py         training loop, periodic evaluation, best checkpoint
  evaluate.py      raw-score evaluation, random baseline, video
  report_v1.py     analysis of the original Colab runs
configs/           rainbow_lite, v1_dqn_equivalent, smoke
results/           v1 metrics + summary, random baseline, figures
docs/              original v1 write-ups (rubric answers and report)
```

## References

- Mnih et al., 2015. *Human-level control through deep reinforcement learning.* Nature.
- van Hasselt et al., 2016. *Deep Reinforcement Learning with Double Q-learning.*
- Wang et al., 2016. *Dueling Network Architectures for Deep Reinforcement Learning.*
- Schaul et al., 2016. *Prioritized Experience Replay.*
- Hessel et al., 2018. *Rainbow: Combining Improvements in Deep Reinforcement Learning.*
- Machado et al., 2018. *Revisiting the Arcade Learning Environment.*

## License

MIT — see [LICENSE](LICENSE). Atari ROMs are distributed by the ALE project under their own terms.
