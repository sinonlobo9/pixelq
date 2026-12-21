
# Amidar DQN — Answers

## Baseline Performance
Episodes: 300; Avg return: 6.01 (σ=8.84); Best: 72.00
Avg steps/ep: 605.3; Final ε: 0.4250
α(lr)=0.00025, γ=0.99

## Environment Analysis
Observations: Box(0, 255, (210, 160, 3), uint8) preprocessed to grayscale 84×84 with 4-frame stack.
Actions: Discrete(10). Q-table size: ~infeasible (|S|≈256^(210*160*3), |A|=10) → use CNN function approximation.

## Reward Structure
Native game score each step (grid traversal/boxes/chickens positive; death ends episode).

## Bellman Params
Baseline α=0.00025, γ=0.99; also tried α=1e-4, γ=0.95 (see ablation JSON).

## Policy Exploration
Baseline ε-greedy; also tried Boltzmann (τ=0.7) — see metrics_boltz.json.

## Exploration Parameters
Baseline ε: 1.0→0.05 over 3e5 steps; also tried 1.0→0.01 over 6e5.
ε at max_steps (2000): 0.9967

## Performance Metrics
Average steps/episode: 605.3

## Q-Learning Classification
Value-based: learn Q(s,a) and act greedily (or ε-greedily) w.r.t. values.

## Q-Learning vs. LLM Agents
DQN optimizes discounted return via Bellman backups from interactive rewards;
LLM agents mostly plan via language/tool calls with sparse feedback (RLHF/RLAIF).

## Bellman Expected Lifetime Value
E[Σ γ^t r_t] from (s,a) — discounted sum of future rewards; estimated by bootstrapping.

## RL for LLM Agents
Use value estimates over (state, tool) pairs, exploration, and credit assignment for tool-use.

## Planning: RL vs LLM
RL: model-based rollouts/value iteration over MDP; LLM: chain/tree-of-thought and tool planning without explicit transition models.

## Algorithm (DQN)
Q ← Q + α[r + γ max_a' Q_t(s',a') − Q(s,a)]; Huber loss; target net periodic update.

## Integration with LLM Agents
LLM as planner/controller; DQN as low-level skill; or LLM world-model + DQN controller.

## Code Attribution & License
This notebook code is mine; released under MIT License. Cite DQN (Mnih et al., 2015).
