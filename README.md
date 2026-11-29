# rcc

PyTorch implementation of **Representation Classification Chains** from *Factorization Regret mediates compositional generalization in latent space* ([arXiv:2603.27134](https://arxiv.org/abs/2603.27134)).

<img src="docs/images/architecture.png" width="100%">

***Left:** variables' key and query embeddings, contracted into interactions
`Ẑ`. **Centre:** Classifier infers realizations from observations and `Ẑ`, Generator predicts observations back from them. Reward trains the classifier,
self-supervision trains the generator & embeddings. Dashed arrows carry no gradient. **Right:** with
embeddings learned, a controller can be trained to maximize preferred observations.*

## Install

```bash
pip install git+https://github.com/johnschwarcz/rcc
```

Requires Python 3.10+ and PyTorch 2.4.1+.

## Quick start

```python
import torch
from rcc import RCC, RCCConfig

n_vars = 50
n_contexts = 2
n_realizations = 10
n_observations = 5
n_episodes = 100
n_steps = 30

observations = torch.rand(n_episodes, n_steps, n_observations).round()   # random observations
ctx_inds = torch.randint(0, n_vars, (n_episodes, n_contexts))            # which variables are active

cfg = RCCConfig(n_vars, n_contexts, n_realizations, n_observations, hidden_dim=32)
chain = RCC(cfg)

belief, interaction = chain(observations, ctx_inds)
belief.shape        # (100, 30, 2, 10) — episodes, steps, variables, realizations
```

`belief[e, t, c, r]` is how strongly the chain believes, in episode `e`, after `t` observations, that active variable `c` has realization `r`.

## The four stages

| Stage | Module | Reads | Produces |
| --- | --- | --- | --- |
| 1. Representation | `InteractionEncoder` | `ctx_inds` | interactions per channel |
| 2. Classification | `BeliefClassifier` | observations, interactions | beliefs over each active variable |
| 3. Generation | `ObservationGenerator` | realizations, interactions | predicted observation rates |
| 4. Control | `Controller` | interactions | a distribution over joint realizations |

Parameter groups are split by:

```python
estimation = torch.optim.Adam(chain.estimation_parameters(), lr=1e-3)  # InteractionEncoder and ObservationGenerator 
inference  = torch.optim.Adam(chain.inference_parameters(),  lr=1e-3)  # BeliefClassifier
control    = torch.optim.Adam(chain.control_parameters(),    lr=1e-3)  # Controller
```

InteractionEncoder holds *one key and query embedding per variable per channel*. Each pair of active
variables interact through the dot product of their keys with the other's query,
contributing a total of two interactions per channel.
Embeddings are trained to represent the world — not to make classification easier. 
The goal of `BeliefClassifier` is to provide useful classifications for learning to represent the world.

`ObservationGenerator` is a fixed version of the paper's Generator: each of its input streams is layer-normed, a skip runs past its hidden layer, and its interaction weights start along the directions its readout reads; `InteractionEncoder`'s learned key/query projections start orthogonal to match.
`legacy_generator=True` rebuilds the paper's original, which is also what a checkpoint saved before the flag existed (rcc 0.1.0) loads as.

## Configuration

| Field | Default | Meaning |
| --- | --- | --- |
| `n_vars` | `500` | Size of the latent variable pool. |
| `n_contexts` | `2` | Number of simultaneously active latent variables. |
| `n_realizations` | `10` | Number of discrete values each active variable can take. |
| `n_observations` | `5` | Number of binary observation channels. |
| `embedding_dim` | `30` | Dimensionality of the key/query embeddings that are contracted into interactions. |
| `hidden_dim` | `1000` | Width of every hidden layer. |
| `learn_embeddings` | `True` | Whether embeddings are learned. `False` requires you to supply them. |
| `legacy_generator` | `False` | Rebuild stage 3, and the init of stage 1's key/query projections, as the paper originally had them. `False` is the fixed Generator. |
| `seed` | `None` | Seed for initialization and sampling. |
| `device` | `None` | `None` stays on the cpu, `'auto'` takes cuda when it is available, or provide explicitly, e.g. `'cuda:0'`. |
| `classifier_lr` | `0.001` | Adam learning rate for the inference objective. |
| `generator_lr` | `None` | Adam learning rate for the estimation objective. `None` follows `classifier_lr`. |
| `control_lr` | `0.003` | Adam learning rate for the control objective. |
| `classifier_entropy_bonus` | `0.1` | `reward_loss`'s entropy bonus. |
| `controller_entropy_bonus` | `0.05` | `controller_loss`'s entropy bonus. |
| `micro_batch` | `None` | Split each batch into slices of this many episodes, accumulating their gradients: exactly the whole batch's for stage 2, approximately for stages 1 and 3 (closer with larger slices). A seeded run also samples in a different order. |

`RCC(cfg)` reads the architecture and places itself on `device`, and `Trainer(chain)` reads the rest off `chain.cfg`. 
Derived properties: `n_interactions`, `realization_shape`, `n_joint_realizations`, `classifier_input_dim`, `estimation_lr`.

## Objectives

| Function | Trains |
| --- | --- |
| `supervised_loss(belief, target)` | stage 2 (when the true target is available)|
| `reward_loss(goal_belief, selection, correct)` | stage 2 (when only reward is available)|
| `prediction_loss(predicted_rates, observed_rates)` | stages 1, 3 | 
| `embedding_norm_penalty(keys, queries)` | stage 1 |
| `controller_loss(value, predicted_value, log_prob, entropy)` | stage 4 |

## Example classifier training step

To *run* a chain you need a task to provide **observations**, **ctx_inds**, **teaching signal**.
[coggrid](https://github.com/johnschwarcz/coggrid) can be installed with `pip install coggrid`.

```python
import torch
from coggrid import CogGridConfig, World, run_observers
from rcc import RCC, RCCConfig, supervised_loss

world = World(CogGridConfig(n_vars=50, n_contexts=2, n_realizations=4,  n_observations=3, embedding_dim=30, n_steps=20))
batch = world.sample_episodes(128, split="train")

# coggrid works in numpy, rcc in torch. run_observers gives the ideal observer's belief.
observations = torch.as_tensor(batch.observations, dtype=torch.float32)
ctx_inds = torch.as_tensor(batch.ctx_inds, dtype=torch.long)
target_belief = torch.as_tensor(run_observers(batch)["joint"].belief, dtype=torch.float32)

chain = RCC(RCCConfig(n_vars=50, n_contexts=2, n_realizations=4, n_observations=3, hidden_dim=32))
optimizer = torch.optim.Adam(chain.inference_parameters(), lr=1e-3)
belief, interaction = chain(observations, ctx_inds)
loss = supervised_loss(belief, target_belief)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

*The figures from here on were drawn by [`docs/make_assets.py`](docs/make_assets.py) with the paper's original Generator (what `legacy_generator=True` rebuilds), before 0.2.0 made the fixed Generator the default. Rerunning it regenerates them with the fixed one: `python docs/make_assets.py`, a large run of 50,000 iterations of 20,000-episode batches.*

<img src="docs/images/belief_accumulation.png" width="100%">

<img src="docs/images/belief_average.png" width="100%">

## Stage 4

The controller never sees an observation. It reads the interactions and picks a joint realization to put the world into.

```python
from rcc import controller_loss, intrinsic_value

preferences = torch.rand(chain.cfg.n_observations).round()  # 1 for each channel it wants on
optimizer = torch.optim.Adam(chain.control_parameters(), lr=1e-3)

policy, predicted_value = chain.controller(interaction.score)
actions, log_prob, entropy = chain.controller.act(policy)
# The generator's rates for the chosen realizations, held with full confidence. Detached:
# they are the reward here, so the update below trains the controller and nothing else.
predicted_observations = chain.generator(actions, torch.ones(actions.shape), interaction.score).detach()
value = intrinsic_value(predicted_observations, preferences)
loss = controller_loss(value, predicted_value, log_prob, entropy)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

`intrinsic_value` scores a set of predicted observation against preferences.

<img src="docs/images/policy.png" width="85%">

## Example learning curves for Classifier and Generator

<img src="docs/images/losses.png" width="100%">

## Citation

```bibtex
@article{schwarcz2026factorization,
  title  = {Factorization Regret mediates compositional generalization in latent space},
  author = {Schwarcz, John},
  year   = {2026},
  eprint = {2603.27134},
  archivePrefix = {arXiv}
}
```

## License

MIT — see [LICENSE](LICENSE).
