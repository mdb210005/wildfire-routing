# Trustworthy Multimodal AI for Disaster Response

**Michelle Bryarly and Anna Bartlett** · Group 5  
SYSM 6V80 · Trustworthy AI for Autonomous Systems · The University of Texas at Dallas

Our project combines three trustworthy AI concepts: multimodal foundation models, planning under uncertainty, and conformal prediction.

We use images from the CrisisMMD dataset in our evidence packets and simulate a wildfire spreading across a network of 76 roads. The simulation assigns each road one of four hazard levels. We compare three architectures to see whether separating evidence interpretation from route planning, inferring conditions on nearby roads, and penalizing roads without direct observations help us select safer routes. We measure safety by the time spent on roads at hazard level 4 (H4), the highest hazard level.

## How the three architectures work

We give all three architectures the same evidence for each scenario.

1. **Architecture 1 (A1) — Direct routing.** We give GPT-6.1 the directed road network and an evidence packet and ask it to select a route.
2. **Architecture 2 (A2) — Separate perception and planning.** The model organizes the evidence into a structured representation of road conditions. A constrained graph planner uses those estimates to select a route.
3. **Architecture 3 (A3) — Planning under uncertainty.** We use the same structured representation as A2. A3 infers road conditions from nearby observations and uses a weighted planner that penalizes roads without direct observations.

## How to get started

Run the commands from the repository root, which contains `code/`, `data/`, `requirements.txt`, and `reproduce.py`.

### Reproduce our report results

The repository includes simulation ground truth and saved model responses in `data/fire_seed_outputs.zip`. You can rerun the evaluations without extracting the archive, downloading CrisisMMD, or calling the model API.

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

The script runs all four evaluations and checks the results against our report. To run it again, move or rename the existing `results/` folder first. If you extracted `fire_seed_outputs/` into the repository root or `data/`, move that folder outside the repository.

### Run the evaluations individually (optional)

After installing the requirements, you can run the following commands instead of `python reproduce.py`. These commands skip the final automated checks.

```bash
python code/run.py evaluation/eval_heldout.py
python code/run.py evaluation/ablation/evaluate_spatial_penalty_factorial.py
python code/run.py evaluation/bootstrap_heldout_results.py
python code/run.py evaluation/diagnostics/retest_original_road_conformal_API.py
```

The held-out evaluator writes `heldout_routes.csv` and
`heldout_road_hazard_data.csv` to `results/final/`. The road-level CSV
contains the 1,620 individual hazard and confidence records.
The factorial evaluation writes its results to `results/ablations/`.


## Expected results

We evaluated nine evidence configurations for each of 30 held-out fires, for a total of 270 scenarios. The table shows the average time each planner spent on H4 roads.

| Planner | Mean Hazard Level 4 Exposure (min) |
|---|---:|
| Shortest Time | 7.07 |
| Architecture 1 | 6.42 |
| Architecture 2 | 6.12 |
| Architecture 3 without penalty | 6.33 |
| Architecture 3 with penalty | 5.53 |

At the 90% target, the conformal upper bound covered all nine configurations for 28 of the 30 held-out fires (93.3%).

## Download CrisisMMD to rebuild the model inputs (optional)

You only need CrisisMMD if you want to rebuild the image evidence packets and model inputs. Download and extract the labeled images and tweets archive
from the [official CrisisMMD download page](https://crisisnlp.qcri.org/crisismmd).

Place the extracted dataset in `crisisMMD/` at the repository root
or in `data/crisisMMD/`. Keep the original image filenames and
subdirectories.

Install the additional dependencies:

```bash
python -m pip install -r requirements-regeneration.txt
```

For example, to regenerate the simulation, evidence packets, and
model inputs for fire F170 in a separate clean checkout, run:

```bash
python code/run.py data_prep/run_fire_seeds_API.py 170
python code/run.py data_prep/prepare_ai_materials_API.py 170
```

Generating new model responses requires an OpenAI API key set as
`OPENAI_API_KEY` and may incur API usage costs.
