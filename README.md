# HW2 – Advanced Machine Learning

#### Part 1.5 – Sanity Check  
Command to test: python inference.py --ckpt ckpts/memorize.pt --prompt "I love " --tokens 16
Expected: I love machine learning
Training log: logs/memorize.log

#### Part 2.1 – Data Generation
Generated mod task data with: python generate_mod_data.py --op [add|sub|div] --p [97|113]
Output in data/, e.g. data/add_p97/train.txt, etc.

#### Part 2.2 – Training
Trained each model with: python train_mod_task.py --op [add|sub] --p [97|113] --layers [1|2] --seed [0|1|2]
Checkpoints in ckpts/
Logs in logs/
Metrics:
Averages +- stdev
train loss -> 0.052 +- 0.007
test acc  -> 0.990 +- 0.002
| seed | final step | train loss | val acc | test acc  |
| ---- | ---------- | ---------- | ------- | --------- |
| 0    | 6 000      | **0.0441** | 0.994   | **0.992** |
| 1    | 6 000      | **0.0600** | 0.991   | **0.989** |
| 2    | 6 000      | **0.0531** | 0.990   | **0.988** |

#### Part 2.3 – Grokking
Trained on the div task with: python train_mod_task.py --op div --p 97 --layers 1 --seed 0 --steps 6000
Used 6k steps due to time and compute
Plots found in /grok_plots

#### Part 2.4 – Ablation
Trained on: python train_mod_task.py --op div --p 97 --layers 1 --seed 0 \--steps 6000 --eval_every 1000 --lr 1e-3 
Plots found in /ablation_results

My motivation:
In the given grokking paper the writers note that a larger
learning rate (w/ AdamW) often speeds up the sudden gen. jump.
I wanted to test that on the div p=97 task.
The default set beforehand was in train_mod_task.py is 2 ×10⁻⁴

Changed that to 1× 10⁻³

Everything else (batch size 64, 1 layer,seed 0, 6k steps) stays unchanged.

Influence: With lr being 1e-3 validation acc reached 90% about 2 thousand steps earlier than the default run with 6 thousand steps. Both have the same about 96% final accuracy, which confirms faster convergence w/o affecting final performance.
