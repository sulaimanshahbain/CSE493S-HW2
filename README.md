# Learning modular arithmetic with a small GPT

[Model](model.py) · [Training](train_mod_task.py) · [Experiment logs](logs/) · [Research note on algorithmic stability](STABILITY.md)

When a transformer learns modular division, does changing the learning rate affect **when it generalizes** or **how well it finishes**?

## Learning rate experiment

I trained a one-layer model on division modulo 97 for 6,000 steps with batch size 64 and seed 0. Increasing the AdamW learning rate from 0.0002 to 0.001 moved the 90% validation threshold forward by roughly 2,000 steps. Both runs ended near 96% accuracy.

This is a single paired comparison. Repeating it across seeds would help separate an optimizer effect from variation in initialization.

| Baseline accuracy | Baseline loss |
| --- | --- |
| ![Accuracy over training](grok_plots/grok_acc.png) | ![Loss over training](grok_plots/grok_loss.png) |

[See the higher-rate run](ablation_results/)

## Three-seed evaluation

The original training summary below is separate from the division experiment. The mean test accuracy across the three recorded runs was 98.97%.

| seed | final step | train loss | val acc | test acc  |
| ---- | ---------- | ---------- | ------- | --------- |
| 0    | 6 000      | **0.0441** | 0.994   | **0.992** |
| 1    | 6 000      | **0.0600** | 0.991   | **0.989** |
| 2    | 6 000      | **0.0531** | 0.990   | **0.988** |

## Reproduce the comparison

Run from the project root in a Python environment with PyTorch and the imports used by the training scripts. Save each run's outputs separately before starting the next run.

~~~bash
python generate_mod_data.py --op div --p 97
python train_mod_task.py --op div --p 97 --layers 1 --seed 0 --steps 6000 --eval_every 1000 --lr 0.0002
python train_mod_task.py --op div --p 97 --layers 1 --seed 0 --steps 6000 --eval_every 1000 --lr 0.001
~~~

For addition and subtraction, the original experiments used moduli 97 and 113, one or two layers, and seeds 0 through 2. See [data](data/), [checkpoints](ckpts/) and [the original write-up](Advanced_ML_HW_2.pdf).

### Inference smoke test

~~~bash
python inference.py --ckpt ckpts/memorize.pt --prompt "I love " --tokens 16
~~~

The memorization checkpoint should produce “I love machine learning”. [Training log](logs/memorize.log)

---

University of Washington · CSE 493 S · Advanced Machine Learning. Results are from the original coursework runs.
