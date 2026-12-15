# When does stability predict generalization?

**Sulaiman Shahbain · UW CSE 493 S · Spring 2025**

A condensed reading guide based on my ten-page final report, *Understanding Algorithmic Stability & Generalization in Real Environments*. This was a review of five theoretical papers. The [modular arithmetic experiments](README.md) are a separate project.

## Start with one changed observation

Train twice, replacing one example in the second run. How much can the loss on a test point change? That question captures the intuition behind algorithmic stability. The part that matters in practice is choosing a replacement that makes sense for the data.

Consider a series of price ticks. Replacing one tick independently can create a sequence that the original process would almost never produce. Even a small change in the fitted model would tell us little about how it handles a new market regime.

## Five checks before using a bound

| Setting in the report | Question to ask | What to inspect |
| --- | --- | --- |
| Markovian samples | Does a changed observation affect later examples? | How quickly dependence decays relative to the sampling interval. |
| Unbounded loss | Can a few extreme observations dominate the average? | The moment or tail assumptions used to control large losses. |
| Nonconvergent optimization | Does the argument actually need a limiting solution? | Whether it applies to the iterate returned at the stopping time. |
| Adversarial training | Which loss is stable under replacement? | The gap between ordinary and worst-case performance as training proceeds. |
| Domain shift | Which relationships persist when the environment changes? | What is assumed invariant across the source and target distributions. |

## A worked example from the review

For Markov-chain SGD I reconstructed the proof to track where dependence enters the analysis. A useful way to read the argument is to separate two questions.

1. **What does the update do?** Compare two optimization paths after the input changes. Track how subsequent updates amplify or damp the difference.
2. **What does the sampler do?** Ask when later samples become sufficiently independent of the earlier state. A long sequence can still contain relatively little independent information.

A stability statement about the update rule alone cannot settle the second question. In a time-series evaluation I would pair a chronological holdout with a sensitivity check over several gaps between training and evaluation. That is a proposed diagnostic, separate from the theoretical results.

## Reading the result

My main takeaway was to write the data assumptions next to the rate. A familiar rate can conceal a dependence on mixing time, a loss-tail condition, or a restriction on the target environment. Those conditions tell me when a comparison between two learning algorithms is meaningful.
