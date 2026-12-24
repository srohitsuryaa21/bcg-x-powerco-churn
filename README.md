![PowerCo. Who gets a call? In a synthetic holdout, a 300-account list included 67 of 207 departures.](assets/cover.svg)

<img src="demo/logo.svg" width="76" height="76" alt="">

# PowerCo customer churn and retention

**[Try the live demo](https://srohitsuryaa21.github.io/bcg-x-powerco-churn/)**

[![Checks](https://github.com/srohitsuryaa21/bcg-x-powerco-churn/actions/workflows/checks.yml/badge.svg)](https://github.com/srohitsuryaa21/bcg-x-powerco-churn/actions/workflows/checks.yml) &nbsp; **Synthetic data only** &nbsp; / &nbsp; Random forest &nbsp; / &nbsp; Python 3.14

**A model can get 93.1% of these predictions right and still miss everyone who leaves.** Simply predict that every customer stays. For a team with limited time, a better question is how many future departures it can reach with the calls it can afford.

This is an independent, synthetic reimplementation of the **BCG X Data Science job simulation on Forage**. Every account, tariff and outcome comes from [a seeded Python generator](simulate.py). All results below describe that fictional population.

## Choose your call budget

The model ranks 3,000 held-out accounts. **207 leave** in the simulated next quarter. Open a scenario to see what the team gains and what it misses.

<details>
<summary><b>150 calls · Prioritise precision</b></summary>

**45 departures** and 105 stayers appear on the list. The team reaches 21.7% of departures. This list has the highest precision of the three, at 30.0%, but leaves 162 departures outside the campaign.

</details>

<details open>
<summary><b>300 calls · Reach about a third of departures</b></summary>

**67 departures** appear on the list, compared with 20.7 expected from random selection. That is **3.24× the expected yield**. The team also reaches 233 stayers and misses 140 departures. The next 150 calls after the first list add 22 departures.

</details>

<details>
<summary><b>600 calls · Reach just over half</b></summary>

**105 departures** and 495 stayers appear on the list. Doubling the budget from 300 to 600 adds 38 departures and 262 stayers. The extra calls reach a lower-risk group, so precision falls to 17.5%.

</details>

![Cumulative share of simulated departures reached as the contact budget increases. The risk ranking beats random selection at the three featured budgets.](assets/budget.svg)

**Try your own budget without installing packages.** The explorer reads [aggregate results for 100 budgets](results/synthetic.json). Replace 10 with any whole percentage from 1 to 100.

```sh
git clone https://github.com/srohitsuryaa21/bcg-x-powerco-churn.git
cd bcg-x-powerco-churn
python explore.py 10
```

## Does pricing help predict churn?

I deliberately made price shocks matter in the simulation, especially close to renewal. Can a forest recover that signal from monthly prices without seeing the hidden probabilities?

I trained two forests on the same five stratified folds, changing only the inputs. Average precision measures how effectively each ranking concentrates departures near the top.

| Training comparison | Predictors | Mean average precision |
|:--|--:|--:|
| Tenure, renewal, annual usage, complaints and dual-fuel status | 5 | 0.187 |
| Same inputs plus four tariff features | 9 | **0.230** |

The additional features improved average precision in all five folds. That result shows the model recovered a pattern built into the generator. It cannot establish whether real customers respond to prices.

<details>
<summary><b>Inspect the design and individual fold scores</b></summary>

| Fold | Without prices | With prices |
|--:|--:|--:|
| 1 | 0.174 | 0.259 |
| 2 | 0.179 | 0.204 |
| 3 | 0.199 | 0.214 |
| 4 | 0.164 | 0.213 |
| 5 | 0.218 | 0.260 |

1. [Generate](simulate.py) 12,000 fictitious accounts and 144,000 monthly observations. The odds of departure depend on complaints, contract timing, tenure, dual-fuel status, price movement and random noise.
2. **Engineer four tariff measures.** Compare December with January, find the largest positive monthly change, calculate volatility of monthly changes and average the final quarter's tariff. Reject repeated, incomplete or nonpositive prices.
3. [Train and evaluate](run.py) a 200-tree random forest with a minimum of 10 records per leaf. Hold back 25% of accounts. All five validation folds use only the 9,000 training accounts. Account IDs and simulated churn probabilities never enter the predictors.
4. **Rank once.** Use the full model on the held-out sample. Break score ties in seeded split order and read off the number of contacts for each budget. The scenarios illustrate trade-offs without selecting a threshold on the test labels.

</details>

## What accuracy hides

| Test policy | Accounts flagged | Departures found | Missed | Precision | Recall |
|:--|--:|--:|--:|--:|--:|
| Always predict stay | 0 | 0 | 207 | Undefined | 0.0% |
| Forest at the default cutoff | 5 | 3 | 204 | 60.0% | 1.4% |
| Highest-risk 10% | 300 | 67 | 140 | 22.3% | 32.4% |

The full forest achieved **0.743 ROC AUC** and **0.229 average precision** on held-out data. A random ranking has a prevalence reference of 0.069. The default threshold finds only three departures, making it a poor fit for a team able to call 300 accounts.

## Would a retention offer pay for itself?

The 67 departures represent people the team could reach. Their willingness to stay after an offer is unknown. I would randomly assign eligible high-risk customers to an offer or usual service, then compare retained contribution margin after contact costs and discounts. Include discounts paid to customers who would have stayed anyway.

## Reproduce the study

Use Python 3.14 in a virtual environment. Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux after creating it with `python -m venv .venv`.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python run.py
python explore.py 10 --report out/metrics.json
```

The full run writes only aggregates. Use `python run.py --quick` for a smaller smoke test with different results. [Tests](test_powerco.py) cover deterministic generation, monthly alignment, invalid tariffs, tie handling and the accounting of departures across budgets.

---

Built by [Rohit Suryaa Saravanan](https://github.com/srohitsuryaa21). All assumptions and results are illustrative. No customer records, BCG data files or course templates are distributed.
