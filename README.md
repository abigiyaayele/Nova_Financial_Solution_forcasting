# Does financial news improve stock forecasts?

Nova Financial Solutions wants to use news to forecast stocks. This project tests that idea on 60 US-listed stocks, 110,557 headlines and ten years of daily prices, from 2010 to June 2020.

**Short answer:** news helps a little with *how much* a stock will move next week, and not at all with *which way* it will move tomorrow.

| Question | Result on 2015 to June 2020, which the models never saw |
| --- | --- |
| Does news improve a next-week volatility forecast? | Yes, slightly. The error falls 1.1% (95% range 0.7% to 1.5%). |
| Which part of the news helps? | The number of articles. Headline tone adds nothing measurable. |
| Does headline tone predict the next day's tradable return? | No. The rank correlation is -0.003 (95% range -0.017 to 0.011). |
| Can the return forecasts be traded? | No. Every rule loses money after a cost of 0.05% per trade. |
| Is the volatility forecast useful? | Yes. Its error is 27% below repeating last week's volatility. |

![Error of the volatility forecasts](reports/figures/volatility_models.png)

## Who this is for

| User | Decision it supports |
| --- | --- |
| Risk manager | How large a daily loss to plan for in each stock |
| Portfolio manager | How to size positions when volatility is about to change |
| Research lead | Whether paying for a news feed is worth it, and for what |

The project counts as a success if each comparison is fair and repeatable, whichever way it turns out. The measures are QLIKE (a standard error measure for volatility), rank correlation for returns, and how often losses pass their limit.

## How it works

```mermaid
flowchart LR
    A[News archive<br>1.4M headlines] --> C[Clean and validate]
    B[Daily prices] --> C
    C --> D[Score tone<br>FinBERT, VADER]
    D --> E[Features known<br>before each open]
    E --> F[Yearly tests<br>against baselines]
    F --> G[Report and figures]
    F --> H[Saved model]
    H --> I[Command line<br>and dashboard]
```

## Run it

You need Python 3.12 or newer, `make`, about 2 GB of disk space and an internet connection.

```bash
make setup       # create .venv and install everything
make pipeline    # download the data, score the headlines, run every test
make forecast    # print forecasts from the saved model
make dashboard   # open the dashboard
make test        # run the automated tests, no download needed
make lint
```

The first `make pipeline` takes about 20 minutes on four CPU cores, mostly for scoring 51,000 headlines. The scores are saved, so an interrupted run picks up where it stopped. `make analyse` repeats everything after the data step in about a minute.

Example:

```console
$ .venv/bin/nova forecast AA MRK
                   volatility_pct  loss_limit_1%  loss_limit_5%
session    ticker
2020-06-12 AA               94.28         -18.32         -10.71
           MRK              28.47          -5.93          -3.36
```

For Merck, the model expects trading-hours volatility at a yearly rate of 28% over the next week. A one-day fall of more than 3.4% should happen about one day in 20.

![Dashboard](reports/figures/dashboard.png)

## The data

Both files come from [FNSPID](https://huggingface.co/datasets/Zihan1004/FNSPID) (Dong, Fan and Peng, 2024), pinned to one version. The pipeline downloads only the parts it needs. The licence is CC BY-NC 4.0, for non-commercial use, so the data is not stored here.

The first 1,407,328 news rows match the file behind the original notebooks: the same row count, 6,204 tickers, 1,034 publishers and headline lengths.

Four problems in the data shaped the design:

- **Coverage is cut off for many large companies.** AAPL's news starts in 2020. Its earlier days without news are missing data, not quiet days. Only stocks with at least 24 articles in every full year are used.
- **96% of headlines have a date but no time.** A story dated today may have appeared after today's close, so it is only used from the next session.
- **The public copy shifted the remaining times by eight hours.** The code corrects them. Without this, some stories land on the wrong day.
- **53% of the articles are lists or were filed under several stocks,** such as "46 Stocks Moving In Friday's Session". They say little about one company and often describe a past move, so their tone is not used.

![News coverage of two stocks](reports/figures/news_coverage.png)

Counts from every check are in [`reports/data_quality.json`](reports/data_quality.json).

## Method

- **No look-ahead.** A forecast for one day uses prices up to the previous close and news from earlier days. A test changes all later data and confirms that the features stay the same.
- **Yearly testing.** Models are refitted each January on earlier data only. Settings and the final model are chosen on 2013 and 2014, and results are reported for 2015 onward.
- **Fair comparisons.** Every news model is compared with the same model without news, and with simple baselines.
- **Honest uncertainty.** Stocks move together, so results are averaged by day before testing, with errors that allow for correlated days (Newey-West). P-values are adjusted when several tests are run (Holm).

| Forecast | Models | Baselines |
| --- | --- | --- |
| Next-week volatility | Linear (HAR) and LightGBM, each with and without news | Last week, last month |
| Next-day return, open to close | Ridge and LightGBM, each with and without news | Zero, past average |
| One-day loss limit | Volatility forecast combined with past errors | Past year of returns |

## Findings

### 1. General sentiment tools misread financial headlines

9,472 headlines report an analyst raising or lowering a rating or price target, so the right answer is known.

| Model | Raised, correct | Lowered, correct | Called neutral |
| --- | --- | --- | --- |
| FinBERT (trained on financial text) | 95% | 84% | 4% |
| VADER (used in the original notebooks) | 21% | 49% | 53% |

A smaller 8-bit version of FinBERT was four times faster but got only 55% of lowered ratings right in a 500-headline check, so the full version is used.

### 2. Tone follows prices more than it predicts them

![Correlation of tone with returns at three timings](reports/figures/sentiment_timing.png)

Tone and returns on the *same* day have a clear correlation of 0.18. For the next day it is 0.03, and that includes the overnight jump. From the next open, when someone could act on it, nothing is left.

### 3. News volume adds a little to volatility forecasts

| Comparison | Change in error | 95% range | Adjusted p |
| --- | --- | --- | --- |
| Linear model against last week's volatility | -25.6% | -35.2% to -16.1% | below 0.0001 |
| Linear with news against linear without | -1.1% | -1.5% to -0.7% | below 0.0001 |
| Trees with news against trees without | -1.2% | -1.9% to -0.5% | 0.003 |

Added to the linear model one group at a time, article counts cut the error by 1.1% (p below 0.0001). Tone (0.03%, p = 0.49) and events such as upgrades (0.1%, p = 0.25) made no clear difference.

The tree model with news had the lowest test error. The linear model with news is the saved one, because it was better in the 2013 and 2014 selection years. In 2020, repeating last week's volatility beat every model, probably because the models adjusted too slowly to the crash.

### 4. Return forecasts are not worth trading

No return model beat a forecast of zero, and the tree models were 1.6% worse. They did rank stocks slightly better than chance (0.03 without news, 0.02 with it). The best rule breaks even at a cost of 0.01% per trade, far below a realistic cost.

### 5. Volatility forecasts give better loss limits

![Breaches of the 5% loss limit by year](reports/figures/loss_limit_breaches.png)

| 5% daily limit | Days beyond it, 2015 to 2020 | In 2020 |
| --- | --- | --- |
| From the volatility forecast | 5.8% | 10.4% |
| From the past year of returns | 6.4% | 15.3% |

The forecast-based 5% limit scored 7.8% better (p = 0.048). That is encouraging, but not strong evidence. Both methods set limits that were too small during the 2020 crash.

### 6. Seasonality

Volatility is lowest on Mondays and highest on Thursdays, and company news peaks midweek and is thinnest on Fridays. Average returns show no reliable weekday or month effect once the number of tests is considered.

## Recommendations

1. Use the volatility forecast for loss limits and position sizes, not the past year of returns alone.
2. Do not trade on headline tone from daily data. Test it only with exact publication times.
3. Count articles before paying for sentiment scores. Counting gave all of the measured benefit.
4. Keep a separate crash rule, because every method here underestimated early 2020.

## Limits

- The 60 stocks were chosen because they have news and prices for the whole period. Companies that failed or were bought are missing, so the 10% average yearly return of the group is too flattering. The comparisons between models are less affected.
- Daily dates hide any reaction within the day. This project cannot say whether news is useful within minutes.
- The volatility measure covers trading hours only. The loss limits do include overnight moves.
- FinBERT was published in 2019, after most of the test years, and may have learned from later language. This would favour tone, which still showed no benefit.
- The news comes from one publisher, Benzinga, and the data ends in June 2020. The forecasts are a demonstration and not investment advice.

## Project structure

```text
configs/default.yaml   data source and test settings
src/nova/
  download.py          partial downloads from the public archives
  news.py, prices.py   cleaning, validation, stock selection
  sentiment.py         FinBERT, VADER and analyst actions
  features.py          what was known before each session
  models.py            models and yearly refitting
  evaluate.py          comparisons with baselines
  risk.py, stats.py    loss limits, trading rule, statistical tests
  serve.py, cli.py     saved model and commands
dashboard.py           Streamlit dashboard
notebooks/             exploration, plus the original notebooks in archive/
reports/               results and figures written by the pipeline
tests/
```

**Technology choices:** ONNX Runtime runs FinBERT without a multi-gigabyte PyTorch install. LightGBM tests whether non-linear patterns matter. Statsmodels supplies the time-series tests. There is no database or web API, because one person can run the whole project from files.

## Tests

`make test` runs 49 tests on an invented market in under a minute. In one version of that market news really does raise volatility, and the project has to find it. In another it does not, and the project must not claim that it does. The same checks run on every pull request.

## What changed from the first version

The first version explored the headlines and computed indicators for one stock. Its sentiment and price correlation was empty for every stock, because three example scores from 2024 were matched with prices from 2021. It made no forecasts. The original notebooks are kept in [`notebooks/archive`](notebooks/archive).
