# Who Makes Money While Wall Street Sleeps?

## Abstract

Buy an S&P 500 fund at every close and sell it at the next open: from 1998 to 2020, one dollar becomes \$4.74. Hold it only during the trading day, and it shrinks to 80 cents. So who makes money while Wall Street sleeps? We question three suspects: **risk**, whether longer nights are rewarded; **news**, whether the night gain comes from announcements made after the close; and **the crowd**, investors who rush into stocks that get attention, whether it pushes prices up overnight. But news and the crowd often come together, so they are hard to separate. We therefore use a natural experiment: tickers that investors mistake for famous ones receive the crowd's attention without any news of their own.

## Research Questions

1. **Crime:** do overnight returns beat intraday returns, even after cleaning and testing?
2. **Risk:** do longer closures earn more overnight?
3. **News:** do corporate disclosures cluster outside trading hours, and how much of the return gap persists away from observed releases?
4. **Crowd:** does an attention spike bring an overnight gain, then an intraday loss?
5. **Proof:** does a stock mistaken for a famous one gain more overnight after that company's attention spikes than after placebo spikes?

## Proposed additional datasets

### Corporate disclosures (Part IV)

[SEC Form 8-K](https://www.sec.gov/files/form8-k.pdf) is a current report that public companies use to disclose material events, including earnings. `scripts/collect_news.py` verifies ticker-to-issuer matches and retrieves filings from SEC EDGAR. Acceptance timestamps support night-versus-day comparisons from 2003. Filing dates support a longer quiet-day check.

### Macroeconomic calendar (Part IV)

We use SPY to compare returns around the jobs report, CPI, PPI, retail sales, GDP, and FOMC decisions. The expanded comparison covers 2003 through April 2020. The [release calendar notes](external/macro/README.md) document publication dates, source times, coverage, and cache regeneration.

### NYSE trading calendar (Part III)

`pandas_market_calendars` gives the historical schedule (holidays, early closes, daylight saving), hence the length of each night: **17.5 hours** on weekdays, about **66** over a weekend.

### Google Trends (Part V, for P3)

Tested with the unofficial `pytrends` on ten large companies: "*X* stock" works better than the company name, but daily data come only in short windows. We will use it for about 30 large companies, with abnormal volume as fallback.

## Methods

### Data handling (Part I)

Kaggle daily prices of **8,049** Nasdaq-traded stocks and ETFs (1962 to 2020, **28 million rows**), stored as typed Parquet (0.70 GB instead of 2.75 GB, loaded in about 3 seconds). Prices are adjusted for dividends, and each day is split into an **overnight** (close to open) and an **intraday** (open to close) return. From **1998**, the first year without missing opens, a **liquidity filter** uses previous-day values only (close of at least \$5, dollar volume above the bottom 20 % of its year). Foreign, leveraged and inverse ETFs are excluded.

### The crime (Part II)

We follow \$1 invested only overnight or only intraday and split the log return between the two halves, for SPY, portfolios, tickers, years and quality filters. The gap is tested with a night-indicator regression clustered by date and a 21-day block bootstrap.

### Risk (Part III)

We test two predictions: a return **per hour** (a weekend earning 3.7 times a weekday night) or **per closure**. We regress each overnight return on the closure length: per hour predicts a slope proportional to the mean, per closure a zero slope.

### News (Part IV)

We compare equal-weight overnight and intraday returns for verified issuers in the shared domestic sample. The primary quiet window excludes stock-days within two NYSE sessions of an observed filing. Gap intervals and paired changes use a 21-session block bootstrap. Price-only returns check the role of dividends. Date fixed effects with date and ticker clustering compare returns around overnight filings, and SPY macro regressions use HAC errors.

In 2003–2020, 73.9% of observed Form 8-K filings arrived outside trading hours. An overnight earnings filing was associated with a 256 bp larger absolute move, with an imprecise signed-return estimate. The main covered-stock gap fell from 8.42% to 6.86% annualized after the corporate exclusion. The quiet gap's 95% interval includes zero, and its point estimate depends on the quality screen. Excluding tracked macro sessions left SPY's gap estimate broadly similar.

The [integration guide](NEWS_INTEGRATION.md) shows how to join nullable corporate filing flags to attention spikes and confused-ticker events.

### Crowd (Part V)

A spike is a day with volume above three times its previous 20-day mean. An **event study** averages overnight and intraday returns over the five days around each spike, looking for the **hangover**, then repeats it at thresholds 2 and 5 to check it grows with attention.

### Proof (Part VI)

A stock mistaken for a famous company has no news of its own, so an overnight gain after that company's spikes points to the crowd. The famous case `ZOOM` / `ZM` is absent from our data, so we study a similar one, `FORD` (Forward Industries) and `F` (Ford Motor), against a **placebo** of 100 similar-size stocks.

### Limitations

- *Survivorship bias:* only securities listed in 2020.
- *Daily data:* noisy opens for rarely traded names; effects lasting hours are invisible.
- *Fragile significance:* the SPY gap depends on the method (clustered p = 0.073).
- *Associations, not causes:* firms choose when to file, spikes often come with news, and the proof rests on one case.

## Proposed timeline

- 9–20 Nov: P3 analyses of each part start.
- 20 Nov: P2 feedback, used to adjust the plan.
- 21 Nov–4 Dec: P3 analyses completed; results frozen on 4 Dec.
- 5–10 Dec: data story drafted (Jekyll), built as the investigation: crime, suspects, proof, verdict.
- 11 Dec: office hour with the TA.
- 12–17 Dec: final figures, notebook run end to end, code clean-up, README with contributions.
- 18 Dec: P3 submission.

## Organization within the team

Each member carries out the P3 next steps of their part (see the notebook):

- Sara: data pipeline and the crime (Parts I–II).
- Omar: risk (Part III).
- Ismail: news (Part IV).
- Rania: crowd and Google Trends (Part V).
- Majd: proof (Part VI) and code review.

## Questions for TAs

1. Given these limitations, some suspects may stay unresolved. Should we seek other suspects, or deepen our analyses?