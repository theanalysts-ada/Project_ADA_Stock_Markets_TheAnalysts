# Who Makes Money While Wall Street Sleeps?

**Data story:** [read the investigation](https://theanalysts-ada.github.io/Project_ADA_Stock_Markets_TheAnalysts/)

**3D version:** [explore the case in 3D](https://theanalysts-ada.github.io/TheAnalysts3D/), an interactive version of the same story (the article above is the reference). Its code is in [theanalysts-ada/TheAnalysts3D](https://github.com/theanalysts-ada/TheAnalysts3D).

**Results notebook:** [`results.ipynb`](results.ipynb)

## Abstract

Since the late 1990s, almost all of the US stock market's gains have come while the market is closed: between one day's close and the next day's open. During trading hours, returns are close to zero or even negative. We treat this as a crime scene. Using daily prices for thousands of US stocks and ETFs (1998–2020), we first measure the "crime": how much of the return happens overnight versus intraday, and whether it holds across stocks, sizes and years. We then interrogate three suspects. Is it a reward for the **risk** of holding stocks overnight? Is it **news**, since companies often publish important information after the close? Or is it the **crowd**, retail investors who pile in at the open when a stock gets attention? Six pairs of confused tickers, where investors buy a small stock by mistake for a well-known one (e.g. FORD instead of Ford, F), give us a natural experiment to separate the crowd from the news. Finally, we ask whether the effect has stopped, whether a model can predict good nights, and whether anyone could profit once trading costs are paid.

## Research questions

1. **The crime.** How large is the overnight return compared with the intraday return, and is the gap stable across years, stock sizes and asset types?
2. **Suspect 1: risk.** Is holding stocks over a weekend riskier than holding them overnight during the week? If so, do investors earn more for taking that extra risk?
3. **Suspect 2: news.** Is the overnight return concentrated on nights with company news? We use **8-K filings**, the forms US companies must file with the SEC to announce important events (earnings, mergers, CEO changes).
4. **Suspect 3: the crowd.** After a stock suddenly gets attention (a volume spike), is its next overnight return unusually high, and does the price give some of it back during the next day?
5. **The experiment.** When a well-known stock is in the news and some investors buy a look-alike ticker by mistake (FORD instead of F), does the wrong stock trade more and gain overnight, even though nothing happened to its company?
6. **The verdict.** Has the effect weakened recently? Can a model predict which nights will be good? And does any strategy survive realistic trading costs?

## Data

- **Main dataset:** Kaggle *Stock Market Dataset* (daily Open, High, Low, Close, Adjusted Close and Volume for Nasdaq-traded stocks and ETFs). Adjusted prices count each dividend in the overnight return (Part II shows how much of the gap this explains).
- **SEC EDGAR 8-K filings:** filing dates per company, matched to tickers, used to separate spikes with and without news.
- **Macroeconomic releases:** dates and times of jobs, CPI, PPI, retail sales and GDP reports and of FOMC decisions (BLS, Census, BEA, Federal Reserve), stored in `external/macro/`.
- **Market index (SPY):** used to remove market-wide moves from each stock's returns.

Cleaning: from 1998, we keep a row only if the stock was liquid the day before (price of at least $5, dollar volume not in the bottom 20 %), the row has no data error, and its night is a real US night (no foreign or leveraged products). All parts use this shared sample.

## Methods

- **Overnight and intraday returns:** r_night = Open(t) / Close(t−1) − 1 and r_day = Close(t) / Open(t) − 1, using dividend-adjusted opens. Uncertainty is measured with a 21-day block bootstrap.
- **Risk:** we use the New York Stock Exchange calendar to measure the hours from each close to the next open and regress overnight returns on closure duration. We compare volatility and average losses in the worst 5 % of periods, then check whether the weekday or proximity to a holiday matters for nights of the same length.
- **News:** we match timed SEC 8-K filings to stock sessions and test whether the gap survives on quiet stock-days, with no filing within two sessions. A stock-level regression with date fixed effects compares overnight returns and their size around filings.
- **Crowd (event study):** abnormal volume = today's volume / average volume of the previous 20 days; a spike is a ratio above 3 (2 and 5 as robustness checks). We follow returns from 5 days before to 5 days after each spike. Confidence intervals are clustered by date because many spikes happen on the same day. We repeat the study with market-adjusted returns, with and without an 8-K, and without dividends.
- **Confused tickers:** six documented pairs (for example F/FORD and HPQ/HP). The events are the volume spikes of the well-known stock, without the days when the small stock files its own 8-K. We compare the abnormal volume and the overnight return of the small stock after these spikes with placebos (the spikes of the 100 US stocks closest in size to the well-known one), pair by pair and for the six pairs together (10,000 random draws).
- **The witness:** a model predicts from today's information (returns, volume, spikes, news, size) whether a stock's next night will beat the mean stock, trained on past years and tested on each next year (2006–2020). We keep a gradient boosting model.
- **Trading costs:** we estimate each stock's bid-ask spread from its daily high and low prices with the **Corwin–Schultz (2012)** estimator, averaged over 21 days. Net return of a night = (1 + gross return) × (1 − spread) − 1.

## Main results

- **Crime:** from 1998 to 2020, $1 in SPY became $4.74 overnight only and $0.80 during the day only. The night beats the day in all four portfolios, by 7.7 % to 23.2 % a year, most for the most traded stocks and for ETFs. For SPY alone, the result depends on the test. For equal-weighted stocks, it depends on the liquidity filter: with only data errors removed, the gap falls to 1.3 % a year.
- **Risk:** a weekend lasts almost four times as long as a weeknight (65.5 vs 17.5 hours). For equal-weighted stocks, volatility rises from 54 to 69 basis points (bp), yet the average return barely changes (3.87 vs 4.00 bp). None of the four portfolios shows a clear reward for each extra hour. A premium for holding overnight regardless of duration remains possible.
- **News:** 73.9 % of 8-K filings (80.2 % for earnings) are made outside trading hours. Removing the stock-days within two sessions of a filing lowers the annualised gap from 8.42 % to 6.86 % (paired change: −1.55 percentage points, 95 % CI [−1.98, −1.05]). The quiet gap itself is less precisely estimated (95 % CI [−0.01 %, 14.94 %]), and the exclusion does not isolate a causal effect.
- **Crowd:** after a volume spike (stocks and ETFs), the next overnight return rises from about 0.07 % to 0.15 %, 0.08 points above the usual night (the mean of days −5 to −2). The effect is strongest for spikes without news (+0.16 points at night, −0.10 the next day) and disappears when there is an 8-K. The crowd is our main suspect, but not proven.
- **Confused tickers:** the mix-up does not show in the daily volume of the small stock (p = 0.50), so the experiment is an illustration, not a proof. Overnight, the six pairs gain +0.13 points (p = 0.20), driven by two nights of FORD. The test could only detect an effect of about 0.5 points, so it neither shows nor rules out that demand without information lifts prices overnight.
- **Verdict:** the gap has faded for SPY and the largest stocks, not for the average stock. The witness predicts good nights only a little (AUC 0.573). Once each stock pays its own spread, no strategy we tested is clearly profitable: the best loses 2.6 bp a night. **The effect is real but costs about as much as it earns.**

## Repository structure

```
├── results.ipynb          # single notebook with all results
├── src/
│   ├── data/              # loading, cleaning, sample, SEC filings, macro releases
│   ├── features/          # returns, abnormal volume
│   ├── analysis/          # crime, risk, news, crowd, confusion, witness (ML), costs
│   └── visualization/     # plotting helpers
├── scripts/               # build the external data and export the data used by the website
├── external/              # SEC 8-K filings, macro release calendars, confused-ticker results
├── docs/                  # Jekyll website (data story)
└── requirements.txt
```

To reproduce: `pip install -r requirements.txt`, then run `results.ipynb` from top to bottom (about 25 minutes; 16 GB of RAM is enough). Its first cells download the Kaggle dataset (about 520 MB) into `data/`. Two inputs are precomputed and stored in the repository: the placebo draws of Part VI (`external/confusion/`, built by `scripts/run_confusion.py`) and the comparison of 13 witness models in Part VII (from `scripts/witness_search.py`, about 3 hours).

## Contributions

- **Sara:** the data and the crime (Parts I and II: cleaning and study sample, overnight and intraday returns, portfolios and bootstrap tests), the verdict (Part VII: has the crime stopped, the witness model, the strategies and their break-even costs), the story layout of the website, and the 3D version of the story.
- **Omar:** the risk suspect (Part III of the notebook, closure duration, volatility, tail losses and calendar effects), the Risk chapter and its interactive charts on the website, and the initial 3D investigation room.
- **Ismail:** the news suspect (Part IV: SEC 8-K collection and ticker-session matching, filing-category analysis and regressions), and the interactive News visuals of the website.
- **Rania:** the crowd suspect (abnormal volume, event study, Google Trends feasibility test (not kept)), trading-cost estimation (Corwin–Schultz spreads, net strategy returns), crowd and price-tag chapters of the website, code simplification and cleanup.
- **Majd:** the confused-ticker experiment (search for ticker pairs in P2, placebo and pooled tests, Part VI of the notebook and its section of the website), code cleanup, and consistency of the project.

## Use of AI

We used AI assistants to write the front-end code of the website and of the 3D version (HTML, CSS, JavaScript, languages we did not know well), and to check syntax and debug while coding. The ideas, the design choices, the methods, the analysis code in `src/` and the results notebook are our own work.
