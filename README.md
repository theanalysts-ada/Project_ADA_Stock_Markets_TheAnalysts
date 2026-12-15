# The Night Shift: who is stealing the day's returns?

**📖 Data story (main):** [read the investigation](https://theanalysts-ada.github.io/Project_ADA_Stock_Markets_TheAnalysts/)

**🎮 Wanna play?** [Explore the case in 3D](https://theanalysts-ada.github.io/TheAnalysts3D/), an interactive version of the same story (bonus, the article above is the reference).

**Results notebook:** [`results.ipynb`](results.ipynb)

## Abstract

Since the late 1990s, almost all of the US stock market's gains have come while the market is closed: between one day's close and the next day's open. During trading hours, returns are close to zero or even negative. We treat this as a crime scene. Using daily prices for thousands of US stocks and ETFs (1998–2020), we first measure the "crime": how much of the return happens overnight versus intraday, and whether it holds across stocks, sizes and years. We then interrogate three suspects. Is it a reward for the **risk** of holding stocks overnight? Is it **news**, since companies often publish important information after the close? Or is it the **crowd**, retail investors who pile in at the open when a stock gets attention? Six pairs of confused tickers, where investors buy a small stock by mistake for a well-known one (e.g FORD instead of Ford, F), give us a natural experiment to separate the crowd from the news. Finally, we ask whether the effect has stopped, whether a model can predict good nights, and whether anyone could actually profit once trading costs are paid.

## Research questions

1. **The crime.** How large is the overnight return compared with the intraday return, and is the gap stable across years, stock sizes and asset types?
2. **Suspect 1: risk.** Can the overnight premium be explained as compensation for overnight risk (volatility, market exposure)?
3. **Suspect 2: news.** Is the overnight return concentrated on nights with company news? We use **8-K filings**, the forms US companies must file with the SEC to announce important events (earnings, mergers, CEO changes).
4. **Suspect 3: the crowd.** After a stock suddenly gets attention (a volume spike), is its next overnight return unusually high, and does the price give some of it back during the next day? This matters because if the day partly *undoes* the night, the crowd's buying at the open is a plausible cause of the pattern.
5. **The experiment.** When a well-known stock is in the news and some investors buy a look-alike ticker by mistake (FORD instead of F), does the wrong stock trade more and gain overnight, even though nothing happened to its company?
6. **The verdict.** Has the effect weakened recently? Can a model predict which nights will be good? And does any strategy survive realistic trading costs?

## Data

- **Main dataset:** Kaggle *Stock Market Dataset* (daily Open, High, Low, Close, Adjusted Close and Volume for NASDAQ-listed stocks and ETFs). We use adjusted prices to remove splits and dividends from returns.
- **SEC EDGAR 8-K filings:** filing dates per company, matched to tickers, used to separate spikes with and without news.
- **Google Trends:** tested on ten large companies, but it only gives daily data on short windows, so it stays out of the main analysis.
- **Market index (SPY):** used to remove market-wide moves from each stock's returns.

Cleaning: we remove illiquid stocks (liquidity filter), rows where the open equals the previous close or the close (stale prices), and keep a shared sample for all parts.

## Methods

- **Overnight and intraday returns:** r_night = Open(t) / Close(t−1) − 1 and r_day = Close(t) / Open(t) − 1, using dividend-adjusted opens. Uncertainty is measured with a 21-day block bootstrap.
- **Risk:** TODO (Omar, one or two sentences: regressions on volatility / market beta…).
- **News:** TODO (Ismail, one or two sentences: matching 8-K dates to nights, comparing nights with and without filings…).
- **Crowd (event study):** abnormal volume = today's volume / average volume of the previous 20 days; a spike is a ratio above 3 (2 and 5 as robustness checks). We follow returns from 5 days before to 5 days after each spike. Confidence intervals are clustered by date because many spikes happen on the same day. We repeat the study with market-adjusted returns, with and without an 8-K, and without dividends.
- **Confused tickers:** six documented pairs (for example F/FORD and HPQ/HP). The events are the volume spikes of the well-known stock, without the days when the small stock files its own 8-K. We compare the abnormal volume and the overnight return of the small stock after these spikes with placebos (the spikes of the 100 US stocks closest in size to the well-known one), pair by pair and for the six pairs together (10,000 random draws).
- **Verdict model:** a logistic regression predicts whether tomorrow's overnight return is positive from today's information (returns, abnormal volume, spikes, news, size). It is trained only on past years and tested on each following year (walk-forward, 2006–2020).
- **Trading costs:** we estimate each stock's bid-ask spread from its daily high and low prices with the **Corwin–Schultz (2012)** estimator, averaged over 21 days. Net return of a night = (1 + gross return) × (1 − spread) − 1.

## Main results

- **Crime:** TODO (Sara: the key numbers).
- **Risk:** TODO. **News:** TODO.
- **Crowd:** after a volume spike, the next overnight return rises from about 0.07% to 0.15% (excess ≈ 0.08%, 311,113 spikes). The effect is strongest for spikes **without** news (0.16% at night, −0.10% the next day), and almost disappears when there is an 8-K. The crowd is our prime suspect.
- **Confused tickers:** the mix-up does not show in the daily volume of the small stock (p = 0.50), so the experiment is an illustration, not a proof. Overnight, the six pairs gain +0.13 points (p = 0.20), driven by two nights of FORD. The test could only detect an effect of about 0.5 points, so it neither shows nor rules out that demand without information lifts prices overnight.
- **Verdict:** the model barely predicts good nights (AUC 0.518, above 0.5 in 13 of 15 test years). The best signal, quiet volume spikes, earns about 18.6 basis points per night before costs, but the estimated spread on those stocks is about 19.2 bp, so the strategy loses about 24 bp per night after costs. **The effect is real but too costly to exploit, which may explain why it has not disappeared.**

## Repository structure

```
├── results.ipynb          # single notebook with all results
├── src/
│   ├── data/              # loading, cleaning, sample, SEC filings, macro releases
│   ├── features/          # returns, abnormal volume
│   ├── analysis/          # crime, risk, news, crowd, confusion, witness (ML), costs
│   └── visualization/     # plotting helpers
├── scripts/               # export the data used by the website
├── docs/                  # Jekyll website (data story)
└── requirements.txt
```

To reproduce: `pip install -r requirements.txt`, then run `results.ipynb` from top to bottom. Its first cells download the Kaggle dataset (about 520 MB) into `data/`.

## Contributions

- **Sara:** TODO (e.g. the crime: overnight vs intraday measurement, data cleaning and shared sample, 3D structure, verdict ML model).
- **Omar:** TODO (e.g. the risk suspect, website structure).
- **Ismail:** TODO (e.g. the news suspect, 8-K data collection and matching, verdict ML model).
- **Rania:** the crowd suspect (abnormal volume, event study, Google Trends), trading-cost estimation (Corwin–Schultz spreads, net strategy returns), crowd and price-tag chapters of the website, code simplification and cleanup.
- **Majd:** the confused-ticker experiment (search for ticker pairs in P2, placebo and pooled tests, Part VI of the notebook and its section of the website), code cleanup, and consistency of the project.