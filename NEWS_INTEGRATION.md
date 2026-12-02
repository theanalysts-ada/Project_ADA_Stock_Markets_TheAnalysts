# Reusing Part IV corporate filing flags

`src.analysis.news.corporate_news_flags` returns one row per requested ticker and NYSE session. It accepts a table with `ticker` and timezone-naive session `date`, along with the verified mapping, assigned filing table, and NYSE windows. `src.analysis.news_study.news_inputs` loads these from the project cache. Pass the last event-study date, including follow-up windows, as a pandas Timestamp.

```python
from src.analysis.news import corporate_news_flags
from src.analysis.news_study import news_inputs

identity, windows, assigned = news_inputs(spikes["date"].max())
flags = corporate_news_flags(spikes[["ticker", "date"]], identity, assigned, windows)
spike_news = spikes.merge(flags, on=["ticker", "date"], how="left", validate="many_to_one")
observed = spike_news[spike_news["observed_filing"].eq(True)]
covered_without_filing = spike_news[spike_news["observed_filing"].eq(False)]
unknown_coverage = spike_news[spike_news["observed_filing"].isna()]
```

- `observed_filing` includes 8-Ks and 8-K amendments assigned to the session. A filing accepted at or after the close maps to the next session's overnight interval. Untimed records use the filing date, rolled forward if necessary.
- `quiet_2` means no observed filing in the symmetric ±2 NYSE-session window. It is a retrospective classification and uses future filings.
- `news_night`, `news_day`, and `earnings` use original 8-Ks. They are missing before 2003 and on sessions with an untimed original filing. `earnings` includes either half of the session.
- All flags are nullable. Missing means that a connection could not be established at that level of detail, for example because the ticker could not be verified or the requested session preceded its first recorded filing. Keep missing coverage visible when reporting counts. False means the cache contains no qualifying filing.

## Crowd and confused tickers

For Crowd, join the flags on the spike session and compare with the same returns and screens used in the existing event study. For the overnight return after a spike, use the following **NYSE session** as the join date. A ticker can skip a trading session, so advance by exchange calendar rather than by the next observed ticker row.

For Proof, put the famous ticker in the lookup key. Join it onto the pair-event table and keep the follower's filing flags as distinct fields.

```python
famous_keys = pair_events[["famous_ticker", "date"]].rename(columns={"famous_ticker": "ticker"})
identity, windows, assigned = news_inputs(famous_keys["date"].max())
famous = corporate_news_flags(famous_keys, identity, assigned, windows)
famous = famous.rename(columns={
    column: "famous_ticker" if column == "ticker" else f"famous_{column}"
    for column in famous if column != "date"
})
pair_events = pair_events.merge(famous, on=["famous_ticker", "date"], how="left", validate="many_to_one")
```

For any future time-indexed model, record the prediction cutoff and derive features only from timestamped acceptances available at that cutoff. Session-level classifications may include filings after the cutoff, the symmetric window uses future observations, and the verified mapping was built retrospectively. Coverage should remain observable in any reuse.
