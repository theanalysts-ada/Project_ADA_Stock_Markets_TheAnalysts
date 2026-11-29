/* News chapter charts. The global deferred chart helpers finish before this listener runs. */
document.addEventListener('DOMContentLoaded', () => {
  const NH = window.NightHeist;
  const timing = document.getElementById('chart-news-timing');
  const gaps = document.getElementById('chart-news-gaps');
  const exclusion = document.getElementById('news-exclusion');
  const dividends = document.getElementById('news-dividends');
  const selection = document.getElementById('news-selection');
  const exhibitData = () => NH.getJSON('news/exhibits.json');

  NH.whenVisible(timing, (el) => {
    exhibitData().then((data) => {
      const rows = data.timing.slice(1);
      const traces = [
        ['night', 'Outside trading hours', NH.colors.night],
        ['day', 'During trading hours', NH.colors.day],
        ['unknown', 'Time unavailable', NH.colors.neutral],
      ].filter(([key]) => rows.some((row) => row[key] > 0)).map(([key, name, color]) => ({
        type: 'bar', orientation: 'h', name, marker: { color },
        y: ['Earnings 8-Ks', 'Other 8-Ks'], x: rows.map((row) => row[key]),
        customdata: rows.map((row) => row.n),
        hovertemplate: '%{x:.1f}% of %{customdata:,} filings<extra>%{fullData.name}</extra>',
      }));
      return Plotly.newPlot(el, traces, NH.layout({
        barmode: 'stack', height: 310,
        xaxis: { range: [0, 100], ticksuffix: '%', dtick: 25 },
        yaxis: { autorange: 'reversed' }, legend: { orientation: 'h', x: 0, y: -0.17 },
      }), NH.config);
    }).catch((error) => NH.fail(el, error));
  });

  NH.whenVisible(gaps, (el) => {
    exhibitData().then((data) => {
      const draw = () => {
        const mode = dividends.getAttribute('aria-pressed') === 'true' ? 'Price only' : 'With dividends';
        const scenarios = data.gaps[mode];
        const baseline = scenarios[0];
        const current = scenarios.find((row) => row.sample === exclusion.value);
        const rows = current === baseline ? [baseline] : [baseline, current];
        const x = rows.map((row) => row['gap (%)']);
        const format = (value) => value.toLocaleString('en-US');
        selection.textContent = `${current.sample} · ${mode} · ${current['gap (%)'].toFixed(2)}% per year (95% interval ${current['CI low'].toFixed(2)}% to ${current['CI high'].toFixed(2)}%). ${format(current['stock-days'])} stock-days over ${format(current.dates)} trading dates · ${current['coverage (%)'].toFixed(1)}% of baseline observations.`;
        const allRows = Object.values(data.gaps).flat();
        const low = Math.min(0, ...allRows.map((row) => row['CI low']));
        const high = Math.max(0, ...allRows.map((row) => row['CI high']));
        return Plotly.react(el, [{
          type: 'scatter', mode: 'markers', x, y: rows.map((_, index) => index),
          marker: { color: [NH.colors.neutral, NH.colors.night], size: 12, symbol: ['circle-open', 'diamond'] },
          error_x: {
            type: 'data', symmetric: false, color: NH.colors.night, width: 6,
            array: rows.map((row, i) => Math.max(0, row['CI high'] - x[i])),
            arrayminus: rows.map((row, i) => Math.max(0, x[i] - row['CI low'])),
          },
          customdata: rows.map((row) => [row['stock-days'], row.dates, row['change (pp)']]),
          hovertemplate: '%{x:.2f}% annualized<br>%{customdata[0]:,} stock-days over %{customdata[1]:,} dates<br>%{customdata[2]:+.2f} pp versus baseline<extra></extra>',
        }], NH.layout({
          height: 260, xaxis: { range: [low - 1, high + 1], ticksuffix: '%', title: { text: 'Annualized night − day gap' } },
          yaxis: {
            range: [1.55, -0.55], tickvals: rows.map((_, index) => index),
            ticktext: ['Baseline', 'Selected'].slice(0, rows.length), fixedrange: true, showgrid: false,
          },
        }), NH.config);
      };
      const redraw = () => draw().catch((error) => NH.fail(el, error));
      exclusion.addEventListener('change', redraw);
      dividends.addEventListener('click', () => {
        dividends.setAttribute('aria-pressed', String(dividends.getAttribute('aria-pressed') !== 'true'));
        redraw();
      });
      return draw();
    }).catch((error) => NH.fail(el, error));
  });
});
