document.addEventListener('DOMContentLoaded', () => {
  const NH = window.NightHeist;
  const portfolio = document.getElementById('risk-portfolio');
  const gap = document.getElementById('risk-gap');
  const buttons = document.querySelectorAll('#risk-measure button');
  const data = () => NH.getJSON('risk/exhibits.json');

  NH.whenVisible(document.getElementById('chart-risk-length'), (el) => {
    data().then(({ portfolios }) => {
      const draw = () => {
        const selected = portfolios[portfolio.value];
        const rows = selected.closures;
        const labels = rows.map((row) => `${row.label}<br>${row.hours.toFixed(1)} h`);
        const weekend = rows.findIndex((row) => row.label === 'Weekend');
        const observed = rows[weekend].mean;
        const expected = selected.weekend_if_hourly;
        const weeknight = rows.find((row) => row.label === 'Weekday').mean;
        gap.textContent = `At the weeknight rate per hour, a weekend would earn ${expected.toFixed(1)} bp. `
          + `In the data, weekends earned ${observed.toFixed(1)} bp on average and weeknights earned ${weeknight.toFixed(1)} bp. `
          + `The observed gap (weekend minus weeknight) was ${selected.gap.toFixed(1)} bp `
          + `(95% interval from ${selected.low.toFixed(1)} to ${selected.high.toFixed(1)} bp).`;
        return Plotly.react(el, [{
          type: 'scatter', mode: 'markers',
          x: rows.map((row) => row.mean),
          y: labels,
          marker: { color: NH.colors.night, size: 11 },
          error_x: {
            type: 'data', symmetric: false, color: NH.colors.night, thickness: 1.5,
            array: rows.map((row) => row.high - row.mean),
            arrayminus: rows.map((row) => row.mean - row.low),
          },
          customdata: rows.map((row) => [row.count, row.low, row.high]),
          hovertemplate: '%{x:.1f} bp over %{customdata[0]:,} nights<br>95% interval [%{customdata[1]:.1f}, %{customdata[2]:.1f}]<extra></extra>',
        }, {
          type: 'scatter', mode: 'markers',
          x: [expected], y: [labels[weekend]],
          marker: { symbol: 'diamond-open', color: NH.colors.neutral, size: 13, line: { width: 2 } },
          hovertemplate: 'Weekend at the weeknight rate<br>%{x:.1f} bp<extra></extra>',
        }], NH.layout({
          height: 330, showlegend: false,
          xaxis: { title: { text: 'Mean return (bp)' }, fixedrange: true },
          yaxis: { autorange: 'reversed', showgrid: false, fixedrange: true },
        }), NH.config);
      };
      portfolio.addEventListener('change', () => draw().catch((error) => NH.fail(el, error)));
      return draw();
    }).catch((error) => NH.fail(el, error));
  });

  NH.whenVisible(document.getElementById('chart-risk-losses'), (el) => {
    data().then(({ returns }) => {
      const comparison = document.getElementById('risk-comparison');
      const periods = ['Intraday', 'Overnight', 'Weekday', 'Weekend'];
      const draw = (measure) => {
        comparison.textContent = measure === 'worst'
          ? `In the worst 5%, losses averaged ${Math.abs(returns.Weekend.worst).toFixed(0)} bp on weekends and ${Math.abs(returns.Weekday.worst).toFixed(0)} bp on weeknights. `
            + 'The 95% interval for the difference includes zero, so we can’t be sure weekend losses are generally larger.'
          : `Across all observations, weekends earned ${returns.Weekend.mean.toFixed(1)} bp on average and weeknights earned ${returns.Weekday.mean.toFixed(1)} bp. `
            + 'Two extra days brought little extra return.';
        const values = periods.map((period) => returns[period][measure]);
        const title = measure === 'worst' ? 'Mean of worst 5% (bp)' : 'Mean return (bp)';
        return Plotly.react(el, [{
          type: 'bar', orientation: 'h',
          x: values, y: ['Trading day', 'Overnight', 'Weeknight', 'Weekend'],
          marker: { color: periods.map((period) => period === 'Intraday' ? NH.colors.day : NH.colors.night) },
          text: values.map((value) => value.toFixed(1)),
          textposition: 'outside', textfont: { color: NH.colors.ink }, cliponaxis: false,
          hovertemplate: '%{y} · %{x:.1f} bp<extra></extra>',
        }], NH.layout({
          height: 310, bargap: 0.42,
          xaxis: {
            title: { text: title }, fixedrange: true,
            range: [Math.min(0, ...values) * 1.45, Math.max(0, ...values) * 1.45],
          },
          yaxis: { autorange: 'reversed', showgrid: false, fixedrange: true },
        }), NH.config);
      };
      buttons.forEach((button) => button.addEventListener('click', () => {
        NH.press(buttons, button);
        draw(button.dataset.measure).catch((error) => NH.fail(el, error));
      }));
      return draw('worst');
    }).catch((error) => NH.fail(el, error));
  });
});
