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
        const direction = selected.gap < 0 ? 'less' : 'more';
        gap.textContent = `A weekend earns ${Math.abs(selected.gap).toFixed(2)} bp ${direction} than a weeknight on average. The 95% interval for the difference runs from ${selected.low.toFixed(2)} to ${selected.high.toFixed(2)} bp and includes zero.`;
        return Plotly.react(el, [{
          type: 'scatter', mode: 'markers',
          x: rows.map((row) => row.mean),
          y: rows.map((row) => `${row.label}<br>${row.hours.toFixed(1)} h`),
          marker: { color: NH.colors.night, size: 11 },
          error_x: {
            type: 'data', symmetric: false, color: NH.colors.night, thickness: 1.5,
            array: rows.map((row) => row.high - row.mean),
            arrayminus: rows.map((row) => row.mean - row.low),
          },
          customdata: rows.map((row) => [row.count, row.low, row.high]),
          hovertemplate: '%{x:.2f} bp over %{customdata[0]:,} nights<br>95% interval [%{customdata[1]:.2f}, %{customdata[2]:.2f}]<extra></extra>',
        }], NH.layout({
          height: 330,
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
      const periods = ['Intraday', 'Overnight', 'Weekday', 'Weekend'];
      const draw = (measure) => {
        const values = periods.map((period) => returns[period][measure]);
        const title = measure === 'worst' ? 'Mean of worst 5% (bp)' : 'Mean return (bp)';
        return Plotly.react(el, [{
          type: 'bar', orientation: 'h',
          x: values, y: ['Trading day', 'Overnight', 'Weeknight', 'Weekend'],
          marker: { color: periods.map((period) => period === 'Intraday' ? NH.colors.day : NH.colors.night) },
          text: values.map((value) => value.toFixed(2)),
          textposition: 'outside', textfont: { color: NH.colors.ink }, cliponaxis: false,
          hovertemplate: '%{y} · %{x:.2f} bp<extra></extra>',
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
