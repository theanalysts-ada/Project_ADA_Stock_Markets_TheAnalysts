/* Price tag chapter chart. The global deferred chart helpers finish before this listener runs. */
document.addEventListener('DOMContentLoaded', () => {
  const NH = window.NightHeist;
  const chart = document.getElementById('chart-costs');

  // Exhibit P: mean night return of each strategy, before costs and after each stock's own spread
  NH.whenVisible(chart, (el) => {
    NH.getJSON('verdict/costs.json').then((data) => {
      const rows = data.strategies;
      const y = rows.map((row) => row.strategy);
      const before = {
        type: 'bar', orientation: 'h', name: 'Before costs', y, x: rows.map((row) => row.gross),
        marker: { color: NH.colors.night },
        error_x: {
          type: 'data', symmetric: false, color: NH.colors.ink, thickness: 1.2, width: 4,
          array: rows.map((row) => row.gross_high - row.gross),
          arrayminus: rows.map((row) => row.gross - row.gross_low),
        },
        customdata: rows.map((row) => row.spread),
        hovertemplate: '%{y}: %{x:+.1f} bp per night before costs<br>mean spread paid %{customdata:.1f} bp<extra></extra>',
      };
      const after = {
        type: 'bar', orientation: 'h', name: 'After each stock pays its spread', y, x: rows.map((row) => row.net),
        marker: { color: NH.colors.neutral, pattern: { shape: '/' } },
        error_x: {
          type: 'data', symmetric: false, color: NH.colors.ink, thickness: 1.2, width: 4,
          array: rows.map((row) => row.net_high - row.net),
          arrayminus: rows.map((row) => row.net - row.net_low),
        },
        hovertemplate: '%{y}: %{x:+.1f} bp per night after costs<extra></extra>',
      };
      return Plotly.newPlot(el, [before, after], NH.layout({
        height: 380, barmode: 'group',
        xaxis: { title: { text: 'Mean return per night (basis points)' }, zeroline: true },
        yaxis: { autorange: 'reversed' },
        margin: { l: 16, r: 16, t: 40, b: 16 },
      }), NH.config);
    }).catch((error) => NH.fail(el, error));
  });
});
