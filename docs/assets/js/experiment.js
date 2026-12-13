/* Experiment chart (experiment of Part VI). The global deferred chart helpers finish before this listener runs. */
document.addEventListener('DOMContentLoaded', () => {
  const NH = window.NightHeist;
  const pairsEl = document.getElementById('chart-experiment-pairs');
  const nullEl = document.getElementById('chart-experiment-null');
  const exhibitData = () => NH.getJSON('experiment/exhibits.json');

  // Exhibit J2: score of each pair against the spread of its placebos, then the six pooled
  NH.whenVisible(pairsEl, (el) => {
    exhibitData().then((data) => {
      const rows = data.pairs;
      const labels = rows.map((row) => row.label);
      // One trace draws every bar: segments separated by nulls
      const bars = (lo, hi, name, width, color) => ({
        type: 'scatter', mode: 'lines', name,
        x: rows.flatMap((row) => [row[lo], row[hi], null]),
        y: rows.flatMap((row) => [row.label, row.label, null]),
        line: { color, width, shape: 'linear' }, hoverinfo: 'skip',
      });
      return Plotly.newPlot(el, [
        bars('p5', 'p95', 'Placebos (90 %)', 14, 'rgba(201, 196, 186, 0.45)'),
        bars('p25', 'p75', 'Placebos (middle half)', 14, 'rgba(201, 196, 186, 0.85)'),
        {
          type: 'scatter', mode: 'markers', name: 'Observed score',
          x: rows.map((row) => row.score), y: labels,
          marker: { color: NH.colors.night, size: 12, symbol: 'circle', line: { color: NH.colors.ink, width: 1.5 } },
          customdata: rows.map((row) => [row.p, row.events]),
          hovertemplate: '%{y}: %{x:+.2f} points<br>p = %{customdata[0]:.2f}, %{customdata[1]} events<extra></extra>',
        },
      ], NH.layout({
        height: 360, margin: { l: 16, r: 16, t: 34, b: 16 },
        xaxis: { title: { text: 'Extra overnight return of the small stock (points)' }, zeroline: true, range: [-1.6, 2.1] },
        yaxis: { autorange: 'reversed', categoryorder: 'array', categoryarray: labels, automargin: true },
        shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: rows.length - 1.5, y1: rows.length - 1.5, line: { color: NH.colors.neutral, dash: 'dot', width: 1 } }],
        legend: { orientation: 'h', x: 0, y: 1.14 },
      }), NH.config);
    }).catch((error) => NH.fail(el, error));
  });

  // Exhibit J3: what chance alone gives for the pooled score, with our result
  NH.whenVisible(nullEl, (el) => {
    exhibitData().then((data) => {
      const h = data.hist;
      const centers = h.left.map((left) => left + h.width / 2);
      const inZone = (x) => x >= h.threshold;
      const bars = (keep, name, color, pattern) => ({
        type: 'bar', name,
        x: centers.filter((x) => keep(x)), y: h.count.filter((c, i) => keep(centers[i])), width: h.width,
        marker: { color, line: { color: 'rgba(0,0,0,0)', width: 0 }, pattern: { shape: pattern } },
        hovertemplate: '%{x:.2f} points: %{y} draws<extra></extra>',
      });
      const key = (name, color, dash, symbol) => ({
        type: 'scatter', mode: symbol ? 'markers' : 'lines', name, x: [null], y: [null],
        line: { color, dash, width: 3 }, marker: { color, symbol: symbol || 'circle', size: 12 },
      });
      const top = Math.max(...h.count) * 1.08;
      const line = (x, color, dash, width) => ({ type: 'line', x0: x, x1: x, y0: 0, y1: top, line: { color, dash, width } });
      return Plotly.newPlot(el, [
        bars((x) => !inZone(x), 'What chance alone gives', NH.colors.neutral, ''),
        bars(inZone, 'Significant zone (top 5 % of chance)', NH.colors.stamp, '/'),
        key('Our result', NH.colors.day, 'solid'),
        key('Smallest effect seen reliably', NH.colors.ink, 'dash'),
      ], NH.layout({
        height: 360, barmode: 'overlay', margin: { l: 16, r: 16, t: 34, b: 16 },
        xaxis: { title: { text: 'Pooled score of the six pairs (points)' }, zeroline: false },
        yaxis: { title: { text: 'Number of draws' }, range: [0, top], zeroline: false },
        shapes: [
          line(h.observed, NH.colors.day, 'solid', 3),
          line(h.detect, NH.colors.ink, 'dash', 2),
        ],
        legend: { orientation: 'h', x: 0, y: 1.2 },
      }), NH.config);
    }).catch((error) => NH.fail(el, error));
  });
});
