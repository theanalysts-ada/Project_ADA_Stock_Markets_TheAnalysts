/* Crowd chapter charts. The global deferred chart helpers finish before this listener runs. */
document.addEventListener('DOMContentLoaded', () => {
  const NH = window.NightHeist;
  const spikes = document.getElementById('chart-crowd-spikes');
  const excess = document.getElementById('chart-crowd-excess');
  const samples = Array.from(document.querySelectorAll('#crowd-sample button'));
  const selection = document.getElementById('crowd-selection');
  const exhibitData = () => NH.getJSON('crowd/exhibits.json');

  // Exhibit H: mean night and day returns around a spike, for the sample chosen with the buttons
  NH.whenVisible(spikes, (el) => {
    exhibitData().then((data) => {
      const draw = (button) => {
        const c = data.curves[button.dataset.sample];
        const label = button.textContent;
        selection.textContent = `${label} · ${c.events.toLocaleString('en-US')} spikes.`;
        const trace = (y, ci, name, color, dash, symbol) => ({
          type: 'scatter', mode: 'lines+markers', name, x: c.day, y,
          line: { color, dash, width: 2 }, marker: { color, symbol, size: 8 },
          error_y: { type: 'data', array: ci, color, thickness: 1.5, width: 4 },
          customdata: ci,
          hovertemplate: `${name}: %{y:.3f}% ± %{customdata:.3f}<extra></extra>`,
        });
        return Plotly.react(el, [
          trace(c.night, c.night_ci, 'Night (close to open)', NH.colors.night, 'solid', 'circle'),
          trace(c.day_mean, c.day_ci, 'Day (open to close)', NH.colors.day, 'dash', 'square'),
        ], NH.layout({
          height: 360, hovermode: 'x unified',
          xaxis: { title: { text: 'Sessions relative to the spike (day 0)' }, dtick: 1, zeroline: false },
          yaxis: { title: { text: 'Mean return (%)' }, ticksuffix: '%' },
          shapes: [{ type: 'line', x0: 0, x1: 0, yref: 'paper', y0: 0, y1: 1, line: { color: NH.colors.neutral, dash: 'dot', width: 1 } }],
          annotations: [{ x: 1, yref: 'paper', y: 1, text: 'the morning after', showarrow: false, yanchor: 'bottom', font: { color: NH.colors.muted, size: 12 } }],
        }), NH.config);
      };
      samples.forEach((b) => b.addEventListener('click', () => {
        NH.press(samples, b);
        draw(b).catch((error) => NH.fail(el, error));
      }));
      return draw(samples[0]);
    }).catch((error) => NH.fail(el, error));
  });

  // Exhibit I: day +1 minus the usual level, by size of the spike and by news
  NH.whenVisible(excess, (el) => {
    exhibitData().then((data) => {
      const labels = {
        'threshold 2': '×2 volume',
        'all spikes': '×3 volume',
        'threshold 5': '×5 volume',
        'with an 8-K': 'With an 8-K',
        'quiet (no 8-K)': 'Quiet, no 8-K',
      };
      const rows = data.excess;
      const x = rows.map((row) => labels[row.group] || row.group);
      const bars = (key, name, color, pattern) => ({
        type: 'bar', name, x, y: rows.map((row) => row[key]),
        marker: { color, line: { color, width: 1.5 }, pattern: { shape: pattern } },
        error_y: { type: 'data', array: rows.map((row) => row[`${key}_ci`]), color: NH.colors.ink, thickness: 1.2, width: 4 },
        customdata: rows.map((row) => [row.events, row[`${key}_ci`]]),
        hovertemplate: `${name}: %{y:+.3f} points ± %{customdata[1]:.3f}<extra></extra>`,
      });
      return Plotly.newPlot(el, [
        bars('night', 'Night after the spike', NH.colors.night, ''),
        bars('day', 'Day after the spike', NH.colors.day, '/'),
      ], NH.layout({
        height: 340, barmode: 'group', hovermode: 'x unified', margin: { l: 16, r: 16, t: 34, b: 16 },
        yaxis: { title: { text: 'Extra return on day +1 (points)' }, zeroline: true },
        shapes: [{ type: 'line', x0: 2.5, x1: 2.5, yref: 'paper', y0: 0, y1: 1, line: { color: NH.colors.neutral, dash: 'dot', width: 1 } }],
        annotations: [
          { x: 1, yref: 'paper', y: 1.02, text: 'size of the spike', showarrow: false, yanchor: 'bottom', font: { color: NH.colors.muted, size: 12 } },
          { x: 3.5, yref: 'paper', y: 1.02, text: '×3 spikes: with or without an 8-K', showarrow: false, yanchor: 'bottom', font: { color: NH.colors.muted, size: 12 } },
        ],
        legend: { orientation: 'h', x: 0, y: -0.18 },
      }), NH.config);
    }).catch((error) => NH.fail(el, error));
  });
});