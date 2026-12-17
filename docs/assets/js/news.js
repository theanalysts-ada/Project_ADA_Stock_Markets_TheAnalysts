/* News chapter charts. The global deferred chart helpers finish before this listener runs. */
document.addEventListener('DOMContentLoaded', () => {
  const NH = window.NightHeist;
  const timing = document.getElementById('chart-news-timing');
  const gaps = document.getElementById('chart-news-gaps');
  const exclusion = document.getElementById('news-exclusion');
  const dividends = document.getElementById('news-dividends');
  const selection = document.getElementById('news-selection');
  const types = document.getElementById('chart-news-types');
  const exhibitData = () => NH.getJSON('news/exhibits.json');

  // Night and day steps of the shared hues, darkened into the dark-mode lightness band (validated).
  const NIGHT = '#7399EE';
  const DAY = '#D08A1C';
  const SURFACE = '#0A0F1C';

  // The site loads plotly-basic (no polar charts), so the clock is drawn with filled scatter wedges.
  NH.whenVisible(timing, (el) => {
    exhibitData().then((data) => {
      const buttons = [...document.querySelectorAll('.news-clock-kind')];
      const label = { earnings: 'earnings 8-Ks', other: 'other 8-Ks' };
      // Radius = square root of the share, so wedge area (not length) is proportional to the share.
      // Same scale for both views, so they can be compared.
      const radius = Math.sqrt;
      const rmax = radius(1.1 * Math.max(...data.clock.map((row) => Math.max(row.earnings, row.other))));
      const point = (hour, r) => [r * Math.sin(hour * Math.PI / 12), r * Math.cos(hour * Math.PI / 12)];
      const clockTime = (hour) => `${String(Math.floor(hour) % 24).padStart(2, '0')}:${hour % 1 ? '30' : '00'}`;
      // NYSE trades 9:30 to 16:00 New York time.
      const isOpen = (hour) => hour >= 9.5 && hour < 16;
      const line = (points, color, width = 1) => ({
        type: 'scatter', mode: 'lines', x: points.map((p) => p[0]), y: points.map((p) => p[1]),
        line: { color, width }, hoverinfo: 'skip', showlegend: false,
      });
      const text = (points, labels, color, size = 12) => ({
        type: 'scatter', mode: 'text', x: points.map((p) => p[0]), y: points.map((p) => p[1]),
        text: labels, textfont: { color, size }, hoverinfo: 'skip', showlegend: false,
      });
      const rings = [1, 5, 10, 20].filter((share) => radius(share) < rmax);
      const frame = [
        ...rings.map((share) => line(Array.from({ length: 97 }, (_, i) => point(i / 4, radius(share))), NH.colors.grid)),
        text(rings.map((share) => point(0, radius(share))), rings.map((share) => `${share}%`), NH.colors.muted, 11),
        text([0, 3, 6, 9, 12, 15, 18, 21].map((h) => point(h, rmax * 1.14)), ['00:00', '03:00', '06:00', '09:00', '12:00', '15:00', '18:00', '21:00'], NH.colors.muted),
        // Outer arc over the trading session, labelled inside where the wedges are short.
        line(Array.from({ length: 27 }, (_, i) => point(9.5 + i / 4, rmax * 1.03)), DAY, 3),
        text([point(12.75, rmax * 0.82)], ['NYSE open<br>9:30–16:00'], NH.colors.ink, 12),
      ];
      const draw = (kind) => {
        const shown = { closed: false, open: false };
        const wedges = data.clock.map((row) => {
          const state = isOpen(row.hour) ? 'open' : 'closed';
          // A small angular gap separates neighbouring half-hours.
          const arc = Array.from({ length: 7 }, (_, i) => point(row.hour + 0.02 + i * 0.46 / 6, radius(row[kind])));
          const shape = [[0, 0], ...arc, [0, 0]];
          const wedge = {
            type: 'scatter', mode: 'lines', fill: 'toself', hoveron: 'fills',
            x: shape.map((p) => p[0]), y: shape.map((p) => p[1]),
            fillcolor: state === 'open' ? DAY : NIGHT, line: { width: 0, color: state === 'open' ? DAY : NIGHT },
            name: state === 'open' ? 'Market open' : 'Market closed', legendgroup: state, showlegend: !shown[state],
            text: `${clockTime(row.hour)}–${clockTime(row.hour + 0.5)} New York · ${row[kind].toFixed(1)}% of ${label[kind]}`,
            hoverinfo: 'text',
          };
          shown[state] = true;
          return wedge;
        });
        const peak = data.clock.reduce((best, row) => (row[kind] > best[kind] ? row : best));
        const callout = {
          ...text([point(peak.hour + 0.25, radius(peak[kind]) + rmax * 0.03)], [`${peak[kind].toFixed(1)}% in 30 min `], NH.colors.ink, 13),
          textposition: 'middle left',
        };
        const box = rmax * 1.25;
        return Plotly.react(el, [...frame, ...wedges, callout], NH.layout({
          height: 480, margin: { l: 8, r: 8, t: 8, b: 8 }, hovermode: 'closest',
          legend: { orientation: 'h', x: 0, y: 1.02 },
          xaxis: { range: [-box, box], visible: false, fixedrange: true },
          yaxis: { range: [-box, box], visible: false, fixedrange: true, scaleanchor: 'x' },
        }), NH.config);
      };
      buttons.forEach((button) => button.addEventListener('click', () => {
        NH.press(buttons, button);
        draw(button.dataset.kind).catch((error) => NH.fail(el, error));
      }));
      return draw('earnings');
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
        selection.textContent = `${current.sample} · ${mode} · ${current['gap (%)'].toFixed(1)}% per year (95% interval ${current['CI low'].toFixed(1)}% to ${current['CI high'].toFixed(1)}%). ${format(current['stock-days'])} stock-days over ${format(current.dates)} trading dates · ${current['coverage (%)'].toFixed(1)}% of baseline observations.`;
        if (current !== baseline) {
          const change = current['change (pp)'];
          const lower = current['change CI low'];
          const upper = current['change CI high'];
          const signed = (value) => (value > 0 ? '+' : '') + value.toFixed(2);
          selection.textContent += ` Paired change vs baseline: ${signed(change)} percentage points (95% interval ${signed(lower)} to ${signed(upper)}).`;
        }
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
          hovertemplate: '%{x:.1f}% annualised<br>%{customdata[0]:,} stock-days over %{customdata[1]:,} dates<br>%{customdata[2]:+.1f} pp versus baseline<extra></extra>',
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

  NH.whenVisible(types, (el) => {
    exhibitData().then((data) => {
      // Dot-and-interval plot, sorted by the overnight move; night and day sit just above and below each row.
      const rows = [...data.types].sort((a, b) => b.abs_night - a.abs_night);
      const trace = (half, name, color, symbol, offset) => ({
        type: 'scatter', mode: 'markers', name,
        x: rows.map((row) => row[`abs_${half}`]), y: rows.map((_, i) => i + offset),
        marker: { color, symbol, size: 10, line: { color: SURFACE, width: 2 } },
        error_x: {
          type: 'data', symmetric: false, color, thickness: 2, width: 0,
          array: rows.map((row) => row[`abs_${half}_high`] - row[`abs_${half}`]),
          arrayminus: rows.map((row) => row[`abs_${half}`] - row[`abs_${half}_low`]),
        },
        customdata: rows.map((row) => [row.type, row[`abs_${half}_low`], row[`abs_${half}_high`], row.filings, row.night_share]),
        hovertemplate: '<b>%{customdata[0]}</b><br>%{x:.0f} bp larger move (95% interval %{customdata[1]:.0f} to %{customdata[2]:.0f})'
          + '<br>%{customdata[3]:,} filings · %{customdata[4]:.0f}% filed at night<extra>%{fullData.name}</extra>',
      });
      return Plotly.newPlot(el, [
        trace('night', 'Filed at night → overnight move', NIGHT, 'circle', -0.17),
        trace('day', 'Filed in the day → intraday move', DAY, 'diamond', 0.17),
      ], NH.layout({
        height: 440, hovermode: 'closest', hoverdistance: 30,
        xaxis: { title: { text: 'Extra absolute move vs the average stock that date (bp)' }, zeroline: true, rangemode: 'tozero' },
        yaxis: {
          tickvals: rows.map((_, i) => i), ticktext: rows.map((row) => row.type),
          range: [rows.length - 0.4, -0.6], showgrid: false, zeroline: false, fixedrange: true,
        },
        legend: { orientation: 'h', x: 0, y: 1.1 },
      }), NH.config);
    }).catch((error) => NH.fail(el, error));
  });
});
