/* Verdict chapters (Part VII): the identity parade, before and after 2009, the cost slider,
   the witness game and the witness charts. Data: assets/data/verdict/verdict.json. */
document.addEventListener('DOMContentLoaded', () => {
  const NH = window.NightHeist;
  const data = () => NH.getJSON('verdict/verdict.json');
  const fmt = (x, d = 1) => (x > 0 ? '+' : '') + x.toFixed(d);

  // The case file: the stamp falls on the suspects board when it comes into view
  const file = document.getElementById('file-board');
  if (file) {
    file.classList.add('is-open');
    new IntersectionObserver((entries, observer) => {
      if (!entries[0].isIntersecting) return;
      setTimeout(() => file.classList.remove('is-open'), 400);
      observer.disconnect();
    }, { threshold: 0.3 }).observe(file);
  }

  // Exhibit L: the identity parade. Height of each suspect = its share of the gap (or night return) / its share of the nights
  const measures = Array.from(document.querySelectorAll('#parade-measure button'));
  const parade = document.getElementById('parade');
  const sheet = document.getElementById('rap-sheet');
  const TOP = 8;  // the height chart goes from ×0 to ×8
  const body = '<svg viewBox="0 0 50 122" aria-hidden="true"><circle cx="25" cy="12" r="10"/>'
    + '<path d="M14 26h22a8 8 0 0 1 8 8v30a3 3 0 0 1-6 0v-26h-2v80a4 4 0 0 1-8 0v-46h-6v46a4 4 0 0 1-8 0v-80h-2v26a3 3 0 0 1-6 0v-30a8 8 0 0 1 8-8z"/></svg>';
  const colour = { Crowd: 'crowd', 'Crowd, no 8-K': 'crowd', News: 'news', Macro: 'news' };
  const shown = { Macro: 'Macro (news)' };  // macro releases are tested with the news (Part IV)
  if (parade) {
    data().then(({ lineup }) => {
      const order = ['Crowd', 'Crowd, no 8-K', 'News', 'Risk', 'Macro', 'No suspect'];
      const rows = order.map((n) => lineup.find((s) => s.suspect === n));
      const ticks = Array.from({ length: TOP }, (_, i) => `<span class="tick" style="bottom:${(i + 1) / TOP * 100}%">×${i + 1}</span>`).join('');
      parade.innerHTML = `<div class="wall">${ticks}<span class="fair"></span>`
        + rows.map((s, i) => `<button type="button" class="suspect-col ${colour[s.suspect] || ''}" data-i="${i}">`
          + `<span class="value"></span><span class="figure">${body}</span></button>`).join('') + '</div>'
        + '<div class="placards">' + rows.map((s) => `<span>${shown[s.suspect] || s.suspect}</span>`).join('') + '</div>';
      const cols = Array.from(parade.querySelectorAll('.suspect-col'));
      let measure = 'gap';
      let picked = 0;
      const ratio = (s) => (measure === 'gap' ? s.ratio : s.night_return / s.nights);
      const read = () => {
        const s = rows[picked];
        const what = measure === 'gap' ? 'of the night − day gap' : 'of the night return';
        sheet.innerHTML = `<strong>${shown[s.suspect] || s.suspect}</strong> · ${s.nights.toFixed(1)}% of the stock-nights, `
          + `${s[measure].toFixed(1)}% ${what}: ×${ratio(s).toFixed(1)} its fair share.`
          + (measure === 'gap' ? ` Gap earned: ${s.earned.toFixed(2)} points a year [${s.low.toFixed(2)}; ${s.high.toFixed(2)}].` : '');
        cols.forEach((c, i) => c.setAttribute('aria-pressed', i === picked));
      };
      const draw = () => {
        rows.forEach((s, i) => {
          const r = ratio(s);
          cols[i].querySelector('.figure').style.height = Math.max(Math.min(r, TOP) / TOP * 100, 7) + '%';
          cols[i].querySelector('.value').textContent = '×' + r.toFixed(1);
          cols[i].setAttribute('aria-label', `${shown[s.suspect] || s.suspect}: ×${r.toFixed(1)} its fair share`);
        });
        read();
      };
      cols.forEach((c, i) => c.addEventListener('click', () => { picked = i; read(); }));
      measures.forEach((b) => b.addEventListener('click', () => { NH.press(measures, b); measure = b.dataset.measure; draw(); }));
      draw();
    }).catch((error) => NH.fail(parade, error));
  }

  // Exhibit M: the gap before and after 2009
  NH.whenVisible(document.getElementById('chart-before-after'), (el) => {
    data().then(({ stopped }) => {
      const x = stopped.map((b) => b.book);
      const bar = (key, name, color) => ({
        type: 'bar', name, x, y: stopped.map((b) => b[key]), marker: { color },
        customdata: stopped.map((b) => [b.change, b.low, b.high]),
        hovertemplate: `%{x}<br>${name}: %{y:.1f}% a year<br>change %{customdata[0]:+.1f} [%{customdata[1]:.1f}; %{customdata[2]:.1f}]<extra></extra>`,
      });
      return Plotly.newPlot(el, [bar('before', '1998–2008', NH.colors.neutral), bar('after', '2009–2020', NH.colors.night)],
        NH.layout({ height: 340, barmode: 'group', yaxis: { title: { text: 'Night − day gap (% a year)' }, ticksuffix: '%' } }),
        NH.config);
    }).catch((error) => NH.fail(el, error));
  });

  // VII.3a: the cost slider. $1 overnight after N nights at cost c: night × (1 − c)^N
  const cost = document.getElementById('cost');
  const label = document.getElementById('cost-label');
  const rows = document.getElementById('cost-rows');
  if (cost && rows) {
    const money = (x) => '$' + (x >= 100 ? Math.round(x).toLocaleString('en-US') : x.toFixed(2));
    const say = document.createElement('p');
    rows.after(say);
    data().then(({ wealth }) => {
      const lines = [
        ['SPY, held only at night', wealth.SPY, true],
        ['SPY, bought and held (one trade)', { night: wealth.SPY.buy_hold, nights: 0 }, false],
        ['Average stock, held only at night', wealth.Stocks, true],
        ['Average stock, bought and held', { night: wealth.Stocks.buy_hold, nights: 0 }, false],
      ];
      const draw = () => {
        const c = cost.value / 1e4;
        label.textContent = cost.value + ' bp';
        const value = (w) => w.night * (1 - c) ** w.nights;
        const pct = (v) => ((v - 1) * 100 > 0 ? '+' : '−') + Math.abs(Math.round((v - 1) * 100)) + '%';
        rows.innerHTML = '<dt>You start with</dt><dd>$1.00</dd>' + lines.map(([name, w]) => {
          const v = value(w);
          return `<dt>${name}</dt><dd class="${v >= 1 ? 'gain' : 'loss'}">${money(v)} <span>${v >= 1 ? '▲' : '▼'} ${pct(v)}</span></dd>`;
        }).join('');
        // Does trading every night still beat buying SPY once and holding it?
        const beats = value(wealth.SPY) > wealth.SPY.buy_hold;
        say.className = 'cost-verdict ' + (beats ? 'win' : 'lose');
        say.textContent = `At ${cost.value} bp, the SPY night ${beats ? 'still beats' : 'no longer beats'} buying and holding.`;
      };
      cost.addEventListener('input', draw);
      draw();
    }).catch((error) => { rows.textContent = 'The values could not be loaded.'; console.error(error); });
  }

  // VII.3b: play the witness. Real pairs of large stocks; one beat the average stock that night, one did not
  const game = document.getElementById('game');
  if (game) {
    const board = document.getElementById('game-board');
    const result = document.getElementById('game-result');
    const score = document.getElementById('game-score');
    const right = game.dataset.right;
    const tally = { rounds: 0, you: 0, witness: 0 };
    let pairs = [];
    let turn = -1;
    let done = false;
    let choice;
    const confirm = document.getElementById('game-confirm');
    const when = (d) => new Date(d + 'T12:00:00').toLocaleDateString('en-US', { weekday: 'short', day: 'numeric', month: 'short', year: 'numeric' });

    const reveal = (picked) => {
      if (done) return;
      done = true;
      const pair = pairs[turn];
      const best = pair.stocks[0].night > pair.stocks[1].night ? 0 : 1;
      const witness = pair.stocks[0].score > pair.stocks[1].score ? 0 : 1;
      board.querySelectorAll('.stock-card').forEach((card, i) => {
        const s = pair.stocks[i];
        card.disabled = true;
        const badges = [i === witness ? "Witness's pick" : '', i === picked ? 'Your pick' : ''].filter(Boolean).join(' · ');
        card.insertAdjacentHTML('beforeend', `<p class="witness-says">Witness: ${(100 * s.score).toFixed(0)}% chance to beat the average stock</p>
          <p class="outcome ${s.night >= 0 ? 'up' : 'down'}">Tonight: ${fmt(s.night, 2)}%${i === best ? ' · the better night' : ''}</p>
          <p class="badges">${badges}</p>`);
      });
      const lower = pair.stocks[witness].close < pair.stocks[1 - witness].close ? ' It chose the stock that closed lower in its day: its favourite clue.' : '';
      const said = (witness === best ? 'The witness was right.' : 'The witness was wrong this time.') + lower;
      confirm.disabled = true;
      if (picked === undefined) {
        result.textContent = said;
      } else {
        tally.rounds += 1;
        tally.you += picked === best;
        tally.witness += witness === best;
        result.textContent = (picked === best ? 'You were right. ' : 'You were wrong. ') + said;
        score.textContent = `You: ${tally.you} of ${tally.rounds} · Witness: ${tally.witness} of ${tally.rounds} · `
          + `Over thousands of real nights, the witness is right ${right}% of the time; a coin, 50%.`;
      }
    };

    const next = () => {
      turn = (turn + 1) % pairs.length;
      done = false;
      choice = undefined;
      confirm.disabled = true;
      result.textContent = '';
      const pair = pairs[turn];
      board.innerHTML = `<p class="small" style="grid-column: 1 / -1">Evening of ${when(pair.date)}, 16:00.</p>`;
      pair.stocks.forEach((s, i) => {
        const card = document.createElement('button');
        card.type = 'button';
        card.className = 'stock-card';
        card.setAttribute('aria-pressed', 'false');
        card.innerHTML = `<span class="ticker">${s.ticker}</span><span class="company">${s.name}</span><dl>
          <dt>Close in the day's range (0% = low)</dt><dd>${s.close}%</dd>
          <dt>Return of the day</dt><dd>${fmt(s.day, 2)}%</dd>
          <dt>Mean night, last month</dt><dd>${fmt(s.nights, 1)} bp</dd></dl>`;
        card.addEventListener('click', () => {
          if (done) return;
          choice = i;
          NH.press(Array.from(board.querySelectorAll('.stock-card')), card);
          confirm.disabled = false;
        });
        board.appendChild(card);
      });
    };

    NH.whenVisible(game, () => {
      data().then((d) => {
        pairs = d.pairs.slice().sort(() => Math.random() - 0.5);
        document.getElementById('game-next').addEventListener('click', next);
        document.getElementById('game-reveal').addEventListener('click', () => reveal());
        confirm.addEventListener('click', () => { if (choice !== undefined) reveal(choice); });
        next();
      }).catch((error) => NH.fail(board, error));
    });
  }

  // Exhibit N: AUC of the two witnesses each year
  NH.whenVisible(document.getElementById('chart-auc'), (el) => {
    data().then(({ auc }) => {
      const bar = (y, name, color) => ({ type: 'bar', name, x: auc.years, y, marker: { color },
        hovertemplate: `%{x}: AUC %{y:.3f}<extra>${name}</extra>` });
      return Plotly.newPlot(el, [bar(auc.logit, 'First witness (logistic regression)', NH.colors.neutral),
        bar(auc.boost, 'Sharper witness (gradient boosting)', NH.colors.night)], NH.layout({
        height: 340, barmode: 'group',
        yaxis: { title: { text: 'AUC' }, range: [0.45, 0.6] },
        xaxis: { dtick: 2 },
        shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 0.5, y1: 0.5, line: { color: NH.colors.day, dash: 'dash', width: 2 } }],
        annotations: [{ xref: 'paper', x: 0, y: 0.5, text: 'coin toss', showarrow: false, xanchor: 'left', yanchor: 'top', font: { color: NH.colors.day, size: 12 } }],
      }), NH.config);
    }).catch((error) => NH.fail(el, error));
  });

  // Exhibit O: the clues the witness relies on most
  NH.whenVisible(document.getElementById('chart-clues'), (el) => {
    data().then(({ importance }) => {
      const rows = importance.slice().reverse();
      return Plotly.newPlot(el, [{
        type: 'bar', orientation: 'h', x: rows.map((r) => r.drop), y: rows.map((r) => r.clue),
        marker: { color: rows.map((r, i) => (i === rows.length - 1 ? NH.colors.stamp : NH.colors.night)) },
        hovertemplate: '%{y}: the AUC drops by %{x:.4f} when shuffled<extra></extra>',
      }], NH.layout({ height: 340, xaxis: { title: { text: 'Drop in AUC when the clue is shuffled' } } }), NH.config);
    }).catch((error) => NH.fail(el, error));
  });

  // Exhibit P: the night and the next session of the stocks chosen
  NH.whenVisible(document.getElementById('chart-morning'), (el) => {
    data().then(({ night_after: rows }) => {
      const x = rows.map((r) => r.strategy);
      const bar = (key, name, color, pattern) => ({ type: 'bar', name, x, y: rows.map((r) => r[key]),
        marker: { color, pattern: { shape: pattern } }, hovertemplate: `%{x}: %{y:+.1f} bp<extra>${name}</extra>` });
      return Plotly.newPlot(el, [bar('night', 'The night', NH.colors.night, ''), bar('after', 'The next session', NH.colors.day, '/')],
        NH.layout({ height: 320, barmode: 'group', yaxis: { title: { text: 'Mean return (bp)' }, zeroline: true } }), NH.config);
    }).catch((error) => NH.fail(el, error));
  });

  // Exhibit Q: the break-even cost of the witness's large stocks, by period
  NH.whenVisible(document.getElementById('chart-periods'), (el) => {
    data().then(({ periods }) => Plotly.newPlot(el, [{
      type: 'bar', x: periods.map((p) => p.period), y: periods.map((p) => p.be), marker: { color: NH.colors.night },
      error_y: { type: 'data', symmetric: false, array: periods.map((p) => p.high - p.be), arrayminus: periods.map((p) => p.be - p.low),
        color: NH.colors.ink, thickness: 1.2, width: 6 },
      customdata: periods.map((p) => [p.low, p.high]),
      hovertemplate: '%{x}: %{y:.1f} bp [%{customdata[0]:.1f}; %{customdata[1]:.1f}]<extra></extra>',
    }], NH.layout({ height: 280, yaxis: { title: { text: 'Break-even cost (bp)' }, rangemode: 'tozero' } }), NH.config))
      .catch((error) => NH.fail(el, error));
  });
});
