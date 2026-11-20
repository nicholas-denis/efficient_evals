/* Charts and generated diagrams of the deck.
 *
 * Every number comes from window.SLIDE_DATA (data/slides_data.js, built by build_data.py).
 * A slide asks for a chart with an empty element:
 *
 *     <div class="chart" data-chart="history-arms" data-width="1100" data-height="300"></div>
 *
 * and this file fills it. Each chart also offers its numbers as a table (the "Table" button).
 * To add a chart: write a function in CHARTS that returns {figure, legend?, table?}.
 */
(function () {
  "use strict";

  const DATA = window.SLIDE_DATA;
  const css = getComputedStyle(document.documentElement);
  const token = (name, fallback) => css.getPropertyValue(name).trim() || fallback;
  const C = {
    ink: token("--ink", "#0b0b0b"),
    ink2: token("--ink-2", "#52514e"),
    muted: token("--muted", "#898781"),
    grid: token("--grid", "#e1e0d9"),
    axis: token("--axis", "#c3c2b7"),
    surface: token("--surface", "#fcfcfb"),
    wash: token("--wash", "#f0efec"),
    accent: token("--accent", "#2a78d6"),
    own: token("--arm-own", "#2a78d6"),
    borrowed: token("--arm-borrowed", "#eb6834"),
    mixed: token("--arm-mixed", "#1baf7a"),
    small: token("--size-small", "#86b6ef"),
    large: token("--size-large", "#1c5cab"),
    // categorical slots in order, for series that are not histories (the ranking figures)
    series1: token("--series-1", "#2a78d6"),
    series2: token("--series-2", "#eb6834"),
    series3: token("--series-3", "#1baf7a"),
  };

  // ---------------------------------------------------------------- data access

  const ROWS = DATA
    ? DATA.rows.values.map((v) => Object.fromEntries(DATA.rows.columns.map((c, i) => [c, v[i]])))
    : [];

  /** Rows matching every key of `query`: a value, a list of values, or a test. */
  function find(query) {
    return ROWS.filter((row) =>
      Object.entries(query).every(([key, want]) =>
        typeof want === "function"
          ? want(row[key])
          : Array.isArray(want)
            ? want.includes(row[key])
            : row[key] === want,
      ),
    );
  }

  const TASK = { gsm8k: "GSM8K", mmlu_pro: "MMLU-Pro" };
  const TASKS = ["gsm8k", "mmlu_pro"];
  const ARM = {
    borrowed: "Borrowed (downloaded)",
    own: "Own (19 run here)",
    mixed: "Mixed (both)",
    mixed_focus: "Mixed, focused draw",
  };
  const ARMS = ["borrowed", "own", "mixed"];
  const ARM_COLOR = { borrowed: C.borrowed, own: C.own, mixed: C.mixed };
  const SELECTOR = {
    srs: "Random sample",
    bestrand: "BestRand",
    tiny: "IRT anchors",
    anchors: "Anchor points",
  };
  const PREDICTOR = {
    irt: "IRT",
    factor: "factor model",
    ridge: "score-vector ridge",
    curve: "difficulty curve",
  };

  function methodLabel(row) {
    const chosen = SELECTOR[row.selector] + (row.extra ? " + 50 random" : "");
    if (row.predictor === "none") return `${chosen} · mean`;
    if (row.how === "p-IRT" || row.how === "gp-IRT") return `${chosen} · ${row.how}`;
    return `${chosen} · ${PREDICTOR[row.predictor]}, ${row.how}`;
  }

  // ---------------------------------------------------------------- formatting

  const none = (f) => (v) => (v == null || Number.isNaN(v) ? "–" : f(v));
  const pct = none((v) => `${(100 * v).toFixed(1)}%`);
  const pct0 = none((v) => `${Math.round(100 * v)}%`);
  const f2 = none((v) => v.toFixed(2));
  const f3 = none((v) => v.toFixed(3));
  const f4 = none((v) => v.toFixed(4));
  const signed = none((v) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(3));
  const int = none((v) => v.toLocaleString("en-US"));

  // ---------------------------------------------------------------- shared pieces

  function node(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text != null) el.textContent = text;
    return el;
  }

  /** Plot options every chart shares: inherited font, secondary ink for axes. */
  function frame(options) {
    return {
      style: {
        fontFamily: "inherit",
        fontSize: "13px",
        color: C.ink2,
        background: "transparent",
        overflow: "visible",
      },
      ...options,
    };
  }

  /** An HTML legend: [{label, color, kind: "dot" | "hollow" | "line"}]. */
  function legend(items) {
    const box = node("div", "chart-legend");
    for (const item of items) {
      const key = node("span", "key");
      const mark = node("span", item.kind === "line" ? "line" : item.kind === "hollow" ? "dot hollow" : "dot");
      if (item.kind === "hollow") mark.style.borderColor = item.color;
      else mark.style.background = item.color;
      key.append(mark, document.createTextNode(item.label));
      box.append(key);
    }
    return box;
  }
  const armLegend = (arms = ARMS) => arms.map((a) => ({ label: ARM[a], color: ARM_COLOR[a] }));
  // the reference line at efficiency 1 is named in the legend, not on the plot (no collisions)
  const unitLine = () => ({ label: "line at 1 = a plain random sample", color: C.ink, kind: "line" });
  // a surface-coloured halo keeps a label legible over grid lines and rules
  const halo = { stroke: C.surface, strokeWidth: 4, paintOrder: "stroke" };

  /** A table from {columns: [{key, label, format?, num?}], rows}. */
  function tableNode({ columns, rows }) {
    const table = node("table");
    const head = table.createTHead().insertRow();
    for (const col of columns) {
      const th = node("th", col.num ? "num" : "", col.label);
      head.append(th);
    }
    const body = table.createTBody();
    for (const row of rows) {
      const tr = body.insertRow();
      for (const col of columns) {
        const value = typeof col.key === "function" ? col.key(row) : row[col.key];
        const td = tr.insertCell();
        td.textContent = col.format ? col.format(value) : value ?? "–";
        if (col.num) td.className = "num";
      }
    }
    return table;
  }

  const COLUMNS = {
    task: { key: (r) => TASK[r.task], label: "Benchmark" },
    arm: { key: (r) => ARM[r.arm], label: "History" },
    method: { key: methodLabel, label: "Method" },
    used: { key: "used", label: "Items", num: true },
    interval: { key: (r) => (r.interval ? `${r.interval} (${r.kind})` : "none"), label: "Interval" },
    mae: { key: "mae", label: "MAE", format: f4, num: true },
    eff: { key: "eff", label: "Efficiency", format: f2, num: true },
    cov: { key: "cov", label: "Coverage", format: pct, num: true },
    width: { key: "width", label: "Width", format: f3, num: true },
    bias: { key: "bias", label: "Bias", format: signed, num: true },
  };
  const cols = (...names) => names.map((n) => COLUMNS[n]);

  // ---------------------------------------------------------------- charts

  const CHARTS = {};

  /** One benchmark: full scores of the downloaded history against the models run here. */
  CHARTS["history-strip"] = (el, { width = 1100, height = 150 }) => {
    const task = el.dataset.task;
    const history = DATA.history[task];
    const facts = DATA.facts[task];
    const old = history.scores.map((score) => ({ lane: "old", score }));
    const pool = DATA.pool.map((m) => ({ lane: "new", score: m[task], model: m.short }));
    const lanes = {
      old: `Downloaded: ${int(history.systems)} systems`,
      new: `Run here: ${pool.length} models`,
    };
    // thousands of ticks need a faint stroke for density to show; dozens can be darker
    const opacity = Math.min(0.5, Math.max(0.05, 25 / history.systems));
    const above = facts.pool_above_all_history;
    const figure = Plot.plot(
      frame({
        width,
        height,
        marginLeft: 230,
        marginRight: 16,
        marginTop: 22,
        marginBottom: 34,
        x: { domain: [0, 1], grid: true, label: `${TASK[task]}: score on all ${int(history.items)} items →`, labelAnchor: "right" },
        y: { domain: ["old", "new"], tickFormat: (d) => lanes[d], label: null, tickSize: 0, padding: 0.2 },
        marks: [
          Plot.tickX(old, { x: "score", y: "lane", stroke: C.borrowed, strokeOpacity: opacity, strokeWidth: 1.5 }),
          Plot.tickX(pool, {
            x: "score", y: "lane", stroke: C.own, strokeWidth: 2,
            channels: { Model: "model", Score: (d) => f3(d.score) }, tip: { format: { x: false, y: false } },
          }),
          Plot.ruleX([facts.history_max], { stroke: C.ink2, strokeWidth: 1 }),
          Plot.text([facts.history_max], {
            x: (d) => d, frameAnchor: "top", dy: -12, textAnchor: "end", dx: -4, fill: C.ink2,
            text: (d) => `best downloaded system: ${d.toFixed(2)}`,
          }),
          // in the lane of the models run here, just left of them (and of the rule)
          Plot.text([Math.min(facts.pool_min, facts.history_max)], {
            x: (d) => d, y: () => "new", textAnchor: "end", dx: -10, fill: C.ink,
            text: () =>
              above === pool.length
                ? `all ${above} are above the best downloaded system →`
                : `${above} of ${pool.length} are above the best downloaded system`,
          }),
        ],
      }),
    );
    const summary = (lane, scores, count) => ({
      lane, count, min: d3.min(scores), median: d3.median(scores), max: d3.max(scores),
    });
    return {
      figure,
      table: {
        columns: [
          { key: "lane", label: TASK[task] },
          { key: "count", label: "Systems", format: int, num: true },
          { key: "min", label: "Lowest", format: f3, num: true },
          { key: "median", label: "Median", format: f3, num: true },
          { key: "max", label: "Highest", format: f3, num: true },
        ],
        rows: [
          summary(`Downloaded (${history.source})`, history.scores, history.systems),
          summary("Run here", pool.map((d) => d.score), pool.length),
        ],
      },
    };
  };

  /** The models run here: MMLU-Pro against GSM8K. */
  CHARTS["pool-scatter"] = (el, { width = 560, height = 420 }) => {
    const pool = DATA.pool;
    // a few labels, where there is room: the extremes and the outliers
    const left = new Set(["gpt-5.4-nano", "phi-4", "qwen3-32b"]);
    const right = new Set(["gemini-4-argon", "Muse-Glimmer-30B"]);
    const figure = Plot.plot(
      frame({
        width,
        height,
        marginLeft: 52,
        marginBottom: 42,
        marginRight: 16,
        marginTop: 30,
        x: { label: "MMLU-Pro score →", grid: true, domain: [0.68, 0.95] },
        y: { label: "↑ GSM8K score", grid: true, domain: [0.905, 0.99] },
        marks: [
          Plot.dot(pool, {
            x: "mmlu_pro", y: "gsm8k", r: 5.5, fill: C.own, stroke: C.surface, strokeWidth: 2,
            channels: { Model: "short", GSM8K: (d) => f3(d.gsm8k), "MMLU-Pro": (d) => f3(d.mmlu_pro) },
            tip: { format: { x: false, y: false } },
          }),
          Plot.text(pool.filter((d) => left.has(d.short)), {
            x: "mmlu_pro", y: "gsm8k", text: "short", dx: 9, textAnchor: "start", fill: C.ink2,
          }),
          Plot.text(pool.filter((d) => right.has(d.short)), {
            x: "mmlu_pro", y: "gsm8k", text: "short", dx: -9, textAnchor: "end", fill: C.ink2,
          }),
        ],
      }),
    );
    return {
      figure,
      table: {
        columns: [
          { key: "short", label: "Model" },
          { key: "provider", label: "Served by" },
          { key: "gsm8k", label: "GSM8K", format: f3, num: true },
          { key: "mmlu_pro", label: "MMLU-Pro", format: f3, num: true },
        ],
        rows: [...pool].sort((a, b) => b.mmlu_pro - a.mmlu_pro),
      },
    };
  };

  /** The plain mean of a random sample: coverage of each interval, at 30 and 100 items. */
  CHARTS["interval-coverage"] = (el, { width = 1100, height = 250 }) => {
    const rows = find({ arm: "mixed", method: "srs", n: [30, 100], interval: ["t", "wilson", "exact"] });
    const name = { t: "t (textbook)", wilson: "Wilson", exact: "Exact" };
    const spans = d3
      .groups(rows, (r) => r.task, (r) => r.interval)
      .flatMap(([task, byInterval]) =>
        byInterval.map(([interval, rs]) => ({ task, interval, lo: d3.min(rs, (r) => r.cov), hi: d3.max(rs, (r) => r.cov) })),
      );
    const worst = d3.least(rows, (r) => r.cov);
    const figure = Plot.plot(
      frame({
        width,
        height,
        marginLeft: 100,
        marginRight: 20,
        marginTop: 34,
        marginBottom: 40,
        fx: { domain: TASKS, tickFormat: (t) => TASK[t], label: null, padding: 0.1 },
        x: { domain: [0.6, 1], grid: true, tickFormat: ".0%", label: "Share of 95% intervals that contain the true score →", labelAnchor: "right" },
        y: { domain: ["t", "wilson", "exact"], tickFormat: (d) => name[d], label: null, tickSize: 0, padding: 0.3 },
        color: { type: "ordinal", domain: [30, 100], range: [C.small, C.large] },
        marks: [
          Plot.ruleX([0.95], { stroke: C.ink, strokeWidth: 1.2 }),
          Plot.text([0.95], { x: (d) => d, frameAnchor: "top", dy: -10, text: () => "95% target", fill: C.ink }),
          Plot.ruleY(spans, { fx: "task", y: "interval", x1: "lo", x2: "hi", stroke: C.axis, strokeWidth: 2 }),
          Plot.dot(rows, {
            fx: "task", x: "cov", y: "interval", fill: "n", r: 7, stroke: C.surface, strokeWidth: 2,
            channels: { Interval: (r) => name[r.interval], Items: "n", Coverage: (r) => pct(r.cov), Width: (r) => f3(r.width) },
            tip: { format: { x: false, y: false, fx: false, fill: false } },
          }),
          Plot.text([worst], { fx: "task", x: "cov", y: "interval", text: (r) => pct0(r.cov), dy: -15, fill: C.ink, fontWeight: 650 }),
        ],
      }),
    );
    return {
      figure,
      legend: legend([
        { label: "30 items", color: C.small },
        { label: "100 items", color: C.large },
      ]),
      table: {
        columns: [COLUMNS.task, { key: "n", label: "Items", num: true }, { key: (r) => name[r.interval], label: "Interval" }, COLUMNS.cov, COLUMNS.width],
        rows,
      },
    };
  };

  /** A random sample of 100 with each predictor: efficiency under each history. */
  CHARTS["history-arms"] = (el, { width = 1100, height = 300 }) => {
    const methods = [
      ["srs-ridge", "Score-vector ridge · corrected"],
      ["srs-curve", "Difficulty curve · corrected"],
      ["srs-irt", "IRT · corrected"],
      ["srs-factor", "Factor model · corrected"],
      ["srs-p-irt", "IRT · p-IRT (no correction)"],
    ];
    const label = Object.fromEntries(methods);
    const rows = find({ arm: ARMS, method: methods.map((m) => m[0]), n: 100, main: true });
    const spans = d3
      .groups(rows, (r) => r.task, (r) => r.method)
      .flatMap(([task, byMethod]) =>
        byMethod.map(([method, rs]) => ({ task, method, lo: d3.min(rs, (r) => r.eff), hi: d3.max(rs, (r) => r.eff) })),
      );
    const offset = { borrowed: -8, own: 8, mixed: 0 }; // so equal values stay visible
    const story = rows.filter((r) => r.task === "gsm8k" && r.method === "srs-ridge");
    const figure = Plot.plot(
      frame({
        width,
        height,
        marginLeft: 220,
        marginRight: 20,
        marginTop: 34,
        marginBottom: 40,
        fx: { domain: TASKS, tickFormat: (t) => TASK[t], label: null, padding: 0.08 },
        x: { domain: [0.4, 2.2], grid: true, label: "Efficiency: worth this many times its items in random items →", labelAnchor: "right" },
        y: { domain: methods.map((m) => m[0]), tickFormat: (m) => label[m], label: null, tickSize: 0, padding: 0.35 },
        color: { domain: ARMS, range: ARMS.map((a) => ARM_COLOR[a]) },
        marks: [
          Plot.ruleX([1], { stroke: C.ink, strokeWidth: 1.2 }),
          Plot.ruleY(spans, { fx: "task", y: "method", x1: "lo", x2: "hi", stroke: C.axis, strokeWidth: 2 }),
          ...ARMS.map((arm) =>
            Plot.text(story.filter((r) => r.arm === arm), {
              fx: "task", x: "eff", y: "method", dy: offset[arm], dx: 11, textAnchor: "start",
              text: (r) => f2(r.eff), fill: C.ink, fontWeight: 650, ...halo,
            }),
          ),
          ...ARMS.map((arm) =>
            Plot.dot(rows.filter((r) => r.arm === arm), {
              fx: "task", x: "eff", y: "method", dy: offset[arm], fill: "arm", r: 6.5, stroke: C.surface, strokeWidth: 2,
              channels: { Method: (r) => label[r.method], History: (r) => ARM[r.arm], Efficiency: (r) => f2(r.eff), Coverage: (r) => pct(r.cov), MAE: (r) => f4(r.mae) },
              tip: { format: { x: false, y: false, fx: false, fill: false } },
            }),
          ),
        ],
      }),
    );
    return {
      figure,
      legend: legend([...armLegend(), unitLine()]),
      table: { columns: cols("task", "arm", "method", "eff", "cov", "width", "mae"), rows },
    };
  };

  /** Predictions alone (plug-in) against predictions corrected by the sample. */
  CHARTS["plugin-vs-corrected"] = (el, { width = 1100, height = 250 }) => {
    const predictor = el.dataset.predictor || "ridge";
    const rows = find({ arm: ARMS, method: [`srs-${predictor}`, `srs-${predictor}-plug-in`], n: 100, main: true })
      .map((r) => ({ ...r, plugin: r.how === "plug-in" }));
    // a plug-in's label goes on the side away from its corrected partner
    const partner = new Map(rows.filter((r) => !r.plugin).map((r) => [`${r.task}|${r.arm}`, r.eff]));
    const below = (r) => r.eff < partner.get(`${r.task}|${r.arm}`);
    const spans = d3
      .groups(rows, (r) => r.task, (r) => r.arm)
      .flatMap(([task, byArm]) =>
        byArm.map(([arm, rs]) => ({ task, arm, lo: d3.min(rs, (r) => r.eff), hi: d3.max(rs, (r) => r.eff) })),
      );
    const tip = {
      channels: {
        History: (r) => ARM[r.arm], Estimate: (r) => (r.plugin ? "plug-in (no interval)" : "corrected"),
        Efficiency: (r) => f2(r.eff), Bias: (r) => signed(r.bias), Coverage: (r) => pct(r.cov),
      },
      tip: { format: { x: false, y: false, fx: false, fill: false, stroke: false } },
    };
    const figure = Plot.plot(
      frame({
        width,
        height,
        marginLeft: 170,
        marginRight: 20,
        marginTop: 34,
        marginBottom: 40,
        fx: { domain: TASKS, tickFormat: (t) => TASK[t], label: null, padding: 0.08 },
        x: { domain: [0, 2.5], grid: true, label: "Efficiency →", labelAnchor: "right" },
        y: { domain: ARMS, tickFormat: (a) => ARM[a], label: null, tickSize: 0, padding: 0.3 },
        color: { domain: ARMS, range: ARMS.map((a) => ARM_COLOR[a]) },
        marks: [
          Plot.ruleX([1], { stroke: C.ink, strokeWidth: 1.2 }),
          Plot.ruleY(spans, { fx: "task", y: "arm", x1: "lo", x2: "hi", stroke: C.axis, strokeWidth: 2 }),
          Plot.text(rows.filter((r) => r.plugin && below(r)), {
            fx: "task", x: "eff", y: "arm", dx: -12, textAnchor: "end", text: (r) => f2(r.eff), fill: C.ink2, ...halo,
          }),
          Plot.text(rows.filter((r) => r.plugin && !below(r)), {
            fx: "task", x: "eff", y: "arm", dx: 12, textAnchor: "start", text: (r) => f2(r.eff), fill: C.ink2, ...halo,
          }),
          Plot.dot(rows.filter((r) => !r.plugin), {
            fx: "task", x: "eff", y: "arm", fill: "arm", r: 7, stroke: C.surface, strokeWidth: 2, ...tip,
          }),
          Plot.dot(rows.filter((r) => r.plugin), {
            fx: "task", x: "eff", y: "arm", stroke: "arm", fill: C.surface, r: 6, strokeWidth: 2.5, ...tip,
          }),
        ],
      }),
    );
    return {
      figure,
      legend: legend([
        ...armLegend(),
        { label: "filled: corrected, with an interval", color: C.ink2 },
        { label: "hollow: plug-in, no interval (value shown)", color: C.ink2, kind: "hollow" },
        unitLine(),
      ]),
      table: { columns: cols("task", "arm", "method", "eff", "bias", "cov", "mae"), rows },
    };
  };

  /** Every method at 100 items: how efficient, and how honest its interval. */
  CHARTS["accuracy-honesty"] = (el, { width = 1100, height = 380 }) => {
    const arm = el.dataset.arm || "mixed";
    const rows = find({ arm, used: 100, main: true }).filter((r) => r.cov != null);
    const named = {
      "srs": "random sample · mean",
      "srs-ridge": "random sample · ridge, corrected",
      "tiny-p-irt": "IRT anchors · p-IRT",
      "anchors-gp-irt": "anchor points · gp-IRT",
    };
    // labels sit in a column over the empty left of each panel, spread apart in y, each with a
    // leader line to its point: the points themselves are too crowded to label in place
    const column = 0.8;
    const gap = 0.32;
    const labels = TASKS.flatMap((task) => {
      const mine = rows.filter((r) => r.task === task && named[r.method]).sort((a, b) => a.eff - b.eff);
      let last = -Infinity;
      return mine.map((r) => {
        const y = Math.max(r.eff, last + gap);
        last = y;
        return { task, y, x: r.cov, eff: r.eff, text: named[r.method] };
      });
    });
    const tip = {
      channels: {
        Method: methodLabel, Efficiency: (r) => f2(r.eff), Coverage: (r) => pct(r.cov),
        Interval: (r) => `${r.interval} (${r.kind})`, MAE: (r) => f4(r.mae),
      },
      tip: { format: { x: false, y: false, fx: false } },
    };
    const figure = Plot.plot(
      frame({
        width,
        height,
        marginLeft: 50,
        marginRight: 30,
        marginTop: 26,
        marginBottom: 42,
        fx: { domain: TASKS, tickFormat: (t) => TASK[t], label: null, padding: 0.08 },
        x: { domain: [0.3, 1.02], grid: true, tickFormat: ".0%", label: "Coverage of the 95% interval →", labelAnchor: "right" },
        y: { domain: [0, 3.8], grid: true, label: "↑ Efficiency" },
        marks: [
          Plot.rect([0], { x1: 0.93, x2: 0.97, fill: C.wash }),
          Plot.ruleY([1], { stroke: C.ink2, strokeWidth: 1 }),
          Plot.ruleX([0.95], { stroke: C.ink, strokeWidth: 1.2 }),
          Plot.link(labels, {
            fx: "task", x1: () => column, y1: "y", x2: "x", y2: "eff", stroke: C.muted, strokeWidth: 1,
          }),
          Plot.dot(rows.filter((r) => r.kind === "assumed"), {
            fx: "task", x: "cov", y: "eff", stroke: C.ink2, fill: C.surface, r: 5, strokeWidth: 1.8, ...tip,
          }),
          Plot.dot(rows.filter((r) => r.kind === "design"), {
            fx: "task", x: "cov", y: "eff", fill: C.accent, stroke: C.surface, r: 6.5, strokeWidth: 2, ...tip,
          }),
          Plot.text(labels, {
            fx: "task", x: () => column, y: "y", text: "text", textAnchor: "end", dx: -5, fill: C.ink, ...halo,
          }),
        ],
      }),
    );
    return {
      figure,
      legend: legend([
        { label: "design-based interval (rests on the random draw)", color: C.accent },
        { label: "assumed interval (treats chosen items as random)", color: C.ink2, kind: "hollow" },
        { label: "band: 93–97% coverage", color: C.axis },
      ]),
      table: {
        columns: cols("task", "method", "interval", "eff", "cov", "width", "mae"),
        rows: [...rows].sort((a, b) => d3.ascending(a.task, b.task) || b.eff - a.eff),
      },
    };
  };

  /** A seed plus 50 random items against the same total all drawn at random. */
  CHARTS["seed-vs-random"] = (el, { width = 1100, height = 260 }) => {
    const arm = el.dataset.arm || "mixed";
    const methods = [
      ["srs-ridge", "All random"],
      ["bestrand+50-ridge", "BestRand seed + 50 random"],
      ["tiny+50-ridge", "IRT-anchor seed + 50 random"],
      ["anchors+50-ridge", "Anchor-point seed + 50 random"],
    ];
    const label = Object.fromEntries(methods);
    const rows = find({ arm, method: methods.map((m) => m[0]), used: [80, 150], main: true });
    const offset = { 80: -6, 150: 6 };
    const figure = Plot.plot(
      frame({
        width,
        height,
        marginLeft: 220,
        marginRight: 20,
        marginTop: 34,
        marginBottom: 40,
        fx: { domain: TASKS, tickFormat: (t) => TASK[t], label: null, padding: 0.08 },
        x: { domain: [0.4, 2.2], grid: true, label: "Efficiency against a random sample of the same total →", labelAnchor: "right" },
        y: { domain: methods.map((m) => m[0]), tickFormat: (m) => label[m], label: null, tickSize: 0, padding: 0.35 },
        color: { type: "ordinal", domain: [80, 150], range: [C.small, C.large] },
        marks: [
          Plot.ruleX([1], { stroke: C.ink, strokeWidth: 1.2 }),
          ...[80, 150].map((used) =>
            Plot.dot(rows.filter((r) => r.used === used), {
              fx: "task", x: "eff", y: "method", dy: offset[used], fill: "used", r: 6.5, stroke: C.surface, strokeWidth: 2,
              channels: { Method: (r) => label[r.method], Items: "used", Efficiency: (r) => f2(r.eff), Coverage: (r) => pct(r.cov), Width: (r) => f3(r.width) },
              tip: { format: { x: false, y: false, fx: false, fill: false } },
            }),
          ),
        ],
      }),
    );
    return {
      figure,
      legend: legend([
        { label: "80 items in all (seed of 30)", color: C.small },
        { label: "150 items in all (seed of 100)", color: C.large },
        unitLine(),
      ]),
      table: { columns: cols("task", "method", "used", "eff", "cov", "width", "mae"), rows },
    };
  };

  /** The overview table: selected methods at 100 items, under a chosen history. */
  const OVERVIEW = [
    { method: "srs", interval: "wilson" },
    { method: "bestrand", interval: "wilson" },
    { method: "tiny", interval: "wilson" },
    { method: "anchors", interval: "wilson" },
    { sep: true, method: "srs-ridge" },
    { method: "srs-curve" },
    { method: "srs-p-irt" },
    { sep: true, method: "tiny-p-irt" },
    { method: "anchors-gp-irt" },
  ];

  CHARTS["overview"] = (el) => {
    const wrap = node("div");
    const bar = node("div", "chart-legend");
    const buttons = {};
    const holder = node("div");
    const draw = (arm) => {
      for (const [a, b] of Object.entries(buttons)) b.setAttribute("aria-pressed", String(a === arm));
      holder.replaceChildren(overviewTable(arm));
    };
    bar.append(node("span", "", "History:"));
    for (const arm of ARMS) {
      const b = node("button", "arm-button", ARM[arm]);
      b.type = "button";
      b.addEventListener("click", () => draw(arm));
      buttons[arm] = b;
      bar.append(b);
    }
    wrap.append(bar, holder);
    draw(el.dataset.arm || "mixed");
    return { figure: wrap };
  };

  function overviewTable(arm) {
    const table = node("table", "results");
    const head = table.createTHead();
    const top = head.insertRow();
    top.append(node("th", "", ""), node("th", "", ""));
    for (const task of TASKS) {
      const th = node("th", "group", TASK[task]);
      th.colSpan = 4;
      top.append(th);
    }
    const second = head.insertRow();
    second.append(node("th", "", "Method (100 items)"), node("th", "", "Interval"));
    for (const _ of TASKS) for (const h of ["MAE", "Efficiency", "Coverage", "Width"]) second.append(node("th", "", h));
    const body = table.createTBody();
    const cell = (tr, text, className = "") => {
      const td = tr.insertCell();
      td.textContent = text;
      if (className) td.className = className;
      return td;
    };
    const picked = OVERVIEW.map((spec) => {
      const byTask = Object.fromEntries(
        TASKS.map((task) => {
          const rows = find({ arm, task, method: spec.method, n: 100 });
          const row = spec.interval ? rows.find((r) => r.interval === spec.interval) : rows.find((r) => r.main);
          return [task, row];
        }),
      );
      return { spec, byTask };
    });
    const best = Object.fromEntries(TASKS.map((t) => [t, d3.max(picked, (p) => p.byTask[t]?.eff)]));
    for (const { spec, byTask } of picked) {
      const any = byTask.gsm8k || byTask.mmlu_pro;
      if (!any) continue;
      const tr = body.insertRow();
      if (spec.sep) tr.className = "sep";
      cell(tr, methodLabel(any));
      cell(tr, any.interval ? `${any.interval} · ${any.kind}` : "none", "interval");
      for (const task of TASKS) {
        const r = byTask[task];
        if (!r) {
          for (let i = 0; i < 4; i++) cell(tr, "–");
          continue;
        }
        cell(tr, f4(r.mae));
        cell(tr, f2(r.eff), r.eff === best[task] ? "best" : "");
        const off = r.cov != null && (r.cov < 0.93 || r.cov > 0.97);
        cell(tr, pct(r.cov), off ? (r.cov < 0.93 ? "off low" : "off") : "");
        cell(tr, f3(r.width));
      }
    }
    return table;
  }

  // ---------------------------------------------------------------- ranking (reports/ranking.html, sections 3 and 4)

  const columnar = (t) => t.values.map((v) => Object.fromEntries(t.columns.map((c, i) => [c, v[i]])));
  const RANK = DATA && DATA.ranking ? columnar(DATA.ranking.rows) : [];
  const GAPS = DATA && DATA.ranking ? columnar(DATA.ranking.gaps) : [];
  // the ranking page's default comparison and colours: its reference and three methods
  const RANK_SERIES = [
    { method: "srs", label: "Random sample · mean (reference)", color: C.ink2 },
    { method: "srs-ridge", label: "Random sample · score-vector ridge, corrected", color: C.series1 },
    { method: "tiny-gp-irt", label: "IRT anchors · gp-IRT", color: C.series2 },
    { method: "anchors", label: "Anchor points · mean", color: C.series3 },
  ];
  const RANK_NAME = Object.fromEntries(RANK_SERIES.map((s) => [s.method, s.label]));
  const RANK_COLOR = { domain: RANK_SERIES.map((s) => s.method), range: RANK_SERIES.map((s) => s.color) };
  // side by side at each x, so that equal values and their whiskers stay visible
  const RANK_OFFSET = Object.fromEntries(RANK_SERIES.map((s, k) => [s.method, (k - 1.5) * 5]));
  const rankLegend = (extra) => legend([...RANK_SERIES.map((s) => ({ label: s.label, color: s.color })), extra]);

  /** One line per method: whiskers, a 2px line, dots with a surface ring. `facets` names the
   *  facet channels (benchmarks across; optionally the number of items down). */
  function rankMarks(rows, x, y, lo, hi, tip, facets = { fx: "task" }) {
    return RANK_SERIES.flatMap((s) => {
      const mine = rows.filter((r) => r.method === s.method);
      const dx = RANK_OFFSET[s.method];
      return [
        Plot.ruleX(mine, { ...facets, x, y1: lo, y2: hi, dx, stroke: "method", strokeWidth: 1.5, strokeOpacity: 0.5 }),
        Plot.line(mine, { ...facets, x, y, dx, stroke: "method", strokeWidth: 2 }),
        Plot.dot(mine, { ...facets, x, y, dx, fill: "method", r: 4.5, stroke: C.surface, strokeWidth: 2, ...tip }),
      ];
    });
  }

  /** Section 3: Kendall's tau (near-ties dropped) against the number of items used. */
  CHARTS["ranking-items"] = (el, { width = 1150, height = 330 }) => {
    const rows = RANK.filter((r) => RANK_NAME[r.method]);
    const items = [...new Set(RANK.map((r) => r.n_used))].sort((a, b) => a - b);
    const tip = {
      channels: {
        Method: (r) => RANK_NAME[r.method], Items: "n_used", Tau: (r) => f3(r.tau_far),
        "95% interval": (r) => `${f3(r.tau_far_lo)} to ${f3(r.tau_far_hi)}`, "True best ranked first": (r) => pct0(r.top1),
      },
      tip: { format: { x: false, y: false, fx: false, fill: false } },
    };
    const figure = Plot.plot(
      frame({
        width,
        height,
        marginLeft: 52,
        marginRight: 20,
        marginTop: 30,
        marginBottom: 42,
        fx: { domain: TASKS, tickFormat: (t) => TASK[t], label: null, padding: 0.1 },
        x: { type: "log", domain: [items[0] * 0.85, items[items.length - 1] * 1.12], ticks: items, tickFormat: (d) => String(d), grid: true, label: "Items used →", labelAnchor: "right" },
        y: { grid: true, nice: true, label: "↑ Kendall's tau, near-ties dropped" },
        color: RANK_COLOR,
        marks: rankMarks(rows, "n_used", "tau_far", "tau_far_lo", "tau_far_hi", tip),
      }),
    );
    return {
      figure,
      legend: rankLegend({ label: "whiskers: 95% intervals over the 10 splits", color: C.axis, kind: "line" }),
      table: {
        columns: [
          COLUMNS.task, { key: (r) => RANK_NAME[r.method], label: "Method" }, { key: "n_used", label: "Items", num: true },
          { key: "tau_far", label: "Tau", format: f3, num: true },
          { key: (r) => `${f3(r.tau_far_lo)} to ${f3(r.tau_far_hi)}`, label: "95% interval" },
        ],
        rows: [...rows].sort((a, b) => d3.ascending(a.task, b.task) || d3.ascending(RANK_SERIES.findIndex((s) => s.method === a.method), RANK_SERIES.findIndex((s) => s.method === b.method)) || a.n_used - b.n_used),
      },
    };
  };

  /** Section 4: share of pairs put in the right order, by their true gap. `data-n` is one number
   *  of items, or several ("30,100"): one row of panels each, benchmarks across. */
  CHARTS["ranking-gaps"] = (el, { width = 1150, height = 330 }) => {
    const ns = String(el.dataset.n || "100").split(",").map(Number);
    const several = ns.length > 1;
    const short = (gap) => gap.replace(" to ", "–").replace("under ", "< ").replace(" or more", "+");
    const labels = DATA.ranking.gap_labels.map(short);
    const rows = GAPS.filter((g) => RANK_NAME[g.method] && ns.includes(g.n_used)).map((g) => ({ ...g, label: short(g.gap) }));
    for (const n of ns) {
      if (!rows.some((r) => r.n_used === n)) throw new Error(`the ranking study has no gaps at ${n} items`);
    }
    const tip = {
      channels: {
        Method: (r) => RANK_NAME[r.method], Items: "n_used", "True gap": "gap", "In the right order": (r) => pct0(r.right),
        "95% interval": (r) => `${pct0(r.right_lo)} to ${pct0(r.right_hi)}`, Pairs: "pairs",
      },
      tip: { format: { x: false, y: false, fx: false, fy: false, fill: false } },
    };
    const lowest = Math.min(0.4, d3.min(rows, (r) => r.right_lo));
    const facets = several ? { fx: "task", fy: "n_used" } : { fx: "task" };
    const figure = Plot.plot(
      frame({
        width,
        height,
        marginLeft: 52,
        marginRight: several ? 84 : 20,
        marginTop: 30,
        marginBottom: 42,
        fx: { domain: TASKS, tickFormat: (t) => (several ? TASK[t] : `${TASK[t]} · ${ns[0]} items`), label: null, padding: 0.1 },
        ...(several ? { fy: { domain: ns, tickFormat: (n) => `${n} items`, label: null, padding: 0.2 } } : {}),
        x: { type: "point", domain: labels, padding: 0.4, label: "True gap between the two models →", labelAnchor: "right" },
        y: { domain: [lowest, 1], grid: true, tickFormat: ".0%", label: "↑ Share of pairs in the right order" },
        color: RANK_COLOR,
        marks: [
          Plot.ruleY([0.5], { stroke: C.ink, strokeWidth: 1.2 }),
          ...rankMarks(rows, "label", "right", "right_lo", "right_hi", tip, facets),
        ],
      }),
    );
    return {
      figure,
      legend: rankLegend({ label: "line at 50% = a coin toss", color: C.ink, kind: "line" }),
      table: {
        columns: [
          COLUMNS.task, { key: "n_used", label: "Items", num: true }, { key: (r) => RANK_NAME[r.method], label: "Method" },
          { key: "gap", label: "True gap" }, { key: "pairs", label: "Pairs", num: true },
          { key: "right", label: "Right order", format: pct, num: true },
          { key: (r) => `${pct0(r.right_lo)} to ${pct0(r.right_hi)}`, label: "95% interval" },
        ],
        rows: [...rows].sort((a, b) => d3.ascending(a.task, b.task) || a.n_used - b.n_used || d3.ascending(RANK_SERIES.findIndex((s) => s.method === a.method), RANK_SERIES.findIndex((s) => s.method === b.method)) || a.bin - b.bin),
      },
    };
  };

  /** IRT anchors as a seed, with each estimate: one benchmark pair per cell (GSM8K / MMLU-Pro). */
  const IRT_SEED_ROWS = [
    { method: "tiny-curve", interval: "z", label: "IRT anchors + difficulty curve, corrected" },
    { method: "tiny-ridge", interval: "z", label: "IRT anchors + ridge, corrected" },
    { method: "tiny-irt", interval: "z", label: "IRT anchors + IRT, corrected" },
    { method: "tiny-gp-irt", interval: "t", label: "IRT anchors + gp-IRT" },
  ];

  CHARTS["irt-seed-table"] = (el) => {
    const arm = el.dataset.arm || "own";
    const n = Number(el.dataset.n || 100);
    const table = node("table", "results big");
    const head = table.createTHead().insertRow();
    for (const h of ["Method", "Interval", "MAE GSM8K / MMLU-Pro", "Coverage", "Width"]) head.append(node("th", "", h));
    const body = table.createTBody();
    for (const spec of IRT_SEED_ROWS) {
      const [g, m] = TASKS.map((task) => find({ arm, task, method: spec.method, n, interval: spec.interval })[0]);
      if (!g || !m) throw new Error(`no ${spec.method} (${spec.interval}) at ${n} items in the ${arm} history`);
      const tr = body.insertRow();
      const cell = (text, className = "") => {
        const td = tr.insertCell();
        td.textContent = text;
        if (className) td.className = className;
      };
      cell(spec.label);
      cell(`${g.interval}, ${g.kind}`, "interval");
      cell(`${f4(g.mae)} / ${f4(m.mae)}`);
      cell(`${pct(g.cov)} / ${pct(m.cov)}`);
      cell(`${f3(g.width)} / ${f3(m.width)}`);
    }
    return { figure: table };
  };

  // ---------------------------------------------------------------- generated diagrams

  /** A small deterministic random generator, so the illustrations never change. */
  function seeded(seed) {
    let s = seed >>> 0;
    return () => {
      s = (s + 0x6d2b79f5) >>> 0;
      let t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  const SVG = "http://www.w3.org/2000/svg";
  function svgEl(tag, attrs = {}, text) {
    const el = document.createElementNS(SVG, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    if (text != null) el.textContent = text;
    return el;
  }

  /** The history: systems x items, items grouped by benchmark, and one new model. */
  CHARTS["history-matrix"] = (el, { width = 560, height = 430 }) => {
    const rand = seeded(7);
    const cell = 15;
    const gap = 3;
    const groups = [
      { name: "GSM8K", items: 13 },
      { name: "MMLU-Pro", items: 11 },
    ];
    const rows = [
      { name: "Downloaded (H_old)", systems: 7, ability: [-2.2, 0.4], color: C.borrowed },
      { name: "Run here (H_new)", systems: 4, ability: [0.8, 1.8], color: C.own },
    ];
    const left = 150;
    const top = 44;
    const groupGap = 16;
    const rowGap = 14;
    const items = [];
    let x = left;
    groups.forEach((g, gi) => {
      for (let j = 0; j < g.items; j++) {
        items.push({ group: gi, x, difficulty: (gi === 0 ? -0.9 : 0.1) + 2.4 * rand() - 1.2 });
        x += cell + gap;
      }
      x += groupGap;
    });
    const right = x - groupGap;
    // the drawing sets its own width (cells + the rotated label at the right); `width` is ignored
    const svg = svgEl("svg", { viewBox: `0 0 ${right + 26} ${height}`, class: "diagram", role: "img", "aria-label": "Illustration of a history score matrix" });
    // benchmark labels
    let gx = left;
    groups.forEach((g) => {
      const w = g.items * (cell + gap) - gap;
      svg.append(svgEl("text", { x: gx + w / 2, y: top - 22, class: "title", "text-anchor": "middle", style: "font-size:15px" }, g.name));
      svg.append(svgEl("line", { x1: gx, x2: gx + w, y1: top - 12, y2: top - 12, class: "link" }));
      gx += w + gap + groupGap;
    });
    let y = top;
    const logistic = (z) => 1 / (1 + Math.exp(-z));
    rows.forEach((group) => {
      const y0 = y;
      for (let i = 0; i < group.systems; i++) {
        const ability = group.ability[0] + (group.ability[1] - group.ability[0]) * rand();
        for (const item of items) {
          const correct = rand() < logistic(2.2 * (ability - item.difficulty));
          svg.append(svgEl("rect", {
            x: item.x, y, width: cell, height: cell, rx: 3,
            fill: correct ? group.color : C.wash,
          }));
        }
        y += cell + gap;
      }
      svg.append(svgEl("text", { x: left - 12, y: (y0 + y - gap) / 2 + 5, class: "text", "text-anchor": "end" }, group.name));
      y += rowGap;
    });
    // the new model: a few items run, the rest unknown
    const target = y + 6;
    const run = new Set();
    while (run.size < 6) run.add(Math.floor(rand() * items.length));
    items.forEach((item, j) => {
      if (run.has(j)) {
        const correct = rand() < logistic(2.2 * (1.6 - item.difficulty));
        svg.append(svgEl("rect", { x: item.x, y: target, width: cell, height: cell, rx: 3, fill: correct ? C.ink : C.wash, stroke: C.ink, "stroke-width": 1.4 }));
      } else {
        svg.append(svgEl("rect", { x: item.x, y: target, width: cell, height: cell, rx: 3, fill: "none", stroke: C.axis, "stroke-width": 1 }));
        svg.append(svgEl("text", { x: item.x + cell / 2, y: target + cell - 3.5, "text-anchor": "middle", class: "label", style: "font-size:11px" }, "?"));
      }
    });
    svg.append(svgEl("text", { x: left - 12, y: target + cell - 3, class: "title", "text-anchor": "end", style: "font-size:14px" }, "New model"));
    // dimensions
    const bottom = target + cell + 26;
    svg.append(svgEl("line", { x1: left, x2: right - gap, y1: bottom, y2: bottom, class: "link" }));
    svg.append(svgEl("text", { x: (left + right) / 2, y: bottom + 18, class: "label", "text-anchor": "middle" }, "N items, each in exactly one benchmark (its frame)"));
    svg.append(svgEl("line", { x1: right + 6, x2: right + 6, y1: top, y2: y - rowGap - gap, class: "link" }));
    svg.append(svgEl("text", { x: right + 14, y: (top + y - rowGap) / 2, class: "label", transform: `rotate(90 ${right + 14} ${(top + y - rowGap) / 2})`, "text-anchor": "middle" }, "M systems with full results"));
    // key
    const ky = bottom + 44;
    const key = [
      { fill: C.borrowed, label: "right (downloaded)" },
      { fill: C.own, label: "right (run here)" },
      { fill: C.wash, label: "wrong" },
      { fill: "none", stroke: C.axis, label: "? not run yet" },
    ];
    let kx = left;
    for (const k of key) {
      svg.append(svgEl("rect", { x: kx, y: ky - 11, width: 12, height: 12, rx: 3, fill: k.fill, stroke: k.stroke || "none" }));
      const t = svgEl("text", { x: kx + 17, y: ky, class: "label" }, k.label);
      svg.append(t);
      kx += 17 + k.label.length * 6.6 + 18;
    }
    return { figure: svg };
  };

  /** A seed taken in full plus a random sample of the rest. */
  CHARTS["seed-strip"] = (el, { width = 1100, height = 200 }) => {
    const rand = seeded(11);
    const cell = 14;
    const gap = 3;
    const rowsN = 4;
    const seedCols = 5;
    const restCols = 46;
    const sampled = new Set();
    while (sampled.size < 20) sampled.add(Math.floor(rand() * rowsN * restCols));
    const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, class: "diagram", role: "img", "aria-label": "Seed plus random sample illustration" });
    const x0 = 10;
    const y0 = 40;
    const rest0 = x0 + 220; // room for the seed's captions
    const panelW = (cols) => cols * (cell + gap) - gap;
    svg.append(svgEl("text", { x: x0, y: 22, class: "title", style: "font-size:15px" }, "Seed C (c items)"));
    svg.append(svgEl("text", { x: rest0, y: 22, class: "title", style: "font-size:15px" }, "The rest R (N − c items): a simple random sample s of r items"));
    for (let r = 0; r < rowsN; r++) {
      for (let c = 0; c < seedCols; c++) {
        svg.append(svgEl("rect", { x: x0 + c * (cell + gap), y: y0 + r * (cell + gap), width: cell, height: cell, rx: 3, fill: C.ink }));
      }
      for (let c = 0; c < restCols; c++) {
        const k = r * restCols + c;
        const hit = sampled.has(k);
        svg.append(svgEl("rect", {
          x: rest0 + c * (cell + gap), y: y0 + r * (cell + gap), width: cell, height: cell, rx: 3,
          fill: hit ? C.accent : C.wash,
        }));
      }
    }
    const yb = y0 + rowsN * (cell + gap) + 26;
    svg.append(svgEl("text", { x: x0, y: yb, class: "text" }, "taken with certainty, π = 1"));
    svg.append(svgEl("text", { x: x0, y: yb + 20, class: "label" }, "scores enter exactly"));
    const caption = (y, className, colour, text) => {
      const t = svgEl("text", { x: rest0, y, class: className });
      t.append(svgEl("tspan", { fill: colour }, "■ "), svgEl("tspan", {}, text));
      svg.append(t);
    };
    caption(yb, "text", C.accent, "sampled: π = r / (N − c), known; the predictor's error is measured here");
    caption(yb + 20, "label", C.axis, "not run: only the prediction f is used");
    svg.append(svgEl("line", { x1: rest0, x2: rest0 + panelW(restCols), y1: y0 - 8, y2: y0 - 8, class: "link" }));
    return { figure: svg };
  };

  // ---------------------------------------------------------------- mounting

  function mount(el) {
    const name = el.dataset.chart;
    const size = {};
    if (el.dataset.width) size.width = Number(el.dataset.width);
    if (el.dataset.height) size.height = Number(el.dataset.height);
    try {
      if (!DATA) throw new Error("data/slides_data.js did not load: run `npm run data`, then render again");
      if (typeof Plot === "undefined") throw new Error("Observable Plot did not load: run `npm install` (it copies assets/vendor/)");
      const make = CHARTS[name];
      if (!make) throw new Error(`no chart called "${name}" in assets/charts.js`);
      const out = make(el, size);
      el.replaceChildren();
      const figure = node("div", "chart-figure");
      figure.append(out.figure);
      // one row above the figure: the legend on the left, the table switch on the right
      if (out.legend || out.table) {
        const head = node("div", "chart-head");
        head.append(out.legend || node("span"));
        el.append(head);
        if (out.table) {
          const button = node("button", "chart-switch", "Table");
          button.type = "button";
          const table = node("div", "chart-table");
          table.hidden = true;
          table.append(tableNode(out.table));
          button.addEventListener("click", () => {
            const showTable = table.hidden;
            table.hidden = !showTable;
            figure.hidden = showTable;
            if (out.legend) out.legend.style.visibility = showTable ? "hidden" : "";
            button.textContent = showTable ? "Chart" : "Table";
          });
          head.append(button);
          el.append(figure, table);
        } else {
          el.append(figure);
        }
      } else {
        el.append(figure);
      }
    } catch (error) {
      console.error(error);
      el.replaceChildren(node("div", "chart-missing", `Chart "${name}": ${error.message}`));
    }
  }

  function mountAll() {
    document.querySelectorAll(".chart[data-chart]").forEach(mount);
    const stamp = document.querySelector("[data-generated]");
    if (stamp && DATA) stamp.textContent = DATA.generated;
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mountAll);
  else mountAll();
})();
