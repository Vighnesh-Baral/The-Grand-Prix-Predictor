// Model Intelligence & Evaluation. Every number shown here is read from
// artifacts/metrics.json via /api/model/metrics. Nothing is computed or invented
// client-side beyond formatting; missing metrics are labelled as not evaluated.
import React, { useMemo, useState } from 'react';
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid, Legend } from 'recharts';
import { AlertTriangle, CheckCircle2, CircleHelp, Database, Layers, Target, Timer, Flag, Cpu, ChevronDown } from 'lucide-react';

const pct = v => (v === null || v === undefined || !Number.isFinite(Number(v)) ? null : `${(Number(v) * 100).toFixed(1)}%`);
const num = (v, d = 2) => (v === null || v === undefined || !Number.isFinite(Number(v)) ? null : Number(v).toFixed(d));
const int = v => (v === null || v === undefined || !Number.isFinite(Number(v)) ? null : Number(v).toLocaleString());
const MODEL_NAMES = { xgboost: 'XGBoost', random_forest: 'Random Forest' };
const label = key => MODEL_NAMES[key] || key.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());

const RANKER_STAGES = [
  { key: 'pole_ranker_pre_fp', title: 'Pole Predictor', stage: 'Before free practice', metric: 'pole_top_pick_accuracy', icon: Target,
    what: 'Ranks the field for pole using recent form and constructor strength only.' },
  { key: 'pole_ranker_fp1', title: 'Pole Predictor', stage: 'After FP1', metric: 'pole_top_pick_accuracy', icon: Timer,
    what: 'Adds FP1 pace relative to the field.' },
  { key: 'pole_ranker_fp2', title: 'Pole Predictor', stage: 'After FP2', metric: 'pole_top_pick_accuracy', icon: Timer,
    what: 'Adds FP1 and FP2 pace.' },
  { key: 'pole_ranker_fp3', title: 'Pole Predictor', stage: 'After FP3', metric: 'pole_top_pick_accuracy', icon: Timer,
    what: 'Uses all practice sessions before qualifying.' },
  { key: 'race_ranker', title: 'Race Predictor', stage: 'After qualifying', metric: 'winner_top_pick_accuracy', icon: Flag,
    what: 'Ranks the race finishing order from the official grid, qualifying gaps and form.' },
];

const CLASSIFIER_TASKS = [
  ['pole', 'Pole (legacy classifier)'], ['winner', 'Race winner (legacy classifier)'], ['podium', 'Podium finish'],
  ['dnf', 'Did not finish (DNF) risk'], ['position', 'Finishing position (regression)'],
];

const METRIC_HELP = {
  accuracy: ['Accuracy', 'higher', 'Share of driver rows classified correctly. Misleading here: with one pole sitter in ~20 drivers, predicting "no" for everyone already scores about 95%.'],
  precision: ['Precision', 'higher', 'Of the drivers the model flagged, how many actually achieved the outcome.'],
  recall: ['Recall', 'higher', 'Of the drivers who achieved the outcome, how many the model flagged.'],
  f1: ['F1 score', 'higher', 'Balance of precision and recall (harmonic mean).'],
  average_precision: ['Average precision', 'higher', 'Ranking quality across all thresholds; a fairer headline than accuracy for rare outcomes.'],
  roc_auc: ['ROC AUC', 'higher', 'Probability that a random positive driver is scored above a random negative one. 0.5 is chance.'],
  event_top_pick_accuracy: ['Top-1 per Grand Prix', 'higher', 'Share of Grands Prix where the model’s single top pick was correct.'],
  event_top3_recall: ['Top-3 recall per Grand Prix', 'higher', 'Average share of the real podium found in the model’s top three.'],
  mae: ['Mean absolute error', 'lower', 'Average difference, in places, between predicted and actual finishing position.'],
  r2: ['R²', 'higher', 'Share of finishing-position variance explained. 1 is perfect, 0 is no better than the mean.'],
  within_one_position: ['Within one place', 'higher', 'Share of predictions within one position of the actual result.'],
};

const UNAVAILABLE = [
  ['Log loss', 'Not recorded by the evaluation pipeline (src/models/train_models.py scores accuracy, precision, recall, F1, average precision and ROC AUC).'],
  ['Brier score', 'Not recorded. It would need the saved per-driver probabilities from the holdout season, which are not stored.'],
  ['Calibration curve / reliability', 'Not measured. The rankers fit a softmax temperature on walk-forward predictions, which is a calibration step, but no reliability statistic was saved.'],
  ['Blended Score', 'Not implemented. No blended evaluation score exists in the code or metrics file. (The legacy pole path blends classifier and priority scores 50/50 for inference; that is a prediction rule, not a metric.)'],
  ['Race Predictor before qualifying', 'Not separately evaluated. It feeds the pole ranker’s projected grid into the race ranker; only the post-qualifying race ranker has a backtest.'],
  ['Training-set scores', 'Not recorded. Only validation (2024) and unseen test (2025) scores were saved, which is the honest comparison anyway.'],
];

function Stat({ title, value, note, better }) {
  return <div className="ml-stat">
    <span>{title}</span>
    <strong>{value ?? <em>Not evaluated</em>}</strong>
    {note && <small>{note}</small>}
    {better && value && <i className={`ml-better ${better}`}>{better === 'higher' ? 'Higher is better' : 'Lower is better'}</i>}
  </div>;
}

function Section({ kicker, title, intro, children, icon: Icon }) {
  return <section className="panel ml-section">
    <div className="panel-heading"><div><div className="panel-kicker">{kicker}</div><h3>{Icon && <Icon size={18}/>} {title}</h3>{intro && <p>{intro}</p>}</div></div>
    {children}
  </section>;
}

export default function ModelLab({ metrics }) {
  const [showRaw, setShowRaw] = useState(false);
  const m = metrics?.metrics;
  const split = m?.temporal_split || {};
  const bt = m?.backtest_summary || {};
  const tasks = m?.tasks || {};
  const data = m?.data || {};

  const seasonChart = useMemo(() => {
    const seasons = new Set();
    RANKER_STAGES.forEach(s => Object.keys(bt[s.key]?.model?.by_season_top_pick || {}).forEach(y => seasons.add(y)));
    return [...seasons].sort().map(season => {
      const row = { season };
      RANKER_STAGES.forEach(s => { const v = bt[s.key]?.model?.by_season_top_pick?.[season]; if (v !== undefined) row[`${s.title === 'Race Predictor' ? 'Race' : s.stage}`] = +(v * 100).toFixed(1); });
      return row;
    });
  }, [bt]);

  if (!metrics) return <div className="panel"><div className="loading-state"><div className="loader"/><b>Loading model evaluation</b></div></div>;
  if (!metrics.available) return <section className="panel"><div className="empty-state"><CircleHelp size={24}/><b>No evaluation file found</b><p>{metrics.detail || 'Run python -m src.models.train_models to create artifacts/metrics.json.'} Nothing is shown until real metrics exist.</p></div></section>;

  const priority = (obj) => Object.entries(obj || {}).filter(([k, v]) => typeof v === 'number').map(([k, v]) => ({ name: label(k), weight: +(v * 100).toFixed(0) }));

  return <div className="model-lab">
    <section className="ml-hero">
      <div>
        <span className="section-number">WHAT THE MODELS DO</span>
        <h2>Two forecasts, one weekend.</h2>
        <p>The <b>Pole Predictor</b> ranks who is most likely to qualify fastest, with a separate model for each point in the weekend (before practice, after FP1, FP2 and FP3). The <b>Race Predictor</b> ranks the likely finishing order and simulates podium chances. Each driver gets a share of probability relative to the rest of the field, not a guarantee.</p>
      </div>
      <ol className="ml-pipeline">
        <li><b>Collect</b><span>Jolpica-F1 results, qualifying and calendar; OpenF1 laps, stints, pit stops, weather and race control; TIF1/FastF1-derived practice laps; Open-Meteo forecasts.</span></li>
        <li><b>Build features</b><span>Lagged form, field-relative practice and qualifying gaps, teammate deltas, constructor strength, circuit history and weather. Every feature only uses information available at that cut-off.</span></li>
        <li><b>Rank the field</b><span>An XGBoost pairwise ranker scores every driver in a Grand Prix against the others.</span></li>
        <li><b>Turn scores into chances</b><span>A softmax (temperature fitted on out-of-sample backtests) gives each driver a share; the race model simulates Plackett-Luce finishing orders for podium odds.</span></li>
      </ol>
    </section>

    <Section kicker="ARCHITECTURE" title="Models actually in the saved bundle" icon={Layers}
      intro="Read from artifacts/f1_models.joblib metadata and metrics.json. Primary models produce the forecasts you see; legacy classifiers remain for context such as DNF risk.">
      <div className="ml-arch">
        <article className="ml-arch-card primary"><span>PRIMARY · POLE</span><b>{m.primary_models?.pole || 'Not recorded'}</b><p>One ranker per cut-off: before practice, FP1, FP2, FP3. A model trained with later-session data is never reused at an earlier cut-off.</p></article>
        <article className="ml-arch-card primary"><span>PRIMARY · RACE</span><b>{m.primary_models?.race || 'Not recorded'}</b><p>Trained on post-qualifying information. Before qualifying, the Pole Predictor’s projected grid stands in for the official grid.</p></article>
        <article className="ml-arch-card"><span>LEGACY CLASSIFIERS</span><b>Random Forest vs XGBoost, chosen per task on the 2024 validation season</b>
          <div className="ml-chips">{CLASSIFIER_TASKS.map(([k, name]) => tasks[k] && <span key={k}>{name}: <b>{label(tasks[k].selected_model || '—')}</b></span>)}</div></article>
        <article className="ml-arch-card"><span>EXPERT PRIORITY WEIGHTS</span><b>Design weights, not fitted coefficients</b><p>{m.race_priority_hierarchy?.note}</p></article>
      </div>
      <div className="ml-two">
        <div><h4>Pole priority hierarchy</h4><div className="ml-chart"><ResponsiveContainer width="100%" height={230}><BarChart data={priority(m.pole_priority_hierarchy)} layout="vertical" margin={{ left: 30, right: 20 }}><CartesianGrid stroke="rgba(255,255,255,.06)" horizontal={false}/><XAxis type="number" unit="%" stroke="#7d8795" fontSize={10}/><YAxis type="category" dataKey="name" width={150} stroke="#a7b0bd" fontSize={10}/><Tooltip cursor={{ fill: 'rgba(255,255,255,.04)' }} contentStyle={{ background: '#151922', border: '1px solid rgba(255,255,255,.12)', fontSize: 11 }}/><Bar isAnimationActive={false} dataKey="weight" fill="#ed2638" radius={[0, 3, 3, 0]}/></BarChart></ResponsiveContainer></div></div>
        <div><h4>Race priority hierarchy</h4><div className="ml-chart"><ResponsiveContainer width="100%" height={230}><BarChart data={priority(m.race_priority_hierarchy)} layout="vertical" margin={{ left: 30, right: 20 }}><CartesianGrid stroke="rgba(255,255,255,.06)" horizontal={false}/><XAxis type="number" unit="%" stroke="#7d8795" fontSize={10}/><YAxis type="category" dataKey="name" width={150} stroke="#a7b0bd" fontSize={10}/><Tooltip cursor={{ fill: 'rgba(255,255,255,.04)' }} contentStyle={{ background: '#151922', border: '1px solid rgba(255,255,255,.12)', fontSize: 11 }}/><Bar isAnimationActive={false} dataKey="weight" fill="#6b7686" radius={[0, 3, 3, 0]}/></BarChart></ResponsiveContainer></div></div>
      </div>
    </Section>

    <Section kicker="HOW RELIABLE IS IT?" title="Walk-forward backtest of the primary rankers" icon={Target}
      intro={`${bt.race_ranker?.method || bt.pole_ranker_fp3?.method || 'Method not recorded'}. Every Grand Prix is predicted by a model that never saw it, which makes this the most honest view of real-world performance.`}>
      <div className="ml-stage-grid">
        {RANKER_STAGES.map(s => {
          const r = bt[s.key];
          const Icon = s.icon;
          if (!r) return <article className="ml-stage" key={s.key}><header><Icon size={16}/><div><b>{s.title}</b><span>{s.stage}</span></div></header><p className="ml-missing">Not evaluated.</p></article>;
          const model = r.model?.[s.metric]; const base = r.baseline?.[s.metric];
          const delta = model !== undefined && base !== undefined ? model - base : null;
          return <article className="ml-stage" key={s.key}>
            <header><Icon size={16}/><div><b>{s.title}</b><span>{s.stage}</span></div></header>
            <p>{s.what}</p>
            <div className="ml-big"><strong>{pct(model) ?? 'Not evaluated'}</strong><small>{s.metric === 'winner_top_pick_accuracy' ? 'winner picked correctly' : 'pole sitter picked correctly'} · {int(r.model?.events)} Grands Prix</small></div>
            <dl>
              <div><dt>Rank correlation (Spearman)</dt><dd>{num(r.model?.order_spearman) ?? '—'}</dd></div>
              {r.model?.podium_top3_overlap !== undefined && <div><dt>Podium top-3 overlap</dt><dd>{pct(r.model.podium_top3_overlap)}</dd></div>}
              <div><dt>Baseline: {r.baseline_name || 'none recorded'}</dt><dd>{pct(base) ?? '—'}</dd></div>
            </dl>
            {delta !== null && <div className={`ml-verdict ${delta >= 0 ? 'good' : 'bad'}`}>{delta >= 0 ? <CheckCircle2 size={14}/> : <AlertTriangle size={14}/>}
              {delta >= 0 ? `Beats the baseline by ${(delta * 100).toFixed(1)} points` : `Trails the baseline by ${(-delta * 100).toFixed(1)} points on top-pick accuracy`}</div>}
          </article>;
        })}
        <article className="ml-stage muted"><header><Flag size={16}/><div><b>Race Predictor</b><span>Before qualifying</span></div></header><p className="ml-missing">Not separately evaluated. It chains the Pole Predictor’s projected grid into the race ranker, and that chain has no backtest yet.</p></article>
      </div>
      {seasonChart.length > 0 && <div className="ml-chart-block"><h4>Top-pick accuracy by season (%)</h4><p>Seasons vary a lot: a dominant car makes picks easy, a close season makes them hard.</p>
        <div className="ml-chart"><ResponsiveContainer width="100%" height={280}><BarChart data={seasonChart} margin={{ right: 10 }}><CartesianGrid stroke="rgba(255,255,255,.06)" vertical={false}/><XAxis dataKey="season" stroke="#a7b0bd" fontSize={11}/><YAxis unit="%" stroke="#7d8795" fontSize={10} domain={[0, 100]}/><Tooltip cursor={{ fill: 'rgba(255,255,255,.04)' }} contentStyle={{ background: '#151922', border: '1px solid rgba(255,255,255,.12)', fontSize: 11 }}/><Legend wrapperStyle={{ fontSize: 11 }}/>
          {['Before free practice', 'After FP1', 'After FP2', 'After FP3', 'Race'].map((k, i) => <Bar isAnimationActive={false} key={k} dataKey={k} fill={['#5b6575', '#8a2a33', '#b3303c', '#ed2638', '#e9e1d2'][i]} radius={[2, 2, 0, 0]}/>)}
        </BarChart></ResponsiveContainer></div></div>}
      <div className="method-warning"><AlertTriangle size={18}/><div><b>2026 races are not in these backtests yet</b><p>The 2026 race results arrived without a <code>position_order</code> value, so training silently skipped them. That data gap is now fixed in the data files, but the saved models and these numbers were produced before the fix. Retraining (python -m src.models.train_models) will add 2026 to the backtest.</p></div></div>
    </Section>

    <Section kicker="HOLDOUT EVALUATION" title="Legacy classifiers: validation vs unseen test season" icon={Cpu}
      intro={`Trained on seasons up to ${split.train_through ?? '—'}, tuned on ${split.validation_season ?? '—'}, then scored once on ${split.test_season ?? '—'}, which was never used for model choice.`}>
      <div className="ml-task-grid">
        {CLASSIFIER_TASKS.map(([key, name]) => {
          const t = tasks[key]; if (!t) return null;
          const chosen = t.selected_model; const lb = t.leaderboard?.[chosen] || {};
          const metricKeys = key === 'position' ? ['mae', 'r2', 'within_one_position'] : ['average_precision', 'roc_auc', 'precision', 'recall', 'f1', 'accuracy', ...(key === 'podium' ? ['event_top3_recall'] : key === 'dnf' ? [] : ['event_top_pick_accuracy'])];
          return <article className="ml-task" key={key}>
            <header><b>{name}</b><span>{label(chosen || '—')} · {int(t.samples?.test)} test rows</span></header>
            <table><thead><tr><th>Metric</th><th>Validation {split.validation_season}</th><th>Test {split.test_season}</th><th/></tr></thead>
              <tbody>{metricKeys.map(mk => { const help = METRIC_HELP[mk] || [label(mk), 'higher', '']; const v = lb.validation?.[mk]; const te = lb.test?.[mk];
                const fmt = mk === 'mae' ? (x => num(x)) : mk === 'r2' ? (x => num(x)) : pct;
                return <tr key={mk} title={help[2]}><td>{help[0]}</td><td>{fmt(v) ?? '—'}</td><td>{fmt(te) ?? <em>Not evaluated</em>}</td><td className={`dir ${help[1]}`}>{help[1] === 'higher' ? '↑' : '↓'}</td></tr>; })}</tbody></table>
            {key !== 'position' && key !== 'dnf' && t.test_baseline && Object.keys(t.test_baseline).some(k => k !== 'events_evaluated') && <small className="ml-note">Simple baseline on the same test season: {Object.entries(t.test_baseline).filter(([k]) => k !== 'events_evaluated').map(([k, v]) => `${METRIC_HELP[k]?.[0] || label(k)} ${pct(v)}`).join(' · ')}</small>}
          </article>;
        })}
      </div>
      <div className="ml-glossary">{Object.entries(METRIC_HELP).map(([k, [name, dir, text]]) => <div key={k}><b>{name} <i className={`ml-better ${dir}`}>{dir === 'higher' ? 'Higher is better' : 'Lower is better'}</i></b><p>{text}</p></div>)}</div>
    </Section>

    <Section kicker="NOT YET EVALUATED" title="Metrics the pipeline does not produce" icon={CircleHelp}
      intro="These are commonly expected for probabilistic forecasts. They are listed so their absence is visible, not hidden.">
      <div className="ml-unavailable">{UNAVAILABLE.map(([name, why]) => <div key={name}><b>{name}</b><p>{why}</p></div>)}</div>
    </Section>

    <Section kicker="DATA" title="Training data and coverage" icon={Database}
      intro={data.note}>
      <div className="ml-stats">
        <Stat title="Race result rows used" value={int(data.training_rows ?? data.rows)} note={`Seasons ${(data.seasons || []).join(', ') || '—'}`}/>
        <Stat title="Practice classification rows" value={int(data.practice_rows)} note={`${pct(data.practice_coverage_fraction) ?? '—'} of driver-events covered`}/>
        <Stat title="Lap rows (OpenF1)" value={int(data.session_lap_rows_by_source?.openf1)} note={`${pct(data.combined_session_event_driver_coverage_fraction) ?? '—'} of driver-events have lap data`}/>
        <Stat title="Weather observations" value={int(data.weather_observation_rows)} note={`Race-start forecasts stored: ${int(data.race_weather_forecast_rows) ?? '0'}`}/>
      </div>
      <p className="ml-caption">Low lap and weather coverage means those features are absent for most historical driver-events. The models treat missing inputs as missing, not as zero.</p>
      <div className="ml-stack"><b>Technology</b><span>Python · pandas · scikit-learn · XGBoost (rankers and classifiers) · FastAPI · React + Vite · Recharts · Three.js</span></div>
    </Section>

    <section className="panel ml-raw">
      <button className="ml-raw-toggle" onClick={() => setShowRaw(v => !v)} aria-expanded={showRaw}><ChevronDown size={15} style={{ transform: showRaw ? 'rotate(180deg)' : 'none' }}/> Technical details: raw metrics.json</button>
      {showRaw && <pre className="metrics-json">{JSON.stringify(m, null, 2)}</pre>}
    </section>
  </div>;
}
