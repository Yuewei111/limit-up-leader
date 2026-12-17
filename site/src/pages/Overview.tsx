import { useMemo } from "react";
import { Card, HitChip, Pct, StreakBadge } from "../components/bits";
import { baseOption, Chart, cssVar } from "../components/Chart";
import type { Key } from "../i18n";
import { useApp } from "../store";
import type { Day } from "../types";

function Thermometer({ day }: { day: Day }) {
  const { t } = useApp();
  const s = day.sentiment.score;
  const tier = day.sentiment.tier;
  const option = useMemo(() => {
    const o = baseOption();
    return {
      ...o,
      grid: { left: 4, right: 8, top: 10, bottom: 4, containLabel: true },
      legend: { show: false },
      xAxis: { ...(o.xAxis as object), data: day.trail.map((x) => x[0].slice(5)) },
      yAxis: { ...(o.yAxis as object), min: 0, max: 100, scale: false, interval: 50 },
      series: [
        {
          type: "line", data: day.trail.map((x) => x[1]), showSymbol: false, lineStyle: { width: 2, color: cssVar("--ink") },
          markLine: {
            silent: true, symbol: "none", label: { show: false },
            lineStyle: { color: cssVar("--line"), type: "dashed" }, data: [{ yAxis: 35 }, { yAxis: 65 }],
          },
        },
      ],
    };
  }, [day]);

  return (
    <Card title={t("thermo")} className="thermo">
      <div className="thermo-top">
        <div className="thermo-num">
          <span className="big num">{s === null ? "—" : s.toFixed(0)}</span>
          {tier && <span className={`tier t-${tier}`}>{t(`tier_${tier}` as Key)}</span>}
        </div>
        <div className="thermo-bar" aria-hidden="true">
          <div className="zone cold" />
          <div className="zone warm" />
          <div className="zone hot" />
          {s !== null && <div className="marker" style={{ left: `${s}%` }} />}
        </div>
        <div className="thermo-scale muted" aria-hidden="true">
          <span>0 · {t("tier_冷")}</span>
          <span>{t("tier_温")}</span>
          <span>{t("tier_热")} · 100</span>
        </div>
      </div>
      <p className="label muted">{t("trail20")}</p>
      <Chart option={option} height={130} label={t("trail20")} />
    </Card>
  );
}

function Kpis({ day }: { day: Day }) {
  const { t } = useApp();
  const k = day.kpi;
  return (
    <div className="kpis">
      <div className="kpi"><span className="label">{t("kpi_up")}</span><span className="val num up">{k.n_up}</span></div>
      <div className="kpi"><span className="label">{t("kpi_down")}</span><span className="val num down">{k.n_down}</span></div>
      <div className="kpi" title={t("kpi_broken_tip")}>
        <span className="label">{t("kpi_broken")}</span>
        <span className="val num">{k.broken_ratio === null ? "—" : `${k.broken_ratio.toFixed(0)}%`}</span>
      </div>
      <div className="kpi"><span className="label">{t("kpi_max")}</span><span className="val num">{t("boards", { n: k.max_streak })}</span></div>
      <div className="kpi wide"><span className="label">{t("kpi_prev")}</span><span className="val"><Pct v={k.prev_up_ret} /></span></div>
    </div>
  );
}

export function Overview({ day }: { day: Day }) {
  const { t, version, meta, sectorName, go } = useApp();
  const picks = day.picks[version].map((c) => day.stocks.find((s) => s.c === c)!).filter(Boolean);
  const prev = day.prev ? day.prev[version] : null;

  return (
    <div className="grid-overview">
      <Thermometer day={day} />
      <Kpis day={day} />

      <Card title={t("picks_today")} aside={<span className="muted small">{t("picks_rule", { n: meta.max_picks, s: meta.min_score })}</span>}>
        {picks.length === 0 ? (
          <div className="empty">
            <strong>{t("picks_empty")}</strong>
            <span className="muted">{t("picks_empty_why", { s: meta.min_score })}</span>
          </div>
        ) : (
          <ol className="picks">
            {picks.map((s, i) => (
              <li key={s.c}>
                <span className="rank num">{i + 1}</span>
                <span className="who">
                  <strong>{s.n}</strong>
                  <span className="muted num">{s.c}</span>
                </span>
                <span className="muted sec">{sectorName(s.sec)}</span>
                <StreakBadge n={s.st} />
                <span className="score">
                  <span className="label">{t("score")}</span>
                  <strong className="num">{s.s[version]}</strong>
                </span>
              </li>
            ))}
          </ol>
        )}
        <button className="link" onClick={() => go("scores")}>{t("nav_scores")} →</button>
      </Card>

      <Card title={t("prev_result")} aside={day.prev && <span className="muted small num">{day.prev.date}</span>}>
        {!prev || prev.length === 0 ? (
          <div className="empty"><span className="muted">{t("prev_none")}</span></div>
        ) : (
          <ul className="results">
            {prev.map((p) => (
              <li key={p.c}>
                <span className="who">
                  <strong>{p.n}</strong>
                  <span className="muted num">{p.c}</span>
                </span>
                <StreakBadge n={p.st} />
                <HitChip hit={p.hit} />
                <span className="pct"><Pct v={p.pct} /></span>
              </li>
            ))}
          </ul>
        )}
        <button className="link" onClick={() => go("record")}>{t("nav_record")} →</button>
      </Card>
    </div>
  );
}
