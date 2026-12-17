import { useMemo, useState } from "react";
import { useData } from "../api";
import { Card, PageHead, Pager, Pct, PeriodTag, Status } from "../components/bits";
import { baseOption, Chart, cssVar } from "../components/Chart";
import type { Key } from "../i18n";
import { useApp } from "../store";
import type { Group, Scoreboard } from "../types";

const PER_PAGE = 30;

function GroupBars({ title, groups, base, label }: { title: string; groups: Group[]; base: number; label: (k: string) => string }) {
  const { t } = useApp();
  return (
    <Card title={title}>
      <ul className="hbars">
        {groups.map((g) => (
          <li key={g.k}>
            <span className="hb-name">{label(g.k)}</span>
            <span className="hb-track">
              <span className="hb-fill" style={{ width: `${g.hit ?? 0}%` }} />
              <span className="hb-base" style={{ left: `${base}%` }} title={t("base_all")} />
            </span>
            <span className="hb-val num">{g.hit === null ? "—" : `${g.hit.toFixed(1)}%`}</span>
            <span className="hb-n muted num">{g.n}</span>
          </li>
        ))}
      </ul>
    </Card>
  );
}

export function Record() {
  const { t, version, go } = useApp();
  const [sb, err] = useData<Scoreboard>("scoreboard.json");
  const [page, setPage] = useState(1);

  const option = useMemo(() => {
    if (!sb) return null;
    const o = baseOption();
    const v = sb.versions[version];
    return {
      ...o,
      xAxis: { ...(o.xAxis as object), data: v.cum.map((x) => x[0]) },
      yAxis: { ...(o.yAxis as object), min: 0, scale: false, axisLabel: { formatter: "{value}%", color: cssVar("--muted") } },
      series: [
        { name: t(`v_${version}` as Key), type: "line", showSymbol: false, data: v.cum.map((x) => x[1]), lineStyle: { width: 2.5, color: cssVar("--up") }, itemStyle: { color: cssVar("--up") } },
        { name: t("base_all"), type: "line", showSymbol: false, data: sb.baseline.cum.map((x) => x[1]), lineStyle: { width: 1.5, color: cssVar("--muted") }, itemStyle: { color: cssVar("--muted") } },
      ],
    };
  }, [sb, version, t]);

  if (!sb || !option) return <Status loading={!err} err={err} />;
  const v = sb.versions[version];
  const pages = Math.ceil(sb.records.length / PER_PAGE);
  const rows = sb.records.slice((page - 1) * PER_PAGE, page * PER_PAGE);
  const streakLabel = (k: string) => (k === "1" ? t("first_board") : k === "2" ? t("boards", { n: 2 }) : t("streak_3plus"));

  return (
    <>
      <PageHead title={t("record_title")} sub={t("record_sub")} />
      <div className="headline">
        <div className="hl main">
          <span className="label">{t("hit_rate")} · {t(`v_${version}` as Key)}</span>
          <span className="big num up">{v.hit.toFixed(1)}%</span>
          <span className="muted small">{t("n_picks", { n: v.n, d: v.days_with_picks })}</span>
        </div>
        <div className="hl">
          <span className="label">{t("base_all")}</span>
          <span className="big num">{sb.baseline.all.toFixed(1)}%</span>
        </div>
        <div className="hl">
          <span className="label">{t("base_rand")}</span>
          <span className="big num">{sb.baseline.random5.toFixed(1)}%</span>
        </div>
      </div>

      <Card title={t("cum_chart")}>
        <Chart option={option} height={260} label={t("cum_chart")} />
      </Card>

      <div className="grid-3">
        <GroupBars title={t("by_streak")} groups={v.by_streak} base={sb.baseline.all} label={streakLabel} />
        <GroupBars title={t("by_tier")} groups={v.by_tier} base={sb.baseline.all} label={(k) => t(`tier_${k}` as Key)} />
        <GroupBars title={t("by_year")} groups={v.by_year} base={sb.baseline.all} label={(k) => k} />
      </div>

      <Card title={t("daily_log")} aside={<span className="legend small"><PeriodTag p="research" /> <PeriodTag p="holdout" /> <PeriodTag p="live" /></span>}>
        <div className="table-wrap">
          <table className="data log">
            <thead>
              <tr>
                <th>{t("date")}</th>
                <th>{t("list")}</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.d} className={`p-${r.period}`}>
                  <td className="num nowrap">
                    <button className="link" onClick={() => go("overview", r.d)}>{r.d}</button>
                  </td>
                  <td>
                    {r[version].length === 0 ? (
                      <span className="muted">{t("no_list")}</span>
                    ) : (
                      <span className="log-picks">
                        {r[version].map(([c, n, , hit, pct]) => (
                          <span key={c} className={`log-pick ${hit ? "hit" : "miss"}`} title={c}>
                            {n} <Pct v={pct} digits={1} />
                          </span>
                        ))}
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <Pager page={page} pages={pages} onChange={setPage} />
      </Card>
    </>
  );
}
