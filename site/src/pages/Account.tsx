import { useMemo, useState } from "react";
import { useData } from "../api";
import { Card, PageHead, Pager, Pct, Status } from "../components/bits";
import { baseOption, Chart, cssVar } from "../components/Chart";
import { trData } from "../i18n";
import { useApp } from "../store";
import type { Account as AccountData } from "../types";

const PER_PAGE = 25;

export function Account() {
  const { t, version, lang } = useApp();
  const [acct, err] = useData<AccountData>("account.json");
  const [page, setPage] = useState(1);

  const charts = useMemo(() => {
    if (!acct) return null;
    const v = acct.versions[version];
    const o = baseOption();
    const hs = new Map(acct.hs300);
    const pct = { formatter: (x: number) => `${((x - 1) * 100).toFixed(0)}%`, color: cssVar("--muted") };
    const fmt = (x: unknown) => (typeof x === "number" ? `${((x - 1) * 100).toFixed(1)}%` : "—");
    const main = {
      ...o,
      tooltip: { ...(o.tooltip as object), valueFormatter: fmt },
      xAxis: { ...(o.xAxis as object), data: v.curve.map((x) => x[0]) },
      yAxis: { ...(o.yAxis as object), axisLabel: pct },
      series: [
        { name: t("sim_line"), type: "line", showSymbol: false, data: v.curve.map((x) => x[1]), lineStyle: { width: 2.5, color: cssVar("--ink") }, itemStyle: { color: cssVar("--ink") } },
        { name: t("hs300"), type: "line", showSymbol: false, connectNulls: true, data: v.curve.map((x) => hs.get(x[0]) ?? null), lineStyle: { width: 1.5, color: cssVar("--muted") }, itemStyle: { color: cssVar("--muted") } },
      ],
    };
    const theory = {
      ...o,
      tooltip: { ...(o.tooltip as object), valueFormatter: fmt },
      xAxis: { ...(o.xAxis as object), data: v.theory.map((x) => x[0]) },
      yAxis: { ...(o.yAxis as object), axisLabel: pct },
      series: [
        { name: t("theory_line"), type: "line", showSymbol: false, data: v.theory.map((x) => x[1]), lineStyle: { width: 2, type: "dashed", color: cssVar("--amber") }, itemStyle: { color: cssVar("--amber") } },
        { name: t("sim_line"), type: "line", showSymbol: false, data: v.curve.map((x) => x[1]), lineStyle: { width: 2, color: cssVar("--ink") }, itemStyle: { color: cssVar("--ink") } },
      ],
    };
    return { main, theory };
  }, [acct, version, t]);

  if (!acct || !charts) return <Status loading={!err} err={err} />;
  const v = acct.versions[version];
  const s = v.stats;
  const pages = Math.ceil(v.trades.length / PER_PAGE);
  const rows = v.trades.slice((page - 1) * PER_PAGE, page * PER_PAGE);
  const fails = Object.entries(v.fail_reasons).sort((a, b) => b[1] - a[1]);
  const failTotal = fails.reduce((a, x) => a + x[1], 0);

  return (
    <>
      <PageHead title={t("account_title")} sub={t("account_sub")} />
      <div className="kpis six">
        <div className="kpi"><span className="label">{t("st_total")}</span><span className="val"><Pct v={s["累计收益%"]} digits={1} /></span></div>
        <div className="kpi"><span className="label">{t("st_dd")}</span><span className="val"><Pct v={s["最大回撤%"]} digits={1} /></span></div>
        <div className="kpi"><span className="label">{t("st_win")}</span><span className="val num">{s["胜率%"]?.toFixed(1) ?? "—"}%</span></div>
        <div className="kpi"><span className="label">{t("st_avg")}</span><span className="val"><Pct v={s["平均每笔收益%"]} /></span></div>
        <div className="kpi"><span className="label">{t("st_idle")}</span><span className="val num">{s["空仓天数占比%"]?.toFixed(0) ?? "—"}%</span></div>
        <div className="kpi"><span className="label">{t("st_trades")}</span><span className="val num">{v.n_trades}</span></div>
      </div>

      <Card title={t("nav_curve")}>
        <Chart option={charts.main} height={300} label={t("nav_curve")} />
      </Card>

      <Card title={t("theory_title")} className="theory">
        <p className="note">{t("theory_note")}</p>
        <Chart option={charts.theory} height={260} label={t("theory_title")} />
      </Card>

      <Card title={t("fail_reasons")} aside={<span className="muted small num">{failTotal}</span>}>
        <ul className="hbars">
          {fails.map(([k, n]) => (
            <li key={k}>
              <span className="hb-name wide">{trData(lang, k)}</span>
              <span className="hb-track"><span className="hb-fill gray" style={{ width: `${(n / failTotal) * 100}%` }} /></span>
              <span className="hb-val num">{n}</span>
            </li>
          ))}
        </ul>
      </Card>

      <Card title={t("trades")} aside={<span className="muted small">{t("trades_note")}</span>}>
        <div className="table-wrap">
          <table className="data">
            <thead>
              <tr>
                <th>{t("name")}</th>
                <th>{t("t_signal")}</th>
                <th>{t("t_buy")}</th>
                <th>{t("t_sell")}</th>
                <th className="r">{t("t_ret")}</th>
                <th>{t("t_status")}</th>
                <th>{t("t_note")}</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(([c, n, sig, buy, sell, , , ret, status, note], i) => (
                <tr key={`${c}-${sig}-${i}`} className={status === "买入失败" ? "failed" : ""}>
                  <td className="nowrap"><strong>{n}</strong> <span className="muted num">{c}</span></td>
                  <td className="num nowrap">{sig}</td>
                  <td className="num nowrap">{status === "买入失败" ? "—" : buy}</td>
                  <td className="num nowrap">{sell ?? "—"}</td>
                  <td className="r"><Pct v={ret} /></td>
                  <td className="nowrap">{trData(lang, status)}</td>
                  <td className="muted small">{trData(lang, note)}</td>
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
