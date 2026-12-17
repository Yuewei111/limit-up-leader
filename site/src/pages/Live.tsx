import { useMemo, useState } from "react";
import { useData } from "../api";
import { Card, PageHead, Pager, Pct, Status } from "../components/bits";
import { baseOption, Chart, cssVar } from "../components/Chart";
import { useApp } from "../store";

// 模拟仓:两个冻结的模型从 2026-11-11 起逐日买卖。数据由 research/live_export.py 导出。
interface Trade {
  code: string; name: string; signal: string; buy: string; buy_px: number | null; shares?: number; cost: number | null;
  sell: string | null; sell_px: number | null; pnl: number | null; ret: number | null; status: "sold" | "held"; note: string;
}
interface Acct { final: number; ret: number; dd: number; curve: number[]; trades: Trade[] }
interface LiveData {
  period: [string, string];
  cash0: number;
  dates: string[];
  bench: { csi1000: number[]; hs300: number[] };
  bench_ret: { csi1000: number; hs300: number };
  streak: Acct & { picks: number; hit_rate: number | null; base_hit_rate: number | null; fails: Record<string, number> };
  bottom: Acct & { signals: number; selected: number; threshold: number; skips: Record<string, number> };
}

const PER_PAGE = 20;
const money = (x: number | null) => (x === null ? "—" : Math.round(x).toLocaleString("zh-CN"));

function TradeTable({ rows, showShares }: { rows: Trade[]; showShares: boolean }) {
  const { t } = useApp();
  const [page, setPage] = useState(1);
  const pages = Math.ceil(rows.length / PER_PAGE);
  const view = rows.slice((page - 1) * PER_PAGE, page * PER_PAGE);
  return (
    <>
      <div className="table-wrap">
        <table className="data">
          <thead>
            <tr>
              <th>{t("name")}</th>
              <th>{t("t_signal")}</th>
              <th>{t("t_buy")}</th>
              <th className="r">{t("l_buy_px")}</th>
              {showShares && <th className="r">{t("l_shares")}</th>}
              <th className="r">{t("l_cost")}</th>
              <th>{t("t_sell")}</th>
              <th className="r">{t("l_sell_px")}</th>
              <th className="r">{t("t_ret")}</th>
              <th className="r">{t("l_pnl")}</th>
              <th>{t("l_status")}</th>
            </tr>
          </thead>
          <tbody>
            {view.map((r) => (
              <tr key={`${r.code}-${r.buy}`}>
                <td className="nowrap"><strong>{r.name}</strong> <span className="muted num">{r.code}</span></td>
                <td className="num nowrap">{r.signal}</td>
                <td className="num nowrap">{r.buy}</td>
                <td className="r num">{r.buy_px?.toFixed(2) ?? "—"}</td>
                {showShares && <td className="r num">{r.shares ?? "—"}</td>}
                <td className="r num">{money(r.cost)}</td>
                <td className="num nowrap">{r.sell ?? "—"}</td>
                <td className="r num">{r.sell_px?.toFixed(2) ?? "—"}</td>
                <td className="r"><Pct v={r.ret} /></td>
                <td className="r num">{money(r.pnl)}</td>
                <td className="nowrap small" title={r.note}>{r.status === "sold" ? t("l_sold") : <span className="muted">{t("l_holding")}</span>}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Pager page={page} pages={pages} onChange={setPage} />
    </>
  );
}

function Reasons({ title, items }: { title: string; items: Record<string, number> }) {
  const list = Object.entries(items).sort((a, b) => b[1] - a[1]);
  const total = list.reduce((a, x) => a + x[1], 0);
  if (!total) return null;
  return (
    <>
      <h3 className="sub-h">{title}</h3>
      <ul className="hbars">
        {list.map(([k, n]) => (
          <li key={k}>
            <span className="hb-name wide">{k}</span>
            <span className="hb-track"><span className="hb-fill gray" style={{ width: `${(n / total) * 100}%` }} /></span>
            <span className="hb-val num">{n}</span>
          </li>
        ))}
      </ul>
    </>
  );
}

export function Live() {
  const { t } = useApp();
  const [data, err] = useData<LiveData>("live.json");

  const chart = useMemo(() => {
    if (!data) return null;
    const o = baseOption();
    const line = (name: string, d: number[], color: string, width: number, dashed = false) => ({
      name, type: "line", showSymbol: false, data: d, lineStyle: { width, color, type: dashed ? "dashed" : "solid" }, itemStyle: { color },
    });
    return {
      ...o,
      tooltip: { ...(o.tooltip as object), valueFormatter: (x: unknown) => (typeof x === "number" ? `${((x - 1) * 100).toFixed(2)}%` : "—") },
      xAxis: { ...(o.xAxis as object), data: data.dates },
      yAxis: { ...(o.yAxis as object), axisLabel: { formatter: (x: number) => `${((x - 1) * 100).toFixed(0)}%`, color: cssVar("--muted") } },
      series: [
        line(t("l_streak"), data.streak.curve, cssVar("--up"), 2.5),
        line(t("l_bottom"), data.bottom.curve, cssVar("--ink"), 2.5),
        line(t("l_csi1000"), data.bench.csi1000, cssVar("--amber"), 1.5, true),
        line(t("l_hs300"), data.bench.hs300, cssVar("--muted"), 1.5, true),
      ],
    };
  }, [data, t]);

  if (!data || !chart) return <Status loading={!err} err={err} />;
  const s = data.streak;
  const b = data.bottom;
  const held = (a: Acct) => a.trades.filter((x) => x.status === "held").length;
  const failsN = Object.values(s.fails).reduce((a, x) => a + x, 0);
  const skipsN = Object.values(b.skips).reduce((a, x) => a + x, 0);

  return (
    <>
      <PageHead title={t("l_title")} sub={t("l_sub")} />
      <div className="banner">{t("l_banner", { d: data.period[1] })}</div>

      <Card title={t("l_curve")}>
        <div className="kpis six">
          <div className="kpi"><span className="label">{t("l_streak")}</span><span className="val"><Pct v={s.ret} /></span>
            <span className="muted small">{t("l_dd")} {s.dd.toFixed(2)}%</span></div>
          <div className="kpi"><span className="label">{t("l_bottom")}</span><span className="val"><Pct v={b.ret} /></span>
            <span className="muted small">{t("l_dd")} {b.dd.toFixed(2)}%</span></div>
          <div className="kpi"><span className="label">{t("l_csi1000")}</span><span className="val"><Pct v={data.bench_ret.csi1000} /></span></div>
          <div className="kpi"><span className="label">{t("l_hs300")}</span><span className="val"><Pct v={data.bench_ret.hs300} /></span></div>
        </div>
        <Chart option={chart} height={300} label={t("l_curve")} />
        <p className="note">{t("l_curve_note")}</p>
      </Card>

      <Card title={t("l_streak")}>
        <p className="note">{t("l_streak_rule")}</p>
        <div className="kpis six">
          <div className="kpi"><span className="label">{t("l_final")}</span><span className="val num">{money(s.final)}</span></div>
          <div className="kpi"><span className="label">{t("l_n")}</span><span className="val num">{s.trades.length}</span>
            <span className="muted small">{t("l_held")} {held(s)}</span></div>
          <div className="kpi"><span className="label">{t("l_hit")}</span><span className="val num">{s.hit_rate?.toFixed(1) ?? "—"}%</span>
            <span className="muted small">{t("l_hit_base", { x: s.base_hit_rate?.toFixed(1) ?? "—" })}</span></div>
        </div>
        <h3 className="sub-h">{t("l_trades")}</h3>
        <TradeTable rows={s.trades} showShares={false} />
        <Reasons title={t("l_fails", { n: failsN })} items={s.fails} />
      </Card>

      <Card title={t("l_bottom")}>
        <p className="note">{t("l_bottom_rule", { thr: b.threshold })}</p>
        <div className="kpis six">
          <div className="kpi"><span className="label">{t("l_final")}</span><span className="val num">{money(b.final)}</span></div>
          <div className="kpi"><span className="label">{t("l_n")}</span><span className="val num">{b.trades.length}</span>
            <span className="muted small">{t("l_held")} {held(b)}</span></div>
          <div className="kpi"><span className="label">{t("l_sel")}</span><span className="val num">{b.selected}</span>
            <span className="muted small">{t("l_sel_of", { x: b.signals })}</span></div>
        </div>
        <h3 className="sub-h">{t("l_trades")}</h3>
        <TradeTable rows={b.trades} showShares />
        <Reasons title={t("l_skips", { n: skipsN })} items={b.skips} />
      </Card>

      <Card title={t("l_limits")}>
        <ul className="plain">
          <li>{t("l_limit_1")}</li>
          <li>{t("l_limit_2")}</li>
          <li>{t("l_limit_3")}</li>
          <li>{t("l_limit_4")}</li>
        </ul>
      </Card>
    </>
  );
}
