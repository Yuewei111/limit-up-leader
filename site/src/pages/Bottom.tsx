import { useMemo, useState } from "react";
import { useData } from "../api";
import { Card, PageHead, Pager, Pct, Status } from "../components/bits";
import { baseOption, Chart, cssVar } from "../components/Chart";
import type { Key } from "../i18n";
import { useApp } from "../store";

// 底部放量阳线模型:和连板评分分开的另一条模型线。数据由 research/bottom_export.py 导出。
type R3 = [number, number, number]; // 5 个种子的 [中位数, 最小, 最大]
interface Tier { tier: string; n: number; net: number; median: number; win: number; loss10: number; years: Record<string, number>; pos_years: number; mkt: number; excess_net: number }
interface Stats { cum: number; ann: number; dd: number; vol: number; sharpe: number | null; years: Record<string, number> }
interface Cand {
  name: [string, string];
  exit: [string, string];
  all_n: number;
  all_net: number;
  tiers: Tier[];
  account: Stats & { n: number; taken_share: number; expo: number; turnover: number };
  bench: Stats;
  vs_market: { gross: R3; mkt: R3; excess_net: R3; same_day: R3; acct: R3; acct_dd: R3; bench_acct: R3; acct_minus_bench: R3; seeds_better: number };
  curve: number[];
  bench_curve: number[];
}
interface BottomData {
  updated_at: string;
  period: [string, string];
  stake_pct: number;
  cost_pct: number;
  dates: string[];
  ew: number[];
  ew_stats: Stats;
  order: string[];
  candidates: Record<string, Cand>;
}
// [代码, 名称, 行业, 信号日, 买入日, 卖出日, 持有天数, 净收益%, 门槛档, 账户是否成交, 扣成本后相对指数的超额%]
type Trade = [string, string, string | null, string, string, string, number, number, string, number, number];

const PER_PAGE = 25;
const sign = (v: number, d = 1) => `${v > 0 ? "+" : ""}${v.toFixed(d)}%`;
const r3 = (a: R3, d = 2) => `${sign(a[0], d)} (${sign(a[1], d)} ~ ${sign(a[2], d)})`;

export function Bottom() {
  const { t, lang, sectorName } = useApp();
  const li = lang === "zh" ? 0 : 1;
  const [data, err] = useData<BottomData>("bottom.json");
  const [cid, setCid] = useState<string | null>(null);
  const id = cid ?? data?.order[0] ?? null;
  const [trades, terr] = useData<Trade[]>(id ? `bottom_trades_${id}.json` : null);
  const [page, setPage] = useState(1);
  const [onlyTaken, setOnlyTaken] = useState(false);

  const chart = useMemo(() => {
    if (!data || !id) return null;
    const c = data.candidates[id];
    const o = baseOption();
    const pct = { formatter: (x: number) => `${((x - 1) * 100).toFixed(0)}%`, color: cssVar("--muted") };
    const line = (name: string, d: number[], color: string, width: number, dashed = false) => ({
      name, type: "line", showSymbol: false, data: d, lineStyle: { width, color, type: dashed ? "dashed" : "solid" }, itemStyle: { color },
    });
    return {
      ...o,
      tooltip: { ...(o.tooltip as object), valueFormatter: (x: unknown) => (typeof x === "number" ? `${((x - 1) * 100).toFixed(1)}%` : "—") },
      xAxis: { ...(o.xAxis as object), data: data.dates },
      yAxis: { ...(o.yAxis as object), axisLabel: pct },
      series: [
        line(t("b_this"), c.curve, cssVar("--ink"), 2.5),
        line(t("b_bench_line"), c.bench_curve, cssVar("--amber"), 2),
        line(t("b_ew_line"), data.ew, cssVar("--muted"), 1.5, true),
      ],
    };
  }, [data, id, t]);

  if (!data || !id || !chart) return <Status loading={!err} err={err} />;
  const c = data.candidates[id];
  const a = c.account;
  const v = c.vs_market;
  const years = Object.keys(a.years);
  const list = (trades ?? []).filter((x) => !onlyTaken || x[9] === 1);
  const pages = Math.ceil(list.length / PER_PAGE);
  const rows = list.slice((page - 1) * PER_PAGE, page * PER_PAGE);
  const pick = (k: string) => { setCid(k); setPage(1); };
  const vsRows: [Key, string][] = [
    ["b_vs_gross", r3(v.gross)], ["b_vs_mkt", r3(v.mkt)], ["b_vs_excess", r3(v.excess_net)], ["b_vs_sameday", r3(v.same_day)],
    ["b_vs_acct", r3(v.acct, 1)], ["b_vs_bench", r3(v.bench_acct, 1)], ["b_vs_diff", r3(v.acct_minus_bench, 1)],
  ];
  const num = (x: number | null) => (x === null ? "—" : x.toFixed(2));

  return (
    <>
      <PageHead title={t("b_title")} sub={t("b_sub")} />
      <div className="banner">{t("b_banner")}</div>

      <div className="seg wrap-seg" role="group" aria-label={t("b_exit")}>
        {data.order.map((k) => (
          <button key={k} className={k === id ? "on" : ""} onClick={() => pick(k)} aria-pressed={k === id}>
            {data.candidates[k].name[li]}
          </button>
        ))}
      </div>

      <Card title={t("b_vs_title")} className="theory">
        <p className="note">{t("b_vs_text")}</p>
        <div className="table-wrap">
          <table className="data">
            <thead>
              <tr><th>{t("b_item")}</th><th className="r">{t("b_med_range")}</th></tr>
            </thead>
            <tbody>
              {vsRows.map(([k, val]) => (
                <tr key={k}><td>{t(k)}</td><td className="r num nowrap">{k === "b_vs_excess" || k === "b_vs_diff" ? <strong>{val}</strong> : val}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="note">{t("b_vs_better", { n: v.seeds_better })} {t("b_vs_note")}</p>
      </Card>

      <Card title={t("b_rules")}>
        <dl className="rules">
          <dt>{t("b_rule_signal")}</dt><dd>{t("b_rule_signal_v")}</dd>
          <dt>{t("b_rule_buy")}</dt><dd>{t("b_rule_buy_v")}</dd>
          <dt>{t("b_rule_pick")}</dt><dd>{t("b_rule_pick_v")}</dd>
          <dt>{t("b_rule_sell")}</dt><dd><strong>{c.exit[li]}</strong></dd>
          <dt>{t("b_rule_size")}</dt><dd>{t("b_rule_size_v", { p: data.stake_pct })}</dd>
          <dt>{t("b_rule_cost")}</dt><dd>{t("b_rule_cost_v", { c: data.cost_pct })}</dd>
        </dl>
      </Card>

      <Card title={t("b_picked")}>
        <p className="note">{t("b_picked_note")}</p>
        <div className="table-wrap">
          <table className="data">
            <thead>
              <tr>
                <th>{t("b_tier")}</th>
                <th className="r">{t("b_n")}</th>
                <th className="r">{t("b_net")}</th>
                <th className="r">{t("b_win")}</th>
                <th className="r">{t("b_loss10")}</th>
                {years.map((y) => <th key={y} className="r">{y}</th>)}
                <th className="r">{t("b_mkt_col")}</th>
                <th className="r">{t("b_excess_col")}</th>
              </tr>
            </thead>
            <tbody>
              {c.tiers.map((x) => (
                <tr key={x.tier}>
                  <td className="nowrap">{t("b_tier_v", { x: x.tier })}</td>
                  <td className="r num">{x.n}</td>
                  <td className="r"><Pct v={x.net} /></td>
                  <td className="r num">{x.win.toFixed(1)}%</td>
                  <td className="r num">{x.loss10.toFixed(1)}%</td>
                  {years.map((y) => <td key={y} className="r"><Pct v={x.years[y]} /></td>)}
                  <td className="r"><Pct v={x.mkt} /></td>
                  <td className="r"><strong><Pct v={x.excess_net} /></strong></td>
                </tr>
              ))}
              <tr className="failed">
                <td className="nowrap">{t("b_all")}</td>
                <td className="r num">{c.all_n}</td>
                <td className="r"><Pct v={c.all_net} /></td>
                <td colSpan={4 + years.length} />
              </tr>
            </tbody>
          </table>
        </div>
      </Card>

      <Card title={t("b_acct")}>
        <p className="note">{t("b_acct_note")}</p>
        <div className="kpis six">
          <div className="kpi"><span className="label">{t("b_cum")}</span><span className="val"><Pct v={a.cum} digits={1} /></span>
            <span className="muted small">{t("b_bench_line")} {sign(c.bench.cum)}</span></div>
          <div className="kpi"><span className="label">{t("b_ann")}</span><span className="val"><Pct v={a.ann} digits={1} /></span></div>
          <div className="kpi"><span className="label">{t("b_dd")}</span><span className="val"><Pct v={a.dd} digits={1} /></span>
            <span className="muted small">{t("b_dd_worst")} {sign(v.acct_dd[1])}</span></div>
          <div className="kpi"><span className="label">{t("b_sharpe")}</span><span className="val num">{num(a.sharpe)}</span>
            <span className="muted small">{t("b_bench_line")} {num(c.bench.sharpe)}</span></div>
          <div className="kpi"><span className="label">{t("b_expo")}</span><span className="val num">{a.expo.toFixed(0)}%</span></div>
          <div className="kpi"><span className="label">{t("b_taken")}</span><span className="val num">{a.n}</span>
            <span className="muted small">{t("b_taken_share", { x: a.taken_share })}</span></div>
        </div>
        <Chart option={chart} height={300} label={t("b_curve")} />
        <div className="table-wrap">
          <table className="data">
            <thead>
              <tr>
                <th>{t("b_year")}</th>
                {years.map((y) => <th key={y} className="r">{y}</th>)}
                <th className="r">{t("b_cum")}</th>
                <th className="r">{t("b_dd")}</th>
                <th className="r">{t("b_sharpe")}</th>
              </tr>
            </thead>
            <tbody>
              {([[t("b_this"), a], [t("b_bench_line"), c.bench], [t("b_ew_line"), data.ew_stats]] as [string, Stats][]).map(([name, s]) => (
                <tr key={name}>
                  <td className="nowrap">{name}</td>
                  {years.map((y) => <td key={y} className="r"><Pct v={s.years[y]} digits={1} /></td>)}
                  <td className="r"><strong><Pct v={s.cum} digits={1} /></strong></td>
                  <td className="r"><Pct v={s.dd} digits={1} /></td>
                  <td className="r num">{num(s.sharpe)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <Card
        title={t("b_trades")}
        aside={
          <label className="muted small check">
            <input type="checkbox" checked={onlyTaken} onChange={(e) => { setOnlyTaken(e.target.checked); setPage(1); }} /> {t("b_only_taken")}
          </label>
        }
      >
        <p className="note">{t("b_trades_note")}</p>
        {!trades ? <Status loading={!terr} err={terr} /> : (
          <>
            <div className="table-wrap">
              <table className="data">
                <thead>
                  <tr>
                    <th>{t("name")}</th>
                    <th>{t("b_sector")}</th>
                    <th>{t("t_signal")}</th>
                    <th>{t("t_buy")}</th>
                    <th>{t("t_sell")}</th>
                    <th className="r">{t("b_days")}</th>
                    <th className="r">{t("t_ret")}</th>
                    <th className="r">{t("b_excess_col")}</th>
                    <th>{t("b_tier")}</th>
                    <th>{t("b_in_acct")}</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map(([code, name, sec, sig, buy, sell, days, ret, tier, taken, ex]) => (
                    <tr key={`${code}-${buy}`} className={taken ? "" : "failed"}>
                      <td className="nowrap"><strong>{name}</strong> <span className="muted num">{code}</span></td>
                      <td className="nowrap muted small">{sectorName(sec)}</td>
                      <td className="num nowrap">{sig}</td>
                      <td className="num nowrap">{buy}</td>
                      <td className="num nowrap">{sell}</td>
                      <td className="r num">{days}</td>
                      <td className="r"><Pct v={ret} /></td>
                      <td className="r"><Pct v={ex} /></td>
                      <td className="nowrap small">{t("b_tier_v", { x: tier })}</td>
                      <td className="nowrap small">{taken ? t("b_yes") : <span className="muted">{t("b_no")}</span>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <Pager page={page} pages={pages} onChange={setPage} />
          </>
        )}
      </Card>

      <Card title={t("b_limits")}>
        <ul className="plain">
          <li><strong>{t("b_limit_0")}</strong></li>
          <li>{t("b_limit_1")}</li>
          <li>{t("b_limit_2")}</li>
          <li>{t("b_limit_3")}</li>
          <li>{t("b_limit_4")}</li>
        </ul>
      </Card>
    </>
  );
}
