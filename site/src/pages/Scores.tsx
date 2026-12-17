import { Fragment, useMemo, useState } from "react";
import { PageHead, StreakBadge } from "../components/bits";
import type { Key } from "../i18n";
import { useApp } from "../store";
import type { Day, Stock } from "../types";

type SortKey = "score" | "prob" | "st" | "to" | "mv" | "n" | "sec";

function Detail({ s }: { s: Stock }) {
  const { t, meta, lang } = useApp();
  const rows = meta.indicators.map((ind, i) => ({ name: ind[lang], v: s.d[i] ?? 0 })).sort((a, b) => Math.abs(b.v) - Math.abs(a.v));
  const max = Math.max(1, ...rows.map((r) => Math.abs(r.v)));
  const total = rows.reduce((a, r) => a + r.v, 0);
  return (
    <div className="detail">
      <h3>{t("detail_title")}</h3>
      <ul className="bars">
        {rows.map((r) => (
          <li key={r.name}>
            <span className="bar-name">{r.name}</span>
            <span className="bar-track">
              <span className={`bar-fill ${r.v >= 0 ? "pos" : "neg"}`} style={{ width: `${(Math.abs(r.v) / max) * 50}%`, [r.v >= 0 ? "left" : "right"]: "50%" }} />
            </span>
            <span className={`bar-val num ${r.v > 0 ? "up" : r.v < 0 ? "down" : ""}`}>{`${r.v > 0 ? "+" : ""}${r.v.toFixed(1)}`}</span>
          </li>
        ))}
        <li className="sum">
          <span className="bar-name">{t("total")}</span>
          <span className="bar-track" />
          <span className="bar-val num">{`${total > 0 ? "+" : ""}${total.toFixed(1)}`}</span>
        </li>
      </ul>
      <p className="muted small">{t("detail_note")}</p>
    </div>
  );
}

export function Scores({ day }: { day: Day }) {
  const { t, version, sectorName } = useApp();
  const [sort, setSort] = useState<{ key: SortKey; dir: 1 | -1 }>({ key: "score", dir: -1 });
  const [sector, setSector] = useState("");
  const [streak, setStreak] = useState("");
  const [open, setOpen] = useState<string | null>(null);

  const sectors = useMemo(() => [...new Set(day.stocks.map((s) => s.sec ?? ""))].sort((a, b) => sectorName(a || null).localeCompare(sectorName(b || null))), [day, sectorName]);
  const ranks = useMemo(() => {
    const m = new Map<string, number>();
    [...day.stocks].sort((a, b) => b.s[version] - a.s[version] || (b.p ?? 0) - (a.p ?? 0)).forEach((s, i) => m.set(s.c, i + 1));
    return m;
  }, [day, version]);

  const rows = useMemo(() => {
    const val = (s: Stock): number | string => {
      switch (sort.key) {
        case "score": return s.s[version] * 1000 - (ranks.get(s.c) ?? 0);
        case "prob": return s.p ?? -1;
        case "st": return s.st;
        case "to": return s.to ?? -1;
        case "mv": return s.mv ?? -1;
        case "n": return s.n;
        case "sec": return sectorName(s.sec);
      }
    };
    return day.stocks
      .filter((s) => (!sector || (s.sec ?? "") === sector) && (!streak || (streak === "3" ? s.st >= 3 : s.st === Number(streak))))
      .sort((a, b) => {
        const x = val(a), y = val(b);
        return (typeof x === "string" ? x.localeCompare(y as string) : x - (y as number)) * sort.dir;
      });
  }, [day, sort, sector, streak, version, ranks, sectorName]);

  const th = (key: SortKey, label: Key, cls = "") => (
    <th className={cls} aria-sort={sort.key === key ? (sort.dir === 1 ? "ascending" : "descending") : undefined}>
      <button onClick={() => setSort((s) => ({ key, dir: s.key === key ? (s.dir === 1 ? -1 : 1) : key === "n" || key === "sec" ? 1 : -1 }))}>
        {t(label)}
        <span className="arrow" aria-hidden="true">{sort.key === key ? (sort.dir === 1 ? "▲" : "▼") : ""}</span>
      </button>
    </th>
  );

  return (
    <>
      <PageHead title={t("scores_title")} sub={t("scores_sub")} />
      <div className="filters">
        <select value={sector} onChange={(e) => setSector(e.target.value)} aria-label={t("sector")}>
          <option value="">{t("all_sectors")}</option>
          {sectors.map((k) => <option key={k} value={k}>{sectorName(k || null)}</option>)}
        </select>
        <select value={streak} onChange={(e) => setStreak(e.target.value)} aria-label={t("streak")}>
          <option value="">{t("all_streaks")}</option>
          <option value="1">{t("first_board")}</option>
          <option value="2">{t("boards", { n: 2 })}</option>
          <option value="3">{t("streak_3plus")}</option>
        </select>
        <span className="muted small">{t("count_stocks", { n: rows.length })}</span>
      </div>
      <div className="table-wrap">
        <table className="data">
          <thead>
            <tr>
              <th className="r">{t("rank")}</th>
              {th("n", "name")}
              {th("sec", "sector")}
              {th("st", "streak")}
              {th("score", "score", "r")}
              {th("prob", "prob", "r")}
              {th("to", "turnover", "r")}
              {th("mv", "float_mv", "r")}
            </tr>
          </thead>
          <tbody>
            {rows.map((s) => (
              <Fragment key={s.c}>
                <tr className={`${s.rk[version] > 0 ? "listed" : ""} ${open === s.c ? "open" : ""}`} onClick={() => setOpen(open === s.c ? null : s.c)}>
                  <td className="r num muted">{ranks.get(s.c)}</td>
                  <td>
                    <button className="row-toggle" aria-expanded={open === s.c}>
                      <strong>{s.n}</strong> <span className="muted num">{s.c}</span>
                      {s.ow && <span className="chip warn" title={t("one_word_tip")}>{t("one_word")}</span>}
                      {s.rk[version] > 0 && <span className="chip listed">{t("in_list")}</span>}
                    </button>
                  </td>
                  <td className="muted">{sectorName(s.sec)}</td>
                  <td><StreakBadge n={s.st} /></td>
                  <td className="r num"><strong>{s.s[version]}</strong></td>
                  <td className="r num">{s.p === null ? "—" : `${(s.p * 100).toFixed(0)}%`}</td>
                  <td className="r num">{s.to === null ? "—" : `${s.to.toFixed(1)}%`}</td>
                  <td className="r num">{s.mv === null ? "—" : s.mv.toFixed(0)}</td>
                </tr>
                {open === s.c && (
                  <tr className="detail-row">
                    <td colSpan={8}><Detail s={s} /></td>
                  </tr>
                )}
              </Fragment>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
