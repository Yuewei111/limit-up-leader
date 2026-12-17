import { useMemo, useState } from "react";
import { PageHead } from "../components/bits";
import { useApp } from "../store";
import type { Day, Stock } from "../types";

export function Ladder({ day }: { day: Day }) {
  const { t, version, sectorName } = useApp();
  const [sector, setSector] = useState<string>("");

  const sectors = useMemo(() => {
    const cnt = new Map<string, number>();
    for (const s of day.stocks) cnt.set(s.sec ?? "", (cnt.get(s.sec ?? "") ?? 0) + 1);
    return [...cnt.entries()].sort((a, b) => b[1] - a[1]);
  }, [day]);
  const active = sectors.some(([k]) => k === sector) ? sector : ""; // 换了日期后原来选的板块可能没有了

  const rungs = useMemo(() => {
    const by = new Map<number, Stock[]>();
    for (const s of day.stocks) {
      if (active && (s.sec ?? "") !== active) continue;
      by.set(s.st, [...(by.get(s.st) ?? []), s]);
    }
    return [...by.entries()].sort((a, b) => b[0] - a[0]).map(([n, list]) => ({ n, list: list.sort((a, b) => b.s[version] - a.s[version]) }));
  }, [day, active, version]);

  return (
    <>
      <PageHead title={t("ladder_title")} sub={t("ladder_sub")} />
      <div className="filters" role="group" aria-label={t("sector")}>
        <button className={`pill ${active === "" ? "on" : ""}`} onClick={() => setSector("")}>
          {t("all_sectors")} <span className="num">{day.stocks.length}</span>
        </button>
        {sectors.map(([k, n]) => (
          <button key={k} className={`pill ${active === k ? "on" : ""} ${day.top_sectors.includes(k) ? "hot" : ""}`} onClick={() => setSector(k)}
                  title={day.top_sectors.includes(k) ? t("hot_sectors") : undefined}>
            {sectorName(k || null)} <span className="num">{n}</span>
          </button>
        ))}
      </div>
      <p className="legend muted small">
        <span className="dot hot" /> {t("hot_sectors")}
      </p>

      <div className="ladder">
        {rungs.map(({ n, list }) => (
          <section key={n} className="rung">
            <div className="rung-head">
              <span className={`rung-n num s${Math.min(n, 5)}`}>{n}</span>
              <span>
                <strong>{n <= 1 ? t("first_board") : t("boards", { n })}</strong>
                <small className="muted">{t("count_stocks", { n: list.length })}</small>
              </span>
            </div>
            <div className="cards">
              {list.map((s) => (
                <article key={s.c} className={`stock ${s.rk[version] > 0 ? "listed" : ""} ${s.sec && day.top_sectors.includes(s.sec) ? "hot" : ""}`}>
                  <div className="stock-top">
                    <strong>{s.n}</strong>
                    <span className="score num" title={t("score")}>{s.s[version]}</span>
                  </div>
                  <div className="stock-meta muted">
                    <span className="num">{s.c}</span>
                    <span>{sectorName(s.sec)}</span>
                  </div>
                  <div className="stock-tags">
                    {s.ow && <span className="chip warn" title={t("one_word_tip")}>{t("one_word")}</span>}
                    {s.rk[version] > 0 && <span className="chip listed">{t("in_list")}</span>}
                  </div>
                </article>
              ))}
            </div>
          </section>
        ))}
      </div>
    </>
  );
}
