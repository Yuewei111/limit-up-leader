import type { ReactNode } from "react";
import { useApp } from "../store";
import type { Period } from "../types";

/** 涨跌幅:涨红跌绿(国内习惯),带正负号 */
export function Pct({ v, digits = 2 }: { v: number | null | undefined; digits?: number }) {
  if (v === null || v === undefined) return <span className="muted">—</span>;
  const cls = v > 0 ? "up" : v < 0 ? "down" : "";
  return <span className={`num ${cls}`}>{`${v > 0 ? "+" : ""}${v.toFixed(digits)}%`}</span>;
}

export function StreakBadge({ n }: { n: number }) {
  const { t } = useApp();
  return <span className={`badge streak s${Math.min(n, 5)}`}>{n <= 1 ? t("first_board") : t("boards", { n })}</span>;
}

export function PeriodTag({ p }: { p: Period }) {
  const { t } = useApp();
  return <span className={`badge period ${p}`}>{t(`period_${p}`)}</span>;
}

export function HitChip({ hit }: { hit: boolean }) {
  const { t } = useApp();
  return <span className={`chip ${hit ? "hit" : "miss"}`}>{hit ? t("hit") : t("miss")}</span>;
}

export function PageHead({ title, sub, children }: { title: string; sub?: string; children?: ReactNode }) {
  return (
    <div className="page-head">
      <div>
        <h1>{title}</h1>
        {sub && <p className="sub">{sub}</p>}
      </div>
      {children}
    </div>
  );
}

export function Card({ title, children, className = "", aside }: { title?: string; children: ReactNode; className?: string; aside?: ReactNode }) {
  return (
    <section className={`card ${className}`}>
      {(title || aside) && (
        <div className="card-head">
          {title && <h2>{title}</h2>}
          {aside}
        </div>
      )}
      {children}
    </section>
  );
}

export function Pager({ page, pages, onChange }: { page: number; pages: number; onChange: (p: number) => void }) {
  const { t } = useApp();
  if (pages <= 1) return null;
  return (
    <div className="pager">
      <button disabled={page <= 1} onClick={() => onChange(page - 1)}>
        {t("prev_page")}
      </button>
      <span className="muted">{t("page_of", { a: page, b: pages })}</span>
      <button disabled={page >= pages} onClick={() => onChange(page + 1)}>
        {t("next_page")}
      </button>
    </div>
  );
}

export function Status({ loading, err }: { loading: boolean; err: string | null }) {
  const { t } = useApp();
  if (err) return <div className="status err">{`${t("load_fail")}: ${err}`}</div>;
  if (loading) return <div className="status">{t("loading")}</div>;
  return null;
}
