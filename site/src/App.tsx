import { useData } from "./api";
import { Status } from "./components/bits";
import type { Key } from "./i18n";
import { Account } from "./pages/Account";
import { Bottom } from "./pages/Bottom";
import { Ladder } from "./pages/Ladder";
import { Method } from "./pages/Method";
import { Overview } from "./pages/Overview";
import { Record as RecordPage } from "./pages/Record";
import { Scores } from "./pages/Scores";
import { Live } from "./pages/Live";
import { Provider, SECTION_ROUTES, SECTIONS, sectionOf, useApp, type Route } from "./store";
import type { Day, Meta, Period } from "./types";

const DAILY: Route[] = ["overview", "ladder", "scores"]; // 这三页的内容跟着日期变

function periodOf(meta: Meta, date: string): Period {
  for (const p of ["live", "holdout", "research"] as Period[]) {
    const r = meta.periods[p];
    if (r && date >= r[0] && date <= r[1]) return p;
  }
  return "research";
}

function DateBar() {
  const { meta, date, go, t } = useApp();
  const i = meta.dates.indexOf(date);
  const last = meta.dates.length - 1;
  return (
    <div className="datebar">
      <button onClick={() => go(undefined, meta.dates[i - 1])} disabled={i <= 0} aria-label={t("prev_day")}>
        ‹ {t("prev_day")}
      </button>
      <input
        type="date"
        value={date}
        min={meta.dates[0]}
        max={meta.dates[last]}
        onChange={(e) => e.target.value && go(undefined, e.target.value)}
        aria-label={t("date")}
      />
      <button onClick={() => go(undefined, meta.dates[i + 1])} disabled={i >= last} aria-label={t("next_day")}>
        {t("next_day")} ›
      </button>
      <button onClick={() => go(undefined, meta.dates[last])} disabled={i >= last}>
        {t("latest")}
      </button>
      <span className={`badge period ${periodOf(meta, date)}`}>{t(`period_${periodOf(meta, date)}` as Key)}</span>
    </div>
  );
}

function Shell() {
  const { meta, route, date, go, lang, setLang, version, setVersion, t } = useApp();
  const daily = DAILY.includes(route);
  const section = sectionOf(route);
  const [day, err] = useData<Day>(daily ? `days/${date}.json` : null);

  return (
    <>
      <header className="top">
        <div className="wrap top-row">
          <a className="brand" href="#/overview" onClick={() => window.scrollTo(0, 0)}>
            <span className="brand-mark" aria-hidden="true">研</span>
            <span>
              <strong>{t("site")}</strong>
              <small>{t("tagline")}</small>
            </span>
          </a>
          <div className="controls">
            {section === "streak" && ( // 规则版/机器学习版是连板模型的版本,底部放量板块用不到
              <div className="seg" role="group" aria-label={t("version")}>
                {meta.versions.map((v) => (
                  <button key={v} className={v === version ? "on" : ""} onClick={() => setVersion(v)} aria-pressed={v === version}>
                    {t(`v_${v}` as Key)}
                  </button>
                ))}
              </div>
            )}
            <div className="seg" role="group" aria-label="Language">
              <button className={lang === "zh" ? "on" : ""} onClick={() => setLang("zh")} aria-pressed={lang === "zh"}>
                中文
              </button>
              <button className={lang === "en" ? "on" : ""} onClick={() => setLang("en")} aria-pressed={lang === "en"}>
                EN
              </button>
            </div>
          </div>
        </div>
        <div className="wrap sections" role="group" aria-label={t("sections")}>
          {SECTIONS.map((s) => (
            <a key={s} href={`#/${SECTION_ROUTES[s][0]}`} className={s === section ? "on" : ""} aria-current={s === section ? "true" : undefined}
               onClick={(e) => { e.preventDefault(); go(SECTION_ROUTES[s][0]); }}>
              <strong>{t(`sec_${s}` as Key)}</strong>
              <small>{t(`sec_${s}_sub` as Key)}</small>
            </a>
          ))}
        </div>
        <nav className="wrap tabs" aria-label="Pages">
          {SECTION_ROUTES[section].map((r) => (
            <a key={r} href={`#/${r}`} className={r === route ? "on" : ""} aria-current={r === route ? "page" : undefined}
               onClick={(e) => { e.preventDefault(); go(r); }}>
              {t(`nav_${r}` as Key)}
            </a>
          ))}
        </nav>
      </header>

      <main className="wrap">
        {meta.stale && <div className="banner warn">{t("stale")}</div>}
        {lang === "en" && <div className="banner">{t("glossary")}</div>}
        {section === "streak" && !meta.periods.holdout && !meta.periods.live && <div className="banner">{t("period_note_research")}</div>}
        {daily && <DateBar />}
        {daily && !day && <Status loading={!err} err={err} />}
        {route === "overview" && day && <Overview day={day} />}
        {route === "ladder" && day && <Ladder day={day} />}
        {route === "scores" && day && <Scores day={day} />}
        {route === "record" && <RecordPage />}
        {route === "account" && <Account />}
        {route === "bottom" && <Bottom />}
        {route === "live" && <Live />}
        {route === "method" && <Method />}
      </main>

      <footer className="foot">
        <div className="wrap">
          <p>{t("disclaimer")}</p>
          <p className="muted">
            {t("updated")}: {meta.updated_at.replace("T", " ")}
          </p>
        </div>
      </footer>
    </>
  );
}

export function App() {
  const [meta, err] = useData<Meta>("meta.json");
  if (!meta) return <div className="status boot">{err ? `数据加载失败 / Failed to load data: ${err}` : "加载中… / Loading…"}</div>;
  return (
    <Provider meta={meta}>
      <Shell />
    </Provider>
  );
}
