import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { tr, type Key } from "./i18n";
import type { Lang, Meta, Version } from "./types";

export type Route = "overview" | "ladder" | "scores" | "record" | "account" | "bottom" | "live" | "method";
export const ROUTES: Route[] = ["overview", "ladder", "scores", "record", "account", "bottom", "live", "method"];
// 网站分三个板块,各有自己的页面。底部放量和模拟仓目前各只有一页。
export type Section = "streak" | "bottom" | "live";
export const SECTIONS: Section[] = ["streak", "bottom", "live"];
export const SECTION_ROUTES: Record<Section, Route[]> = {
  streak: ["overview", "ladder", "scores", "record", "account", "method"],
  bottom: ["bottom"],
  live: ["live"],
};
export const sectionOf = (r: Route): Section => SECTIONS.find((s) => SECTION_ROUTES[s].includes(r)) ?? "streak";

interface Ctx {
  meta: Meta;
  lang: Lang;
  setLang: (l: Lang) => void;
  version: Version;
  setVersion: (v: Version) => void;
  route: Route;
  date: string;
  go: (route?: Route, date?: string) => void;
  t: (key: Key, vars?: Record<string, string | number>) => string;
  sectorName: (code: string | null) => string;
}

const C = createContext<Ctx | null>(null);

function readPref(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null; // 隐私模式等情况下存储不可用,用默认值
  }
}
function writePref(key: string, v: string) {
  try {
    localStorage.setItem(key, v);
  } catch {
    /* 存不了就算了 */
  }
}

/** 地址栏的 #/页面?d=日期 */
function parseHash(meta: Meta): { route: Route; date: string } {
  const [path, query] = window.location.hash.replace(/^#\/?/, "").split("?");
  const route = (ROUTES as string[]).includes(path) ? (path as Route) : "overview";
  const want = new URLSearchParams(query ?? "").get("d");
  const dates = meta.dates;
  let date = dates[dates.length - 1];
  if (want) {
    // 选了非交易日:退到它之前最近的一个交易日
    const earlier = dates.filter((d) => d <= want);
    date = earlier.length ? earlier[earlier.length - 1] : dates[0];
  }
  return { route, date };
}

export function Provider({ meta, children }: { meta: Meta; children: ReactNode }) {
  const [lang, setLangState] = useState<Lang>(() => (readPref("lang") === "en" ? "en" : "zh"));
  const [version, setVersionState] = useState<Version>(() => {
    const v = readPref("version");
    return v === "rule" || v === "ml" ? v : meta.default_version;
  });
  const [loc, setLoc] = useState(() => parseHash(meta));

  useEffect(() => {
    const on = () =>
      setLoc((old) => {
        const next = parseHash(meta);
        if (next.route !== old.route) window.scrollTo(0, 0); // 换页面回到顶部;只换日期则留在原处
        return next;
      });
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, [meta]);

  useEffect(() => {
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
    document.title = tr(lang, "site");
  }, [lang]);

  const setLang = useCallback((l: Lang) => {
    writePref("lang", l);
    setLangState(l);
  }, []);
  const setVersion = useCallback((v: Version) => {
    writePref("version", v);
    setVersionState(v);
  }, []);
  const go = useCallback(
    (route?: Route, date?: string) => {
      const r = route ?? loc.route;
      const d = date ?? loc.date;
      const latest = meta.dates[meta.dates.length - 1];
      window.location.hash = d === latest ? `/${r}` : `/${r}?d=${d}`;
    },
    [loc, meta],
  );

  const value = useMemo<Ctx>(
    () => ({
      meta,
      lang,
      setLang,
      version,
      setVersion,
      route: loc.route,
      date: loc.date,
      go,
      t: (key, vars) => tr(lang, key, vars),
      sectorName: (code) => (code && meta.sectors[code] ? meta.sectors[code][lang] : tr(lang, "unknown_sector")),
    }),
    [meta, lang, version, loc, go, setLang, setVersion],
  );
  return <C.Provider value={value}>{children}</C.Provider>;
}

export function useApp(): Ctx {
  const c = useContext(C);
  if (!c) throw new Error("useApp 要在 Provider 里用");
  return c;
}
