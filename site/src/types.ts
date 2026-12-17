export type Lang = "zh" | "en";
export type Version = "rule" | "ml";
export type Period = "research" | "holdout" | "live";
export type Tier = "冷" | "温" | "热";

export interface Meta {
  updated_at: string;
  dates: string[];
  versions: Version[];
  default_version: Version;
  periods: Record<Period, [string, string] | null>;
  holdout_runs: number;
  min_score: number;
  max_picks: number;
  stale?: boolean;
  sectors: Record<string, { zh: string; en: string }>;
  indicators: { key: string; zh: string; en: string }[];
  costs: { commission: number; slippage: number; stamp_duty: number };
  /** 名单按"次日开盘买不买得到"分两组后的收益(毛收益 %) */
  finding?: {
    locked_share: number; locked_more_boards: number; locked_ret: number;
    open_share: number; open_more_boards: number; open_ret_from_close: number; open_gap: number; open_ret_from_open: number;
  };
}

export interface Stock {
  c: string; // 代码
  n: string; // 名称
  sec: string | null; // 行业代码
  st: number; // 连板数
  ow: boolean; // 一字板
  to: number | null; // 换手率 %
  mv: number | null; // 流通市值 亿
  s: Record<Version, number>; // 评分
  p: number | null; // 连板概率
  rk: Record<Version, number>; // 名单里的排名,0 表示没进名单
  d: (number | null)[]; // 规则版各指标得分
}

export interface PickResult {
  c: string;
  n: string;
  st: number;
  hit: boolean;
  pct: number | null;
}

export interface Day {
  date: string;
  period: Period;
  sentiment: { score: number | null; tier: Tier | null; parts: Record<string, number | null> };
  trail: [string, number | null][];
  kpi: { n_up: number; n_down: number; broken_ratio: number | null; max_streak: number; prev_up_ret: number | null };
  top_sectors: string[];
  stocks: Stock[];
  picks: Record<Version, string[]>;
  prev: ({ date: string } & Record<Version, PickResult[]>) | null;
}

export interface Group {
  k: string;
  n: number;
  hit: number | null;
}

export interface Scoreboard {
  baseline: { all: number; random5: number; n_all: number; days: number; cum: [string, number][] };
  versions: Record<
    Version,
    { n: number; hit: number; days_with_picks: number; by_streak: Group[]; by_tier: Group[]; by_year: Group[]; by_period: Group[]; cum: [string, number][] }
  >;
  // 每条记录:[代码, 名称, 连板数, 是否命中, 次日涨跌幅]
  records: ({ d: string; period: Period } & Record<Version, [string, string, number, number, number | null][]>)[];
}

export interface Account {
  initial: number;
  hs300: [string, number][];
  versions: Record<
    Version,
    {
      curve: [string, number][];
      theory: [string, number][];
      stats: Record<string, number | null>;
      fail_reasons: Record<string, number>;
      n_trades: number;
      // [代码, 名称, 信号日, 买入日, 卖出日, 买入价, 卖出价, 收益%, 状态, 备注]
      trades: [string, string, string, string, string | null, number | null, number | null, number | null, string, string][];
    }
  >;
}
