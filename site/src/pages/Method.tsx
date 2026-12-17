import type { ReactNode } from "react";
import { useData } from "../api";
import { Card, PageHead } from "../components/bits";
import { useApp } from "../store";
import type { Account, Scoreboard } from "../types";

const sign = (v: number) => `${v > 0 ? "+" : ""}${v.toFixed(1)}%`;

/** 核心发现的示意图:一份名单分成两半,钱在哪一段 */
function Finding() {
  const { meta, lang } = useApp();
  const f = meta.finding;
  if (!f) return null;
  const zh = lang === "zh";
  return (
    <div className="finding">
      <div className="f-row head">
        <span />
        <span>{zh ? "占名单的比例" : "Share of list"}</span>
        <span>{zh ? "之后平均再连几板" : "More limit-up days after"}</span>
        <span>{zh ? "出名单当天收盘买" : "If bought at that day's close"}</span>
        <span>{zh ? "第二天开盘买" : "Bought at next open"}</span>
      </div>
      <div className="f-row">
        <strong>{zh ? "第二天一字涨停" : "Locked at the cap next day"}</strong>
        <span className="num">{f.locked_share.toFixed(0)}%</span>
        <span className="num">{f.locked_more_boards.toFixed(1)}</span>
        <span className="num up">{sign(f.locked_ret)}</span>
        <span className="muted">{zh ? "买不到" : "Cannot buy"}</span>
      </div>
      <div className="f-row">
        <strong>{zh ? "第二天开盘买得到" : "Buyable at next open"}</strong>
        <span className="num">{f.open_share.toFixed(0)}%</span>
        <span className="num">{f.open_more_boards.toFixed(1)}</span>
        <span className="num up">
          {sign(f.open_ret_from_close)}
          <small className="muted"> ({zh ? "其中隔夜高开" : "of which overnight gap"} {sign(f.open_gap)})</small>
        </span>
        <span className={`num ${f.open_ret_from_open >= 0 ? "up" : "down"}`}>{sign(f.open_ret_from_open)}</span>
      </div>
      <p className="muted small">
        {zh
          ? "机器学习版每天前 5 只,测算期样本外预测,未扣交易成本。卖法相同:连板不破一直拿,断板当天尾盘卖。"
          : "Machine-learning top 5 per day, out-of-sample research-period predictions, before trading costs. Same exit in both cases: hold while the streak lasts, sell at the close on the day it breaks."}
      </p>
    </div>
  );
}

export function Method() {
  const { lang, meta, version } = useApp();
  const [sb] = useData<Scoreboard>("scoreboard.json");
  const [acct] = useData<Account>("account.json");
  const zh = lang === "zh";
  const hit = sb ? sb.versions[version].hit.toFixed(0) : "…";
  const base = sb ? sb.baseline.all.toFixed(0) : "…";
  const total = acct ? acct.versions[version].stats["累计收益%"] : null;
  const c = meta.costs;
  const pc = (x: number) => `${(x * 100).toFixed(x < 0.001 ? 3 : 2)}%`;

  const S = ({ title, children }: { title: string; children: ReactNode }) => <Card title={title} className="prose">{children}</Card>;

  return (
    <>
      <PageHead
        title={zh ? "方法与局限" : "Method & limits"}
        sub={zh ? "这个网站怎么选股、怎么验证、哪些地方不能信" : "How the lists are made, how they are checked, and where not to trust them"}
      />

      <S title={zh ? "先说结论" : "The short version"}>
        <ul>
          <li>
            {zh
              ? <>模型能预测连板:它每天选的 5 只,第二天继续涨停的比例约 <strong>{hit}%</strong>,而全部涨停股只有 <strong>{base}%</strong>。</>
              : <>The model can predict continuation: about <strong>{hit}%</strong> of its daily top 5 close limit-up again the next day, versus <strong>{base}%</strong> for all limit-up stocks.</>}
          </li>
          <li>
            {zh
              ? <>但照着名单买是亏钱的:模拟账户的累计收益是 <strong>{total === null ? "…" : `${total.toFixed(0)}%`}</strong>。</>
              : <>But trading the list loses money: the paper account's total return is <strong>{total === null ? "…" : `${total.toFixed(0)}%`}</strong>.</>}
          </li>
          <li>
            {zh
              ? "两者不矛盾。涨停股收盘时封死在涨停价,买不进去;等到第二天能买的时候,涨幅的大头已经过去了。"
              : "These do not conflict. A limit-up stock closes locked at its cap and cannot be bought; by the time it can be bought the next day, most of the gain has already happened."}
          </li>
        </ul>
        <Finding />
        <p>
          {zh
            ? "模型最看好的股票里,约四成第二天直接一字涨停,之后还能再连两板,但一股也买不到。剩下买得到的六成,收益主要是隔夜高开那一下,从开盘价买进去之后平均是亏的。同样被模型选中,能连很多板的恰恰是买不到的那些。"
            : "About four in ten of the model's favourites open locked at the cap the next day and go on for two more limit-up days — but not a single share can be bought. For the six in ten that can be bought, the gain is mostly the overnight gap; from the opening price onward the average is a loss. Among the picks, the ones that keep running are exactly the ones nobody can get into."}
        </p>
      </S>

      <S title={zh ? "数据来源" : "Data"}>
        <ul>
          <li>{zh ? "日线行情:东方财富(通过开源库 AKShare),不复权。前收盘价和 ST 标记用 baostock 交叉核对。" : "Daily bars: Eastmoney via the open-source AKShare library, unadjusted. Previous close and ST flags are cross-checked against baostock."}</li>
          <li>{zh ? "复权因子:新浪。行业分类:申万一级行业,按历史上当时的归属,不拿今天的分类去套过去。" : "Adjustment factors: Sina. Sectors: Shenwan level-1 industries as they were on each date, not today's classification applied backwards."}</li>
          <li>{zh ? "涨停、连板、炸板全部由日线还原,并和东方财富的涨停股池逐日核对。" : "Limit-ups, streaks and failed seals are reconstructed from daily bars and checked day by day against Eastmoney's limit-up pool."}</li>
          <li>{zh ? "包含已退市的股票,避免只看活下来的公司。" : "Delisted stocks are included, to avoid looking only at survivors."}</li>
          <li>{zh ? "本站只展示评分和统计结果,不提供原始行情数据下载。" : "This site shows scores and statistics only; raw market data is not offered for download."}</li>
        </ul>
      </S>

      <S title={zh ? "哪些股票会被评分" : "Which stocks are scored"}>
        <ul>
          <li>{zh ? "只做沪深主板:沪市 60 开头、深市 00 开头,涨停幅度 10%。不含创业板、科创板、北交所。" : "Shanghai and Shenzhen main boards only (codes starting 60 or 00), where the daily cap is 10%. ChiNext, STAR and Beijing exchange stocks are excluded."}</li>
          <li>{zh ? "排除 ST 股、上市不满一年的新股、退市整理期的股票、停牌股。" : "ST stocks, stocks listed for less than a year, stocks in their delisting period and suspended stocks are excluded."}</li>
          <li>{zh ? "涨停的判定:收盘价等于“前收盘价 × 1.1,四舍五入到分”。除权除息日用交易所的除权参考价。" : "A limit-up means the close equals the previous close × 1.1, rounded half-up to the cent. On ex-dividend days the exchange's reference price is used."}</li>
        </ul>
      </S>

      <S title={zh ? "评分方法" : "Scoring"}>
        <p>{zh ? "三层指标,全部可以从日线算出:" : "Three layers of indicators, all computable from daily bars:"}</p>
        <ul>
          <li><strong>{zh ? "市场" : "Market"}</strong> — {zh ? "最高连板数、连板家数、昨日涨停股今天的连板率。" : "the longest streak, how many stocks are on a streak, how yesterday's limit-ups did today."}</li>
          <li><strong>{zh ? "板块" : "Sector"}</strong> — {zh ? "板块近期涨幅、板块龙头的高度和是否晋级。" : "recent sector return, how long the sector leader's streak is and whether it extended."}</li>
          <li><strong>{zh ? "个股" : "Stock"}</strong> — {zh ? "连板数、近期涨幅、换手和成交额的变化、振幅、是否一字板、流通市值、在同高度里的身位。" : "streak length, recent return, changes in turnover and volume, intraday range, whether it was locked all day, float market cap, and its standing among stocks at the same streak length."}</li>
        </ul>
        <p>
          <strong>{zh ? "规则打分版" : "Rule-based"}</strong>
          {zh
            ? ":每个指标把历史样本分成几组,落在哪组就得那组的“历史连板率 − 平均连板率”分,加总后换算成 0 到 100。每一分都能解释。"
            : ": each indicator splits history into buckets; a stock earns its bucket's historical hit rate minus the average. The sum is mapped to 0–100. Every point can be explained."}
        </p>
        <p>
          <strong>{zh ? "机器学习版" : "Machine learning"}</strong>
          {zh
            ? ":梯度提升树,直接输出连板概率。参数事先定好,没有反复调。"
            : ": gradient-boosted trees that output a hit probability directly. Parameters were fixed in advance and not tuned repeatedly."}
        </p>
        <p>
          {zh
            ? `每天的名单:评分最高的 ${meta.max_picks} 只,且评分不低于 ${meta.min_score}。没有达标的就是空名单。`
            : `Daily list: the top ${meta.max_picks} by score, with a score of at least ${meta.min_score}. If none qualifies the list is empty.`}
        </p>
      </S>

      <S title={zh ? "为什么分三段时间" : "Why three time periods"}>
        <ul>
          <li><span className="badge period research">{zh ? "测算期" : "Research"}</span> {zh ? "2016 至 2022 年。检验每个指标、训练模型。期内用逐年滚动的办法检验:检验某一年时只用它之前的数据。" : "2016–2022. Indicators are tested and models trained here. Within it, each year is predicted using only earlier years."}</li>
          <li><span className="badge period holdout">{zh ? "回测期" : "Hold-out"}</span> {zh ? `2023 年至 2026 年 10 月。模型定稿后只跑一次,相当于闭卷考试。目前已运行 ${meta.holdout_runs} 次。` : `2023 to October 2026. Run once after the model is frozen — a closed-book exam. Runs so far: ${meta.holdout_runs}.`}</li>
          <li><span className="badge period live">{zh ? "上线后" : "Live"}</span> {zh ? "每天收盘后出名单并提交到 GitHub,提交时间早于次日开盘,之后不再修改。" : "Each day's list is committed to GitHub after the close and before the next open, and never edited afterwards."}</li>
        </ul>
        <p>{zh ? "在同一份数据上既找规律又验证规律,结果一定好看,但不可信。所以回测期在定稿前不看;如果看过之后又改了模型,这里的运行次数会如实增加。" : "Finding a pattern and validating it on the same data always looks good and proves nothing. So the hold-out period is not looked at before the model is frozen; if the model is changed after looking, the run count above goes up."}</p>
      </S>

      <S title={zh ? "模拟交易规则" : "Paper-trading rules"}>
        <ul>
          <li>{zh ? "买入:当天收盘后出名单,下一个交易日按开盘价买。开盘即涨停或停牌,记为买入失败,不追。" : "Buy: the list is made after the close; buy at the next day's open. If it opens at the cap or is suspended, the buy fails and is not chased."}</li>
          <li>{zh ? "卖出:连板不破一直拿;哪天收盘没封住涨停,当天尾盘卖。买入当天不能卖(T+1),顺延到下一个交易日尾盘再看。" : "Sell: hold while the streak lasts; on the day it fails to close at the cap, sell at the close. Shares cannot be sold on the day they are bought (T+1), so that decision moves to the next day's close."}</li>
          <li>{zh ? "仓位:每只占总资金的 20%,最多同时持有 5 只。情绪为“冷”时不开新仓。" : "Sizing: 20% of equity per stock, at most 5 at a time. No new positions when sentiment is “cold”."}</li>
          <li>{zh ? `成本:佣金买卖各 ${pc(c.commission)},卖出印花税 ${pc(c.stamp_duty)}(2023 年 8 月 28 日前为 0.1%),滑点单边 ${pc(c.slippage)}。` : `Costs: ${pc(c.commission)} commission each way, ${pc(c.stamp_duty)} stamp duty on sells (0.1% before 28 Aug 2023), ${pc(c.slippage)} slippage each way.`}</li>
        </ul>
      </S>

      <S title={zh ? "局限" : "Limits"}>
        <ul>
          <li>{zh ? "模拟成交和真实打板不是一回事。真实打板是涨停瞬间排队买入,日线数据模拟不了。本站的结果只能说明“涨停次日开盘接力”这个做法的表现。" : "Simulated fills are not the real thing. Real traders queue to buy at the moment a stock hits the cap, which daily data cannot simulate. The results here only describe buying at the next day's open."}</li>
          <li>{zh ? "日线看不到盘中。封板时间、封单大小、炸板次数没有历史数据,只能从上线起每天存档积累。" : "Daily bars cannot see inside the day. Seal time, order-queue size and the number of failed seals have no history and can only be archived from launch onward."}</li>
          <li>{zh ? "“收盘在涨停价但没封住”会被当成涨停,约占 0.7%。" : "A stock that closes at the cap price without being sealed is counted as a limit-up — about 0.7% of cases."}</li>
          <li>{zh ? "尾盘卖按收盘价成交。实际要在收盘前几分钟判断是否封住,和收盘价有偏差。" : "Selling “at the close” is filled at the closing price. In practice the decision is made a few minutes earlier, so the price differs slightly."}</li>
          <li>{zh ? "板块用的是行业分类。实际炒作的是概念题材,概念板块的历史成份拿不到,没有纳入。" : "Sectors here are industries. What actually drives these moves is themes, and historical theme membership is not available, so themes are not used."}</li>
          <li>{zh ? "历史规律可能失效。测算期只包含有限的几轮行情;涨跌幅限制、异常波动监管的调整会直接改变结果。" : "Past patterns may stop working. The research period covers only a few market cycles, and changes to price limits or trading-halt rules would change the outcome directly."}</li>
          <li>{zh ? "股票简称显示的是最新名称,不是当时的名称。所以历史记录里会看到带 ST 或“退”字的名字,那是它后来的名字;当时是 ST 的股票不会进入评分。" : "Stock names shown are the latest names, not the names at the time. Historical records may therefore show names marked ST or delisted — those came later; stocks that were ST at the time are not scored."}</li>
          <li>{zh ? "数据来自抓取公开网站的开源库,个别日期可能有误。" : "Data comes from open-source scrapers of public websites and may contain occasional errors."}</li>
        </ul>
        <p><strong>{zh ? "本站不提供投资建议。名单是模型的预测,不是买卖建议。" : "This site does not give investment advice. The lists are a model's predictions, not suggestions to buy or sell."}</strong></p>
      </S>
    </>
  );
}
