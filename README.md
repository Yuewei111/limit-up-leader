# 短线研究台(limit-up-leader)

两个 A 股沪深主板短线模型的公开检验:规则、预测和结果都如实展示,好的坏的都不改。
个人学习研究项目,全部为模拟交易,不构成投资建议。

网站:<https://yuewei111.github.io/limit-up-leader/>(GitHub Pages 上的静态网站,数据不会每天自动更新)

- **连板评分**:每天收盘后给涨停股打分,预测谁明天会继续涨停。
- **底部放量**:找放量上涨的阳线,次日突破时买入,检验四种卖法。

需求文档:《龙头打板 · 网站需求文档》(不在仓库里;最初只有连板评分,底部放量是研究过程中加的第二条线)

## 结论先看

| | 连板评分 | 底部放量 |
|---|---|---|
| 测算期(2019–2022,逐年滚动) | 名单命中率 53.5% / 55.9%,基准 23.1% | 选中交易每笔 +3% 左右,但相对同期等权指数扣成本后约为 0 |
| 回测期(2023-01 至 2026-10,只用一次) | **通过**:命中率 55.7% / 57.4%,基准 23.6%,每年都高于基准 | **没有通过**:主要候选 B20 每笔超额 −0.23%,t 值 −0.46 |
| 照着买的模拟账户 | 两段都亏掉 93% 以上 | 回测期 +53%,同样的日子买中证 1000 是 +41%,但每笔超额为负 |
| 一句话 | 预测是真的准,但赚钱的票买不进去 | 赚的是市场本身的涨幅,自己没有超额 |

两个版本指连板评分的规则打分版 / 机器学习版。这个项目没有产出能上实盘的策略;产出的是一个经过样本外验证的预测模型、一个经过检验的"不成立",以及一套检验流程。

## 时间划分和纪律

| 区间 | 用途 |
|---|---|
| 2015 | 只给指标留回看窗口 |
| 2016–2022 测算期 | 研究、挑规则、训练。展示 2019–2022 的逐年滚动结果:预测某一年只用它之前的数据训练 |
| 2023-01-01 至 2026-10-31 回测期 | 规则定稿后只跑一次。代码层面隔离,研究时读不到(`pipeline/db.py`) |
| 2026-11-11 起 | 上线后 / 模拟仓 |

- 回测期的判定标准在跑之前写进 [docs/holdout/PREREGISTRATION.md](docs/holdout/PREREGISTRATION.md),跑完不改。
- 运行记录:[docs/holdout/RUN_LOG.json](docs/holdout/RUN_LOG.json)(连板,1 次)、[docs/holdout/BOTTOM_RUN_LOG.json](docs/holdout/BOTTOM_RUN_LOG.json)(底部放量,3 次:1 次正式,2 次应要求补到 2026-11-10 的补充运行,正式结论以第一次为准)。
- 模型、规格、判定标准从 2026-11-17 起冻结。

## 连板评分

**做什么**:每个交易日收盘后,给当天沪深主板涨停股打 0 到 100 分,取评分最高的 5 只(不低于 80 分)作为名单,预测它们第二天会不会继续涨停,第二天公开对错。

**两个版本**:

- 规则打分版:17 个指标按历史命中率分桶给分(`pipeline/score_rule.py`)。
- 机器学习版:62 个指标,梯度提升树,参数事先定死没有调(`pipeline/score_ml.py`)。

**模拟账户**:次日开盘买(开盘就涨停的买不到),每只 20%、最多 5 只;连板不破就拿着,断板当天尾盘卖;情绪为"冷"的日子不开新仓(`pipeline/sim.py`)。

**为什么准却赚不到钱**:明天会涨停的股票,四成多次日开盘就封在涨停价上,买不进去;买得进去的恰好是相对弱的那部分。假设能按涨停价买到,每笔能赚 7% 到 9%(网站上的"理论收益线"),但那是做不到的。

定稿模型:`models/rule_v1.json`、`models/ml_v1.joblib`,校验值在 `models/meta_v1.json`。

## 底部放量

**规格**(已冻结,`models/bottom_spec_v1.json`,含三次修订):

- 信号:主板、上市满一年、非 ST;收盘涨 5% 以上;成交量不低于前 5 天均量的 1.5 倍;前一天没有涨停。
- 买入:次日盘中越过信号日最高价时买,成交价取开盘价和信号日最高价里较高的那个。
- 筛选:模型用 27 个个股和板块指标预测每笔收益,只做预测值排在训练期前 10% 的。
- 仓位:每笔总资产的 2%,不限只数,现金用完为止。
- 四种卖法:B20 一律拿 20 天;B10 一律拿 10 天;M5 破 5 日线或放量阴 + 分批止盈;M10 破 10 日线或放量阴。判定看 B20。

**为什么不成立**:选中的交易绝对收益看着不错,但和同一持有期的指数比,扣成本后没有超额。它挑中的是"信号多的日子",那些日子之后全市场都在涨。2026-11-17 的一次"能不能上实盘"审查发现了这个问题(此前只报绝对收益、只和沪深 300 比),之后补上了超额口径、逐日盯市、多随机种子等检验,详见说明文档的更正一节。

## 成本

一买一卖合计 0.55%(2023-08-28 印花税减半后为 0.50%):

| 项目 | 买入 | 卖出 |
|---|---|---|
| 佣金 | 0.025% | 0.025% |
| 印花税 | — | 0.1%(之后 0.05%) |
| 滑点(估计的成交价偏差,不是收费) | 0.2% | 0.2% |

## 说明文档

| 文档 | 内容 |
|---|---|
| [docs/00-接口实测说明.md](docs/00-接口实测说明.md) | 第 0 步:各数据接口能不能用 |
| [docs/01-历史数据入库说明.md](docs/01-历史数据入库说明.md) | 第 1 步:数据来源、前收盘价、涨跌停判定、纳入范围 |
| [docs/02-测算期研究说明.md](docs/02-测算期研究说明.md) | 第 2 步:连板评分的研究,以及三十轮探索的原始记录 |
| [docs/02b-底部放量阳线模型说明.md](docs/02b-底部放量阳线模型说明.md) | 底部放量的规格、测算期结果、审查后的更正 |
| [docs/03-回测期验证说明.md](docs/03-回测期验证说明.md) | 第 3 步:回测期结果和两次补充运行 |
| [docs/04-网站说明.md](docs/04-网站说明.md) | 第 4 步:网站结构 |
| [docs/05-模拟仓说明.md](docs/05-模拟仓说明.md) | 2026-11-11 起的模拟仓 |

每份文档都按"做了什么、为什么、结论、面试可能被问到什么"组织。

## 进度

- [x] 第 0 步:接口实测、启动每日存档
- [x] 第 1 步:历史数据入库(baostock 前收盘价和 ST 标记已补齐,与 baostock 涨停判定漏判 0、多判 0;人工抽查 20 个交易日还没做)
- [x] 第 2 步:测算期研究
- [x] 第 3 步:回测期验证(2026-11-17)
- [ ] 第 4 步:网站(三个板块:连板评分、底部放量、模拟仓;前两个板块展示的是测算期结果,回测期结果还没接入)
- [ ] 第 5 步:上线(2026-12-17 部署到 GitHub Pages,`site/` 有改动推到 main 就自动重新发布;每日自动运行还没做)
- [x] 模拟仓:从 2026-11-11 起用冻结的模型逐日买卖,目前到 2026-12-07 → [docs/05-模拟仓说明.md](docs/05-模拟仓说明.md)(连板 −1.24%,底部放量 −0.24%,同期中证 1000 −9.11%;19 个交易日,只是记录)

## 使用

**环境**

```
python -m venv .venv            # 需要 Python 3.12
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

运行前设置 `PYTHONIOENCODING=utf-8`、`OPENBLAS_NUM_THREADS=1`(机器内存小)。

**打开网站**

```
cd site
npm install      # 第一次
npm run dev
```

浏览器打开 http://localhost:5173 ,顶部切换"连板评分""底部放量""模拟仓"三个板块。

**补数据和重建**

```
.venv\Scripts\python.exe scripts\update_daily.py --source bs --end 2026-12-07         # baostock 日线补到指定日期(可加 --shard 0/4 并行)
.venv\Scripts\python.exe scripts\update_daily.py --source em_from_bs --end 2026-12-07 # 东财限流时,用 baostock 补东财格式的日线
.venv\Scripts\python.exe scripts\update_daily.py --source factor --exdates-since 2026-11-10   # 只重下期间有除权的复权因子
.venv\Scripts\python.exe scripts\update_daily.py --source index                     # 指数
.venv\Scripts\python.exe -m pipeline.build_db
.venv\Scripts\python.exe -m pipeline.features
.venv\Scripts\python.exe -m pipeline.features_all
.venv\Scripts\python.exe -m pytest tests -q
```

**网站数据**

```
.venv\Scripts\python.exe -m pipeline.export_site     # 连板评分
.venv\Scripts\python.exe -m research.bottom_eval     # 底部放量:5 个种子的超额评估(先跑)
.venv\Scripts\python.exe -m research.bottom_export   # 底部放量
.venv\Scripts\python.exe -m research.paper_live      # 模拟仓:两个账户逐日买卖
.venv\Scripts\python.exe -m research.live_export     # 模拟仓
```

**每日存档**(手动,交易日 15:05 之后)

```
.venv\Scripts\python.exe scripts\archive_pools.py
```

**回测**(已经跑过,不要再跑;再跑必须写明原因并会被记录)

```
.venv\Scripts\python.exe -m research.holdout_run --confirm
.venv\Scripts\python.exe -m research.bottom_holdout --confirm
```

## 目录

```
archive/raw/YYYYMMDD/   每日原始股池存档,保存后不修改(只在本地)
data/                   行情、复权因子、指数、数据库(ltdb.duckdb)(只在本地)
docs/                   各阶段说明;holdout/ 回测期结果和运行记录;research/ 研究结果;live/ 模拟仓
models/                 定稿的模型和规格
pipeline/               建库、指标、评分、模拟账户
research/               研究脚本(roundNN_*)、回测脚本、模拟仓
scripts/                下载、补数据、核对、存档
site/                   网站(Vite + React + TypeScript + ECharts)
tests/                  测试
```

## 公开仓库里没有的

- **行情数据和数据库**(`data/`,约 4.5 GB):太大,而且是从 baostock、东方财富下载的原始数据,不适合转发。下载方法见 [docs/01-历史数据入库说明.md](docs/01-历史数据入库说明.md)。网站只用 `site/public/data` 里导出好的 JSON,这部分在仓库里。
- **每日股池原始快照**(`archive/raw/`):东方财富的原始数据,只留在本地。
- **第三方付费方法的检验细节**(第二十八至三十轮):作者声明不得转载,规则、脚本和逐项结果只留在本地,[docs/02](docs/02-测算期研究说明.md) 里只保留不含规则的结论。

## 已知的不足

- 买点是日线近似:连板按开盘价、底部放量按信号日最高价成交,真实成交价可能更差。
- 底部放量的规格在测算期里改过三次,测算期数字偏乐观。
- 2026-11-11 以后东方财富限流,这段日线用 baostock 按东财格式补,补了哪些日子记在 `data/em_from_bs.json`。
- 每日存档和每日更新都还是手动的。
