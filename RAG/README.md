# Java 开发手册智能问答（RAG）

把 39 页《阿里巴巴 Java 开发手册》做成可检索、可追问、**回答必带来源页码**的问答服务。
不依赖向量数据库，用 TF-IDF + BM25 双路融合（RRF）做可解释的检索，全部指标可一条命令复现。

```
提问：重写 equals 后必须重写什么
回答：重写 equals 必须重写 hashCode。[1]
来源：第 12 页 ——「只要重写 equals，就必须重写 hashCode……」
```

## 架构与数据流

![架构与数据流](docs/architecture.svg)

## 问答界面

![问答界面](web/screenshot.png)

## 验收状态

**v1.0 已冻结**（tag `rag-v1.0`）

| 项 | 状态 |
|---|---|
| 评测集 | 50 题：tune 35（选型）/ holdout 15（验收，选型阶段不看） |
| holdout 验收 | 12 道可答题：引用命中 **100%**、误拒 **0%** |
| 全量指标 | recall@1 0.897 / @5 1.0 / MRR 0.929；拒答 11/11；引用 97.4%；误拒 0/39（0%）；延迟随模型 API 波动（单次约 1.7s） |
| 已知失败 | q20「常量命名规则」引用第 6 页（gold 第 4 页），此前一次表现为误拒，见 `eval/error_analysis.md` |
| 复现 | `python RAG/eval/run_hybrid_eval.py`、`run_answer_eval.py --top-k 5`、`run_citation_check.py` |

## 效果指标

50 道评测题（39 道可答 + 11 道不可答），全部由脚本自动跑出。

| 层级 | 指标 | 数值 |
|---|---|---|
| 检索 | recall@1 / recall@5 / MRR | 0.897 / 1.0 / 0.929 |
| 回答 | 引用指向正确页码 | 97.4%（38/39） |
| 回答 | 引用块支撑答案（LLM-as-judge） | 100%（39/39，见 `eval/citation_check.json`） |
| 拒答 | 不可答题正确拒答 | 100%（11/11） |
| 拒答 | 可答题被误拒 | 0%（0/39） |
| 性能 | 平均 / 最大延迟 | 1749ms / 2896ms（DeepSeek API 波动；历史 653ms / 1571ms） |

对比实验见 `eval/compare_chunk_size.json`、`eval/compare_hybrid.json`、`eval/compare_dense.json` 与 `eval/baseline_answer_*.json`：
块长 300/500/800 中 500 最优；top_k 3/5/10 中取 5；TF-IDF 单路 vs TF-IDF+BM25 融合中融合最优；
本地 BGE-small dense（recall@1 0.667）与 dense+BM25（0.821）均低于稀疏混合（0.897），见 `eval/dense_experiment.md`。

> 口径说明：上表基于 2026-12 版 50 题（tune 35 / holdout 15）复跑，tune 用于选型、holdout 用于验收：
> holdout（12 道可答）引用命中 100%、误拒 0%；tune（27 道可答）引用命中 96.3%、误拒 0（q20 引用错页）。
> 块数为 113（代码主导块二次切分后由 101 增加），page 级 recall@5 到 1.0 有一部分是块变多
> 带来的（同一页更容易被覆盖），不能全算算法提升；可比的硬证据是误拒题 q24 从「检索不到」
> 变为第 4 名、引用命中率 94.9% → 97.4%。q20 的失败形式受模型输出影响，三次复跑分别是引用错页 /
> 误拒 / 引用错页，误拒率在 0%～2.6% 波动，不要把单次数值当成稳定保证。错误分析见
> `eval/error_analysis.md`。多文档版重建索引后，hybrid recall@1/@5 不变、MRR 0.930 → 0.929
> （TF-IDF 单路受 8000 词表上限截断影响 0.872 → 0.846），融合结论不变。
> 引用支撑率 100% 为 LLM-as-judge 自评（裁判与生成同为 DeepSeek，可能偏宽松），只说明「引用块内容
> 能支撑答案」，不等于「引用了 gold 页」，仍需人工抽检；脚本见 `eval/run_citation_check.py`。

## 数据流

```
离线：PDF 目录（RAG/pdf/ 下所有 PDF）
  → parse.py    逐文档抽取文本，去掉页眉、水印、页脚页码，生成 doc_id/doc_name
  → chunk.py    按句子边界切块，500 字 + 80 字重叠，稳定 chunk_id
  → embed.py    TF-IDF 向量化（char 2-3 gram，8000 维）
  → build_index.py  编排以上四步，汇总多文档块并落盘 data/index.pkl

在线：问题
  → index.search        TF-IDF 余弦 + BM25 双路 RRF 融合取 Top-5，返回带页码的块
  → prompt.build_prompt 拼成带编号的上下文 [1][2][3]
  → answer.call_llm     调 DeepSeek，429/5xx 重试，401/400 不重试
  → answer.extract_citations  解析 [n]，映射回页码，过滤越界
  → answer._should_refuse     无引用或以「资料中未找到」开头 → 拒答
  → api.ask             FastAPI 结构化返回，日志记录耗时与融合分
```

## 目录

```
RAG/
├── app/                 正式实现
│   ├── config.py        读取根目录 .env（API key、模型名、超时）
│   ├── parse.py         解析与清洗
│   ├── chunk.py         切块与稳定 ID
│   ├── embed.py         向量化与索引存取
│   ├── build_index.py   索引流水线
│   ├── bm25.py          BM25 检索（词法第二路）
│   ├── index.py         检索（TF-IDF + BM25 融合）
│   ├── prompt.py        上下文组装
│   ├── answer.py        生成、引用解析、拒答
│   ├── api.py           HTTP 端点 + 前端托管
│   └── test_api.py      接口测试
├── eval/                评测（50 题、基线、对比实验）
├── web/index.html       前端（单文件、零依赖）
├── pdf/                 语料
├── 需求说明.md          功能边界与验收标准
└── 架构与数据流研习.md   逐文件讲解与能力边界
```

根目录下的 `00LangChain.py`、`02LocalPDFRAG.py` 等是早期学习脚本，不属于正式实现。

## 快速开始

环境：Python 3.11+（在 3.11.17 上验证）。

```bash
pip install fastapi uvicorn scikit-learn pymupdf requests python-dotenv
```

在仓库根目录创建 `.env`：

```
DEEPSEEK_API_KEY=你的key
```

构建索引并启动：

```bash
python RAG/app/build_index.py
cd RAG/app && python -m uvicorn api:app --port 8000
```

浏览器打开 http://127.0.0.1:8000 。

## Docker

```bash
cd RAG
docker build -t rag-qa:0.1 .
docker run --rm -p 8000:8000 --env-file ../.env rag-qa:0.1
```

- 依赖版本已锁定（`requirements.txt`），镜像内会按同一环境重建索引，可由 `docker logs` 直接确认块数与维度
- API Key 只在运行时注入，不写入镜像
- 基础镜像默认走镜像加速源，可直连时覆盖：

```bash
docker build -t rag-qa:0.1 --build-arg BASE_IMAGE=python:3.11-slim .
```

### 已验证

本地实测通过：

| 验证项 | 结果 |
|---|---|
| `docker build -t rag-qa:0.1 .` | 成功，镜像 `8013d78340af` |
| `docker run --env-file ../.env` | 启动正常 |
| `GET /health` | `{"status":"ok","service":"rag-qa"}` |
| `POST /ask` | 200，引用第 15 页，约 1.5s |

注意：`--env-file` 要求 `.env` 为 `KEY=值` 格式（等号两侧不要留空格、值不要加引号）。`python-dotenv` 能容忍这类写法，但 `docker run --env-file` 会直接报 `contains whitespaces` 拒绝启动。

## 评测

```bash
# 检索层（不调模型，秒级）
python RAG/eval/run_eval.py

# 答案层（调用模型，约 50 次请求）
python RAG/eval/run_answer_eval.py --top-k 5

# 切块长度对比（纯内存，不覆盖生产索引）
python RAG/eval/compare_chunk_size.py
```

## 关键设计决策

| 决策 | 理由 |
|---|---|
| TF-IDF + BM25 而非 dense embedding | 实测本地 BGE-small dense：recall@1 0.667、dense+BM25 融合 0.821，均低于 TF-IDF+BM25 的 0.897；且 2.7ms vs 23ms。词袋 + BM25 可解释、零依赖、可离线。代价是不懂语义，见「已知局限」；实验见 `eval/dense_experiment.md` |
| 双路 RRF 融合而非分数加权 | TF-IDF 余弦与 BM25 分数纲量不同，不能直接相加；RRF 只看排名，`score = Σ 1/(60+名次)`，无需调权重 |
| char 2-3 gram 而非分词 | 中文分词会把「HashCode」切碎，导致召回骤降。同一份切块与检索下，仅改分词方式，18 题基线的 recall@1 从 0.36 升到 0.93 |
| 块长 500 + 重叠 80 | 对比实验显示 500 在 recall@1 与 MRR 上优于 300 和 800；重叠保证答案不被切在边界 |
| 拒答只用引用校验，不设分数阈值 | 可答题最低 0.058 与不可答题最高 0.149 完全交织；融合后 `Hit.score` 变成 1/(60+名次) 的排名分，旧阈值彻底失效，故只保留「无候选」兜底 |
| 路由用 `def` 不用 `async def` | 链路同步阻塞，`async def` 会占住事件循环；`def` 自动进线程池 |

## 已知局限

1. **不懂语义**：问「索引如何命名」会命中「索引规约」整章，而非那条命名规则；纯数字查询（如「单行 120 字符」）几乎检索不到。
2. **对表述敏感**：同一问题加一个问号，检索结果可能完全不同；切块重叠差 3 个字符，recall@1 波动 2.5 个点。所有对比实验必须控制变量。
3. **表格未结构化**：PDF 表格按文本流抽取，行列关系丢失。
4. **多文档评测未覆盖**：v1.1 已支持 `RAG/pdf/` 下多文档入库，`Hit`/引用均带 `doc_id` 与 `doc_name`；但现有题库仍是单文档 page 级口径，跨文档问题尚未补测。
5. **页级命中判定偏宽**：同页多块时「命中页」不等于「命中内容」，recall 存在高估（案例：q42）。
6. **拒答依赖模型**：引用校验能挡住 11/11 不可答题，但若模型编造带引用的错误答案，规则无法识别。
7. **引用卡片展示块开头**：同页有多条规约时，卡片文字未必是命中句所在片段（见上方截图第 12 页卡片），需点开原文确认。

更完整的边界说明见 [需求说明.md](需求说明.md)。
