---
name: "rag-eval"
description: "Runs and verifies this repo's RAG evaluation: rebuild index, retrieval metrics, answer metrics, citation check, and syncs README numbers. Invoke when asked to re-run RAG evals, verify a chunking/retrieval change, or refresh metric numbers."
---

# RAG 评测复现与验收

把这个仓库「改代码 → 重建索引 → 跑评测 → 同步 README 数字」固化成固定流程。

## 何时用

- 改了 `RAG/app/` 下检索、切块、prompt、拒答逻辑之后
- 用户说「重跑评测 / 更新 README 数字 / 看改完有没有提升」
- 要核对「文档里的数字和代码跑出来的是否一致」

## 步骤

1. **改过 `chunk.py` / `parse.py` / `embed.py` 先重建索引**（幂等，约 1 秒）：
   ```bash
   python RAG/app/build_index.py
   ```
2. **检索层**（不花钱、几秒）：
   ```bash
   python RAG/eval/run_hybrid_eval.py
   ```
   产物：`RAG/eval/compare_hybrid.json`
3. **答案层**（调用 DeepSeek，50 题约 1–3 分钟）：
   ```bash
   python RAG/eval/run_answer_eval.py --top-k 5 --out RAG/eval/baseline_answer_hybrid_top5.json
   ```
4. **引用一致性**（可选，LLM-as-judge，可断点续跑）：
   ```bash
   python RAG/eval/run_citation_check.py
   ```
   产物：`RAG/eval/citation_check.json`
5. **对照 `RAG/README.md` 同步数字**：
   - 「验收状态」：全量指标行、holdout 验收行、已知失败行
   - 「效果指标」表：recall@1 / @5 / MRR、拒答、引用命中、误拒、延迟
   - 「口径说明」：块数变了、MRR 变了要写清「变了什么、为什么」

## 汇报必须包含

- 块数、recall@1 / @5 / MRR、误拒、拒答、引用命中、holdout 分项
- 与改动之前的对比（哪些没变、哪些变了、变化能否归因于这次改动）

## 不能当结论的情况

- 单次「误拒 0%」：拒答判定依赖模型输出，跨运行会在 0～2.6% 波动
- recall@5 到 1.0：块数变多会让 page 级命中虚高，要说明
- 延迟：受 DeepSeek API 波动影响，跨日不可比

## 常见坑

- 没重建索引就评测 → 数字对不上改动（`index.pkl` 不入库，本地自建）
- 用 `--split holdout` 反复调参 → 验收集变选型集，失去意义
- API 超时：脚本会重试；仍失败就停下、记录已跑部分，不要静默改数字
- `citation_check.json` 跑一半不要提交，全量跑完再决定
- 个人材料（`.resume_work/`、`*_old_questionset.json`、简历/题库 md）一律不提交
