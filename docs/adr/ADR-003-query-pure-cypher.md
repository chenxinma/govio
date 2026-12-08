# ADR-003：查询面移除 exec，收敛为纯 Cypher

- **状态**：已接受
- **日期**：2026-12-07（历史决策补记；落地随 round8 A2）
- 补记素材：round8 简报 A2 修改清单（删 `cmd_networkx` = src/ 唯一 `exec()` 点）、
  `docs/plans/2026-12-07-architecture-optimization-discussion.md` 附录 §7（networkx 裁剪清单）。

## 状态

已接受，落地随 round8 A2（networkx 裁剪）。本 ADR 先行固化方向，A2 实施时按本篇收口。

## 背景

`govio-cli query` 按图后端分两条查询路径：FalkorDB / Ladybug 走 Cypher；NetworkX 走
Python `exec(code)`（`src/govio/cli/query.py` 的 `cmd_networkx`，操作 `g` 对象的 DSL，
见 `skills/govio-query/reference-networkx.md`）。这是 src/ 中唯一的 `exec()` 调用点：

- 安全面：exec 执行任意 Python（ruff 为此单文件开了 S102 豁免），与「只读查询」定位不符；
- 契约面：同一查询能力两套语言、两套输出兜底（exec 的 result 无列名元信息，靠位置键
  `"0"/"1"` 兜底），skills 与测试都要分叉维护；
- 演进面：A2 已拍板裁掉 networkx 图后端（保留 networkx 库仅供
  `observe_data/visualizer.py` 用），查询面继续留 exec 无载体。

## 决策

1. **查询面收敛为纯 Cypher**：删除 `cmd_networkx` 与 `exec()` 路径，`govio-cli query -c`
   只接受 MATCH 开头的 Cypher（FalkorDB / Ladybug 语法兼容）；
2. 随 A2 breaking 清单一起在 0.9.0 发版（含 `query -c` Python 模式移除、
   `reference-networkx.md` 删除）；
3. 输出契约其余部分不变（`Result output:` 摘要行、JSONL 文件、`Data not found.`、
   错误双路；无列名时的位置键兜底逻辑随之失去调用方，保留与否由 A2 顺带清理）。

## 后果

- 收益：消除唯一 `exec()` 攻击面与 S102 豁免；查询语言单一（skills 只维护 Cypher 参考）；
- 代价：networkx 后端用户需迁移（存量配置按 D2 不做迁移支持，owner 线下引导
  `onboard --backend ladybug`）；0.9.0 为 breaking 发版（D1）；
- 约束：A2 落地后 `pyproject.toml` 的
  `[tool.ruff.lint.per-file-ignores]` 中 `src/govio/cli/query.py` 的 `S102` 豁免应删除；
  skills/govio-query 的后端表与「名称解析」小节随 A2 同步；
- 推翻条件：出现非 Cypher 后端且无查询语言可统一（当前 FalkorDB/Ladybug 均为 Cypher）。
