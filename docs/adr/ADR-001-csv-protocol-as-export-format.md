# ADR-001：CSV 从内部协议降为导出格式

- **状态**：已接受
- **日期**：2026-12-07（历史决策补记）
- 补记素材：`docs/plans/2026-12-07-architecture-optimization-discussion.md` §0「CSV 协议的历史成因」
  （讨论中说明，事实已在 0.8.2 代码核实）；本篇为历史成因固化，非新决策。

## 状态

已接受。「CSV 是暂存协议」这一历史定位已随 node_id 机制落地而解除约束；「CSV 降为导出格式」
的执行由 round8 A4（MetadataRepository 仓储化）承接，本 ADR 固化其依据。

## 背景

govio 的元数据管线长期以「目录里的 CSV 文件」作为模块间协议：`step_*_export` 写 CSV →
`merge.py` 按业务键合并 + `import-delta.json` → 各图后端 loader 各自解析同一套 CSV →
`graph_ops` → assets。文件系统成了模块间 API：schema 变更要动 5+ 处、表头容错写了 3 遍、
测试依赖真实文件。

该形态的历史成因：FalkorDB 基于 Redis，**早期要求全局唯一数值型 ID**，CSV 是「凑齐全量 →
统一导入时分配 ID」的暂存协议——先落文件、后分配 ID，是当时满足数值 ID 唯一性的手段。

## 决策

1. **CSV 定位为导出格式**，不再视为内部协议：模块间传递改用类型化的仓储表示
   （MetadataRepository + ChangeSet，落位 `~/.govio/`，见 round8 A4）；
2. 「凑齐所有 CSV 再导入」不再有存在理由：node_id 已是**确定性 10 位字符串 ID**
   （`<2-char 前缀><SHA256(业务键)[:8]>`，data-model.md 明确 "not sequential integers"，
   falkordb_loader 已按字符串 `:ID(...)` MERGE），数值 ID 约束已解除；
3. CSV 保留为对外交付物与外部工具接口（`--output` 导出、falkordb-bulk-loader 等），
   外部 CSV 格式（表头/命名）不因仓储化而破坏。

## 后果

- 收益：schema 单点化（round8 A3 graphmodel.py）、删掉重复解析器与分类器、测试不再依赖
  真实文件系统做模块间传递；
- 约束：`--output` CSV 的对外格式保持兼容；`import-report.json` 口径逐字节兼容（A4 硬约束）；
- **对根级共享模块的原则**（A1 引入 import-linter 契约时明确）：包间依赖方向由
  `pyproject.toml [tool.importlinter]` 五条 forbidden 合约锁住；根级共享模块
  （`govio.errors`/`govio.fsutil`/`govio.crypto`/`govio.locks`）属基座不在契约内，
  **将来新增根级共享模块同样不得引入包间新边**（import-linter 也拦不住字符串形式的动态
  import，此为人工纪律）；
- 推翻条件：出现需要「先攒齐后赋 ID」的新后端硬约束（当前三后端均无）。
