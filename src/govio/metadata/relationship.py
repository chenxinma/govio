"""
govio.metadata.relationship
读取表关系定义 JSON 文件（结构由 relationship_schema.json 定义），
生成物理表之间的关系边数据
"""

import json
import logging
from pathlib import Path
from typing import Any

import jsonschema
import pandas as pd

logger = logging.getLogger(__name__)

SCHEMA_PATH = Path(__file__).parent / "relationship_schema.json"

VALID_RELATIONSHIP_TYPES = {"one_to_one", "one_to_many", "many_to_one", "many_to_many"}

# 表引用必须是全限定名（见 relationship_schema.json 的 pattern）；报错时作为指引复用
QUALIFIED_TABLE_HINT = (
    "表引用必须是 <datasource>.<schema>.<table>（例：chocolate.chocolate.fact_sales）"
)

# 单个 context 的候选列表最多列出条数（超出以「…」收尾，避免刷屏）
MAX_LISTED_CANDIDATES = 10

# 汇总告警里最多附几条补全映射示例（逐条映射走 logger.info，CLI 默认不输出）
MAX_LISTED_MAPPINGS = 3


class RelationshipValidationError(Exception):
    """关系文件校验失败（表引用无法解析，或输入非空但 0 条有效关系）

    reasons 为逐条可读原因（每条一行）。
    """

    def __init__(self, reasons: list[str]) -> None:
        self.reasons = list(reasons)
        super().__init__(f"关系文件未通过校验（{len(self.reasons)} 条原因）")


class RelationshipLoader:
    """加载和验证表关系JSON文件

    ``datasource`` 非 None 时启用**数据源作用域**解析（``meta rel --datasource``）：
    两段式 ``schema.table`` / 裸 ``table`` 在该数据源内确定性解析，跨源矛盾报错而不是
    静默取全局唯一后缀（见 ``_validate_table_exists``）。
    """

    def __init__(
        self,
        json_path: str,
        df_tables: pd.DataFrame,
        df_columns: pd.DataFrame,
        *,
        datasource: str | None = None,
    ):
        """
        Args:
            json_path: JSON文件路径
            df_tables: PhysicalTable DataFrame
            df_columns: Col DataFrame
            datasource: 数据源作用域（``--datasource``）；None 时为 Q1 的全局唯一
                后缀补全行为（逐字节不变）
        """
        self.json_path = Path(json_path)
        self.df_tables = df_tables
        self.df_columns = df_columns
        self.datasource = datasource or None
        # 拒绝原因（供 RelationshipValidationError.reasons）与补全记录（输入名, 全限定名）
        self._rejections: list[str] = []
        self._autocompletions: list[tuple[str, str]] = []
        # 有表引用无法解析时整体报错：不猜、不静默跳过，也避免退化成裸 schema 报错
        self._unresolved_table_refs = False
        self._validate_inputs()

    def _validate_inputs(self):
        """验证输入参数"""
        if not self.json_path.exists():
            raise FileNotFoundError(f"关系文件不存在: {self.json_path}")

        if self.df_tables.empty:
            raise ValueError("PhysicalTable DataFrame 为空")

        if self.df_columns.empty:
            raise ValueError("Col DataFrame 为空")

    def load_json(self) -> dict[str, Any]:
        """加载JSON文件"""
        with open(self.json_path, encoding="utf-8") as f:
            data = json.load(f)

        if "version" not in data:
            raise ValueError("JSON 缺少 version 字段")

        if "relationships" not in data:
            raise ValueError("JSON 缺少 relationships 字段")

        # 先做表引用归一（唯一后缀补全），再 schema 校验：schema 的 pattern 要求
        # 全限定名，若反过来则两段式输入会在 schema 阶段被拒、补全永远不生效
        # （owner 2026-12-26 裁决「允许补全」）。归一仅在内存内，不回写用户文件。
        self._normalize_table_refs(data)
        if self._unresolved_table_refs:
            # 未解析的表引用无法通过 pattern 校验；先抛可读异常（含候选）
            raise RelationshipValidationError(self._rejections)
        self._validate_schema(data)
        return data

    def validate(self) -> None:
        """使用 JSON Schema 校验文件结构（relationship_schema.json）"""
        self.load_json()

    def _validate_schema(self, data: dict[str, Any]) -> None:
        """使用 JSON Schema 校验关系定义结构

        传 ``format_checker``：draft-07 下 ``format`` 默认仅作注解，不校验即失效。
        """
        with open(SCHEMA_PATH, encoding="utf-8") as f:
            schema = json.load(f)
        jsonschema.validate(
            instance=data, schema=schema, format_checker=jsonschema.FormatChecker()
        )

    def _record_rejection(self, reason: str) -> None:
        """累计拒绝原因（同一原因只记一次：归一与校验会各调用一次解析）"""
        if reason not in self._rejections:
            self._rejections.append(reason)

    def _normalize_table_refs(self, data: dict[str, Any]) -> None:
        """把 source/target 的表引用归一为全限定名（仅在内存内改写）"""
        relationships = data.get("relationships")
        if not isinstance(relationships, list):
            return
        for index, rel in enumerate(relationships):
            if not isinstance(rel, dict):
                continue
            for role in ("source", "target"):
                table_ref = rel.get(role)
                if not isinstance(table_ref, dict):
                    continue
                table_name = table_ref.get("PhysicalTable")
                if not isinstance(table_name, str) or not table_name:
                    continue
                resolved = self._validate_table_exists(
                    table_name, f"关系 {index} {role}"
                )
                if resolved is not None:
                    table_ref["PhysicalTable"] = resolved

    def validate_relationship(self, rel: dict[str, Any], index: int) -> bool:
        """
        验证单个关系的有效性

        Args:
            rel: 关系字典
            index: 关系索引（用于错误消息）

        Returns:
            bool: 是否有效
        """
        required_fields = ["source", "target", "relationship_type"]
        for field in required_fields:
            if field not in rel:
                logger.warning(f"关系 {index} 缺少必需字段 '{field}'，跳过")
                self._record_rejection(f"关系 {index}: 缺少必需字段 '{field}'")
                return False

        if rel["relationship_type"] not in VALID_RELATIONSHIP_TYPES:
            logger.warning(
                f"关系 {index} 的 relationship_type '{rel['relationship_type']}' 无效，"
                f"有效值: {VALID_RELATIONSHIP_TYPES}，跳过"
            )
            self._record_rejection(
                f"关系 {index}: relationship_type '{rel['relationship_type']}' 无效"
                f"（有效值: {sorted(VALID_RELATIONSHIP_TYPES)}）"
            )
            return False

        if "PhysicalTable" not in rel["source"] or "Cols" not in rel["source"]:
            logger.warning(
                f"关系 {index} 的 source 缺少 PhysicalTable 或 Cols 字段，跳过"
            )
            self._record_rejection(f"关系 {index} source: 缺少 PhysicalTable 或 Cols")
            return False

        if "PhysicalTable" not in rel["target"] or "Cols" not in rel["target"]:
            logger.warning(
                f"关系 {index} 的 target 缺少 PhysicalTable 或 Cols 字段，跳过"
            )
            self._record_rejection(f"关系 {index} target: 缺少 PhysicalTable 或 Cols")
            return False

        return True

    def _datasource_of(self, full_table_name: str) -> str:
        """全限定表名的第一段（即所属数据源名）"""
        return full_table_name.split(".", 1)[0]

    def _record_completion(self, table_name: str, resolved: str, context: str) -> None:
        """记录作用域内的确定性补全（逐条 info + 累计进 ``_autocompletions``）"""
        logger.info(
            f"{context}: 表引用 '{table_name}' 已按 --datasource {self.datasource} "
            f"解析为 '{resolved}'"
        )
        self._autocompletions.append((table_name, resolved))

    def _fail_resolution(self, table_name: str, reason: str, context: str) -> None:
        """表引用无法解析的统一收尾：告警 + 记拒绝原因 + 置整体失败标志"""
        logger.warning(
            f"{context}: 表 '{table_name}' 无法解析为全限定表名（整份文件失败）"
        )
        self._record_rejection(reason)
        self._unresolved_table_refs = True

    def _validate_table_exists(self, table_name: str, context: str) -> str | None:
        """
        验证表引用是否存在，并返回解析后的全限定表名

        匹配规则（``datasource`` 为 ``--datasource``，None 时按 Q1 口径）：

        1. 全限定名精确命中 ``full_table_name`` → 原样返回；给了 ``datasource`` 时
           还要求第一段一致，不一致直接报错（跨源矛盾不静默）；
        2. 未精确命中且给了 ``datasource``：先试 ``<datasource>.<引用>`` 精确命中
           （``schema.table`` 与裸 ``table`` 都靠它确定性解析）；
        3. 仍不命中：给了 ``datasource`` 时只在该数据源作用域内做后缀唯一匹配；
           否则按全局后缀唯一匹配（Q1 行为，逐字节不变）；
        4. 0 或多个候选一律不猜，记录拒绝原因（含候选列表与全限定名指引）。

        Args:
            table_name: 表引用（可以是全限定名、schema.table 或裸 table）
            context: 上下文描述（用于错误消息）

        Returns:
            str | None: 解析后的全限定表名；None 表示未命中、多候选或跨源矛盾
        """
        table_names = self.df_tables.get(
            "full_table_name", self.df_tables.get("name", pd.Series())
        )
        known_names = {str(name) for name in table_names.values}

        if table_name in known_names:
            if self.datasource is not None:
                actual = self._datasource_of(table_name)
                if actual != self.datasource:
                    self._fail_resolution(
                        table_name,
                        f"{context}: 表 '{table_name}' 属于数据源 '{actual}'，"
                        f"与 --datasource '{self.datasource}' 不一致；"
                        f"请改用属于 '{self.datasource}' 的表，"
                        f"或把 --datasource 改为 '{actual}'",
                        context,
                    )
                    return None
            return table_name

        if self.datasource is not None:
            return self._resolve_in_datasource(table_name, known_names, context)

        return self._resolve_by_suffix_unique(table_name, known_names, context)

    def _resolve_in_datasource(
        self, table_name: str, known_names: set[str], context: str
    ) -> str | None:
        """作用域解析：``<datasource>.<引用>`` 精确命中 → 作用域内后缀唯一"""
        prefixed = f"{self.datasource}.{table_name}"
        if prefixed in known_names:
            self._record_completion(table_name, prefixed, context)
            return prefixed

        candidates = sorted(
            name
            for name in known_names
            if self._datasource_of(name) == self.datasource
            and name.endswith("." + table_name)
        )
        if len(candidates) == 1:
            self._record_completion(table_name, candidates[0], context)
            return candidates[0]

        if not candidates:
            reason = (
                f"{context}: 表 '{table_name}' 在数据源 '{self.datasource}' 内不存在（无候选）；"
                f"{QUALIFIED_TABLE_HINT}（数据源 '{self.datasource}' 下的表可用 "
                "govio-cli meta schema relationship 或 PhysicalTable.csv 查看）"
            )
        else:
            listed = "、".join(candidates[:MAX_LISTED_CANDIDATES])
            if len(candidates) > MAX_LISTED_CANDIDATES:
                listed += " …"
            reason = (
                f"{context}: 表 '{table_name}' 在数据源 '{self.datasource}' 内有 "
                f"{len(candidates)} 个候选（{listed}），请写全限定名避免歧义"
            )
        self._fail_resolution(table_name, reason, context)
        return None

    def _resolve_by_suffix_unique(
        self, table_name: str, known_names: set[str], context: str
    ) -> str | None:
        """全局唯一后缀补全（无 ``--datasource`` 的 Q1 口径，行为与文案不变）"""
        candidates = sorted(n for n in known_names if n.endswith("." + table_name))
        if len(candidates) == 1:
            resolved = candidates[0]
            if "." in table_name:
                logger.info(
                    f"{context}: 表引用 '{table_name}' 未使用全限定名，"
                    f"已补全为 '{resolved}'"
                )
            else:
                # 裸表名信息量最少，升 warning 让用户看到契约应写全限定名
                logger.warning(
                    f"{context}: 裸表名 '{table_name}' 未使用全限定名，"
                    f"已补全为 '{resolved}'"
                )
            self._autocompletions.append((table_name, resolved))
            return resolved

        if not candidates:
            reason = (
                f"{context}: 表 '{table_name}' 在 PhysicalTable 中没有任何后缀匹配；"
                f"{QUALIFIED_TABLE_HINT}；现有全限定表名可用 "
                "govio-cli meta schema relationship 或 PhysicalTable.csv 查看"
            )
        else:
            listed = "、".join(candidates[:MAX_LISTED_CANDIDATES])
            if len(candidates) > MAX_LISTED_CANDIDATES:
                listed += " …"
            reason = (
                f"{context}: 表 '{table_name}' 有 {len(candidates)} 个候选"
                f"（{listed}），请写全限定名避免歧义"
            )
        self._fail_resolution(table_name, reason, context)
        return None

    def _validate_column_exists(
        self, table_name: str, column_name: str, context: str
    ) -> tuple[bool, str | None, str | None]:
        """
        验证列是否存在（大小写不敏感匹配）

        Args:
            table_name: 表名
            column_name: 列名
            context: 上下文描述（用于错误消息）

        Returns:
            tuple[bool, str | None, str | None]: (是否存在, 实际列名或None, 实际表名或None)
        """
        full_col_name = f"{table_name}.{column_name}"

        if "column" in self.df_columns.columns:
            col_names = self.df_columns["column"]
        else:
            logger.warning(
                f"{context}: 列 '{full_col_name}' 无法验证，DataFrame 缺少列名列，跳过"
            )
            self._record_rejection(
                f"{context}: 列 '{full_col_name}' 无法验证（Col 数据缺少列名列）"
            )
            return False, None, None

        if full_col_name in col_names.values:
            matched = self.df_columns[self.df_columns["column"] == full_col_name]
            ft = (
                matched["full_table_name"].values[0]
                if "full_table_name" in matched.columns and not matched.empty
                else None
            )
            return True, column_name, ft

        col_names_lower = {str(c).lower(): c for c in col_names.values}
        full_col_name_lower = full_col_name.lower()

        if full_col_name_lower in col_names_lower:
            actual_col_name = col_names_lower[full_col_name_lower]
            actual_simple_name = actual_col_name.split(".")[-1]
            logger.info(
                f"{context}: 列名大小写不匹配，'{column_name}' -> '{actual_simple_name}'"
            )
            matched = self.df_columns[self.df_columns["column"] == actual_col_name]
            ft = (
                matched["full_table_name"].values[0]
                if "full_table_name" in matched.columns and not matched.empty
                else None
            )
            return True, actual_simple_name, ft

        logger.warning(f"{context}: 列 '{full_col_name}' 不存在于 Col 数据中，跳过")
        self._record_rejection(f"{context}: 列 '{full_col_name}' 不存在于 Col 数据中")
        return False, None, None

    def _get_table_id(self, full_table_name: str) -> int:
        return self.df_tables[
            self.df_tables["full_table_name"] == full_table_name
        ].index[0]

    def validate_table_and_columns(self, rel: dict[str, Any], index: int) -> bool:
        """
        验证关系中的表和列是否存在

        Args:
            rel: 关系字典
            index: 关系索引

        Returns:
            bool: 是否有效
        """
        source_table = self._validate_table_exists(
            rel["source"]["PhysicalTable"], f"关系 {index} source"
        )
        if source_table is None:
            return False

        target_table = self._validate_table_exists(
            rel["target"]["PhysicalTable"], f"关系 {index} target"
        )
        if target_table is None:
            return False

        # 列校验与 ID 解析必须与解析后的全限定名同口径（补全结果只落内存）
        rel["source"]["PhysicalTable"] = source_table
        rel["target"]["PhysicalTable"] = target_table

        normalized_source_cols = []
        full_table_names = set()
        for col in rel["source"]["Cols"]:
            valid, actual_col, full_table_name = self._validate_column_exists(
                source_table, col, f"关系 {index} source"
            )
            if not valid:
                return False
            normalized_source_cols.append(actual_col)
            if full_table_name is not None:
                full_table_names.add(full_table_name)
        rel["source"]["Cols"] = normalized_source_cols
        if len(full_table_names) > 1:
            logger.warning(f"source 表 {source_table}, 元数据定义出现重复")
            return False
        source_id_table = full_table_names.pop() if full_table_names else source_table
        rel["source"]["ID"] = self._get_table_id(source_id_table)

        normalized_target_cols = []
        full_table_names = set()
        for col in rel["target"]["Cols"]:
            valid, actual_col, full_table_name = self._validate_column_exists(
                target_table, col, f"关系 {index} target"
            )
            if not valid:
                return False
            normalized_target_cols.append(actual_col)
            if full_table_name is not None:
                full_table_names.add(full_table_name)
        rel["target"]["Cols"] = normalized_target_cols
        if len(full_table_names) > 1:
            logger.warning(f"target 表 {target_table}, 元数据定义出现重复")
            return False
        target_id_table = full_table_names.pop() if full_table_names else target_table
        rel["target"]["ID"] = self._get_table_id(target_id_table)

        return True

    def _convert_to_edge_row(self, rel: dict[str, Any]) -> dict[str, Any]:
        """
        将单个关系转换为边数据行

        Args:
            rel: 关系字典

        Returns:
            dict: 边数据行
        """
        return {
            "source": rel["source"]["ID"],
            "target": rel["target"]["ID"],
            "relationship_type": rel["relationship_type"],
            "description": rel.get("description", ""),
            "source_columns": ",".join(rel["source"]["Cols"]),
            "target_columns": ",".join(rel["target"]["Cols"]),
        }

    def load_relationships(self) -> pd.DataFrame:
        """
        加载并验证所有关系，返回边数据 DataFrame

        Returns:
            pd.DataFrame: 包含边数据的 DataFrame

        Raises:
            RelationshipValidationError: 有表引用无法解析，或 0 条有效关系
        """
        data = self.load_json()
        relationships = data["relationships"]

        edge_rows = []
        for idx, rel in enumerate(relationships):
            if not self.validate_relationship(rel, idx):
                continue

            if not self.validate_table_and_columns(rel, idx):
                continue

            edge_row = self._convert_to_edge_row(rel)
            edge_rows.append(edge_row)

        if not edge_rows:
            reasons = self._rejections or [
                "关系文件中的每条关系都未通过校验（未得到更具体的原因）"
            ]
            raise RelationshipValidationError(reasons)

        if self._autocompletions:
            # CLI 未配置 logging，逐条 logger.info 映射在终端不可见；汇总告警因此附示例，
            # 让用户不读日志也知道补了什么
            examples = "、".join(
                f"{raw} → {resolved}"
                for raw, resolved in self._autocompletions[:MAX_LISTED_MAPPINGS]
            )
            if len(self._autocompletions) > MAX_LISTED_MAPPINGS:
                examples += "、…"
            logger.warning(
                f"该文件表引用未使用全限定名 <datasource>.<schema>.<table>，"
                f"已在内存中补全 {len(self._autocompletions)} 处（如 {examples}），"
                f"建议直接改写文件"
            )

        df = pd.DataFrame(edge_rows)
        logger.info(f"成功加载 {len(df)} 个表关系")

        return df


def load_relationships(
    json_path: str,
    df_tables: pd.DataFrame,
    df_columns: pd.DataFrame,
    *,
    datasource: str | None = None,
) -> pd.DataFrame:
    """
    便捷函数：加载关系JSON并返回边数据

    Args:
        json_path: JSON文件路径
        df_tables: PhysicalTable DataFrame
        df_columns: Col DataFrame
        datasource: 数据源作用域（``--datasource``）；None 时按全局唯一后缀补全

    Returns:
        pd.DataFrame: 边数据 DataFrame

    Raises:
        RelationshipValidationError: 关系非空但 0 条有效（reasons 为逐条原因）
    """
    loader = RelationshipLoader(json_path, df_tables, df_columns, datasource=datasource)
    return loader.load_relationships()
