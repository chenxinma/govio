"""observe DataFrame 文件持久化存储

DataFrame 存储在 .govio/observe/dataframes/ 目录下的 parquet 文件中。
清单保存在 .govio/observe/manifest.json。
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from govio.fsutil import atomic_replace, read_text_with_retry
from govio.locks import advisory_lock

if TYPE_CHECKING:
    import pandas as pd


OBSERVE_DIR = Path(".govio/observe")
DATAFRAMES_DIR = OBSERVE_DIR / "dataframes"
MANIFEST_FILE = OBSERVE_DIR / "manifest.json"
MANIFEST_LOCK_FILE = OBSERVE_DIR / "manifest.lock"


@dataclass
class DataFrameInfo:
    """DataFrame 信息"""

    name: str
    datasource: str
    sql: str
    file: str
    loaded_at: str
    rows: int
    columns: int
    column_info: list[dict] = field(default_factory=list)


@dataclass
class Manifest:
    """回放清单"""

    version: str = "1.0"
    dataframes: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def load(cls) -> Manifest:
        if not MANIFEST_FILE.exists():
            return cls()
        data = json.loads(read_text_with_retry(MANIFEST_FILE))
        return cls(
            version=data.get("version", "1.0"),
            dataframes=data.get("dataframes", {}),
        )

    def save(self) -> None:
        """原子写：临时文件 + os.replace（崩溃安全，读者永不见半态）"""
        OBSERVE_DIR.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=OBSERVE_DIR, prefix=".manifest-", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(
                    {"version": self.version, "dataframes": self.dataframes},
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
            atomic_replace(tmp_name, MANIFEST_FILE)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise

    def add(self, info: DataFrameInfo) -> None:
        self.dataframes[info.name] = {
            "datasource": info.datasource,
            "sql": info.sql,
            "file": info.file,
            "loaded_at": info.loaded_at,
            "rows": info.rows,
            "columns": info.columns,
            "column_info": info.column_info,
        }

    def remove(self, name: str) -> bool:
        if name in self.dataframes:
            del self.dataframes[name]
            return True
        return False


class ObserveStore:
    """基于文件的 DataFrame 存储"""

    def __init__(self) -> None:
        self._manifest = Manifest.load()

    def _mutate(self, mutator: Callable[[Manifest], Any]) -> Any:
        """持锁 载-改-存 manifest（防并行丢更新），并同步内存缓存"""
        with advisory_lock(MANIFEST_LOCK_FILE):
            manifest = Manifest.load()
            result = mutator(manifest)
            manifest.save()
        self._manifest = manifest
        return result

    def _ensure_dataframes_dir(self) -> None:
        DATAFRAMES_DIR.mkdir(parents=True, exist_ok=True)

    def store(
        self,
        name: str,
        df: pd.DataFrame,
        datasource: str,
        sql: str,
    ) -> DataFrameInfo:
        """存储 DataFrame 到 parquet 文件（原子替换 + manifest 持锁更新）"""
        self._ensure_dataframes_dir()

        file_path = DATAFRAMES_DIR / f"{name}.parquet"
        fd, tmp_name = tempfile.mkstemp(
            dir=DATAFRAMES_DIR, prefix=".df-", suffix=".parquet.tmp"
        )
        os.close(fd)
        try:
            df.to_parquet(tmp_name, index=False)
            atomic_replace(tmp_name, file_path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise

        column_info = [{"name": col, "dtype": str(df[col].dtype)} for col in df.columns]

        info = DataFrameInfo(
            name=name,
            datasource=datasource,
            sql=sql,
            file=str(file_path),
            loaded_at=datetime.now(UTC).isoformat(),
            rows=len(df),
            columns=len(df.columns),
            column_info=column_info,
        )

        self._mutate(lambda m: m.add(info))

        return info

    def get(self, name: str) -> pd.DataFrame | None:
        """加载 DataFrame 到内存"""
        import pandas as pd

        if name not in self._manifest.dataframes:
            return None

        file_path = Path(self._manifest.dataframes[name]["file"])
        if not file_path.exists():
            # 文件不存在，清理清单（持锁防丢更新）
            self._mutate(lambda m: m.remove(name))
            return None

        return pd.read_parquet(file_path)

    def list(self) -> list[DataFrameInfo]:
        """列出所有 DataFrame"""
        infos = []
        for name, data in self._manifest.dataframes.items():
            column_info = data.get("column_info", [])
            if not column_info:
                # 尝试从文件读取
                file_path = Path(data["file"])
                if file_path.exists():
                    import pandas as pd

                    df = pd.read_parquet(file_path)
                    column_info = [
                        {"name": col, "dtype": str(df[col].dtype)} for col in df.columns
                    ]

            infos.append(
                DataFrameInfo(
                    name=name,
                    datasource=data["datasource"],
                    sql=data["sql"],
                    file=data["file"],
                    loaded_at=data["loaded_at"],
                    rows=data["rows"],
                    columns=data["columns"],
                    column_info=column_info,
                )
            )
        return infos

    def release(self, name: str) -> bool:
        """释放 DataFrame — 持锁移除清单并删除文件"""

        def _remove(m: Manifest) -> str | None:
            entry = m.dataframes.get(name)
            if entry is None:
                return None
            m.remove(name)
            return entry.get("file")

        file_str = self._mutate(_remove)
        if file_str is None:
            return False

        file_path = Path(file_str)
        if file_path.exists():
            file_path.unlink()
        return True

    def exists(self, name: str) -> bool:
        """检查 DataFrame 是否存在"""
        return name in self._manifest.dataframes
