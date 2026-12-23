"""数据源配置类型（observe_data core 与 tools 两层共用）"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from govio.crypto import resolve_credential

if TYPE_CHECKING:
    from sqlalchemy.engine import URL


@dataclass
class DataSourceConfig:
    """数据源配置

    Attributes:
        url: 连接 URL（onboard 落盘形态为脱敏 ***，或无密码；tests 亦支持
            ``DataSourceConfig(url="mysql://u:p@h/db")`` 明文直构）
        connect_args: 额外连接参数
        encrypted_password: Fernet 加密的密码（若有）
    """

    url: str
    connect_args: dict[str, Any] = field(default_factory=dict)
    encrypted_password: str | None = None

    @property
    def sqlalchemy_url(self) -> URL:
        """返回 SQLAlchemy URL 对象（密码已回填），str/repr 自动打码。

        委托 crypto.resolve_credential（凭据「解密回填」单点）：明文直构 URL
        原样返回 URL 对象；脱敏 URL + encrypted_password 解密后回填；脱敏 URL
        缺 encrypted_password 或解密失败时抛可读 ValueError（由
        DatabaseManager._ensure 用真实数据源名再包一层）。运行期不再产生明文
        密码 URL 字符串。
        """
        url_obj, _ = resolve_credential("", self.url, self.encrypted_password)
        return url_obj
