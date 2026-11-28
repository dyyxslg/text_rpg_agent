"""
配置管理模块

职责：
1. 定位项目根目录，加载 .env 文件
2. 把环境变量读成带类型的 Settings 对象，供全项目引用
3. 提供配置校验，启动时给出友好提示（而不是等到调用大模型时才报错）

设计说明：
- 全项目所有可调参数（模型、端口、记忆容量、阈值）都集中在这里，
  换角色只需改 data/character.json，换模型/调参只需改 .env，都不用动代码。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# 路径定位
# ---------------------------------------------------------------------------
# 本文件位于 <项目根>/src/utils/config.py，
# 因此 parents[2] 就是项目根目录（parents[0]=src/utils, [1]=src, [2]=项目根）
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# 加载 .env（不存在也不报错，改用下面的默认值）
ENV_FILE: Path = PROJECT_ROOT / ".env"
load_dotenv(ENV_FILE)


# ---------------------------------------------------------------------------
# 环境变量读取辅助函数：统一做类型转换，避免到处写 int(os.getenv(...))
# ---------------------------------------------------------------------------
def _get_str(key: str, default: str = "") -> str:
    """读取字符串配置，空字符串按未设置处理"""
    value = os.getenv(key)
    return value.strip() if value and value.strip() else default


def _get_int(key: str, default: int) -> int:
    """读取整数配置，非法值回退到默认值"""
    raw = os.getenv(key)
    if not raw:
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _get_float(key: str, default: float) -> float:
    """读取浮点数配置，非法值回退到默认值"""
    raw = os.getenv(key)
    if not raw:
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def _get_bool(key: str, default: bool = False) -> bool:
    """读取布尔配置，接受 true/1/yes/on 等常见写法"""
    raw = os.getenv(key)
    if not raw:
        return default
    return raw.strip().lower() in {"true", "1", "yes", "y", "on"}


class Settings:
    """全局配置对象（整个项目共用同一个实例 settings）"""

    # ==================== 项目路径 ====================
    PROJECT_ROOT: Path = PROJECT_ROOT
    DATA_DIR: Path = PROJECT_ROOT / "data"
    OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
    LOGS_DIR: Path = PROJECT_ROOT / "logs"

    # NPC 人设配置 / 测试样例（需求指定的两个数据文件）
    CHARACTER_FILE: Path = DATA_DIR / "character.json"
    TEST_CASES_FILE: Path = DATA_DIR / "test_cases.json"

    # ==================== 大模型配置 ====================
    # 说明：OpenAI 兼容协议只需要模型名 / Key / Base URL 三项；
    # 这里集中读取，便于启动日志打印与显式传给 Agent。
    LLM_MODEL_ID: str = _get_str("LLM_MODEL_ID", "deepseek-chat")
    LLM_API_KEY: str = _get_str("LLM_API_KEY", "")
    LLM_BASE_URL: str = _get_str("LLM_BASE_URL", "https://api.deepseek.com/v1")
    LLM_TIMEOUT: int = _get_int("LLM_TIMEOUT", 60)
    # NPC 回复需要一点发挥空间，温度比默认 0.7 略高
    LLM_TEMPERATURE: float = _get_float("LLM_TEMPERATURE", 0.85)
    LLM_MAX_TOKENS: int = _get_int("LLM_MAX_TOKENS", 512)
    # Agent 工具循环最多几轮（防止模型反复调工具把一轮对话拖死）
    LLM_MAX_TOOL_ITERATIONS: int = _get_int("LLM_MAX_TOOL_ITERATIONS", 3)
    # 成本统计单价（元 / 百万 token）。不同服务商价格不同，故放在配置里；
    # 不填则只统计 token，不计算金额。
    LLM_INPUT_PRICE_PER_M: float = _get_float("LLM_INPUT_PRICE_PER_M", 0.0)
    LLM_OUTPUT_PRICE_PER_M: float = _get_float("LLM_OUTPUT_PRICE_PER_M", 0.0)

    # ==================== 检索配置 ====================
    # tfidf / bm25 / dense / hybrid / auto
    RETRIEVAL_MODE: str = _get_str("RETRIEVAL_MODE", "hybrid").lower()
    # auto / fastembed / hash / none
    EMBEDDING_BACKEND: str = _get_str("EMBEDDING_BACKEND", "auto").lower()
    EMBEDDING_MODEL: str = _get_str("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
    # hybrid 模式下三路分数的权重（会各自 min-max 归一化）
    HYBRID_DENSE_WEIGHT: float = _get_float("HYBRID_DENSE_WEIGHT", 0.60)
    HYBRID_BM25_WEIGHT: float = _get_float("HYBRID_BM25_WEIGHT", 0.30)
    HYBRID_TFIDF_WEIGHT: float = _get_float("HYBRID_TFIDF_WEIGHT", 0.10)
    # Cross-Encoder 重排：默认关闭（模型约 570MB，首次加载慢）。
    # 评测脚本会显式启用，用来量化 Top-1 提升。
    RERANK_ENABLED: bool = _get_bool("RERANK_ENABLED", False)
    RERANK_MODEL: str = _get_str("RERANK_MODEL", "BAAI/bge-reranker-v2-m3-int8")
    # 只重排融合后的前 N 条，控制延迟
    RERANK_CANDIDATES: int = _get_int("RERANK_CANDIDATES", 20)

    # ==================== 服务配置 ====================
    API_TITLE: str = "RPG NPC 对话系统 API"
    API_VERSION: str = "1.0.0"
    HOST: str = _get_str("HOST", "0.0.0.0")
    PORT: int = _get_int("PORT", 8000)
    CORS_ORIGINS: str = _get_str("CORS_ORIGINS", "*")
    LOG_LEVEL: str = _get_str("LOG_LEVEL", "INFO").upper()

    # ==================== 记忆系统配置 ====================
    # 记忆库是 SQLite 单文件；路径相对于项目根目录
    MEMORY_DB_PATH: Path = PROJECT_ROOT / _get_str(
        "MEMORY_DB_PATH", "data/memory/npc_memory.db"
    )
    # 短期工作记忆：容量 + 存活时长
    WORKING_MEMORY_CAPACITY: int = _get_int("WORKING_MEMORY_CAPACITY", 10)
    WORKING_MEMORY_TTL_MINUTES: int = _get_int("WORKING_MEMORY_TTL_MINUTES", 120)
    # 长期情景记忆：容量上限
    MAX_EPISODIC_CAPACITY: int = _get_int("MAX_EPISODIC_CAPACITY", 100)
    # 重要性阈值：低于此值不参与检索、并被遗忘策略清理
    IMPORTANCE_THRESHOLD: float = _get_float("IMPORTANCE_THRESHOLD", 0.3)
    # 时间衰减系数，越小衰减越快
    DECAY_FACTOR: float = _get_float("DECAY_FACTOR", 0.95)
    # 每隔多少轮对话触发一次记忆固化（短期 -> 长期摘要）
    CONSOLIDATE_EVERY_N_TURNS: int = _get_int("CONSOLIDATE_EVERY_N_TURNS", 5)
    # 固化时要求的最低重要性
    CONSOLIDATE_IMPORTANCE_THRESHOLD: float = _get_float(
        "CONSOLIDATE_IMPORTANCE_THRESHOLD", 0.5
    )
    # 每次检索返回的记忆条数上限
    RETRIEVAL_LIMIT: int = _get_int("RETRIEVAL_LIMIT", 5)

    # ==================== 调试开关 ====================
    # 无 API Key 时置 true，用本地模拟回复跑通全链路（记忆、接口照常工作）
    LLM_MOCK: bool = _get_bool("LLM_MOCK", False)
    # 是否允许 NPC 主动调用工具（记忆检索 / 时间查询）。
    # 现在是完整实现：工具调用轮次会记录到 tool_trace，且不会被持久化进
    # 对话历史（避免孤立的 tool_call_id 导致下一轮 400）。
    ENABLE_TOOL_CALLING: bool = _get_bool("ENABLE_TOOL_CALLING", True)
    # Prompt Injection 护栏开关
    GUARDRAILS_ENABLED: bool = _get_bool("GUARDRAILS_ENABLED", True)

    # ==================== 派生属性 ====================
    @property
    def api_key_missing(self) -> bool:
        """判断 LLM_API_KEY 是不是"等于没配"。

        三种情况都算没配：空值、.env.example 原样抄过来的占位符、
        以 your 开头的示例值。这样判断是为了让「忘记填 Key」的人
        得到模拟模式而不是一堆崩溃堆栈。
        """
        key = (self.LLM_API_KEY or "").strip()
        if not key:
            return True
        lowered = key.lower()
        return "填入" in key or lowered.startswith("your") or lowered in {"sk-xxx", "sk-xxx..."}

    @property
    def effective_mock(self) -> bool:
        """最终是否降级为本地模拟模型。

        规则：显式设置 LLM_MOCK=true，或者压根没有可用的 API Key。

        把这条规则收在 Settings 里，是为了让 **FastAPI 服务** 和 **main.ipynb**
        共用同一个判断 —— 否则会出现"Notebook 跑的是模拟模式、服务端却去连真 API
        然后启动失败"这种自相矛盾的情况。
        """
        return self.LLM_MOCK or self.api_key_missing

    @property
    def cors_origins_list(self) -> List[str]:
        """把 CORS_ORIGINS 的逗号分隔字符串转成列表。

        网页前端走 HTTP 请求，必须在这里放开跨域，否则浏览器会拦下请求；
        现在页面与接口同源（都从 127.0.0.1:8000 打开），默认放开只是为了
        方便单独用 file:// 打开页面调试，以及将来把前端放到别的端口。
        """
        if self.CORS_ORIGINS.strip() == "*":
            return ["*"]
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    # ==================== 校验与展示 ====================
    def validate(self) -> bool:
        """启动时校验配置，返回是否满足「可以真正调用大模型」的条件。

        注意：返回 False 并不代表服务不能启动——LLM_MOCK 模式或用户
        还没填 Key 时依然可以把服务跑起来（记忆功能完全正常），
        只是 NPC 回复会走本地模拟。
        """
        problems: List[str] = []
        warnings: List[str] = []

        if self.api_key_missing:
            warnings.append(
                f"未配置有效的 LLM_API_KEY（当前读取到："
                f"{'空' if not self.LLM_API_KEY.strip() else '占位符'}）"
            )
        if not self.LLM_BASE_URL:
            problems.append("LLM_BASE_URL 为空")
        if not self.LLM_MODEL_ID:
            problems.append("LLM_MODEL_ID 为空")
        if not self.CHARACTER_FILE.exists():
            problems.append(f"找不到 NPC 人设文件：{self.CHARACTER_FILE}")

        # 记忆参数合理性检查（给学生调试用，避免手改 .env 改出诡异行为）
        if not 0.0 < self.DECAY_FACTOR <= 1.0:
            warnings.append(f"DECAY_FACTOR={self.DECAY_FACTOR} 不在 (0, 1] 区间，已回退影响")
        if self.WORKING_MEMORY_CAPACITY < 1:
            problems.append("WORKING_MEMORY_CAPACITY 必须 >= 1")
        if self.CONSOLIDATE_EVERY_N_TURNS < 1:
            problems.append("CONSOLIDATE_EVERY_N_TURNS 必须 >= 1")

        if problems:
            print("[配置错误] 请修正以下问题：")
            for p in problems:
                print(f"   x {p}")
        if warnings:
            print("[配置提醒] 以下项需要你确认：")
            for w in warnings:
                print(f"   ! {w}")
            if self.effective_mock:
                print("   -> 将自动使用本地模拟模型（MockLLM）运行，不需要 API Key，")
                print("      记忆、接口、客户端全部功能都正常，只是回复文字由本地规则生成。")
            else:
                print("   -> 若暂时没有 API Key，可在 .env 中设置 LLM_MOCK=true 先跑通全链路")

        return not problems and not warnings

    def summary(self) -> str:
        """返回一份配置摘要，用于启动时打印，方便确认「跑的是哪套配置」"""
        mock_tag = "（模拟模式）" if self.effective_mock else ""
        return (
            f"  模型      : {self.LLM_MODEL_ID}{mock_tag}\n"
            f"  服务地址  : {self.LLM_BASE_URL}\n"
            f"  监听      : {self.HOST}:{self.PORT}\n"
            f"  记忆库    : {self.MEMORY_DB_PATH}\n"
            f"  短期记忆  : {self.WORKING_MEMORY_CAPACITY} 条 / "
            f"{self.WORKING_MEMORY_TTL_MINUTES} 分钟过期\n"
            f"  长期记忆  : 上限 {self.MAX_EPISODIC_CAPACITY} 条，"
            f"重要性阈值 {self.IMPORTANCE_THRESHOLD}\n"
            f"  记忆固化  : 每 {self.CONSOLIDATE_EVERY_N_TURNS} 轮触发一次\n"
            f"  工具调用  : {'开启' if self.ENABLE_TOOL_CALLING else '关闭'}\n"
            f"  检索模式  : {self.RETRIEVAL_MODE}（embedding={self.EMBEDDING_BACKEND}）\n"
            f"  安全护栏  : {'开启' if self.GUARDRAILS_ENABLED else '关闭'}"
        )


# 全局唯一配置实例：其他模块统一 `from src.utils.config import settings`
settings = Settings()
