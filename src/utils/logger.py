"""
日志工具模块

职责：
1. 修复 Windows 控制台输出中文/emoji 时的乱码问题
2. 提供按日期切分的对话日志（同时输出到文件和控制台）
3. 提供一组语义化日志函数，让「记忆检索 -> 生成回复 -> 写入记忆」这条
   核心链路在日志里一目了然，方便答辩演示和排查问题

日志文件位置：<项目根>/logs/dialogue_YYYY-MM-DD.log
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import settings


# ---------------------------------------------------------------------------
# 1. Windows 控制台 UTF-8 修复
# ---------------------------------------------------------------------------
def setup_console_utf8() -> None:
    """把 stdout/stderr 切成 UTF-8。

    Windows 默认控制台编码是 GBK，直接 print 中文之外的特殊字符（如 emoji）
    或输出大模型返回的字符时容易抛 UnicodeEncodeError。
    Windows 11 也建议顺手把控制台代码页切到 65001。
    """
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        try:
            # reconfigure 仅对 TextIOWrapper 有效；被重定向时可能失败，忽略即可
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except Exception:
            pass

    if sys.platform == "win32":
        try:
            import ctypes

            # 65001 = UTF-8 代码页
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            ctypes.windll.kernel32.SetConsoleCP(65001)
        except Exception:
            pass


setup_console_utf8()


# ---------------------------------------------------------------------------
# 2. Logger 构建
# ---------------------------------------------------------------------------
_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_configured_loggers: Dict[str, logging.Logger] = {}


def get_logger(name: str = "dialogue", to_file: bool = True) -> logging.Logger:
    """获取（并缓存）一个 logger。

    Args:
        name: logger 名称，同名重复调用会返回同一个实例，避免重复挂 handler
              导致日志打印多次。
        to_file: 是否额外写入 logs/ 下的日志文件。单元测试里可以关掉。
    """
    if name in _configured_loggers:
        return _configured_loggers[name]

    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, settings.LOG_LEVEL, logging.INFO))
    logger.handlers.clear()  # 防止重复初始化时 handler 叠加
    logger.propagate = False  # 不再向 root logger 传播，避免第三方库重复打印

    formatter = logging.Formatter(_LOG_FORMAT, _DATE_FORMAT)

    # 控制台 handler
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(formatter)
    logger.addHandler(console)

    # 文件 handler：按日期切分，UTF-8 编码
    if to_file:
        try:
            settings.LOGS_DIR.mkdir(parents=True, exist_ok=True)
            log_file = settings.LOGS_DIR / f"dialogue_{datetime.now():%Y-%m-%d}.log"
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except Exception as exc:  # 日志落盘失败不应影响主流程
            print(f"[警告] 无法创建日志文件，仅输出到控制台：{exc}")

    _configured_loggers[name] = logger
    return logger


dialogue_logger = get_logger("dialogue")


# ---------------------------------------------------------------------------
# 3. 语义化日志函数（覆盖一轮完整对话的关键节点）
# ---------------------------------------------------------------------------
def _brief(text: str, limit: int = 60) -> str:
    """把长文本截断成一行摘要，避免日志被大模型输出刷屏"""
    text = (text or "").replace("\n", " ").strip()
    return text if len(text) <= limit else text[:limit] + "..."


def log_dialogue_start(npc_id: str, npc_name: str, player_id: str, message: str) -> None:
    """记录一轮对话开始"""
    dialogue_logger.info("=" * 62)
    dialogue_logger.info(f"[对话开始] NPC={npc_name}({npc_id})  玩家={player_id}")
    dialogue_logger.info(f"[玩家消息] {_brief(message, 100)}")


def log_memory_retrieval(npc_id: str, memories: List[Any]) -> None:
    """记录记忆检索结果（这是体现「NPC 有记忆」的关键日志）"""
    count = len(memories)
    dialogue_logger.info(f"[记忆检索] 命中 {count} 条相关记忆")
    # 只打印前 3 条，其余略过，保持日志可读
    for i, mem in enumerate(memories[:3], 1):
        content = getattr(mem, "content", str(mem))
        mem_type = getattr(mem, "memory_type", "?")
        importance = getattr(mem, "importance", 0.0)
        score = getattr(mem, "score", None)
        score_text = f" score={score:.3f}" if isinstance(score, float) else ""
        dialogue_logger.info(
            f"           {i}. [{mem_type}] (重要性={importance:.2f}{score_text}) {_brief(content)}"
        )


def log_profile(player_id: str, profile: Dict[str, Any]) -> None:
    """记录玩家画像（长期记忆里沉淀出来的玩家事实）"""
    if not profile:
        dialogue_logger.info("[玩家画像] 暂无，本次对话为初次见面")
        return
    facts = ", ".join(f"{k}={v}" for k, v in list(profile.items())[:6])
    dialogue_logger.info(f"[玩家画像] {_brief(facts, 120)}")


def log_generating_response() -> None:
    """记录即将调用大模型"""
    dialogue_logger.info("[生成中] 正在调用大模型生成回复...")


def log_npc_response(npc_name: str, response: str, latency_ms: int = 0, mock: bool = False) -> None:
    """记录 NPC 回复内容与耗时"""
    tag = " (模拟)" if mock else ""
    dialogue_logger.info(f"[NPC回复{tag}] {npc_name}: {response}")
    if latency_ms:
        dialogue_logger.info(f"[耗时] {latency_ms} ms")


def log_memory_saved(npc_id: str, working_count: int, episodic_count: int) -> None:
    """记录记忆写入情况"""
    dialogue_logger.info(
        f"[记忆写入] {npc_id} 短期记忆 {working_count} 条 / 长期记忆 {episodic_count} 条"
    )


def log_consolidate(npc_id: str, player_id: str, summary_count: int, facts: List[str]) -> None:
    """记录记忆固化（短期 -> 长期摘要）"""
    dialogue_logger.info(
        f"[记忆固化] {npc_id} <- {player_id}: 生成 {summary_count} 条长期记忆"
    )
    if facts:
        dialogue_logger.info(f"[玩家画像更新] {_brief('; '.join(facts), 120)}")


def log_forget(npc_id: str, strategy: str, removed: int) -> None:
    """记录记忆遗忘"""
    if removed:
        dialogue_logger.info(f"[记忆遗忘] {npc_id} 策略={strategy} 清理 {removed} 条")


def log_dialogue_end() -> None:
    """记录一轮对话结束"""
    dialogue_logger.info("[对话结束]")
    dialogue_logger.info("")


def log_info(message: str) -> None:
    """普通信息"""
    dialogue_logger.info(message)


def log_warning(message: str) -> None:
    """警告信息"""
    dialogue_logger.warning(message)


def log_error(message: str, exc: Optional[BaseException] = None) -> None:
    """错误信息（附带异常堆栈，便于定位问题）"""
    dialogue_logger.error(message, exc_info=exc is not None)


def log_api(endpoint: str, payload: Dict[str, Any]) -> None:
    """记录接口调用，用于观察网页前端 <-> 后端的通信"""
    dialogue_logger.info(f"[API] {endpoint} <- {_brief(str(payload), 120)}")
