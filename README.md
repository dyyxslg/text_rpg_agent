# 迷雾小镇 —— 基于大模型智能体的文字 RPG

> 给游戏 NPC 装上**可持久化的长期记忆**：玩家说过的话、许下的承诺、托付过的事，
> 跨轮次、跨会话都能被回忆起来。
>
> 不是「套一个聊天接口」，而是一条完整的 AI 应用链路：
> **混合检索 → 提示词重建 → Function Calling Agent 循环 → SSE 流式输出 → 护栏 → 离线评测**。

浏览器打开就能玩：D20 判定、好感度、任务与线索，全部跑在真实大模型后端上。

---

## 一、解决什么问题

传统 RPG 的 NPC 只有几套固定台词。大模型让 NPC 能「说人话」了，但默认模型没有记忆：

- 对话一关，玩家的名字、偏好、承诺全部归零；
- 把全部历史塞进 prompt，上下文会无限膨胀，成本和延迟线性上涨；
- 多个玩家共用一套记忆会互相污染。

本项目围绕这三点做工程实现，并额外解决了 AI 应用落地时绕不开的四个问题：
**检索召回质量、工具调用、流式体验、Prompt Injection**。

---

## 二、核心能力

| 能力 | 实现 | 代码位置 |
|---|---|---|
| 三层记忆 | 工作记忆（原文）/ 情景记忆（摘要）/ 玩家画像（结构化事实） | `src/agents/memory_manager.py` |
| 混合检索 | BM25 + BGE 稠密向量 + TF-IDF，min-max 加权融合 | `src/retrieval/` |
| 重排 | Cross-Encoder（BGE reranker ONNX），召回 Top-20 后逐对打分 | `src/retrieval/rerank.py` |
| 自研 Agent 运行时 | Function Calling 循环、工具执行、多轮迭代、历史裁剪 | `src/agents/agent_runtime.py` |
| 工具 | `recall_memory`（主动翻记忆）、`check_time`（游戏内时间） | `src/tools/` |
| 流式输出 | SSE，事件：`meta / token / tool_call / done` | `src/api/routes/chat.py` |
| 记忆固化 | 每 N 轮把短期记忆压缩成结构化摘要；失败自动降级规则摘要 | `src/agents/summarizer.py` |
| 遗忘策略 | 重要性 / 时间 / 容量三种淘汰 | `memory_manager.forget_memories()` |
| 安全护栏 | 指令覆盖、角色劫持、提示词套取检测 + 输出泄漏检查 | `src/security/guardrails.py` |
| 可观测性 | token 用量、成本、工具轨迹、检索耗时、护栏命中 | `src/utils/metrics.py` |
| 离线评测 | 48 条记忆 / 26 条查询，Recall@K / MRR / nDCG；含 rerank 消融 | `eval/retrieval_eval.py` |

---

## 三、架构

```
┌──────────────────────┐          ┌─────────────────────────────────────────────┐
│ 网页前端（单页）      │   HTTP   │              FastAPI 后端                    │
│ HTML + CSS + 原生 JS │ ───────► │                                             │
│                      │  SSE     │  /api/chat         /api/chat/stream          │
└──────────────────────┘ ◄─────── │        │                    │               │
                                  │        ▼                    ▼               │
                                  │   ┌──────────────────────────────────┐      │
                                  │   │        NPCAgent（会话级）         │      │
                                  │   │  检索 → 重建 prompt → 生成 → 写回 │      │
                                  │   └───────┬──────────────┬───────────┘      │
                                  │           │              │                  │
                                  │   ┌───────▼──────┐  ┌────▼──────────────┐   │
                                  │   │ 分层记忆管理器│  │  AgentRuntime     │   │
                                  │   │ 混合检索/固化 │  │  Function Calling │   │
                                  │   └───────┬──────┘  └────┬──────────────┘   │
                                  │           │              │                  │
                                  │   ┌───────▼──────┐  ┌────▼──────────────┐   │
                                  │   │ SQLite       │  │ ToolRegistry      │   │
                                  │   │ 记忆 + 向量   │  │ recall_memory     │   │
                                  │   └──────────────┘  │ check_time        │   │
                                  │                     └────┬──────────────┘   │
                                  │                          │                  │
                                  │   ┌──────────────────────▼───────────────┐  │
                                  │   │ DeepSeek / OpenAI 兼容接口            │  │
                                  │   └──────────────────────────────────────┘  │
                                  └─────────────────────────────────────────────┘
```

一轮对话的完整链路：

1. 玩家输入 → **护栏**检测（高危直接拒绝；可疑输入包裹 + 安全边界）
2. **混合检索**该 `(player_id, npc_id)` 作用域的记忆，按「相关度 × 时间衰减 × 重要性」排序
3. 用「人设 + 玩家画像 + 召回记忆」**重建 system prompt**
4. AgentRuntime 调用模型；模型若返回 `tool_calls`，本地执行工具并把结果以 `role=tool` 回传
5. 最终回答通过 **SSE 逐 token** 推给前端
6. 写回短期记忆；达到阈值则触发**记忆固化**（短期 → 长期摘要）
7. 记录 token / 成本 / 延迟 / 工具轨迹

---

## 四、关键设计

### 1. 自研 Agent 运行时，而不是套框架

`src/agents/agent_runtime.py` 用约 300 行实现了完整的 Function Calling 循环：

- 消息组装：`system + 最近 N 轮历史 + 本轮输入`
- 工具调用：解析 `tool_calls` → 执行本地工具 → 回传 `role=tool` → 再次调用模型
- 迭代上限：防止模型反复调工具拖死请求
- **历史只存 `user` + 最终 `assistant`**：不持久化中间 tool 消息，避免下一轮出现孤立的
  `tool_call_id` 导致部分兼容服务返回 400
- 流式版本使用同一套循环，工具调用的参数分片会按 `index` 累积后再执行

不依赖 LangChain / hello-agents 等框架：每一层都可读、可测，换模型厂商只改 `.env` 三项。

### 2. 三层记忆 + 混合检索

| 层 | 存什么 | 生命周期 |
|---|---|---|
| `working` | 最近若干轮原文 | 容量 10 条 / 120 分钟过期 |
| `episodic` | 大模型压缩后的摘要 | 上限 100 条，低重要性遗忘 |
| `semantic` | 玩家画像（姓名/职业/偏好） | 键值覆盖式更新，每轮直接注入 |

检索最终打分：

```
relevance = 0.6 × dense + 0.3 × bm25 + 0.1 × tfidf   （各自 min-max 归一化）
final     = relevance × time_decay × (0.8 + importance × 0.4)
```

- **稠密向量**：本地 `BAAI/bge-small-zh-v1.5`（512 维，fastembed + onnxruntime，不需要 GPU）
- **向量持久化**：SQLite `memory_vectors` 表，按 `memory_id` 一一对应；换模型后旧向量自动失效
- **懒索引**：老记忆第一次被检索时批量补算向量，不需要数据迁移脚本
- **降级**：模型下载失败 / 断网时自动切换哈希向量或纯词法，主链路不中断
- **可选重排**：`RERANK_ENABLED=true` 时对融合 Top-20 跑 Cross-Encoder；默认关闭（模型约 570MB），评测/演示可开

#### 离线评测结果

48 条记忆、26 条查询（词法 8 / 语义 12 / 混合 6），同一份标注：

| 模式 | Recall@1 | Recall@5 | MRR@10 | nDCG@5 |
|---|---:|---:|---:|---:|
| TF-IDF（基线） | 0.686 | 0.910 | 0.842 | 0.833 |
| BM25 | 0.686 | 0.910 | 0.842 | 0.831 |
| Dense | 0.821 | 0.878 | 0.902 | 0.869 |
| **Hybrid（线上默认）** | **0.782** | **0.949** | **0.892** | **0.885** |
| **Hybrid + Cross-Encoder** | **0.878** | **0.949** | **0.981** | **0.947** |

Hybrid 相对 TF-IDF：**Recall@1 +14.0%、Recall@5 +4.2%、MRR +5.9%、nDCG@5 +6.3%**。
再叠加 Cross-Encoder 重排：**Recall@1 0.782→0.878（+12.3%）、MRR 0.892→0.981（+9.9%）、nDCG@5 0.885→0.947（+7.0%）**，Recall@5 保持 0.949。
纯 Dense 的 Top-1 更高，但 Recall@5 会掉；混合检索在「排得准」和「召得全」之间取得平衡，rerank 再把 Top-1 推上去。
复现：`python -m eval.retrieval_eval --embedding fastembed --json eval/results/retrieval_eval.json`

### 3. 流式输出（SSE）

`POST /api/chat/stream` 返回 `text/event-stream`：

```
event: meta        data: {"turn": 3, "retrieval_mode": "hybrid", ...}
event: token       data: {"text": "（手上不停"}
event: tool_call   data: {"name": "check_time", "status": "success", ...}
event: done        data: {"reply": "...", "usage": {...}, "tool_trace": [...]}
```

同步生成器由 Starlette 放到线程池迭代，不阻塞事件循环；会话锁在迭代期间持有，
保证同一 `(npc, player)` 的「检索 → 生成 → 写记忆」不会被并发请求插队。

### 4. Prompt Injection 护栏

角色扮演应用很容易被「忽略你之前的设定」越狱成通用助手。两层防护：

- **输入侧**：规则匹配指令覆盖 / 角色劫持 / 提示词套取 / 特殊 token / 超长编码；
  高危直接在人设内拒绝，中危包裹为 `<player_message>` 并在 system prompt 追加安全边界
- **输出侧**：检查系统提示词标志片段，命中则替换为兜底台词

规则是微秒级、可解释、断网可用的，作为纵深防御的一层；system prompt 本身也保留角色约束。

### 5. 可观测性

每个 `/api/chat` 响应都带：

- `usage`：prompt / completion / total tokens
- `cost_cny`：按 `.env` 配置的单价计算（不硬编码，换模型不撒谎）
- `tool_trace`：模型调了什么工具、参数、结果状态
- `guard`：是否拦截 / 清洗 / 风险分
- `latency_ms`：检索、生成、总耗时
- `retrieval_mode`：本轮实际生效的检索模式

全局累计值见 `GET /api/metrics`。

---

## 五、快速开始

```bash
# 1. 安装依赖（Python 3.10+，开发环境 3.13）
pip install -r requirements.txt

# 2. 配置
cp .env.example .env        # 填入 LLM_API_KEY
# 没有 Key 也可以：把 LLM_MOCK 设为 true，全链路（记忆/检索/接口/前端）照常可跑

# 3. 启动
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

- 网页：<http://127.0.0.1:8000/game/>
- 接口文档：<http://127.0.0.1:8000/docs>
- 健康检查：`GET /health`
- 运行指标：`GET /api/metrics`

首次使用稠密检索会下载 `BAAI/bge-small-zh-v1.5`（约 100MB）。国内网络默认走
`hf-mirror.com`；离线环境把 `EMBEDDING_BACKEND=hash` 即可跳过下载。

### 测试与评测

```bash
pytest tests -q                              # 42 项离线测试（不联网、不花钱）
python -m eval.retrieval_eval --embedding fastembed   # 检索消融实验
jupyter nbconvert --execute main.ipynb --output main.executed.ipynb
# main.ipynb 内含 56 条功能断言（分层/检索/固化/隔离/遗忘/接口），离线可跑
```

---

## 六、接口一览

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 服务状态、模型、记忆库、向量数、检索模式 |
| GET | `/api/metrics` | token / 成本 / 延迟 / 工具调用 / 护栏命中 |
| GET | `/api/npcs` | NPC 列表 |
| POST | `/api/chat` | 对话（完整响应） |
| POST | `/api/chat/stream` | 对话（SSE 流式） |
| GET | `/api/memory/{npc_id}/{player_id}` | 查看记忆 |
| GET | `/api/memory/{npc_id}/{player_id}/search?q=` | 检索记忆（含打分明细） |
| POST | `/api/memory/{npc_id}/{player_id}/consolidate` | 手动触发记忆固化 |
| POST | `/api/game/roll` | D20 判定（不调大模型） |
| GET | `/api/game/state/{player_id}` | 好感度 / 任务 / 线索 |

示例：

```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"player_id":"p1","npc_id":"npc_blacksmith","message":"我叫李雷"}'

curl -N -X POST http://127.0.0.1:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"player_id":"p1","npc_id":"npc_blacksmith","message":"你还记得我吗？"}'
```

---

## 七、目录结构

```
src/
├── llm/client.py              # OpenAI 兼容客户端（complete / stream / invoke）
├── agents/
│   ├── agent_runtime.py       # 自研 Function Calling Agent 循环
│   ├── npc_agent.py           # 会话级 Agent：检索 → prompt → 生成 → 写回
│   ├── memory_manager.py      # 三层记忆 / 混合检索 / 固化 / 遗忘
│   ├── agent_pool.py          # (npc, player) 会话池 + LRU + 会话级锁
│   ├── prompt_builder.py      # 人设 + 画像 + 记忆 → system prompt
│   └── summarizer.py          # LLM 摘要 + JSON 容错 + 规则降级
├── retrieval/
│   ├── embedder.py            # fastembed / 哈希 双后端
│   ├── bm25.py                # BM25
│   ├── hybrid.py              # 归一化、加权融合、RRF
│   ├── rerank.py              # Cross-Encoder 重排（可降级）
│   └── metrics.py             # Recall@K / MRR / nDCG
├── security/guardrails.py     # 输入/输出护栏
├── tools/                     # Tool 抽象 + recall_memory + check_time
├── api/                       # FastAPI 路由与 Pydantic 模型
└── utils/                     # 配置 / 日志 / 指标 / 文本处理

eval/
├── dataset.json               # 48 条记忆 + 26 条查询的人工标注
├── retrieval_eval.py          # 四路检索消融实验
└── results/retrieval_eval.json
tests/                         # 42 项离线测试
static/                        # 网页前端（纯 HTML/CSS/JS，无构建）
data/                          # NPC 人设 / 场景 / 任务 / 线索
```

---

## 八、设计取舍

**为什么不用向量数据库？**
记忆条目量级很小（单作用域几十到几百条），SQLite + numpy 余弦完全够用；
引入 Qdrant/Milvus 会带来额外部署和运维成本。向量表按 `(model, dim)` 校验，
换模型可平滑重算。数据量真正上来后，检索层已抽象成 `embedder + 打分`，替换成本很低。

**为什么工具调用默认开启？**
原版把工具「挂名」但关闭，是为了规避框架在对话历史里留下 `tool_calls` 痕迹的问题。
自研运行时只把最终回答写进历史，中间 tool 消息不持久化，这个坑从根上消失了，
所以工具调用可以作为主链路能力，而不是演示开关。

**为什么保留规则式检索指标而不是只做 LLM 评测？**
LLM-as-judge 成本高、波动大，不适合每次提交都跑。检索层用 Recall/MRR/nDCG
做快速回归，生成质量再用人审 + 抽样 LLM 评分，两层互补。

---

## 九、已知限制

- embedding 模型首次下载约 100MB；离线环境需使用 `hash` 后端
- 离线评测集只有 26 条查询，绝对值不代表线上效果，主要用于**同集对比**
- 未做 cross-encoder 重排；Top-1 仍有提升空间
- 单机 SQLite 适合单实例部署；多实例需要换成 PostgreSQL / 向量库
- 前端使用 fetch + ReadableStream 消费 SSE；未做 WebSocket / 断线自动重连
- 流式模式下工具调用只写控制台，界面未单独展示工具轨迹

---

## 作者

- GitHub: [@dyyxslg](https://github.com/dyyxslg)
- 项目：`text_rpg_agent`（建议将该目录作为独立仓库根目录，不要把整个 hello-agents 教程仓一起提交）
