# 迷雾小镇遗迹传闻 —— 基于大模型智能体的文字 RPG

> 让游戏里的 NPC 拥有长期记忆 —— 你说过的话，他真的会记得。
>
> 浏览器打开就能玩：D20 骰子判定、好感度、任务与线索，
> 全部跑在一个**真实大模型后端**上。

---

## 📝 项目简介

### 解决什么问题

传统 RPG 游戏里的 NPC 只有几套固定台词：第一次见面说「你好，旅行者」，
第十次见面还是说「你好，旅行者」。玩家和 NPC 之间不可能建立任何连贯的关系。

大模型让 NPC 能"说人话"了，但**默认的大模型是没有记忆的**：
它只在单次请求的上下文里有信息，对话一关，你说过的名字、托付过的事、许下的承诺，
全部归零。玩家会立刻感到"它只是在演戏，并没有在听我说话"。

本项目要解决的就是这个问题：**给 NPC 装上长期记忆，并保证它在长期记忆的支撑下
依然稳定地扮演自己的角色。**

### 系统做什么

```
┌──────────────────┐          ┌────────────────────────────────────────┐
│  网页前端（单页） │  HTTP    │           Python 后端 (FastAPI)        │
│  浏览器直接打开   │ ───────► │                                        │
│                  │          │  ┌──────────┐      ┌───────────────┐   │
│ · 场景背景层     │ NPC 回复 │  │ 会话池   │ ───► │  NPC 智能体   │   │
│ · NPC 立绘层     │ ◄─────── │  │(npc,player)     │ 人设+提示词   │   │
│ · 悬浮 HUD 面板  │  骰子结果│  └──────────┘      └───────┬───────┘   │
│ · 装饰特效层     │          │                            │           │
└──────────────────┘          │                   ┌────────▼────────┐  │
                              │                   │  分层记忆管理器 │  │
        ┌──────────────┐      │                   │ 短期/长期/画像  │  │
        │ 玩法模块     │◄─────│                   └────────┬────────┘  │
        │ 骰子/好感度  │      │                            │           │
        │ 任务/线索    │      │                   ┌────────▼────────┐  │
        └──────┬───────┘      │                   │  SQLite 记忆库  │  │
               │              │                   │ (player, npc)   │  │
               └──────────────┼───────────────────┴─────────────────┘  │
                              │                            │           │
                              │                   ┌────────▼────────┐  │
                              │                   │  大模型 DeepSeek│  │
                              │                   └─────────────────┘  │
                              └────────────────────────────────────────┘
```

一次行动的完整数据流：

1. 玩家在网页里输入一句话 → 网页按关键词判定行动类型（打探情报 / 说服 / 侦查 / 交易）
2. 需要判定时先 `POST /api/game/roll` 掷 D20（**这一步很快，不调大模型**），
   前端据此播放骰子弹转动画并展示判定等级
3. 网页把「行动 + 判定结果」组织成一句自然语言 → HTTP POST `/api/chat`，
   带上 `player_id` + `npc_id` + `message`
4. 后端从会话池取出该 (NPC, 玩家) 专属的智能体
5. **按本轮输入检索记忆**（短期原文 + 长期摘要），打分排序后取最相关的几条
6. **重建 system prompt**：NPC 人设 + 当前场景 + 玩家画像 + 召回的往事
7. 调用大模型生成回复
8. 回复返回网页显示，同时把这一轮对话**写入短期记忆**
9. 每到一定轮次，**把旧的短期记忆压缩成长期摘要**（记忆固化），并抽取玩家画像
10. 网页刷新 `GET /api/game/state/{player_id}` → 好感度条、任务、线索随之更新
11. 下次对话，第 5 步就能把这些记忆捞回来 —— NPC 于是"记得"

### 适用场景

RPG / AVG / 文字冒险游戏中的剧情 NPC、虚拟主播、陪伴型对话智能体，
以及任何需要「跨会话保持对话者信息」的 LLM 应用。

---

## ✨ 核心功能

- [x] **多轮对话记忆**：玩家说过的名字、偏好、约定，跨轮次、跨会话都能回忆起来 —— `src/agents/memory_manager.py`
- [x] **人设可配置**：姓名、性格、背景、说话风格、台词范例、禁用词全部写在 JSON 里，改文件即换角色，**不用动代码** —— `data/character.json`
- [x] **REST 通信后端**：FastAPI 提供 REST 接口，CORS 已放开，浏览器 / curl 都能直接调用 —— `src/api/`
- [x] **记忆摘要存储**：每 N 轮把零散对话交付大模型压缩成结构化摘要，写入长期记忆，防止上下文无限膨胀 —— `MemoryManager.consolidate()`
- [x] **网页前端直接开玩**：单页 HTML+CSS+JS，浏览器打开即玩，**无构建步骤、无 npm、无框架** —— `static/`
- [x] **D20 骰子判定**：玩家输入的行动会被识别为技能检定，掷 D20 对抗 DC，五档判定结果 —— `src/game/dice.py`
- [x] **好感度系统**：判定结果增减好感度，**并且真的会改变 NPC 的说话语气** —— `src/game/affinity.py`
- [x] **任务与线索**：数据驱动的解锁条件（`quests.json` / `clues.json`），进度按条件惰性求值 —— `src/game/quests.py`
- [x] **记忆隔离**：换个玩家、或者换个 NPC，看到的都是完全独立的记忆 —— `(player_id, npc_id)` 双维度
- [x] **模拟模式**：没有 API Key 也能跑通全链路，答辩现场断网可用 —— `src/agents/mock_llm.py`

---

## 🎮 玩法：迷雾小镇

### 世界与人物

剧本叫「迷雾小镇遗迹传闻」：小镇北门外立着一道塌了一半的拱门，
两年里进去过的人一个都没回来。镇上的人要么不说，要么说不知道 ——
你得自己把这块拼图拼起来。

六个场景，六位 NPC，每人一个独立人设与独立的好感度（记忆互相隔离）：

| 场景 | NPC | 身份 | `npc_id` |
|---|---|---|---|
| 醉月酒馆 | **艾琳** | 酒馆老板娘 | `npc_tavern` |
| 老张铁匠铺 | **老张** | 铁匠 | `npc_blacksmith` |
| 学者书房 | **塞拉** | 游方学者 | `npc_scholar` |
| 小镇广场 | **莉莉** | 流浪盗贼（也会出现在酒馆门口） | `npc_thief` |
| 小镇门口 | **马克斯** | 守卫队长 | `npc_guard` |
| 遗迹入口 | **神秘老人** | 遗迹看门人 | `npc_elder` |

### 一次行动是怎么走的

**① 识别行动类型。** 玩家用自然语言说话，后端按关键词把它归到四种技能之一
（顺序有意义：先匹配更具体的词，避免「说服他让我搜一下」被判成侦查）：

| 行动类型 | 快捷按钮 | 触发词举例 | 基础难度 DC |
|---|---|---|---|
| `inquire` | 打探情报 | 打探、打听、消息、传闻、风声 | **12** |
| `persuade` | 说服 | 说服、劝、请求、交涉、谈判 | **14** |
| `investigate` | 侦查 | 侦查、搜查、观察、寻找、翻找 | **13** |
| `trade` | 交易 | 买、卖、价钱、多少钱、谈价 | **12** |

「离开」不触发判定，直接回到小镇地图。

**② 掷 D20。** 1 颗 20 面骰 + 修正值，与 DC 比大小，落在五档之一：

| 条件 | 档位 | 中文 |
|---|---|---|
| 骰出 20，或合计 ≥ DC+10 | `critical_success` | 极致大成功 |
| 合计 ≥ DC+5 | `great_success` | 优秀成功 |
| 合计 ≥ DC | `success` | 普通成功 |
| 合计 ≥ DC−4 | `fail` | 失败 |
| 骰出 1，或其余 | `critical_fail` | 大失败 |

**修正值里有一项是好感度修正** —— 好感度 ≥61 时 +2（NPC 愿意配合），
≤30 时 −2（NPC 不配合）。也就是说**关系好坏真的会改变判定难度**，
而不只是个好看的进度条。

**③ 好感度随之增减。** 档位映射到增减值，夹紧在 0–100：

| 判定档位 | 好感度 |
|---|---|
| 极致大成功 | **+8** |
| 优秀成功 | **+5** |
| 普通成功 | **+3** |
| 失败 | **−1** |
| 大失败 | **−2** |

正负仍然不对称（成功 +3~+8、失败 −1~−2），保留「经营关系不容易、
破坏却很快」的手感，但**扣分刻意压得很轻** —— 这组数字是实测调出来的：

> **踩过的坑**：最初失败 −2、大失败 −5 时，四种行动的**好感度期望变化全是负的**
> （打探 −0.25 / 说服 −1.24 / 侦查 −0.74 / 交易 −0.24 每次）。
> 原因是「大失败」的判定区间本来就宽（合计 < DC−4 或骰出 1，
> DC 12 时相当于 D20 掷出 1~7，占 **35%**），再配上 −5 的重罚，
> 玩家从初始 50 分正常游玩只会一路滑到冷淡档（0–30）。
> 而线索与任务里多处门槛要求 **≥61**，结果是「友好档」永远到不了 ——
> 本该展示"好感度改变 NPC 语气"的功能，实战里只会展示出冷淡那一档。
>
> 改成 −1 / −2 后期望变化回到 **+1.00 / +0.31 / +0.63 / +1.00**，
> 关系能随游玩缓慢积累（模拟 30 次互动可从中立 50 走到友好 90 上下），
> 不对称感也还在。

好感度分三档，前端按档位着色（新玩家与任何 NPC 的初始好感度是 **50**）：

| 区间 | 档位 | 颜色 |
|---|---|---|
| 0–30 | 冷淡（提防） | 红 |
| 31–60 | 中立（观望） | 黄 |
| 61–100 | 友好（信任） | 古铜金 |

**④ ⭐ 好感度真的会改变 NPC 的说话语气。**

这一条是整个玩法设计的核心，实现方式值得单独说：

> 好感度档位变化时，后端把一句**写给模型看的态度描述**写进记忆系统的
> **「玩家画像」层**（键名 `你与玩家的关系`），例如：
>
> - 低档 → 「冷淡（提防）——你对这个人有戒心，回答简短、话里带刺，不肯多说，也不会主动帮忙。」
> - 高档 → 「友好（信任）——你把这个人当成自己人，语气热络，愿意主动多说两句，也能透露要紧的事。」
>
> 而**玩家画像每轮都会被注入 system prompt 的【玩家画像】段**，
> 于是 NPC 的语气自然就跟着变了。

这么做的关键好处是：**`prompt_builder.py` 与 `npc_agent.py` 一行都不用改。**
「关系状态」本来就是一个可以放进画像层的事实，复用它既保住了
「不修改既有业务逻辑、不改记忆库结构」的约束，
又在论文里多了一个设计点 —— **画像层承载的不只是静态事实，还包括动态的关系状态**。

并且只在**档位真的跨越时**才写盘，不是每轮都写，避免无谓的写放大。

### 任务与线索

一条主线 + 两条支线：

| 任务 | 类型 | 内容 |
|---|---|---|
| **遗迹传闻的真相** | 主线 | 向艾琳打探传闻 → 从马克斯处问出失踪者名册 → 让塞拉解读石柱刻痕 → 说服马克斯放行 → 带着关键线索去见拱门外的老人 |
| **莉莉的退路** | 支线 | 广场那口干石井下面藏着什么 |
| **艾琳的商队旧事** | 支线 | 酒馆老板娘不愿提起的那趟商队 |

六条线索（`clue_rumor` 北门的传闻、`clue_roster` 失踪者名册、
`clue_rubbing` 石柱拓片、`clue_star` 星图刻痕、`clue_tunnel` 密道、`clue_ember` 余烬），
集齐三块**关键线索**（`clue_roster` / `clue_star` / `clue_tunnel`）才会触发结局。

**解锁条件是数据驱动的**，写在 `quests.json` / `clues.json` 里，
支持 `any` / `all` / `not` 三种组合，叶子条件四种：

```jsonc
{"any": [
  {"type": "dice", "action_type": "investigate", "min_outcome": "success", "npc_id": "npc_scholar"},
  {"type": "affinity", "npc_id": "npc_scholar", "min": 61}
]}
```

> ⚠️ **写好感度条件时有个坑**（加载时会自动检查并对可疑写法打 warning）：
> 初始好感度就是 50，所以 `min` 只要 ≤50 就等于「没有门槛」，
> 玩家一开局就会莫名其妙地解锁线索。要真正卡住，`min` 应当写 **61**。

**任务进度不单独存表** —— 渲染任务面板时逐个求值目标条件，满足即视为完成。
这样「做过的事」只有一份真相源（好感度 / 骰子记录 / 线索状态），
任务面板只是它的一个视图，**不会出现「任务说完成了但线索还没拿到」这种自相矛盾**。

---

## 🧠 记忆系统设计（本项目的核心）

这是论文的主要工作量所在，也是答辩时最值得展开的部分。

### 三层记忆结构

| 层次 | 类型标识 | 存什么 | 生命周期 | 对应人的记忆 |
|---|---|---|---|---|
| **短期工作记忆** | `working` | 最近若干轮对话的**原文** | 容量 10 条 / 120 分钟过期，超限淘汰 | 刚才聊了什么 |
| **长期情景记忆** | `episodic` | 大模型**摘要**压缩后的重要事件 | 上限 100 条，重要性低于阈值会被遗忘 | "去年见过一个游侠" |
| **玩家画像** | `semantic` | 从对话中抽取的**事实**（姓名/职业/偏好） | 键值覆盖式更新 | "李雷是个游侠" |

三层各司其职：短期层保证**当前对话连贯**，长期层保证**跨会话不忘**，
画像层提供**稳定的结构化事实**（不依赖检索，每轮都直接注入提示词）。

### 检索打分公式

沿用《Hello-Agents》第 8 章给出的设计口径：

```
base_relevance = 词法相似度 × 0.7 + 关键词覆盖率 × 0.3
final_score    = base_relevance × 时间衰减 × (0.8 + 重要性 × 0.4)
```

- **词法相似度**：TF-IDF 向量余弦相似度。文档频率 `idf = ln((1+N)/(1+df)) + 1`，
  词频做次线性压缩 `tf = 1 + ln(count)`，避免长记忆仅因字数多而占优。
- **关键词覆盖率**：查询词项在记忆中被命中的比例，带 IDF 加权 —— 弥补余弦相似度
  对短文本不敏感的问题。
- **时间衰减**：`time_decay = max(0.1, decay_factor ^ (记忆年龄小时数 / 6.0))`。
  第 8 章给出了这个函数名但未给公式，本项目采用**半衰期式幂衰减**（半衰期 6 小时），
  下限 0.1 保证再久远的记忆也不会被完全抹掉。
- **重要性权重**：区间 `[0.8, 1.2]`。重要性由规则自动评估（提到姓名、承诺、
  重要物品时偏高，寒暄客套偏低），**不额外消耗一次大模型调用**。
- **相关性兜底**：如果所有记忆的词面相关度都是 0（例如玩家问「我刚才说
  什么了」而记忆里恰好没有可匹配的词），则退回最近的几条短期记忆，
  保证对话不会因为措辞差异而断片。

**零依赖中文分词**：正则切出英文/数字词 + 中文二元组（bigram）+ 中文单字，
再减去一个极小的停用词表。**没有引入 jieba，也没有引入任何向量库或 embedding 模型** ——
整个检索链路只用 Python 标准库。

### 记忆固化（`consolidate()`）

这就是需求里说的「对对话内容做摘要存储」：

```
取该作用域的全部短期记忆（时间升序）
   ↓
保留最近 4 条不动 ←── 保证当前对话的连贯性不受影响
   ↓
其余交给摘要器 → 大模型压缩成结构化 JSON：{摘要要点, 重要性, 玩家画像事实}
   ↓（大模型失败时自动降级为规则摘要：拼接 + 截断）
写入 episodic 层 + 更新玩家画像
   ↓
删除已被压缩的短期记忆，记录固化轮次（落库，重启不丢）
```

触发条件有两个，满足任一即触发：**距上次固化又过了 N 轮**（默认 5），
或者**短期记忆条数超过容量上限**（不固化就会被容量淘汰丢掉）。

### 遗忘机制

长期记忆不能无限膨胀，提供三种策略（第 8 章只给了语义描述，这里给出具体实现）：

- `importance_based` —— 删除重要性低于阈值的记忆
- `time_based` —— 删除超过 `max_age_days` 天的记忆
- `capacity_based` —— 超出上限时，删除「重要性 × 时间衰减」得分最低的

### 持久化与并发

- **SQLite 单文件**（标准库 `sqlite3`），默认 `data/memory/npc_memory.db`
- 表结构以 `(player_id, npc_id)` 建索引，**隔离在 SQL 层面完成**，
  不存在"先查全部再过滤"的泄漏风险
- 开启 `WAL` 日志模式 + `synchronous=NORMAL` + 全局 `RLock`，
  保证 FastAPI 线程池并发写安全
- 记忆、玩家画像、轮次计数**全部落库**，服务重启后继续累加

---

## 🛠️ 技术栈

| 层 | 技术 | 说明 |
|---|---|---|
| 智能体框架 | **hello-agents 1.0.0** | 复用其 `SimpleAgent` / `Config` / `Tool` 体系，未从零重写 Agent |
| 大模型 | **DeepSeek**（`deepseek-chat`） | 走 OpenAI 兼容接口；换服务商只需改 `.env` 里三行 |
| 后端 | **FastAPI** + Uvicorn | REST 接口、CORS、lifespan 生命周期、Pydantic 校验、自动 OpenAPI 文档 |
| 记忆存储 | **SQLite**（Python 标准库） | 零额外依赖 |
| 检索 | **自研 TF-IDF + 关键词加权** | 零额外依赖，不引入向量库 |
| 玩法状态 | **独立 SQLite 库** | `data/game/game_state.db`，与记忆库分开，互不影响 |
| 前端 | **原生 HTML + CSS + JavaScript** | 单页应用，零依赖零构建；画面全部用 CSS 绘制 |
| 调试 | **Jupyter Notebook** | 单元测试 + 演示，脱离网页前端 |

### 智能体范式

| 阶段 | 范式 | 是否默认启用 | 说明 |
|---|---|---|---|
| 对话生成 | **记忆增强生成**（Memory-Augmented Generation） | ✅ 是 | 每轮固定四步：检索记忆 → 取玩家画像 → 重建 system prompt → 生成回复。**不是 ReAct 循环**——没有「思考→行动→观察」的多轮自我往复 |
| 记忆固化 | **反思 / 摘要**（Reflection & Summarization） | ✅ 是 | 每 N 轮（默认 5，见 `CONSOLIDATE_EVERY_N_TURNS`）把零散短期记忆交给大模型，压缩成结构化长期摘要，并顺带抽取玩家画像 |
| 按需检索 | **ReAct 式工具调用** | ❌ 否，需显式开启 | 给 NPC 挂一个 `MemorySearchTool`，让它在大模型判断需要时**自己组织查询词**去翻记忆，用来回答「你记得我上周说过什么吗」这类元问题 |

**三点必须说清楚，避免论文里写错：**

1. **主干不是 ReAct。** `ENABLE_TOOL_CALLING` 默认 `false`，`/health` 也如实回报
   `"tool_calling": false` —— 答辩时如果被问「你用的是 ReAct 吗」，正确答案是
   「主干是记忆增强生成，ReAct 是可选的增强分支，默认关闭」。
2. **为什么默认关闭工具调用。** 工具调用会在对话历史里留下 `tool_calls` 痕迹，
   与本项目「每轮重建 system prompt」的机制相互干扰；且每轮多一次模型往返，延迟上升。
   代码里这条决策有注释，见 `src/agents/npc_agent.py` 的 `enable_tool_calling`。
3. **工具实例不能共享。** `MemorySearchTool` 持有 `(npc_id, player_id)`，
   所以每个会话必须新建一个工具实例 + 一个 `ToolRegistry`，
   否则玩家 A 的工具会去检索玩家 B 的记忆，直接破坏记忆隔离。

**依赖极简**是这个项目一个刻意的取舍：`requirements.txt` 里没有向量数据库、
没有 embedding 模型、没有分词库；前端也没有 npm / 打包工具。
见下文「已知限制与设计偏离」。

---

## 📁 目录结构

```
dyyxslg-rpg-npc-agent/
├── README.md                    # 本文件
├── requirements.txt             # Python 依赖
├── main.ipynb                   # ⭐ 单元测试 + 演示（脱离网页前端调试用）
├── .env.example                 # 环境变量样例（复制为 .env 后填 Key）
├── .gitignore
│
├── data/
│   ├── character.json           # ⭐ NPC 人设配置（6 个 NPC，改这个文件就能换角色性格）
│   ├── scenes.json              # ⭐ 6 个场景：名称/描述/氛围装饰/背景图槽位
│   ├── quests.json              #   主线 + 支线任务及其目标
│   ├── clues.json               #   线索及其解锁条件
│   ├── test_cases.json          #   多轮对话测试样例（含记忆断言，供 Notebook 自动跑）
│   ├── memory/                  #   运行时生成：SQLite 记忆库（已 gitignore）
│   └── game/                    #   运行时生成：玩法状态库（好感度/任务/线索，已 gitignore）
│
├── static/                      # ⭐ 网页前端（单页，无构建步骤）
│   ├── index.html               #   唯一入口，四层画面结构都在这里
│   ├── css/
│   │   ├── theme.css            #   调色板（深黑/旧纸米黄/古铜金/墨绿）、皮革/金属/封蜡材质、按钮、四套字体栈
│   │   ├── layout.css           #   四层画面布局 + 舞台窗口 + HUD 面板定位 + 整屏暗角
│   │   ├── scenes.css           #   6 个场景的背景（全部用 CSS 绘制）+ 环境特效
│   │   ├── actors.css           #   6 个人物的逆光剪影（全部用 CSS 绘制，含骨架与道具）
│   │   ├── panels.css           #   人物名册 / 台词纸带 / 古书两页 / 行动台 / 手绘地图
│   │   ├── dice.css             #   D20 骰子弹转动画与判定等级展示
│   │   └── intro.css            #   开局新手引导弹窗（羊皮纸序章 + 玩法指南）
│   ├── js/
│   │   ├── config.js            #   后端地址与常量
│   │   ├── api.js               #   接口封装
│   │   ├── state.js             #   前端状态机（idle/rolling/awaiting/error）
│   │   ├── scenes.js            #   场景与 NPC 立绘的渲染
│   │   ├── dice.js              #   骰子动画
│   │   ├── ui.js                #   面板、提示条、飘字等 UI 组件
│   │   ├── game.js              #   主循环：串联上面所有模块
│   │   └── intro.js             #   开局新手引导：首次进入自动弹，点【开始冒险】关闭
│   └── assets/
│       ├── README.md            # ⭐ 素材槽位清单（文件名 + 建议尺寸）—— 换素材看这个
│       ├── scenes/              #   6 张背景图槽位（现在为空，全靠 CSS 画）
│       └── portraits/           #   6 张立绘槽位（现在为空，全靠 CSS 画）
│
> **开局新手引导弹窗**（`css/intro.css` + `js/intro.js` + `index.html` 里的 `#intro-overlay`）
> 是**纯新增**的一块：玩家第一次进入 `/game/` 时自动弹出，读完点【开始冒险】关闭。
> 看过一次就不再打扰（标记写在 localStorage 的 `mistside.intro.seen`）。
> **答辩演示时想让它重新弹出来**，二选一：
> ① 加一个参数——`http://127.0.0.1:8000/game/?intro=1`（推荐，不动任何数据）；
> ② 控制台执行 `localStorage.removeItem('mistside.intro.seen')` 后刷新。

├── outputs/
│   ├── screenshots/             # 截图、实验结果（写论文用）
│   └── tool-output/             # 框架工具输出目录（运行时生成）
│
└── src/
    ├── agents/                  # ⭐ 智能体核心
    │   ├── memory_manager.py    #   分层记忆管理器（毕设核心，含记忆检索/固化/遗忘）
    │   ├── npc_agent.py         #   单个 (NPC × 玩家) 会话的对话智能体
    │   ├── agent_pool.py        #   (npc_id, player_id) 会话池 + LRU 淘汰
    │   ├── prompt_builder.py    #   人设 + 记忆 + 画像 → system prompt
    │   ├── summarizer.py        #   调用大模型生成记忆摘要
    │   └── mock_llm.py          #   本地模拟模型（无 Key 也能跑通全链路）
    │
    ├── game/                    # ◀ 新增：玩法模块（全部是新文件，不改动既有业务逻辑）
    │   ├── game_store.py        #   独立 SQLite：好感度/线索/骰子日志
    │   ├── dice.py              #   D20 判定引擎（可注入 RNG，判定可复现）
    │   ├── affinity.py          #   好感度档位与增减，并镜像进玩家画像层
    │   ├── conditions.py        #   解锁条件求值（供任务与线索共用）
    │   ├── quests.py            #   任务与线索的解锁判定
    │   ├── scenes.py            #   场景 + NPC 归属
    │   └── schemas.py           #   玩法接口的 Pydantic 模型
    │
    ├── api/                     # FastAPI 服务
    │   ├── main.py              #   服务入口 + CORS + lifespan + 静态站挂载
    │   ├── schemas.py           #   Pydantic 请求/响应模型
    │   ├── deps.py              #   全局单例（双重检查锁）
    │   └── routes/              #   health / npc / chat / memory / game 五组路由
    │
    ├── tools/                   # 自定义工具
    │   ├── memory_search_tool.py#   让 NPC 主动检索自己的记忆
    │   └── time_tool.py         #   游戏内时间查询
    │
    └── utils/                   # 通用函数、日志
        ├── config.py            #   .env 加载 + Settings
        ├── logger.py            #   对话日志（含 Windows 控制台 UTF-8 修复）
        ├── character_store.py   #   人设加载与缓存
        └── text_utils.py        #   中英文分词 / TF-IDF（零依赖）
```

---

## 🚀 快速开始

### 环境要求

- **Python 3.10+**（开发环境为 3.13）
- **一个现代浏览器**（Chrome / Edge / Firefox 均可 —— 前端是纯 HTML+CSS+JS，不需要任何额外环境）
- 一个 DeepSeek API Key（可选，没有也能用模拟模式跑通全链路）

### 1. 安装依赖

```bash
cd dyyxslg-rpg-npc-agent

# 建议使用虚拟环境
python -m venv venv

# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

> ⚠️ **国内镜像的坑：清华源装不上 `hello-agents`，请务必看这条**
>
> 国内网络慢时，很多人会顺手加清华镜像：
> `pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`
>
> **这条命令在本项目上一定会失败**，报错形如：
> ```
> ERROR: Could not find a version that satisfies the requirement hello-agents>=1.0.0 (from versions: none)
> ERROR: No matching distribution found for hello-agents>=1.0.0
> ```
>
> 原因是 `hello-agents` 这个包清华镜像没有收录（`from versions: none` 就是"这个源里
> 一个版本都查不到"的意思），**不是你的环境有问题，也不是包名写错了**。
>
> 各镜像实测结果（2026-10 实测）：
>
> | 源 | `hello-agents` | 结果 |
> |---|---|---|
> | 官方 PyPI `https://pypi.org/simple` | ✅ 有 1.0.0 | 依赖解析全部通过 |
> | **阿里云 `https://mirrors.aliyun.com/pypi/simple`** | ✅ 有 1.0.0 | 依赖解析全部通过，**国内推荐用这个** |
> | 清华 `https://pypi.tuna.tsinghua.edu.cn/simple` | ❌ 没有 | `from versions: none` |
> | 中科大 `https://mirrors.ustc.edu.cn/pypi/simple` | ⚠️ 有索引但下载 403 | 装不上 |
>
> **所以国内用户请用阿里云源**（既有加速、又收录了 `hello-agents`）：
>
> ```bash
> pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple
> ```
>
> 如果一定要用清华源加速，就必须让官方源兜底 —— 镜像里有的包走镜像（快），
> 镜像里没有的（`hello-agents`）自动去官方源拿：
>
> ```bash
> pip install -r requirements.txt \
>   -i https://pypi.tuna.tsinghua.edu.cn/simple \
>   --extra-index-url https://pypi.org/simple
> ```
>
> 装完确认一下（应输出 `1.0.0`）：
> `python -c "import hello_agents; print(hello_agents.__version__)"`
>
> **如果报的是 `nbconvert` / `nbclient` 的依赖冲突**（而不是上面那个"找不到 hello-agents"），
> 那通常不是源的问题，而是**当前虚拟环境里已经装了旧版的 Jupyter 相关包**，
> pip 的解析器被这些已装的旧包卡住了。两个办法：
>
> ```bash
> # 办法 A：允许 pip 升级这些旧包
> pip install -r requirements.txt --upgrade -i https://mirrors.aliyun.com/pypi/simple
>
> # 办法 B（更干净）：删掉 venv 重建一个空环境再装
> #   Windows:  rmdir /s /q venv   然后 python -m venv venv 重新激活
> ```

### 2. 配置 API Key

```bash
# Windows CMD
copy .env.example .env
# Linux / macOS
cp .env.example .env
```

打开 `.env`，把这一行换成你自己的 Key：

```ini
LLM_API_KEY=sk-你的DeepSeek密钥
```

> **暂时没有 Key 也没关系。** 系统在检测不到有效 Key 时会**自动降级为本地模拟模型**
> （`MockLLM`），此时记忆的写入、检索、打分、固化、落库全部照常运行，
> 接口和网页前端也完全可用，只有"生成那句回复文字"换成本地规则实现。
> 启动日志里会有明确提示。想要真实效果时补上 Key 重启即可。
>
> 也可以主动在 `.env` 里设置 `LLM_MOCK=true` 强制使用模拟模式
> （适合断网演示、或者 API 额度用完时兜底）。

### 3. 运行方式一：Jupyter Notebook（推荐先跑这个）

```bash
jupyter lab
# 打开 main.ipynb → Run → Restart Kernel and Run All Cells
```

这个 Notebook 会**不依赖任何服务**地验证全部能力，并逐条打印结果。
预期看到结尾的 `断言汇总：55 / 55 通过`。

### 4. 运行方式二：启动后端服务

```bash
# 在项目根目录执行（注意是 src.api.main:app）
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

启动后：

- 接口文档（可直接点着测）：<http://127.0.0.1:8000/docs>
- 健康检查：<http://127.0.0.1:8000/health>

### 5. 运行方式三：网页前端（打开就能玩）

后端起来之后，**用浏览器打开**：

```
http://127.0.0.1:8000/game/
```

就这一个地址，不需要装任何东西、不需要构建、不需要 npm。

> **为什么是 `/game/` 而不是双击 `static/index.html`？**
>
> 两种都能打开画面，但直接双击文件时页面是 `file://` 协议，
> 浏览器会因为跨源限制而拒绝向 `http://127.0.0.1:8000` 发请求，
> 表现为"画面正常但一说话就报错"。
> 走 `/game/` 时页面和接口**同源**，完全绕开这个问题 —— 这也是后端
> 把 `static/` 挂载到 `/game` 的原因。

打开后你会看到：

- 画面是**分层**的：中央一个木框舞台窗口（场景布景 + 人物剪影）→ 悬浮的皮革与古书面板 → 脚灯/浮尘/雾
- 顶部挂着**木牌**写场景名与题记；左栏上半是**人物名册**（铜徽章 + 信任刻度）、下半是**玩家落款**（含地图/重置）；
  右侧是一册**古书**，第一页是当前任务、第二页是线索收集；中下是一条**台词纸带**；最底下是**金属行动台**
- 在行动台的输入行里用**自然语言**描述你的行动（例如「我压低声音，问艾琳最近有什么怪事」），
  或者直接点五个**圆形符文徽章**（打探情报 / 说服 / 侦查 / 交易 / 离开）
- **点舞台上的人物剪影**也能切换当前对话对象

### 6. 换成你自己的美术素材（可选）

> **当前项目里一张图片都没有，画面是完整的。**
> 6 张场景背景 + 6 个人物剪影**全部用 CSS 画出来**
> （`static/css/scenes.css` 与 `static/css/actors.css`），
> 所以不依赖任何美术资源就能运行。

素材槽位已经预留好了，替换**不需要改任何代码**：把图片按约定的文件名丢进对应目录，
刷新页面即自动生效，CSS 版本会自动让位。

| 放到哪 | 文件名规则 | 张数 | 建议尺寸 |
|---|---|---|---|
| `static/assets/scenes/` | `<scene_id>.png`，如 `tavern.png` | 6 | 1920×1080 |
| `static/assets/portraits/` | `<npc_id>.png`，如 `npc_tavern.png` | 6 | 800×1090（**全身/大半身、背景透明、脚贴图下沿**） |

**完整的文件名对照表、取景建议、以及"换了之后觉得不对"的排查方法，
见 [`static/assets/README.md`](static/assets/README.md)。**

> 任何一张图加载失败都会自动回退到 CSS 画的版本，**页面不会因此坏掉** ——
> 所以可以一张一张慢慢换，不用一次凑齐。

---

## 📖 使用示例

### 接口一览

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/health` | 健康检查（模型、**大模型是否真的可用**、记忆库、NPC 数量、会话数） |
| GET | `/api/npcs` | NPC 列表（供前端渲染立绘选择） |
| GET | `/api/npcs/{npc_id}` | NPC 详情（完整人设，便于论文截图） |
| POST | `/api/chat` | **对话主接口** |
| GET | `/api/memory/{npc_id}/{player_id}` | 查看该玩家与该 NPC 的记忆 |
| GET | `/api/memory/{npc_id}/{player_id}/search?q=关键词` | 按关键词检索记忆（演示检索效果） |
| POST | `/api/memory/{npc_id}/{player_id}/consolidate` | **手动触发记忆固化**（现场演示短期→长期） |
| DELETE | `/api/memory/{npc_id}/{player_id}` | 清空记忆（测试 / 演示用） |
| GET | `/api/memory/stats` | 记忆系统全局统计 |
| POST | `/api/game/roll` | **掷骰判定**（不调大模型，很快；前端据此播骰子动画） |
| GET | `/api/game/state/{player_id}` | 好感度 + 任务 + 线索 + 场景解锁（顺带惰性求值解锁） |
| GET | `/api/game/scenes` | 6 个场景及各自的 NPC |
| POST | `/api/game/reset/{player_id}` | 重置玩法状态（**只清玩法，不碰记忆库**） |

> 对话仍然走 `/api/chat`，字段 `player_id` / `npc_id` / `message` 保持不变。
> 掷骰结束后前端把「行动 + 判定结果」组织成一句自然语言再发给 `/api/chat`，例如
> `我试图说服守卫队长放行（D20 判定 17+2=19 对抗 DC14 → 优秀成功）` ——
> 于是**骰子事件也自然沉淀进了记忆**，下次 NPC 还能主动提起。

### 示例 1：验证 NPC 真的记住了（curl）

```bash
# 第 1 轮：告诉 NPC 你的名字
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"player_id":"p1","npc_id":"npc_blacksmith","message":"老张，我叫李雷，记住了"}'

# 第 2 轮：问它你叫什么  →  应当答出「李雷」
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"player_id":"p1","npc_id":"npc_blacksmith","message":"我叫什么名字？"}'

# 看看记忆库里落了什么
curl http://127.0.0.1:8000/api/memory/npc_blacksmith/p1
```

> ⚠️ **Windows / Git Bash 用户请务必看这条**
>
> 上面 `-d '{"...中文..."}'` 的写法在 **Git Bash、cmd、PowerShell** 里很可能失败，
> 返回 `{"detail":"There was an error parsing the body"}`。
> 这**不是后端的问题**，而是这三个 shell 在把命令行参数交给 curl 之前，
> 就把中文按 GBK 编码转了一遍，服务端收到的已经是乱码字节流，JSON 自然解析不了
> （可以用纯英文的 `{"message":"hello"}` 试一下——它一定是成功的）。
>
> 解决办法：**把 JSON 存成 UTF-8 文件，用 `--data-binary @文件` 发送**，
> 绕开 shell 的参数编码环节（本项目已实测通过）：
>
> ```bash
> # 1) 用记事本 / VSCode 新建 body.json，编码选 UTF-8，内容：
> #    {"player_id":"p1","npc_id":"npc_blacksmith","message":"老张，我叫李雷，记住了"}
> # 2) 发送（注意是 --data-binary，不是 -d）
> curl -X POST http://127.0.0.1:8000/api/chat \
>   -H "Content-Type: application/json" \
>   --data-binary @body.json
> ```
>
> 或者干脆用 Python，完全不受 shell 编码影响：
> `python -c "import requests;print(requests.post('http://127.0.0.1:8000/api/chat',json={'player_id':'p1','npc_id':'npc_blacksmith','message':'我叫李雷'}).json())"`
>
> Git Bash 下如果只是想看返回的中文不乱码，可以先执行一次 `chcp.com 65001`。

### 示例 2：验证记忆隔离

```bash
# 换个玩家 ID 问同样的问题  →  应当表现为初次见面的陌生人
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"player_id":"p2","npc_id":"npc_blacksmith","message":"我叫什么名字？"}'
```

### 示例 3：现场演示「短期记忆 → 长期记忆」

```bash
# 连续聊几轮，让短期记忆攒起来
# 然后手动触发固化，观察返回的压缩结果
curl -X POST http://127.0.0.1:8000/api/memory/npc_blacksmith/p1/consolidate

# 返回示例：
# {"npc_id":"npc_blacksmith","player_id":"p1","consolidated":true,
#  "compressed_short_term":6,"new_long_term":1,"profile_facts":2,"used_llm":true}
```

### 示例 4：Python 里直接调用（不用起服务）

```python
from src.utils.config import settings
from src.utils.character_store import get_character_store
from src.agents.memory_manager import MemoryManager
from src.agents.mock_llm import build_llm
from src.agents.npc_agent import NPCAgent
from src.agents.summarizer import MemorySummarizer

llm = build_llm(use_mock=settings.effective_mock,
                model=settings.LLM_MODEL_ID, api_key=settings.LLM_API_KEY,
                base_url=settings.LLM_BASE_URL)

npc = get_character_store().get("npc_blacksmith")
memory = MemoryManager("p1", npc.npc_id,
                       summarizer=MemorySummarizer(llm, npc, "p1"))
agent = NPCAgent(character=npc, llm=llm, memory=memory)

print(agent.chat("老张，我叫李雷，是个游侠。").reply)
print(agent.chat("我叫什么名字来着？").reply)   # → 会答出李雷
```

### 示例 5：换一个 NPC 角色

编辑 `data/character.json`，改字段即可，**不需要改任何代码**：

```json
{
  "npc_id": "npc_blacksmith",
  "name": "老张",
  "title": "迷雾小镇铁匠",
  "personality": "沉默寡言，但心思细腻……",
  "speech_style": "短句为主，偶尔带一句俚语……",
  "speech_examples": [
    { "player": "打把刀多少钱？", "npc": "三十枚铜板。好钢的。" }
  ],
  "forbidden": ["我是AI", "语言模型"]
}
```

### 示例 6：玩法的完整链路（骰子 → 好感度 → 线索）

```bash
# ① 掷骰判定（不调大模型，毫秒级返回）
curl -X POST http://127.0.0.1:8000/api/game/roll \
  -H "Content-Type: application/json" \
  --data-binary @roll.json
#  roll.json 内容（UTF-8）：
#  {"player_id":"p1","npc_id":"npc_tavern","action":"打听北门外的传闻","action_type":"inquire"}

# 返回示例（实测）：
# {"action_type":"inquire","action_label":"打探情报","dc":12,
#  "roll":13,"modifier":0,"total":13,"margin":1,
#  "outcome":"success","outcome_label":"普通成功",
#  "affinity_before":50,"affinity_after":53,"affinity_delta":3,
#  "affinity_label":"中立","affinity_color":"yellow",
#  "affinity_level_changed":false,
#  "note":"D20=13，好感度修正+0，合计13 对抗 难度12 → 普通成功",
#  "narration":"我压低声音，向艾琳打听北门外的传闻（本次为「打探情报」判定：
#               D20=13+0=13，对抗难度12，结果普通成功）"}
#
# ★ narration 就是前端接下来要发给 /api/chat 的那句自然语言，
#   这样骰子事件也能像普通对话一样沉淀进记忆。

# ② 看玩法全景（好感度 / 任务 / 线索 / 场景解锁）
curl http://127.0.0.1:8000/api/game/state/p1

# ③ 看六个场景与 NPC 归属
curl http://127.0.0.1:8000/api/game/scenes

# ④ 重置玩法状态（只清玩法，记忆库一个字都不动）
curl -X POST http://127.0.0.1:8000/api/game/reset/p1
```

**想亲眼看到"好感度改变语气"**：连续对同一个 NPC 打探情报，
把好感度推过 61 这条线，然后再问一次同样的问题 ——
`GET /api/memory/{npc_id}/{player_id}` 返回的 `profile` 里会多出一条
`你与玩家的关系`，NPC 的回复也会明显变热络。

---

## 🎯 项目亮点

1. **关系是"看得见、也听得出"的** —— 左侧好感度条实时显示档位，
   而**它真的会改变 NPC 的说话方式**：同一个 NPC，好感度低时话里带刺、
   不肯多说；到了友好档就语气热络、愿意透露要紧的事。
   答辩时不用只靠嘴说"它有记忆"，可以当场掷几次骰子把好感度推上去、
   再问同一个问题，让评委听见语气的变化。
2. **一套记忆，三处复用** —— 同一套记忆管理器同时服务于 HTTP 服务、
   网页前端和 Jupyter Notebook，不存在"演示用一套、实际用另一套"的问题。
3. **依赖极简** —— 记忆检索只用了 Python 标准库，`requirements.txt` 里
   没有向量库、没有 embedding 模型、没有分词库；前端也没有 npm、没有构建步骤。
   整个项目 clone 下来装一次 pip 依赖就能跑。
4. **可测试性设计** —— 摘要器是**可注入的 callable**，骰子引擎是
   **可注入 RNG 的**，因此固化流程与全部判定档位都能在不调用大模型、
   不依赖随机数的情况下被单元测试覆盖，测试不花钱、不受网络影响、结果可复现。
5. **无 Key 也能答辩** —— 检测不到 API Key 时自动降级为本地模拟模型，
   记忆、接口、玩法、网页前端全部功能正常，现场断网也不影响演示。
6. **玩法是数据驱动的** —— 场景、任务、线索、解锁条件全部写在 JSON 里，
   加一条线索或改一个门槛不用改代码。写错条件（比如把好感度门槛写成 ≤50）
   加载时还会自动打 warning。

---

## 📊 性能评估

### 功能验证（`main.ipynb` 自动化断言）

| 测试项 | 结果 |
|---|---|
| 记忆管理器单元测试（分层/打分/衰减/隔离/固化/遗忘） | 全部通过 |
| 工具定义、调用与注册（`recall_memory` / `check_time`） | 10 / 10 通过 |
| `data/test_cases.json` 多轮对话断言（6 个用例 / 17 轮） | 17 / 17 通过 |
| HTTP 接口自检（8 个端点，含 422/404 错误路径） | 全部通过 |
| **断言汇总** | **55 / 55 通过** |

### 性能特征

`main.ipynb` 第 6 部分会自动采集并打印：

- 每轮对话的**检索耗时**与**生成耗时**分解
- 平均 / 最快 / 最慢总耗时
- 短期记忆与长期记忆条数随轮数的变化

实测（模拟模式）：记忆检索是本地 SQLite + 内存计算，通常在**个位数毫秒**；
耗时几乎全部来自大模型生成。这个比例正说明「分层记忆 + 本地检索」的方案
**没有给系统引入明显的延迟负担**。

### 真机联调实录（真实 uvicorn 进程，非 Notebook 内嵌）

Notebook 用的是进程内 `TestClient`，为了排除"只在测试环境里能跑"的可能，
下面这些是**真的起了一个 `uvicorn` 服务进程、用 HTTP 打进去**跑出来的结果：

| 验证项 | 观测到的结果 |
|---|---|
| 服务启动 | `/health` 返回 `"status":"ok"`，`"mock_mode":true`，`npc_count:3`（扩到 6 个 NPC 后应为 6） |
| 连续 7 轮对话 | 全部正常返回，含耗时与 token 统计 |
| **自动固化** | 第 5 轮触发，短期记忆 10 → 4 条，长期记忆 0 → 1 条 |
| **玩家画像抽取** | 第 6 轮自动抽出 `{"玩家姓名": "李雷"}` |
| 手动固化 | `compressed_short_term:4, new_long_term:1` |
| 关键词检索 | 按关键词命中并返回 `score_detail` 打分明细 |
| **重启后记忆仍在** | 杀掉服务进程重新启动，直接问"我叫什么名字"，NPC 仍答出"李雷"，并从 SQLite 召回 3 条相关记忆（1 条 episodic + 2 条 working，附打分） |

最后一项是**记忆持久化**最直接的证据：进程重启后短期工作记忆和长期情景记忆
都从 `data/memory/npc_memory.db` 里被重新读了出来，说明记忆确实落了库，
而不是只活在内存里——这正是本课题相对"每轮把历史拼进 prompt"的朴素做法
要解决的问题。

### 截图与实验结果文件

请把运行截图放入 `outputs/screenshots/`，建议收集：

| 文件名建议 | 内容 |
|---|---|
| `01_notebook_断言汇总.png` | Notebook 结尾的 `55 / 55 通过` |
| `02_notebook_记忆检索打分.png` | 检索打分明细（体现 TF-IDF + 时间衰减） |
| `03_短时记忆到长期记忆.png` | 固化前后条数变化 |
| `04_接口文档.png` | `/docs` 页面 |
| `05_游戏主界面.png` | 网页整体画面（四层结构：舞台窗 + 人物剪影 + HUD 面板 + 环境特效） |
| `06_骰子判定.png` | 骰子弹转落定 + 判定等级 |
| `07_好感度变化.png` | 好感度条上涨、飘出 `+5` |
| `08_任务与线索面板.png` | 右侧线索收集与顶部任务目标 |
| `09_记忆隔离对比.png` | 换玩家 ID 前后的对比 |

---

## 🔮 未来计划

- [ ] 引入可选的向量检索后端，与现有 TF-IDF 做量化对比实验
- [ ] 记忆的"反思"机制：定期让 NPC 对自己记得的事做二次归纳
- [x] ~~关系度/好感度系统：让记忆影响 NPC 对玩家的态度~~（已实现，见上文玩法章节）
- [ ] NPC 之间共享传闻：一个 NPC 听说的事，另一个过几天也知道
- [ ] 用真实美术素材替换现在的 CSS 占位画面（槽位已预留）
- [ ] 记忆可视化图谱（用前端把记忆之间的关系画出来）

---

## 🎓 答辩速查

### 一句话概括

> 我用 hello-agents 框架做了一款文字 RPG《迷雾小镇遗迹传闻》，
> 核心工作是**自己实现了一套分层长期记忆管理器**，
> 让 NPC 能记住玩家说过的话，并且通过记忆隔离保证不同玩家、不同 NPC 之间互不串味。
> 玩法上加了 D20 骰子判定与好感度，而好感度是通过**写进玩家画像层**来影响 NPC 语气的。

### 可能被问到的问题

**Q：为什么不用向量数据库？**
> 三个原因。一，向量库需要 embedding 模型，会给这个"游戏内嵌服务"引入
> 明显的部署成本和首次调用延迟；二，游戏对话的记忆条目量级很小
> （单个作用域几十到上百条），TF-IDF 词法检索在这个量级上完全够用；
> 三，我的打分公式在词法相似度之外还叠加了**关键词覆盖率**和
> **时间衰减 × 重要性**，实际效果比单纯的向量相似度更贴合"回忆"这个语义 ——
> 人会优先想起重要且近的事，而不是字面最像的事。这一点在论文里做了对比讨论。

**Q：记忆是怎么存进去、又是怎么取出来的？**
> 存：每轮对话结束后，把"玩家说的"和"NPC 回的"作为一对写入短期记忆
> （SQLite，按 player_id + npc_id 隔离）。每 N 轮触发一次固化，
> 把旧的短期记忆交给大模型压缩成摘要，写入长期记忆。
> 取：下一轮开始时，用玩家这句话作为 query，对所有候选记忆算
> `相关度 × 时间衰减 × 重要性权重`，排序取前 5 条，
> 和人设、玩家画像一起拼进 system prompt。

**Q：为什么每轮都要重建 system prompt？**
> 因为记忆是动态的。如果只在开局设一次 prompt，新写入的记忆下一轮就用不上，
> NPC 就会出现"刚说完就忘"的矛盾表现。每轮重建的成本很低（本地字符串拼接），
> 换来的是记忆能**实时**影响回复。

**Q：两个玩家同时和同一个 NPC 说话会不会串？**
> 不会。Agent 实例按 `(npc_id, player_id)` 组合在会话池里隔离存放，
> 每个实例持有独立的对话历史；记忆在 SQLite 层面就按这两个字段分区。
> 会话池还带 LRU 淘汰和 TTL，长时间不活跃的会话会被回收，
> 回收前会强制固化它的短期记忆，不会丢数据。

**Q：好感度是怎么影响 NPC 说话的？**
> 没有改任何提示词代码。好感度档位变化时，我把一句**写给模型看的态度描述**
> 写进记忆系统的「玩家画像」层（`player_profiles` 本来就是一张任意 KV 表），
> 而玩家画像每轮都会被注入 system prompt 的【玩家画像】段 ——
> 语气于是自然就跟着变了。这样 `prompt_builder.py` 和 `npc_agent.py` 一行都不用改，
> 而且「关系状态」本来就是一个可以放进画像层的事实。
> 这也让画像层的含义更完整了：它承载的不只是姓名、职业这类静态事实，
> 还包括**动态的关系状态**。只在档位**跨越**时才写盘，避免无谓的写放大。

**Q：骰子判定和记忆是怎么结合的？**
> 掷骰这一步不调大模型（`/api/game/roll` 只是个本地计算，毫秒级返回），
> 前端拿到真实点数后播动画。之后前端把「行动 + 判定结果」组织成一句自然语言
> 再发给 `/api/chat`，例如「我试图说服守卫队长放行（D20 判定 17+2=19 对抗 DC14 → 优秀成功）」。
> 于是**骰子事件会像普通对话一样沉淀进分层记忆**，
> 下次 NPC 还能主动提起"你上次说服我的时候"。判定的结果不只是数字，也是记忆。

**Q：为什么玩法状态要另开一个数据库？**
> 因为记忆库的建表语句只有 `CREATE TABLE IF NOT EXISTS`，**没有迁移机制**，
> 给已有表加列是不安全的；而且「不改记忆存储结构」是本项目的硬性约束。
> 所以玩法状态（好感度 / 线索 / 骰子日志）放进独立的
> `data/game/game_state.db`，两边互不牵连，任一侧损坏不影响另一侧。
> 任务进度甚至不存表 —— 渲染时按条件惰性求值，保证「做过的事」只有一份真相源。

**Q：项目里哪部分是你自己写的？**
> 记忆管理器（`src/agents/memory_manager.py`，约 1300 行）全部自研 ——
> 包括三层记忆结构、TF-IDF 检索打分、时间衰减、记忆固化、遗忘策略、
> SQLite 持久化。Agent 本身是复用框架的 `SimpleAgent`，没有重写。
> 这么选是因为框架的 Agent 已经足够好，而长期记忆恰好是需求的核心，
> 也是框架 1.0.0 版本已经移除的功能（旧版有 `hello_agents.memory` 子模块），
> 所以这部分既是工作量，也是创新点。

### 代码里的注释就是答辩讲稿

按需求要求，源码里写了大量中文注释，**关键设计决策都写明了"为什么这么做"**，
而不只是"做了什么"。答辩前可以直接顺着这些注释过一遍。重点看：

| 文件 | 值得展开的注释 |
|---|---|
| `src/agents/memory_manager.py` | 分层设计、打分公式推导、固化流程、遗忘策略 |
| `src/agents/npc_agent.py` | 每轮 8 步流程、为什么必须自己裁剪历史 |
| `src/agents/agent_pool.py` | 为什么要按 (npc, player) 隔离、两级锁的设计 |
| `src/api/deps.py` | 为什么用双重检查锁而不是 `lru_cache` |
| `src/utils/text_utils.py` | 零依赖中文分词与 IDF 的实现 |
| `src/game/affinity.py` | ⭐ 为什么好感度要写进画像层、为什么只在档位跨越时写 |
| `src/game/dice.py` | 修正值为什么要包含好感度修正 |
| `src/game/game_store.py` | 为什么玩法状态要另开一个库 |
| `src/game/conditions.py` | 条件求值语法、`min` ≤ 50 等于没门槛的坑 |
| `static/css/scenes.css` | 不借助任何图片、纯 CSS 画出 6 个场景的思路与坑 |

---

## 🔧 常见故障排查

### 故障 1：日志里出现 `401 Authentication Fails ... api key is invalid`

```
[ERROR] [依赖] 大模型连通性检查失败：OpenAI API调用失败: Error code: 401
        {'error': {'message': 'Authentication Fails, Your api key: ****3b2f is invalid'}}
```

**这不是代码问题，是 Key 本身服务端不认。** 按可能性排序排查：

1. **Key 复制不全** —— 末尾少几位、或开头少了 `sk-`（最常见）；
2. **Key 已删除或重置** —— 去 [platform.deepseek.com](https://platform.deepseek.com)
   的 API Keys 页面核对；注意重新生成的 Key 和旧的不是同一个；
3. **填的不是 DeepSeek 的 Key** —— 例如误把 OpenAI 的 Key 填进来了；
4. **`.env` 里 Key 两边带了引号或多余空格** —— 写成 `LLM_API_KEY=sk-xxx` 即可，
   不要写成 `LLM_API_KEY="sk-xxx"`。

> **⚠️ 这一条最需要警惕：Key 无效时服务不会崩，对话也不会报错。**
> 后端会正常启动，每轮回复被"人设化兜底台词"接住（例如
> `（迟疑了一下）……抱歉，我一时没听清，你再说一遍？`），
> HTTP 状态码仍然是 `200`，`error` 字段是 `llm_error`。
> 这个设计是为了**不把报错抛给玩家**，但副作用是故障被藏住了 ——
> 不特意看的话，你会以为模型在正常回答。
>
> 因此 `/health` 会显式报出这件事，网页顶部的状态提示条也会变红：
>
> ```bash
> curl http://127.0.0.1:8000/health
> # {"status":"degraded", "llm_ok":false, "llm_error":"API Key 被服务端拒绝（401 认证失败）…", ...}
> ```
>
> `llm_ok` 的三种取值：`null` = 模拟模式或未检查，`true` = 真实模型可用，
> `false` = 检查失败。**只要看到 `llm_ok: false`，回复就一定不是模型写的。**

### 故障 2：服务起来了但 `mock_mode: true`

说明 `LLM_API_KEY` 是空的或还是 `.env.example` 里的占位符，系统自动降级为本地
模拟模型。这不是故障 —— 记忆、接口、玩法、网页前端全部照常可用，只是回复由本地规则生成。

### 故障 3：`pip install` 报 `hello-agents` 找不到 / `nbconvert` 依赖冲突

见上文「2. 安装依赖」里的镜像对照表与说明。

---

## ⚠️ 已知限制与设计偏离

### 需要你知晓的 7 处决策

1. **目录结构新增了 3 个目录**
   需求给定的骨架里没有 `src/api/`（承载阶段 2 的 FastAPI 服务）、
   `static/`（网页前端）和 `src/game/`（骰子 / 好感度 / 任务玩法），
   但这几个阶段必须有地方放代码。其余结构严格照搬需求。

2. **不引入向量库**
   与仓库第 15 章「构建赛博小镇」的方案（使用 Qdrant 向量库）不同，
   本项目采用纯关键词/TF-IDF 检索。取舍理由见上文答辩速查，
   这一点本身也是论文里可写的对比内容。

3. **记忆管理器为自研，未直接使用框架模块**
   依赖 `hello-agents 1.0.0`，而该版本**已移除** 0.2.x 中的
   `hello_agents.memory` 子模块。因此记忆管理器按框架第 8 章文档的
   设计规范（类名、字段名、打分口径）自行实现，以保证论文引用的一致性。

4. **工具调用默认关闭**
   `ENABLE_TOOL_CALLING=false`。原因是工具调用会在对话历史里留下
   `tool_calls` 痕迹，与"每轮重建 system prompt"的机制相互干扰。
   工具（记忆检索、游戏内时间）已经实现并可用，通过 `.env` 开启。

5. **图形客户端已从 Godot 换成网页前端**
   前端改为单页 HTML + CSS + JS（`static/`），**浏览器打开即玩**，
   不需要安装引擎、不需要构建、不需要 npm。
   同时项目里**所有 Godot 相关文件、脚本、资源已全部删除**。
   换成网页的另一个好处是：静态站挂在 `/game`，与 API 同源，
   顺带完全绕开了跨源限制。

6. **好感度影响台词没有走"改提示词"这条路**
   而是把「态度」写进现成的**玩家画像层**（见上文玩法章节）。
   代价是需要小心选一个不会被记忆固化时抽取的 LLM 覆盖掉的键名，
   收益是 `prompt_builder.py` / `npc_agent.py` **零改动**。

7. **玩法状态另开一个 SQLite 库**（`data/game/game_state.db`），
   不塞进记忆库 —— 因为记忆库没有迁移机制，且「不改记忆存储结构」
   是本项目的硬性约束。两边的连接、锁、单例照抄 `MemoryStore` 已被验证的写法。

### 尚未验证的部分（请你在本机确认）

| 项 | 状态 | 说明 |
|---|---|---|
| 记忆管理器 / Agent / 全部 HTTP 接口 | ✅ **已实测** | `main.ipynb` 全量跑通，55/55 断言通过，含错误路径 |
| 记忆持久化（重启后仍在） | ✅ **已实测** | 数据全部落 SQLite，轮次计数同样落库 |
| **真实 DeepSeek API 的对话效果** | ✅ **已实测** | 起真实 `uvicorn` 进程打过：`/health` 返回 `"llm_ok":true`、`"mock_mode":false`；连打两轮，NPC 在**真实模型**下记住了玩家姓名并保持人设（第 1 轮自报「李雷」，第 2 轮问「我叫什么名字？」答出「李雷啊，刚说的还能忘？」），`error` 字段为 `null` |
| **网页前端** | ✅ **已实测** | 用无头 Chrome 逐场景渲染核对过 6 个场景与 6 个人物剪影，**0 个 JS 异常**；舞台窗、面板几何、骰子动画、点击命中（含舞台剪影切换人物）均逐项实测通过 |
| **骰子 / 好感度 / 任务线索** | ✅ **已实测** | 后端自测脚本覆盖判定档位、好感度增减与夹紧、条件求值、状态重置 |
| **素材替换** | ⬜ 待你确认 | 目前 6 张背景与 6 个人物**全部是 CSS 画的**，图片槽位已预留但为空。替换步骤（**注意背景取景比例已变为 2.23:1、立绘改为脚贴下沿的全身图**）见 `static/assets/README.md` |
| 截图 | ⬜ 待补 | 见上文「截图与实验结果文件」的清单 |

---

## 🤝 贡献指南

欢迎提出 Issue 和 Pull Request！

## 📄 许可证

MIT License

## 👤 作者

- GitHub: [@dyyxslg](https://github.com/dyyxslg)
- 项目路径：`hello-agents/Co-creation-projects/dyyxslg-rpg-npc-agent`

## 🙏 致谢

感谢 Datawhale 社区和 Hello-Agents 项目提供的框架与文档支持。
本项目记忆系统的设计规范参考了《Hello-Agents》第 8 章，
客户端与服务端的分层写法参考了第 15 章「构建赛博小镇」的官方示例工程。
