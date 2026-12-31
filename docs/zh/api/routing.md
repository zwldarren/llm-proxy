---
pageClass: api-reference kicker-advanced
aside: false
title: 虚拟模型与智能路由
description: 使用 auto、fast、best 虚拟模型、本地复杂度分类、级联模式与影子路由裁判自动选择最佳上游模型。
---

# 虚拟模型与路由

开启智能路由后，会多出三个虚拟模型名。代理会对每个请求分类，并路由到具体的已配置
模型。启用[路由判定器](#routing-judge)后，模糊的首轮请求还可能额外调用一次判定器
模型。该功能默认关闭，首次开启时以影子模式运行。

| 虚拟模型 | 取向                         |
| -------- | ---------------------------- |
| `fast`   | 最便宜且够用的模型，成本优先 |
| `auto`   | 平衡（默认偏向）             |
| `best`   | 质量优先，成本次要           |

名称不区分大小写。`GET /v1/models` 会以 `"provider": "routing"` 列出它们。

## 启用

需要同时满足两个条件：

1. 在 **设置 → 智能路由** 中开启智能路由（`server_config.smart_routing`）。
2. 至少有一条模型记录设置了 **`auto_eligible: true`**，只有这些模型会进入候选池。

用以下字段配置候选池：

| 字段                     | 作用                                                                                                                                                                                                                           |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `auto_eligible`          | 是否加入路由池（默认 `false`）                                                                                                                                                                                                 |
| `quality_tier`           | 可选的手动档位覆盖：`economy`、`balanced` 或 `premium`。未设置（默认 `null`）或无法识别时，回退为按基准测试总分推断，再按模型在 `auto_eligible` 池内的价格分位推断。显式设置的值仍用于 `fast`/`best` 的档位限制、Cascade 升级阶梯（`served_qualities`）与升级排序                                   |
| `context_length`         | 估算的输入 + 最大输出装不下时排除该候选                                                                                                                                                                                        |
| `supports_images`        | 含图像内容的请求必需，包括嵌套在工具结果里的部分                                                                                                                                                                               |
| `supports_audio_input`   | 含音频内容的请求必需（`input_audio`、`audio`、`audio_url`），包括嵌套在工具结果里的部分                                                                                                                                        |
| `supports_video_input`   | 含视频内容的请求必需（`input_video`、`input_video_reference`、`video_url`、`video`），包括嵌套在工具结果里的部分                                                                                                               |
| `supports_tools`         | 可选的工具调用覆写；设为 `false` 时在携带 `tools` 的请求中排除该模型（`null` 表示允许）                                                                                                                                        |
| `routing_assignments`    | 将模型限定到特定模式（如 `["fast", "auto"]`）；不设表示所有模式                                                                                                                                                                |
| `routing_effort_by_tier` | 可选的按档位 `reasoning_effort` 映射（`simple`、`medium`、`complex` → `none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`），在客户端未显式指定思考参数时自动注入；包含两个及以上不同档位值时也开启（模型，推理强度）联合竞争 |
| `routing_capabilities`   | 可选的分领域能力先验（`0` 到 `1`）：`coding`、`frontend_ui`、`graphics_3d`、`math_reasoning`、`factual_qa`、`creative_writing`、`translation`、`extraction_format`、`analysis_strategy`、`general`、`overall`，在模型表单**路由**标签页的**高级路由覆盖项**中填写；按字段覆盖自动同步的先验（旧版 `writing_translation` 键会自动展开到 `creative_writing` 与 `translation`） |
| `routing_benchmark_slug` | 可选的 OpenRouter 模型 ID 或规范 slug，用于指定该模型的同步基准评分来源（例如 `deepseek/deepseek-v4.1-flash-1214`）。设置后只匹配该目标；无法解析时不会获得同步先验，也不会静默回退到自动匹配                                                                 |
| 定价                     | 预测成本是主要评分信号                                                                                                                                                                                                         |

如果开启了智能路由但没有可用模型，请求 `auto`、`fast` 或 `best` 会返回配置错误。

## 请求分类

每次请求由纯本地集成信号完成分类，不发起额外网络调用：

- **信号 A（元数据）**：工具使用深度、消息与轮次数量，并区分单次直填参数的工具
  调用（如查天气、设温度）与多步调试工具循环。没有工具时只提供弱先验。
- **信号 B（结构）**：基于当前用户提问（前面大段参考材料后跟简短选择问句时只取末尾
  提问，但超过 8,000 tokens 的上下文不会被剥离）的结构特征、Unicode 文字分布与
  字符 n-gram。专有名词简单事实问答以及生成会话标题、commit message 等旁路杂活
  会被识别并降权。
- **本地语义信号 C（Model2Vec 线性头折叠）**：内置静态向量线性分类器
  （`assets/semantic_head.bin`，纯 Python 推理，无任何运行时 ML 依赖，常规提问耗时
  低于 0.1 ms），同时输出档位、连续升级概率和 `task_type`（`coding`、`frontend_ui`、`graphics_3d`、
  `math_reasoning`、`factual_qa`、`creative_writing`、`translation`、`extraction_format`、
  `analysis_strategy`、`general`）。在 `smart_routing.semantic_signal` 下配置（默认开启，档位投票权重
  默认为 `0.08`，仅在高精度投票时参与集成，而 `task_type` 和连续升级概率直接用于
  选模；可通过 `asset_path` 指定自训练的资产）。`min_confidence` 只控制离散档位
  投票是否采纳，`task_type` 和 `escalation_prob` 仍参与选模；`max_chars` 限制参与
  分词的最大字符数。分词规则为整词命中优先，CamelCase/snake_case/kebab 标识符切分成
  词表内直接词片段，中文相邻 2-gram 仅在词表收录时折叠进均值池。v3 资产格式在二进制头部
  显式记录任务标签列表与 OOV 子词回退标志，并保持对旧版 v1/v2 自定义资产的向后兼容。
  离线蒸馏脚本 `routing/flywheel/distill_semantic.py` 还支持通过
  `--pairwise-data` / `--pairwise-weight` 引入真实强弱模型对战胜率数据，以及通过
  `--judge-soft-labels` / `--judge-soft-weight`（配合 `--heuristic-weight`）引入 Judge v4–v7
  概率分布做 L2 正则交叉熵软标签蒸馏，所有外部数据源同样经过评测集前缀去污过滤。
- **可选的 API 嵌入信号 C**：开启 `smart_routing.embedding_signal` 后，只在请求不
  简单且本地信号置信度不足时才调用远端 embedding，并与判定器并发执行。

多轮无工具对话（5 轮以上用户发言或大上下文）和高实质推理问题不再受轮次门槛限制。
最终得到连续复杂度得分与公开档位：**SIMPLE**（低于 0.33）、**MEDIUM**（低于
0.67）或 **COMPLEX**。日志元数据除 `routing_complexity`、`routing_confidence`、
`routing_reasoning`、`routing_cost_estimate`、`routing_savings`、`routing_tier`、
`resolved_model` 外，还记录 `task_type`、`escalation_prob` 与 `signal_votes`
（`metadata`、`structural`、`semantic_local`，以及可选的 `embedding_api`）。

未启用判定器的本地路由实测结果（`RoutingMode.AUTO`）：

| 指标                 | `open-source-103` 改进前 / 后 | `complex-situations-98` 改进前 / 后 |
| -------------------- | ----------------------------- | ----------------------------------- |
| 命中率               | 74.76% → **79.61%**           | 41.84% → **71.43%**                 |
| 欠分级占比           | 14.56% → **7.77%**            | 38.78% → **16.33%**                 |
| `COMPLEX` 召回率     | 0% → **100%**（14/14）        | 0% → **61.8%**（21/34）             |
| APGR（随机基线 = 0） | 0.590 → **0.904**             | 0.042 → **0.603**                   |

在长输入评测集上，本地路由 p95 延迟从 11.7 ms 降至约 4.2 ms，语义信号自身的
中位推理耗时仅 0.015–0.03 ms。

## 路由判定器 {#routing-judge}

可选功能，默认关闭。**路由判定器**是一个 [System One](/zh/api/systemone) 决策模型，
当内置分类器把握不足时调用。判定器返回结论后，该请求的档位由其结论决定。

运行行为：

- 在人类发出的轮次上触发（`judge_followups` 默认开启，覆盖首轮及多轮人类追问；
  设为 `false` 则仅限首轮）。工具循环步骤、以助手结尾的轮次和后台请求
  （`/v1/responses` 的 `background: true`）从不触发判定。判定器只看到当前用户
  提问、配置数量的更早用户轮次以及能力标志，不包含助手或工具输出。
- 除档位与升级概率外，判定器还会并行记录 `task_type` 任务分类（`coding`、`frontend_ui`、`graphics_3d`、
  `math_reasoning`、`factual_qa`、`creative_writing`、`translation`、`extraction_format`、
  `analysis_strategy`、`general`）到 `routing.judge.task_type`，在 System One 上不产生额外 Token 费用。
  实际生效（非影子模式）的结论会把 `task_type`（当结论为 `general` 而本地分类已识别出
  具体领域时保留本地结果）和 `escalation_probability` 传给选模阶段。
- 默认只对 `auto` 和 `best` 启用。`fast` 不调用判定器，以避免额外延迟和成本。
- 可配置的闸门决定哪些首轮请求调用判定器，包括置信度阈值、半开复杂度区间和
  `not_low_anchor`（跳过复杂度为 `0.0` 的请求）。所有闸门条件默认关闭，便于先用
  影子模式收集数据。
- 可选的消费门槛（`apply_min_confidence`、`apply_min_escalation`）决定哪些结论
  生效。设置后，未达到任一门槛的结论仍会完整记录，但档位沿用内置分类器结果（推理
  说明中记为 `judge-held=`）。两者都不设时（默认），所有非弃权结论均生效。
- 视觉、结构化输出、最终校验等下限以及常规上限仍在判定器之后照常生效。
- 任何失败（超时、HTTP 错误、响应无法解析、`ambiguous` 结论或熔断开启）都会回退
  到内置分类器。
- 影子模式（启用时的默认状态）只记录判定器结论，不改变实际路由的模型，并会抽样
  一小部分未触发闸门的轮次。
- 每次判定会发起一次上游调用，按判定器模型的输入 Token 计费。`deadline_s` 默认为
  `2.0s`，需覆盖判定器模型的响应时间（包括本地模型的冷启动）。超时会回退到内置
  分类器，并在 `routing.judge.error` 中记录原因。
- 每次判定调用以 `judge` 日志类型单独记为一行，归属到触发请求和 API 密钥预算，
  显示在日志的 **判定调用** 标签页中，不计入客户端请求数。触发请求在
  `routing.judge` 下保存结论。

在 **设置 → 智能路由 → 路由判定器**（`server_config.smart_routing.judge`）
中配置。选择器只列出标记了 **`supports_systemone`** 的模型。

## 可选的 API 嵌入信号

可选功能，默认关闭（`server_config.smart_routing.embedding_signal`）。指定一个标记
为 `supports_embedding` 的模型并提供轻量 JSON 探针（路由资产目录下的
`embedding_probe.json`）后，路由器会在紧超时（默认 `0.25s`）内获取裁剪后的请求
向量，使用进程内 LRU 缓存并以纯 Python 计算作为第三路集成信号
（`signal_votes.embedding_api`）。超时、错误、探针缺失或维度不匹配时均静默弃权。
简单请求或本地信号已高置信时不会发起远端 embedding 调用。

## 训练数据导出

通过管理 API 以 JSONL 格式导出路由反馈和判定器影子结论：

```http
GET /api/routing/export/dataset?format=feedback|judge_shadow|all
```

- `feedback`：显式用户反馈标签，附带被路由的 prompt 和档位决策。
- `judge_shadow`：判定器记录的结论，附带内置分类器决策、结论分布及用户反馈（如有）。

响应按时间升序流式返回。数据量超过一页时，用已见的最新时间戳作为 `since` 参数继续
分页，`limit` 每份语料最高 50,000 行。

## 模型选择

候选模型先经过硬性过滤：密钥/用户白名单、上下文长度、图像能力和预算。通过过滤的
候选按以下因素综合打分：

- 基于模型生效定价的预测成本。
- 模型档位：显式设置的 `quality_tier` 优先。未设置或无法识别的模型在 `auto_eligible`
  池内按总分先验排序：优先使用手动设置的 `routing_capabilities.overall`（或模型元数据
  里的 `quality_prior`），否则使用自动同步的基准总分先验（存在 Artificial Analysis
  Intelligence Index 时优先使用，否则使用校准回退估计）；
  缺少总分先验的模型按未标注模型间的价格排名补位。整个池都没有总分先验时只按价格分位：
  只有一个未标注模型为 `economy`，两个分为 `economy`/`premium`，三个及以上按价格三等分为
  `economy`/`balanced`/`premium`。显式设置的 `quality_tier` 会覆盖推断结果，并继续用于
  `fast`/`best` 的档位限制、Cascade 升级阶梯（`served_qualities`）与升级排序。
- 与请求目标档位的对齐度。在 `auto` 模式下，`smart_routing.capabilities.soft_lanes`
  （默认开启）允许各档位模型共同参与竞争，把档位对齐作为软评分偏好；关闭后恢复硬性
  档位过滤。`fast` 与 `best` 模式保留硬性档位过滤。各模式质量权重（`fast` 0.35、`auto`
  0.65、`best` 1.0，可配置）控制质量与成本的权衡。相对质量门槛会排除低于最佳可用质量
  50%（`fast`）、60%（`auto`）或 85%（`best`）的候选。
- `auto` 软档位下的边际收益先验：短且缺乏上下文的提问（更依赖模型自身知识）会给更高
  档位模型一个先验加成；包含代码块或多行规格的长自包含提示则会降低该加成（便宜模型
  通常已能直接解答）。长度估算会按中日韩字符密度加权，多轮对话中的简短追问也会自动
  衰减以避免误升档。可通过 `smart_routing.capabilities.marginal_gain_prior`（默认
  `true`）与 `marginal_gain_scale`（默认 `1.7`）配置，或在调用 `route()` /
  `select_from_pool()` 时传 `marginal_gain_prior=False` 关闭。
- 领域专长先验：`smart_routing.capabilities.enabled` 开启时（默认开启），优先按本轮
  分类器的软概率分布 `task_probs`（或非影子裁判的 `task_type_probabilities`）对各领域
  `routing_capabilities` 加权求和，再与通用质量先验混合；没有概率分布时回退到单一
  `task_type` 查询。`smart_routing.capabilities.task_weight`（默认 `0.55`）控制任务
  先验相对通用先验的混合比例。编程强但便宜的模型可以在 `coding` 任务上胜过普通高价模型，
  数学难题优先交给数学能力强的模型，跨领域混合提问也能平滑综合多个领域得分。
- 基准先验自动同步：`smart_routing.capabilities.auto_sync_benchmarks`（默认开启）会让
  后台任务从 OpenRouter 的 `/api/v1/models` 目录获取公开基准分数（接口由
  `benchmark_url` 指定，默认 `https://openrouter.ai/api/v1/models`；刷新间隔为
  `benchmark_refresh_interval_s`，默认 `21600` 秒，范围 `60`–`604800`），将
  Artificial Analysis 能力指数与经 Logistic 校准的 Design Arena ELO（覆盖编程、UI/
  网页、数据可视化、全栈与 PDF/电子表格）多源加权融合到 `intelligence_index` 同一标尺
  后生成先验（自动排除 `openness_index` 等非能力指标）。若配置了已启用的 `openrouter`
  提供商密钥且 `benchmark_url` 指向 `openrouter.ai`，同步还会自动拉取 OpenRouter 原生
  `/api/v1/benchmarks?source=openrouter` 评测（`gpqa_diamond`、`tau_bench`、`search`、
  `ifbench`）补充 `math_reasoning`、工具循环 Agent 编程、`factual_qa` 和
  `extraction_format` 先验；该附加接口失败时自动降级，不影响主目录同步。该功能无需
  Artificial Analysis API 密钥，但实例需要能通过 HTTPS 访问 OpenRouter。主目录拉取或
  解析失败不会中断服务，会保留上一份先验，并在缺失时继续使用手动先验与按价格推断的档位。
  如果自动名称匹配选错了 OpenRouter 条目，可在模型上设置 `routing_benchmark_slug` 指
  定正确目标；显式目标只按它匹配，目录中找不到时不会获得同步先验，也不会静默回退。
- 先验优先级：手动设置的模型级 `routing_capabilities` 与 `quality_tier` 优先于自动同步
  的基准先验，自动同步先验又优先于内置的提问结构边际收益先验与按价格推断的档位。来自
  隐式/显式反馈的在线任务分桶经验在样本足够后会融入评分（即下方历史表现中说明的
  `quality_samples` 门槛）。
- 模型与推理强度联合竞争：`smart_routing.capabilities.joint_effort` 开启（默认开启）且模型
  `routing_effort_by_tier` 配了两个及以上不同强度值时，选模会在硬性过滤之后让多个
  （`model`, `reasoning_effort`）组合一起竞争。每个组合在质量先验上叠加有上限的
  `effort_quality_lifts` 增益，预期输出 Token 成本按 `effort_cost_multipliers` 缩放（输入
  与缓存定价不变）。胜出的推理强度写入 `RoutingDecision.reasoning_effort`；参数注入优先级
  依次为客户端显式思考/推理参数、显式 `parameter_overrides`、联合竞争结果、档位
  `routing_effort_by_tier` 兜底。只配了一档的模型仍只有一个基线组合。
- 历史表现：HTTP 可用性（`reliability`）与输出质量（`quality_reward`）分开统计。
  普通 HTTP 完成请求只更新 `reliability`、延迟和缓存亲和度，不改写 `reward_mean` 或
  `quality_reward`。质量先验收缩时使用的样本数是 `quality_samples`，只统计显式反馈、
  隐式质量信号和 Cascade 结果，因此常规 HTTP 200 既洗不掉差评惩罚，也不会把能力先验
  冲淡；档位与任务分桶同样按各自的 `quality_samples` 收缩。支持按档位与按任务领域
  分桶的经验统计、显式用户反馈和隐式反馈（短时间重复重发、用户明确纠错、连续工具
  校验失败会拉低质量评价，可用 `smart_routing.implicit_feedback.enabled: false` 或
  **设置 → 智能路由** 中的开关关闭）。流式请求读取 `ProviderStatsStore` 的 TTFT
  （首 Token 延迟），非流式读取总耗时，避免长文本高吐字率模型被总耗时误伤。
- 对话连续性：优先沿用同一对话之前轮次使用的模型（30 分钟窗口）。未配置 Redis 时
  由进程内 LRU 缓存兜底，单机部署同样生效；开启 Redis 时后台异步写入 Redis，不阻塞
  首 Token 返回。当原模型存在实测前缀缓存亲和度且不低于当前轮次的能力下限时，即使
  本轮降档也会保留其参与缓存折扣后的成本比价。`smart_routing.cache_stickiness` 默认
  开启，沿用原模型的加分随上下文 Token 数按
  `base_stickiness + span_stickiness * (1 - exp(-tokens / scale_tokens))` 增长并封顶于
  `max_stickiness`（默认 `0.06` 加 `0.14`，尺度 `24,000` Token，上限 `0.20`；设
  `enabled: false` 恢复固定 `0.06`）。从已有热缓存的原模型切走时，若目标模型公布了缓存
  读取价格，还会计入缓存写入溢价（`cache_write_premium_ratio` 默认 `1.25`，限制在
  `[1.0, 2.0]`）。当上下文达到 `ratchet_min_tokens`（默认 `32,000`；`ratchet_enabled:
false` 或设为 `0` 可关闭）且原模型有实测缓存命中时，单向 ratchet 只保留与原模型同一
  服务档位或更高档位的候选，防止因单轮追问简单而掉档。ratchet 从通过硬性过滤的候选池
  取候选，从不覆盖白名单和 `max_cost` 预算（若 ratchet 后的集合超出预算则回退并记录
  `cache-ratchet-skipped=budget(...)`），也不会把路由变成无解。
- 新模型或采样不足的模型会获得少量试探流量以评估表现；工具/agent 步骤中会关闭此
  机制以保持连贯。

若无模型满足条件，请求返回结构化 4xx 错误：

- `400 no_available_models`：没有支持图像或上下文足够的模型。
- `403 allowlist_exhausted`：密钥白名单内无可用模型。
- `400 routing_constraints_unmet`：其他路由约束无法满足。
- `429 budget_exceeded`（`insufficient_quota`）：超出配置的 `max_cost` 上限。

开启**优雅降级**（`smart_routing.graceful_degradation`）后，两项偏好会放宽而非
直接报错（推理说明中记为 `degraded=...`）：使候选池为空的 `routing_assignments`
限制会被忽略；若没有模型能同时装下输入和输出，则选用能装下输入 Token 的模型。
图像能力、白名单和预算上限从不放宽。

## 确定性兜底升级（Cascade）

执行期的低成本兜底机制，在 `smart_routing.cascade` 或 **设置 → 智能路由** 中配置。
默认关闭（`cascade.enabled: false`），因为每次升级都会重新上游服务并产生额外费用。
当 `auto` 或 `fast` 请求的模型返回空响应（既无文本也无工具调用）、工具参数不是合法
JSON、或输出违反请求的 JSON Schema 时，代理会自动换一个更高服务档位的模型重跑一次
（上限由 `max_escalations` 控制，默认 1 次）。候选池提供档位元数据时，升级资格按当前
模型的服务档位判断：ECONOMY 或 BALANCED 档的模型即使 `decision.tier` 为 COMPLEX
也可以升级。没有档位元数据，或模型为 PREMIUM 档时，`decision.tier` 不得高于
`max_initial_tier`（默认 `MEDIUM`）。升级事件会写入路由决策的
`guardrail_notes`（`cascade=...`），且从不放宽密钥白名单。流式请求只在已有的首包预取
窗口内检查（`cascade.streaming`），不会缓冲完整流或延迟已生成的 Token。如果当前
找不到可升级的更高质量候选（例如受密钥白名单限制或已达 `max_escalations` 上限），
已开始预取的原始流会原样放行，不会被误报为 502。升级成功后，会话模型连续性缓存
（进程缓存与 Redis）和隐式反馈追踪器都会同步到最终回答的模型，失败模型的质量扣分
也会通过经验存储的质量通道记到对应分桶。与基于 LLM 打分器的方案不同，确定性
Cascade 本身不发起任何额外的评分调用。

`RoutingCascadeConfig` 上还提供以下零额外调用触发器：

- 截断（`on_truncation`，默认 `true`）：`finish_reason` 为 `length`/`max_tokens` 时，结构化
  输出和参数不完整的工具调用会升级。普通文本在 Token 上限处被截断且结尾明显未完成时
  也会升级，例如未闭合的代码围栏、未闭合的 `$` 公式、未配对的括号，或在单词或 Token
  中间结束。将 `escalate_on_plain_text_length` 设为 `true` 会强制所有普通文本长度截断
  升级。
- 重复退化（`on_repetition`，默认 `true`）：词数达到 `min_repetition_tokens`（默认 120）后，
  n-gram 去重比例低于 `repetition_distinct_ratio`（默认 `0.55`），或同一 n-gram 块连续重复
  达到 `repetition_loop_count`（默认 8）次，触发 `repetition_loop`。
- 模板化拒绝（`on_refusal`，默认关闭）：开启后，极短的样板拒绝响应会触发升级。
- Logprobs 置信度（`max_mean_nll`，默认未设）：设置后，已返回 logprobs 的响应或预取首包在
  token 数达到 `min_logprob_tokens`（默认 16）且平均负对数似然超过 `max_mean_nll` 时触发升级。
  Cascade 从不主动向 upstream 索要 logprobs。
- 期望成本直达强模型（`expected_cost_gate`，默认关闭）：可选门控，在符合 Cascade 条件
  的请求首次调用前比较 `C_strong` 与 `C_weak + p_fail * C_strong`（`p_fail` 取
  `decision.escalation_prob`）。建议在针对自有模型池校准 `escalation_prob` 后再开启；
  当 `C_weak + p_fail * C_strong - C_strong` 大于 `expected_cost_min_savings`（默认
  `0.0`）时直接用强模型服务，恰好相等时仍先走弱模型。
- Split Conformal 风险预算（`conformal_alpha`，默认未设）：在 `conformal_calibration_scores`
  中填入校准集的非一致性分数（`p_under` 取值）后，截断、重复和置信度触发只有在
  `escalation_prob` 达到 split-conformal 阈值（秩 `ceil((n+1)(1-alpha))`）时才升级，把可交换
  流量上的误触发风险控制在 `alpha` 以内。若校准样本太少导致秩 `k > n`，阈值为 `+inf`，这些
  风险触发器一律不升级（缺少 `escalation_prob` 时同样不触发）；空响应、工具参数非法 JSON、
  Schema 失败等确定性缺陷不受 Conformal 闸门限制。

## 反馈

通过 `POST /api/me/feedback` 或在日志详情页对智能路由决策评分：

| 信号     | 含义         |
| -------- | ------------ |
| `ok`     | 模型合适     |
| `weak`   | 对此请求偏弱 |
| `strong` | 强于实际需要 |

反馈仅适用于经过智能路由的请求：未经路由返回 `422`，已评分过返回 `409`（每个请求
限一次），非管理员评价他人请求返回 `404`。

## 离线成本-质量与反事实评测 {#offline-pareto-evaluation}

分类命中率和 APGR 不能衡量真实候选池上的计费成本。离线评测 CLI 提供两个不需要上游
调用的模式（纯标准库实现）：

```bash
# 基于真实 route() 和每模型实测质量/缺陷标签的端到端 Realized Cost-Quality Pareto
uv run python -m llm_proxy.routing.eval pareto --demo --output pareto.json
uv run python -m llm_proxy.routing.eval pareto --pool pool.json --cases cases.jsonl \
  --output pareto.json --mode auto --cascade

# 用只记录了被选中臂的 bandit 日志估计目标策略期望收益
uv run python -m llm_proxy.routing.eval offpolicy --demo --output offpolicy.json
uv run python -m llm_proxy.routing.eval offpolicy --logs logs.jsonl --target large
```

- `pareto` 对每条样本调用 `route()`，用样本中各模型的实测质量分（`quality`）和模拟
  缺陷标记（`fails_check`）计算结果，按各模型价格计算输入、输出、缓存命中读取或缓存
  写入 Token 费用。开启 `--cascade` 时，有缺陷的首轮响应会同时计首轮弱模型和由
  `plan_target_model` 选出的升级模型两次费用；共享 `session_id` 的连续轮次只有在
  继续沿用上一轮最终模型时才享受缓存读取折扣。对比对象包括路由器（开/关 Cascade）、
  每个固定单一模型、按 `escalation_prob` 扫描的两模型阈值基线，以及优先质量最高、
  并列时成本最低的 `oracle` 包络。报告标出非支配的 `(mean_cost, mean_quality)` 前沿
  点，并提供 `pareto_frontier`、`quality_at_cost_budget` 和 `cost_at_quality_target`
  函数。JSON/JSONL 格式见 `src/llm_proxy/routing/eval/README.md`。
- `offpolicy` 从只含被选中臂、`propensity`（日志策略选择概率）、`reward` 和每臂预测
  基线 `predicted_rewards` 的日志估计目标策略收益，输出 IPS（`--weight-clip` 只裁剪
  重要性权重）、自归一化 IPS（SNIPS）、双稳健估计（DR）、直接法（DM）和原始日志均值。
  `propensity` 必须在 `(0, 1]` 内；IPS/DR 能纠正偏向差臂的日志策略带来的选择偏差。

## 诊断

在 **设置 → 智能路由** 中开启**路由诊断**后，请求日志会附带候选评分卡、
信号详情、所用权重和护栏说明。每个智能路由请求都包含 `routing` 块；只要判定器运行，
`routing.judge`（闸门、影子标志、结论、分布、延迟、输入 Token、成本、错误）无论
是否开启诊断都会记录。参见[判定调用](/zh/admin/observability)。

## 运维说明

- 虚拟模型**仅支持聊天**：embeddings、图像和音频端点会拒绝它们。
- 解析出具体模型后仍会按白名单校验，因此受限于部分模型的密钥依然可以在白名单范围
  内使用 `auto`。
- 可选的隐私合规条件路由（`smart_routing.privacy`，默认 `enabled: false`，也可在
  **设置 → 智能路由** 开启）在用户消息文本（上限 `max_scan_chars`，默认 20,000 字符）中
  检测 `email`、`phone`（中国大陆手机号和 `+` 国际号码）、`cn_id_card`（校验出生日期
  合法性）、`api_key`（常见密钥前缀、PEM 私钥头、高熵 Bearer Token）、`private_ip`
  （RFC1918 与 IPv6 ULA）、通过 Luhn 校验的 `credit_card`，以及最多 32 条
  `custom_patterns` 正则（每条不超过 200 字符，配置加载时编译校验）。日志和决策里只
  记录规则 ID（`privacy=restricted(...)`），不记录命中的原文。命中后，路由器在调用
  判定器或远端 embedding 之前，将 `private_providers`（默认 `ollama`、`vllm`、
  `sglang`）和 `private_models` 覆盖的模型与 API 密钥白名单求交集。若没有合规模型，
  请求直接以 `403 allowlist_exhausted` 失败关闭（错误信息只含规则 ID），开启
  `graceful_degradation` 也不会放宽。受限决策同时带有 `constraints.allowed_models` 和
  `model-subset` 标记，Cascade 遇到白名单约束会直接拒绝升级，不会把请求发到子集之外的
  模型。六个内置规则可分别用 `detect_email`、`detect_phone`、`detect_cn_id_card`、
  `detect_api_key`、`detect_private_ip`、`detect_credit_card` 开关控制，
  `scan_all_user_turns` 决定扫描全部用户轮次还是只扫最后一轮。正则规则是启发式防护，
  不能替代正式的 DLP 审查。
- 粘性提供商状态依赖 Redis；对话级模型连续性（`previous_model`）在有无 Redis 时都可
  工作（无 Redis 时使用进程内 30 分钟 TTL LRU 缓存）。`ModelExperienceStore` 将内存中的
  经验统计变更每 5 秒批量落库一次并在关停时刷盘，不再每个请求提交一次事务。
