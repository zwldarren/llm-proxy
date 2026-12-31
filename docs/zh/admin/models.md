---
description: 配置模型映射、优先级回退与流量权重、能力标记、批量导入模型以及从 models.dev 同步定价。
---

# 模型与定价

**模型记录**就是客户端在请求里发送的 `model`：名字由你定义，映射到一个或多个提供商，并附带能力标记、上下文长度和价格。

![模型配置](../../screenshots/models.png)

## 模型记录的构成

| 部分 | 作用 |
| --- | --- |
| **名称** | 面向客户端的别名（例如 `gpt-5.6-luna`）。唯一，只做精确匹配（不支持通配符） |
| **提供商映射** | 每个能服务该模型的提供商一条：`provider_name`、上游的 `provider_model_name`、`priority` 和 `weight` |
| **能力标记** | `supports_images`（视觉）、`supports_audio_input`、`supports_video_input`、`supports_image_generation`、`supports_tts`、`supports_stt`、`supports_embedding`、`supports_rerank`、`supports_realtime`、`supports_systemone`（决策模型） |
| **目录元数据** | `context_length`、`max_output_tokens`、系列、发布日期、知识截止时间，以及 models.dev 属性（`attachment`、`reasoning`、`tool_call`、`structured_output`、`temperature`、`open_weights`、`status`） |
| **定价** | 模型级费率，可按映射覆盖（见下文） |
| **参数覆盖** | 由提供商配置 → 模型 → 映射逐层注入的额外参数（越具体越优先） |
| **重试/超时** | `max_retries` 覆盖该模型的全局默认值 |
| **智能路由字段** | `auto_eligible`、`quality_tier`（可选覆盖：`economy`/`balanced`/`premium`）、`routing_assignments`、`routing_effort_by_tier`、`routing_capabilities`（可选的分领域能力先验）、`routing_benchmark_slug`（可选的同步基准目标覆盖）、`supports_tools`，仅在开启[智能路由](/zh/api/routing)时使用 |

并非每个标记都会在请求路径上强制检查：`supports_images`、`supports_audio_input`、`supports_video_input` 与 `context_length` 用于筛选智能路由候选，`supports_tools: false` 会把模型排除在携带 `tools` 的请求之外（`null` 视为支持工具调用），`supports_realtime` 在 Realtime WebSocket 上强制检查，`supports_rerank` 限制 `/v1/rerank`（缺少该标记返回 `400`），`supports_systemone` 限制 `/v1/systemone` 和 `/v1/decisions`。其余标记（`supports_image_generation`、`supports_tts`、`supports_stt`、`supports_embedding`）仅用于目录和界面展示，对应的音频与图像端点不会按这些标记拦截请求。

将模型设为 `auto_eligible` 即可加入智能路由候选池，不需要再填写其他路由字段。模型表单**路由**标签页中的 `quality_tier` 与 `routing_capabilities` 位于默认折叠的**高级路由覆盖项**区域；当前生效档位摘要行中的基准目标可以点击后直接输入覆盖。默认情况下代理会按模型名与上游模型名匹配 OpenRouter 目录条目；如果自动匹配到了错误的条目（例如本地别名 `deepseek-v4.1-flash` 实际对应上游 `deepseek-v4.1-flash-1214`），可把 `routing_benchmark_slug` 设为应使用的 OpenRouter 模型 ID。显式目标会独占生效：如果当前目录中找不到该目标，模型不会获得同步先验，也不会静默回退到自动匹配。`quality_tier` 保持未设置（界面显示「自动」）时，路由器会在 `auto_eligible` 池内按基准测试总分排序推断档位：优先使用手动设置的 `routing_capabilities.overall`，否则使用自动同步的基准总分先验（存在 Artificial Analysis Intelligence Index 时优先使用，否则使用校准回退估计）。没有总分先验的模型按未标注模型间的价格排名补位；整个池都没有总分先验时只按价格分位：只有一个未标注模型为 `economy`，两个分为 `economy`/`premium`，三个及以上按价格三等分为 `economy`/`balanced`/`premium`。显式设置 `quality_tier` 会覆盖推断结果，并继续用于 `fast`/`best` 的档位限制、Cascade 升级阶梯（`served_qualities`）和升级排序。`routing_capabilities` 只覆盖你填写的任务领域，`overall` 覆盖用于排序的同步总分；`routing_benchmark_slug` 则用来更换提供同步先验的基准目标，无需手动抄写分数。

## 提供商优先级、权重与回退 {#provider-priority-and-fallback}

- 候选按映射上的 `priority` 分组（越高越优先）。先尝试最高的非空组，再依次尝试其余各组。
- 映射上的 **`weight`**（默认 `1`）在同优先级组内决定排序，权重 `0` 保留为最后兜底，只要还有正权重映射可用就不会选中它。支持浮点数（如 `1.5`）。
- 权重的计算方式随[提供商选择策略](/zh/admin/settings#provider-selection)而定：`random` 按权重比例抽样（权重 `2` 与 `1` 并存时，`2` 被选中的次数是 `1` 的两倍）；`session_sticky` 将权重计入会话哈希（同一会话仍保持确定，比例体现在不同会话之间）；`cost_optimized` 和 `balanced` 把打分除以权重（权重 `2` 可容忍两倍于权重 `1` 的价格或综合分）。
- 同一组内由全局选择策略决定顺序（默认 `session_sticky`，可选 `random`、`cost_optimized`、`balanced`）。
- 每个映射在单次请求中只尝试一次。失败后先在提供商内部重试（`max_retries`），再跨提供商回退（`max_fallback_attempts`）。
- 配置了多个 [API 密钥](/zh/admin/providers#multiple-keys-per-provider) 的提供商会在密钥级失败（`401`、`402`、`403`、`429`）时先在映射内部轮换密钥，再离开该映射。密钥重试不占用 `max_fallback_attempts`，也不计为提供商回退；提供商级或请求级错误不会轮换密钥。
- 只要还有映射可试，任何提供商错误都会回退到下一个，因为上游有时会错报错误（例如上下文超限返回泛泛的 `400`）。
- `408`、`429`、`500`、`502`、`503`、`504` 以及网络/超时错误会先重试再回退；其他错误直接切到下一个提供商。

## 定价 {#pricing}

所有价格以**美元**计。除特别说明外，费率按每 1M Token 计算：

| 字段 | 单位 |
| --- | --- |
| `input_cost_per_1m`、`output_cost_per_1m` | Token |
| `cached_read_cost_per_1m`、`cached_write_cost_per_1m` | Token（缓存命中/写入） |
| `cached_write_long_cost_per_1m` | Token（长存活时间缓存写入，例如 OpenAI 的 12 小时写入） |
| `reasoning_cost_per_1m` | 推理/思考 Token |
| `audio_input_cost_per_1m`、`audio_output_cost_per_1m` | Token |
| `image_input_cost_per_1m` | Token |
| `cost_per_image` | 每张生成的图像 |
| `audio_cost_per_minute` | STT 时长 |
| `tts_cost_per_1m_chars` | TTS 字符数 |
| `web_search_cost_per_1k` | 联网搜索请求数 |

计费规则：

- 取值顺序：映射费率逐字段优先于模型级费率；提供商级 `pricing_tiers` 优先于模型级分层。
- 上下文档位（`pricing_tiers`）按输入 Token 阈值计费：命中满足 `threshold <= 输入 token` 的最高一档，未设置的维度沿用基础费率。阈值必须唯一。按单位计费的项目（图像、音频分钟、TTS 字符、搜索次数）不分层。
- 时间窗口（`pricing_time_windows`）用于高峰/低谷定价。每个窗口包含 `HH:MM` 格式的 `start`/`end`、可选的 `days`（ISO 星期，留空表示每天）和 IANA `timezone`（默认 `UTC`）。按窗口所在时区的请求**开始时间**匹配；`end` 等于或早于 `start` 表示跨午夜，`days` 指窗口开始的那一天。不在任何窗口内的请求按基础费率计费。窗口在 UTC 时间上不能重叠。控制台会把时区、起始日和费率相同的多个区间合并为一个时段组编辑。models.dev 不提供按时段定价，需手动录入。
- 服务层级（`service_tier_pricing`）将模式名（`flex`、`priority` 等）映射到费率，按请求的 `service_tier` 选取（提供商回报的层级优先于请求指定的层级）。未配置的层级沿用前面各层叠加后的费率。数据同步自 models.dev 的 `experimental.modes`。
- 提供商覆盖：对于分层、时间窗口和服务层级，提供商映射支持三种状态：未设置/`null` 沿用模型级配置，非空值覆盖它，空列表/空映射则为该提供商关闭该层叠加。
- 叠加顺序：基础费率 → 上下文档位 → 时间窗口 → 服务层级。每层只替换其设置的维度，并对整个请求重新计价。
- 推理 Token 计入 `output_tokens`；设置了 `reasoning_cost_per_1m` 时单独拆出按该费率计费，否则按输出费率计费。
- 缓存 Token 从基础输入费率改按缓存读/写费率计价，净差额记为 `cache_savings_usd`（读取省下的减去写入多出的部分，写入多于读取时可为负数）。未配置基础输入费率时，缓存 Token 直接按缓存费率计费。
- 缓存写入按存活时间拆分：`cached_write_cost_per_1m` 用于默认存活时间写入，`cached_write_long_cost_per_1m` 用于长存活时间写入（如 OpenAI 的 12 小时缓存）。未设置长时费率时，全部写入按默认费率计费。
- 音频/图像 Token 在配置了专属费率时会从 prompt/completion Token 中拆出，不会重复计费。
- `openrouter` 和 `nanogpt` 上报的成本直接替换计算结果。
- `cost_usd = null` 表示未知，不代表免费：没有可计费用量或未配置任何费率时为 `null`。没有上游用量的聊天请求会先估算 Token 再计价。

### 从 models.dev 同步

模型页面上的**从 models.dev 同步**对话框包含**定价**（按提供商映射）和**能力**（按模型）两个标签页。打开对话框时同时加载两份预览，并显示各自会改动的行数。如果其中一个标签页加载失败，会在该页内显示错误和重试按钮，不影响另一个标签页。

- **定价**按 `provider_model_name` 匹配（匹配不到时回退到代理模型名）。每行都可以切换目录来源预览将写入的值，点击费率可手动修改。
- **能力**按「旧值 → 新值」列出每个变动字段。

每行都会标注变更类型：**新增**与**补全**只填写未配置的值，**覆盖**会替换或清空已有值。默认只勾选**新增**与**补全**，底部栏会提示还有多少**覆盖**行未勾选。未勾选的行会被跳过。

底部栏汇总将写入的行数（「3 行将被写入」）。点击**应用**后会就地展开确认，列出受影响的映射和模型，确认后一次性写入两个标签页。

定价同步只写入**映射级**费率，不改动模型级费率。同步会拉取推理 Token 费率、各上下文档位的推理费率和服务层级价格，不会改动手动配置的 `pricing_time_windows`。目录中缺失的数据不计为变更。

## 模型列表 {#model-list}

列表的**模型分组方式**可选**按提供商**、**按品牌**或**不分组**。选按提供商时，一个模型会在每个映射的提供商下各出现一次；不分组时只出现一行。勾选框支持 Shift 选取区间，选中后出现批量操作栏，显示已选数量以及**批量编辑**、**批量删除**。

### 从上游导入模型 {#import-models}

**从上游导入**会先拉取提供商的模型目录并预览，确认后才写入。每一行带状态标记：**新模型**、
**将合并提供商**（名称已存在，会给它加上这条映射）、**已映射该提供商**、**已存在**、
名称超过 100 字符或**重名跳过**。

| 选项 | 作用 |
| --- | --- |
| **跳过已存在** | 名称已存在的模型保持不动 |
| **合并为提供商** | 不跳过，而是给已有模型加上这个提供商的映射 |
| **模型名称前缀** / **去除组织前缀** | 重命名导入的模型，避免和手写别名冲突 |
| **自动填充上下文、价格与能力** | 用上游目录为新模型填入元数据 |

导入只会新建模型和添加映射，不会覆盖你已经配置的字段。结果会分别报告新建、合并、
跳过和失败的数量。

### 批量编辑与删除 {#batch-edit}

**批量编辑**分**提供商**、**能力与元数据**、**路由与策略**三个标签页，只应用你改动的字段；
留在**保持不变**的字段保留每个模型自己的值。提供商操作有添加、移除和更新优先级：
某个模型如果会被移除唯一的映射，会作为失败上报，而不是留下没有上游的模型；
上游名称模板里的 `{name}` 会替换成每个模型的名字。

**批量删除**会先确认并列出将删除的模型数量，失败按模型单独上报，不会中断整批。

## 客户端能看到什么

| 入口 | 内容 |
| --- | --- |
| `GET /v1/models` | 面向客户端的列表：每个已配置的模型名及最高优先级提供商。默认公开；开启**模型列表需要 API 密钥**后需要 API 密钥，并按密钥白名单过滤。开启智能路由时包含 `auto`/`fast`/`best` |
| **模型**页面（管理员） | 完整的管理视图 |
| **模型**页面（查看者） | 该账户可用模型的只读目录 |

## 相关

- [提供商](/zh/admin/providers)：这些模型指向的上游
- [虚拟模型与路由](/zh/api/routing)：`auto`/`fast`/`best`
- [成本控制](/zh/guides/cost-control)：价格、预算与执行
