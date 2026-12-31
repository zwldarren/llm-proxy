---
description: 在控制台添加并测试 OpenAI、Anthropic、Gemini、DeepSeek、Ollama、vLLM、OpenRouter 与兼容 OpenAI 的上游提供商，支持热重载。
---

# 提供商

提供商由一个上游端点和对应凭据组成。提供商与客户端看到的模型名相互独立，你可以添加多个提供同一模型的提供商，由回退和优先级决定谁来应答。

![提供商页面](../../screenshots/providers.png)

## 添加提供商

点击 **提供商 → 添加提供商**，填写以下字段：

| 字段 | 说明 |
| --- | --- |
| **名称** | 唯一标识，模型映射通过它来引用（例如 `openai-prod`） |
| **类型** | 内置提供商类型之一（见下表） |
| **API 密钥** | 可配置多个上游密钥，每个可含标签、权重和启用开关。多数类型必填；`ollama`、`vllm`、`sglang` 不需要 |
| **Base URL** | 按类型预填。`openai-compatible` **必填**。末尾斜杠会被自动去掉 |
| **图标 URL** | 可选，显示在控制台提供商旁边的图标。必须是公网 `http:` 或 `https:` URL，私有地址和回环地址会被拒绝 |
| **Gemini Interactions** | 仅 `gemini` 类型：改用 Google 的 Interactions API 代替 `generateContent`。提供商列表中会显示 **Interactions** 徽标 |
| **Gemini 模型系列覆盖** | 仅 `gemini` 类型，通过 API `metadata.model_family_overrides` 设置：把精确的模型 ID 映射到某个 Gemini 系列版本（例如 `{"gemini-flash-latest": "4.0"}`），作用于 `generateContent`。当模型 ID 不含 `gemini-X.Y` 片段（如 Google 别名或聚合站昵称）时使用；未设置时，代理发送 `thinkingLevel`，并在 schema、签名与采样参数上回退到旧版兼容形态。取值需为 `"4.0"`、`"3.8"` 这类版本号。对 Interactions API 无效 |
| **自定义请求头** | 额外发送给上游的请求头（例如租户或组织标识头）。同名请求头优先于其他来源 |
| **应用归属** | 仅 `openrouter` 类型：应用 URL（`HTTP-Referer`）、名称、市场分类和榜单可见性。未填项默认归功于 LLM Proxy 项目 |
| **端点基础 URL** | 按端点覆盖；URL 原样使用，不会拼接端点路径 |
| **原生联网搜索** | 上游自带联网搜索工具时开启，代理会透传 `web_search` 工具，不再自行拦截 |

提供商 API 密钥在控制台中会被遮蔽，编辑对话框显示每个密钥的掩码值，并可逐个显示或轮换。如需读回单个密钥，调用经过审计的
`POST /api/config/providers/{name}/keys/{key_id}/reveal` 端点；旧的
`POST /api/config/providers/{name}/api-key/reveal` 返回首个密钥。密钥落盘时使用 `ENCRYPTION_KEY` 加密，轮换该环境变量会让已存储的密钥无法解密。

## 每个提供商多个密钥 {#multiple-keys-per-provider}

一个提供商可以配置多个上游密钥，可在提供商对话框中编辑，或通过创建/更新提供商 API 的 `api_keys` 提交。每条包含可选的**标签**（用于日志和控制台显示）、密钥值、**权重**（默认 `1`，`0` 仅作最后兜底）和**启用**开关。停用的密钥不会被选中。旧的单个 `api_key` 字段仍然支持；同一次请求中只能提交 `api_key` 或 `api_keys` 之一。更新时提交完整的目标密钥列表：带 `id` 的条目未提供新值时保留原密钥，缺失的 id 会被删除，不带 id 的条目必须提供密钥。标签仅用于显示，不要求唯一。

密钥只切分所属提供商映射自身的流量，不改变映射的 `priority`、`weight` 以及跨提供商回退顺序。在提供商内部：

- **会话亲和。** 请求带会话键时（与 `session_sticky` 策略使用同一会话标识），密钥按加权 rendezvous 哈希排序：同一会话在密钥健康时固定使用同一密钥，权重体现在不同会话之间。不增加 Redis 往返。
- **轮询。** 没有会话键的请求使用进程内平滑加权轮询计数器轮转首选密钥，使分配随时间符合密钥权重。
- **密钥级失败。** `401`/`403` 冷却 900 秒，`402` 冷却 300 秒，`429` 优先使用上游 `Retry-After`（封顶 1800 秒），否则默认冷却 60 秒；默认时长带 ±10% 抖动。冷却中的密钥会被跳过，请求先在同一提供商的其它密钥上重试，再进入提供商回退。这些密钥尝试不占用 `max_fallback_attempts`，也不计入 `fallback_count`，而是记录在日志元数据的 `key_attempts` 中。
- **提供商级与请求错误。** 网络错误、超时、`5xx` 和流式失败直接回退到下一个提供商映射，不冷却密钥。`400`、`422` 等请求错误不会轮换密钥。流式响应一旦向客户端发出首字节就不再更换密钥。
- **状态保存在进程内。** 冷却状态和轮询计数器位于各 worker 内存中，重启后清零。配置重载会保留未改动密钥的冷却状态并清理已删除的密钥；替换某个密钥的明文会清除该密钥的冷却。提供商详情显示当前 worker 的冷却状态，`POST /api/config/providers/{name}/keys/{key_id}/reset` 可清除单个密钥的冷却。

请求日志和用量记录会写入实际服务请求的 `provider_key_id` 和 `provider_key_label`，不会记录明文密钥。批量任务在提交时绑定选中的密钥，之后轮询和取结果复用该密钥。内部调用（路由判定器、System One、Token 计数）和模型发现遵循同一套密钥选择与冷却规则。`openai-chatgpt` OAuth 提供商不使用 API 密钥。联网搜索使用独立的凭据体系，不属于提供商密钥环。

## 提供商类型

| 类型 | 上游协议 | 默认 Base URL |
| --- | --- | --- |
| `openai` | Chat Completions + Responses | `https://api.openai.com/v1` |
| `openai-chatgpt` | OpenAI Responses（OAuth，ChatGPT 套餐额度） | `https://api.openai.com/v1` |
| `anthropic` | Anthropic Messages（`x-api-key`、`anthropic-version: 2023-06-01`） | `https://api.anthropic.com` |
| `openai-compatible` | Chat Completions（通用；**必须提供 base URL**） | — |
| `gemini` | Google `generateContent`（`x-goog-api-key`） | `https://generativelanguage.googleapis.com/v1beta` |
| `ollama` | 原生 Ollama（`/api/chat`、`/api/tags`）+ OpenAI 兼容语音（`/v1/audio/speech`） | `http://localhost:11434` |
| `ollama-cloud` | 原生 Ollama（`/api/chat`、`/api/tags`）+ OpenAI 兼容语音（`/v1/audio/speech`），云端直连（需要 API 密钥） | `https://ollama.com` |
| `vllm` | Chat Completions | `http://localhost:8000/v1` |
| `sglang` | Chat Completions | `http://localhost:30000/v1` |
| `deepseek` | Chat Completions + 原生 Anthropic/Responses | `https://api.deepseek.com/v1` |
| `xai` | Chat Completions + 原生 Responses | `https://api.x.ai/v1` |
| `zai` | Chat Completions（GLM 布局） | `https://api.z.ai/api/paas/v4` |
| `zai-coding` | Chat Completions + 原生 Anthropic/Responses | `https://api.z.ai/api/coding/paas/v4` |
| `zhipu` | Chat Completions + 原生 Anthropic | `https://open.bigmodel.cn/api/paas/v4` |
| `zhipu-coding` | Chat Completions + 原生 Anthropic/Responses | `https://open.bigmodel.cn/api/coding/paas/v4` |
| `moonshot` | Chat Completions + 原生 Anthropic | `https://api.moonshot.ai/v1` |
| `kimi-code` | Chat Completions + 原生 Anthropic | `https://api.kimi.com/coding/v1` |
| `minimax` | Chat Completions + 原生 Anthropic/Responses | `https://api.minimax.io/v1` |
| `qwen` | Chat Completions + 原生 Anthropic/Responses | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `qwen-intl` | 与 `qwen` 相同（国际版密钥绑定区域） | `https://dashscope-intl.aliyuncs.com/compatible-mode/v1` |
| `openrouter` | Chat Completions + 原生 Responses | `https://openrouter.ai/api/v1` |
| `chutes` | Chat Completions | `https://llm.chutes.ai/v1` |
| `mistral` | Chat Completions | `https://api.mistral.ai/v1` |
| `cohere` | 原生 Cohere v2（`/v2/chat`、`/v2/embed`、`/v2/rerank`、`/v2/audio/transcriptions`） | `https://api.cohere.com` |
| `nanogpt` | Chat Completions | `https://api.nano-gpt.com/api/v1` |
| `opencode-zen` | 按模型选择方言：Chat Completions / Anthropic / Responses / Google / System One（见下文） | `https://opencode.ai/inference` |
| `opencode-go` | 同一网关，订阅线路（自有模型目录） | `https://opencode.ai/inference/go` |
| `command-code` | 按模型选择方言：Chat Completions / Anthropic / Responses / System One（见下文） | `https://api.commandcode.ai/provider/v1` |
| `open-design` | Chat Completions + 原生 Anthropic/Responses | `https://amr-link.open-design.ai/v1` |

**原生协议**指客户端协议与上游一致时，代理把请求原样转发给该上游（Anthropic 客户端发往原生 Anthropic 提供商，Responses 客户端发往原生 Responses 提供商），保留翻译层本来会规整掉的字段。`vllm` 和 `sglang` 可通过提供商元数据 `native_passthrough: true` 按提供商开启。

### 推理凭据的准入

提供商类型描述的就是该厂商自己的端点，因此代理按提供商类型决定思考签名、加密推理数据和
thought signature 的回放规则：真正的 Anthropic 会校验签名；DeepSeek/Kimi 的 Anthropic
兼容端点要求块存在但不校验签名值；DeepSeek 的 `/responses` 只读取明文。由其他厂商签发的
凭据会被丢弃，而不是回放（见[推理](../api/tools.md)）。

如果你把某个提供商类型指向了别的实现（例如用 `anthropic` 类型对接第三方的 Anthropic 兼容
端点），就在提供商元数据里说明适用哪套规则：

```json
{ "reasoning_admission": "tolerant" }
```

- `tolerant`：工具轮保留 thinking 块，去掉端点未签发的签名。适用于不校验签名的
  Anthropic 兼容端点。
- `strict`：只有当签名由该端点签发时才回放 thinking 块，否则丢弃整块。适用于默认规则为
  宽松、但实际会校验签名的端点。

成本上报：`openrouter` 和 `nanogpt` 会返回自己的成本数字，代理直接记录这些数字，不按 Token 价格自行计算。

### OpenAI (ChatGPT OAuth)（`openai-chatgpt`）

使用 `openai-chatgpt` 提供商类型可以通过 OpenAI 官方的 **Sign in with ChatGPT** OAuth 2.0 / OIDC 流程（`chatgpt.tokens.use.direct`）完成登录，直接消耗符合条件的 ChatGPT 套餐额度（Plus、Pro 或 Business），无需平台 API 密钥。

- 动态客户端注册：默认情况下，首次登录会发起动态注册并保存 OpenAI 签发的 `client_id`，用于后续令牌刷新和重新授权。你也可以在 **OAuth 选项** 中手动填入静态 `client_id` 和 `client_secret`。
- 本地与远程回调：在 `localhost` 或 `127.0.0.1` 访问控制台时，弹窗会自动完成授权。远程部署时，将回调地址设为本地回环地址（例如 `http://127.0.0.1:1455/auth/callback`），再把浏览器跳转后的完整 URL 粘贴回对话框的 **回调 URL** 输入框。
- 套餐直连接口要求：上游请求发往 `POST /v1/responses`，并携带 `stream: true` 与 `store: false`。客户端的非流式请求会在代理侧聚合上游流后返回完整 JSON 响应。
- Responses 兼容修复：代理会移除该接口不接受的字段，包括 `max_output_tokens`、`temperature`、`top_p`、`metadata`、`previous_response_id` 和 `conversation`，因此输出长度和采样使用上游默认值。代理还会把 `system` 输入消息改写为 `developer`，转换或移除不支持的 Responses item 和工具，并清理指向已删除工具的 `tool_choice`。
- 令牌生命周期：访问令牌（约 1 小时）与轮换刷新令牌（约 30 天）落盘加密存储，并在临近过期或上游返回 `401` 时自动刷新。
- 模型列表：拉取模型时携带 OAuth 访问令牌请求 `GET /v1/models`，返回当前已登录账号可见的模型目录。

### 在「提供商」和「使用统计」页面查看订阅额度与预估

支持上游额度或余额查询的提供商类型（`command-code`、`kimi-code`、`opencode-go`、`openai-chatgpt`、`deepseek`、`openrouter`、`ollama-cloud`）在控制台中有两处入口（仅管理员可见）：

- **提供商**（`/config/providers`）列表上方显示完整的 **订阅额度与预估** 区块，包含各窗口进度条、余额、预估消耗和单卡详情。它只查询支持额度查询的提供商，窗口按上游自身的周期重置，不受仪表盘日期筛选影响。每个窗口在进度条上方显示剩余百分比，下方并排展示重置倒计时（或重置周期）与预计耗尽时间（用量数据足够时才显示）；按模型的额度折算明细默认折叠、点击展开，用量折算汇总固定在各卡底部对齐展示。账户余额排在窗口之前且只显示一次，同时作为窗口和余额上报的密钥限额也只展示一次。右上角 **刷新** 按钮会跳过 60 秒缓存、一次性重新拉取所有列出的提供商，旁边的箭头按钮可折叠或展开该区块。
- **使用统计**（`/`）在提供商标签行下方放一条紧凑的 **订阅额度与预估** 摘要条，既不挤占首屏图表，又能一眼看到额度余量。每个提供商显示为一个小标签，附带剩余百分比或余额；上游拒绝凭据时只显示简短的不可用提示，不展开错误详情。点击标签或 **详情** 会跳转到 **提供商** 页面查看完整面板。当没有配置支持配额查询的提供商时，摘要条自动隐藏。

| 提供商类型 | 上游数据来源 | 显示内容 |
| --- | --- | --- |
| `opencode-go` | 使用提供商 API 密钥请求 `GET <base>/v1/usage`（如 `https://opencode.ai/inference/go/v1/usage`） | `rolling`（5 小时）、`weekly`、`monthly` 三个窗口的已用比例与重置时间。上游返回 `403` 时提示无有效订阅。 |
| `command-code` | `api.commandcode.ai` 的 `GET /alpha/billing/credits` 和 `GET /alpha/billing/subscriptions` | 月度额度、额外额度、套餐名称和 5 小时 / 每周消费窗口。订阅详情接口超时或失败时仍正常显示额度和窗口。 |
| `kimi-code` | 使用提供商 API 密钥请求 `GET <base>/usages`（默认 `https://api.kimi.com/coding/v1/usages`） | 5 小时窗口以及每周或每月订阅窗口（取决于套餐）。返回比例格式（`usages.limit_5h`、`limit_7d`、`limit_month_total`）时以比例字段为准；旧版计数格式（`usage` 与 `limits[]`）作为兼容回退。`limit_month_code` 份额、非窗口计数器 `totalQuota` 和按量付费的 booster 钱包不显示。 |
| `deepseek` | `GET /user/balance`（自动从 `base_url` 去掉末尾 `/v1`） | 按币种（`CNY`、`USD`）的可用余额、赠送与充值拆分，以及当前余额是否足够调用 API。 |
| `openrouter` | `GET /api/v1/credits` 和 `GET /api/v1/key` | 密钥有权限时显示账户总余额（`total_credits - total_usage`）和单密钥限额。普通推理密钥访问 `/credits` 常返回 `403`，此时控制台明确提示账户余额不可见，并仅在设置了单密钥限额或预算时展示密钥限额；查看账户总余额需使用管理密钥或组织管理员密钥。 |
| `openai-chatgpt` | `GET /backend-api/wham/usage`（先用 Codex 伴随令牌核验 `/chatpass/apps` 注册项） | 通过可选的 Codex 伴随登录读取共享套餐窗口，或跳转到 ChatGPT 设置查看。上游未给 `reset_at` 时用 `reset_after_seconds` 推算重置时间；额度点数（`credits`）按点数显示，不当作美元。 |
| `ollama-cloud` | `GET /api/balance` | 新计划显示月度额度（`allowance_usd` 内的剩余 `balance_usd`，在周期结束时重置）和加购额度。旧计划显示会话与每周剩余百分比窗口，以及加购额度。 |

::: warning OpenAI（Sign in with ChatGPT）额度查询限制
OpenAI 不允许 Sign in with ChatGPT（`chatgpt.tokens.use.direct`）令牌查询剩余套餐额度。用这类令牌请求 `chatgpt.com/backend-api/wham/usage` 会返回 `401`，`/v1/responses` 的响应也不携带套餐限额请求头。这一限制来自 OpenAI 官方策略。
:::

未做额外配置时，控制台会如实说明这一限制，并提供直达 [ChatGPT 设置 → 使用统计](https://chatgpt.com/settings/usage) 的链接。

如果你希望在控制台内直接看到共享的 ChatGPT 套餐窗口（5 小时、每周以及额度余额），可以在 **提供商** 页面 **订阅额度与预估** 面板中该提供商的卡片里绑定一个**用于查询额度的 Codex 登录**：

1. 点击「绑定 Codex 登录」，在打开的页面中登录**与此提供商的 ChatGPT 登录相同的 ChatGPT 账号和工作区**。
2. 授权后浏览器会跳转到 `http://localhost:1455/auth/callback`，页面打不开属于正常现象。复制地址栏中的完整 URL。
3. 把 URL 粘贴到回调输入框，点击「绑定」。

代理如何保证数字准确：

- Codex 伴随令牌仅用于向 `chatgpt.com/backend-api/wham/usage/chatpass/apps` 和 `/wham/usage` 发起只读 `GET` 请求。推理请求继续使用你的 Sign in with ChatGPT 令牌发往 `api.openai.com`，后者绝不会被发送到 `chatgpt.com`。
- 显示数字之前，代理会在 `/chatpass/apps` 中校验是否存在且仅存在一个与当前提供商 `client_id` 匹配的注册项。匹配不到、匹配到多个（例如绑定了另一个 ChatGPT 账号的 Codex 登录）或应用列表分页无法完整核验时，控制台拒绝展示其他账号的额度并给出提示（可在「详情」中展开上游原因）；伴随接口返回 `401` 或 `403` 时会先强制刷新一次令牌再重试。
- Codex 伴随令牌加密存储并自动刷新，点击「解绑」即删除。在 ChatGPT 设置中为特定客户端单独设置的限额与共享套餐窗口相互独立，仍需在 ChatGPT 设置中调整。

### 基于用量的额度估算

只提供百分比窗口的套餐（例如 Ollama Cloud 旧计划的会话 / 每周窗口，或 ChatGPT 套餐窗口）不会返回具体金额。代理会把 `usage_records` 中已记录的用量按已配置的 API 模型价格折算，并在每次额度响应中附带 `estimate`：

- 最近 24 小时、7 天和 30 天的等价 API 消耗、请求数与 Token 数，以及 7 天（或 24 小时）消耗速率和 30 天预计消耗。
- 百分比窗口按模型建模的额度消耗。订阅套餐中不同模型消耗额度的速率可能不同，因此同一个窗口能折算出的等价 API 金额也不同，例如模型 A 是 $1000、模型 B 是 $1500。每次刷新额度时会把当前窗口百分比和距上次刷新期间各模型的用量记录到 `provider_quota_observations`；代理再根据观察到的百分比变化和各模型的等价 API 消耗，用带 API 价格先验的非负岭回归拟合每个模型的“百分比 / 美元”权重，并在 `models` 中按模型给出整窗等价额度、剩余等价金额、权重以及是否来自校准。
- 窗口整体按当前模型组合给出等价额度和剩余金额、按模型权重加权的每日百分比消耗，以及与重置时间比较的预计耗尽时间。预计耗尽使用加权百分比消耗而不是原始 API 金额，因为切换模型会改变额度耗尽的快慢。
- 对已有美元余额且能匹配窗口限额的条目，使用校准后的额度消耗速率预计耗尽；无法校准时回退到最近的 API 金额消耗速率，并给出能匹配到的窗口重置时间。

即使上游完全不提供数字额度，**提供商** 页面 **订阅额度与预估** 面板中的提供商卡片也会展示估算结果。窗口的折算金额与估算依据放在「本窗折算」及其旁的提示气泡里（整窗折算在可计算时直接并排显示），不再堆砌技术标签。在观察数据尚未区分不同模型的权重之前，窗口会使用低置信度的混合先验（`basis` 为 `blended_mix` 而非 `model_calibrated`，`calibration_pairs` 表示参与拟合的区间数量）。估算依赖已配置的模型定价：无法解析价格的用量会计入 `unpriced_requests`，只统计 Token 数量而不折算美元。

管理接口（均需管理员权限）：

- `GET /api/config/providers/{name}/quota`（加 `?force=true` 跳过缓存）
- `POST /api/config/providers/{name}/quota/refresh`
- 伴随登录接口：`GET /api/config/providers/{name}/quota/companion/status`、`POST .../companion/start`、`POST .../companion/complete`、`DELETE .../companion`。

### OpenCode（`opencode-zen` / `opencode-go`）

接入 OpenCode 网关请使用专用的 `opencode-zen` 或 `opencode-go` 类型。通用的 `openai-compatible` 提供商不会发送网关要求的身份头和会话头。

OpenCode 网关背后包含多个使用不同协议的模型系列。协议是按模型从 models.dev 目录（缓存 6 小时）中读取的数据 —— 目录自带的 `provider.npm` 标记，而不是根据模型名猜测。代理在决定如何翻译请求之前就完成解析，因此 Chat Completions 客户端请求一个 Responses 原生模型时，会被翻译到 Responses 线上，而不是走网关的 Chat Completions 桥。Claude 模型走 Anthropic Messages，GPT/Grok/Muse 走 OpenAI Responses，Gemini 走 `generateContent`，Jev 走 System One（仅 `/v1/systemone` 端点，聊天请求会被拒绝），其余走 Chat Completions —— 这是每条线路对每个模型都提供的唯一协议，因此也是目录中没有该模型时的回落选择。

- 线路：`opencode-zen` 是 Console 按量付费线路（`https://opencode.ai/inference`），`opencode-go` 是订阅线路（`https://opencode.ai/inference/go`），两条线路的模型目录不同。每条线路根路径下按协议分段（`/openai/v1`、`/anthropic/v1`、`/google/v1beta`、`/systemone/v1`，模型列表位于 `<root>/v1/models`）。旧的扁平根路径（`https://opencode.ai/zen/v1`、`https://opencode.ai/zen/go/v1`）和旧 Console 根路径（`https://opencode.ai/inference/v1`）仍可通过 **Base URL** 使用。
- 请求头：统一发送 `Authorization: Bearer`，并在需要时附带对应协议的鉴权头（Anthropic 用 `x-api-key`，Google 用 `x-goog-api-key`）。默认发送身份头（`x-opencode-client`、`x-opencode-project`、按会话固定的 `x-opencode-session`、每次请求新生成的 `x-opencode-request`）。Zen 线路保留 `User-Agent: opencode/...` 以满足免费额度要求，Go 线路发送 `User-Agent: llm-proxy/<version>`。这些头均可通过**自定义请求头**覆盖（包括设为空值）。
- 会话亲和：`x-opencode-session` 标识同一段对话，便于 OpenCode 固定后端并复用提示缓存。代理按顺序取用客户端会话头（`x-opencode-session`、`x-claude-code-session-id`、Codex `session_id` / `thread-id`、`x-session-affinity`、`x-deepseek-harness-session-id`、`agent-session-id`、`x-amp-thread-id`）、请求体 `session_id` / `conversation_id` / `thread_id`、Anthropic `metadata.user_id` 或 `prompt_cache_key`，最后取首条真实用户消息的确定性指纹（自动剥离 Copilot 风格的 `<environment_info>` / `<context>` 块）。在**自定义请求头**中设置 `x-opencode-session` 可固定 ID 并关闭按对话亲和。
- 自愈：当网关以模型相关的 400 或 404 拒绝请求时，代理会在本次请求内改用其余协议重试（优先 Chat Completions）。不会记住任何结果：目录是唯一的依据，纠正后的目录条目在下一次请求即生效。
- 模型列表：`/v1/models` 只返回裸 ID，显示名、上下文窗口和定价从 models.dev 目录补充。把提供商元数据 `opencode_catalog_url` 设为镜像 URL 可固定目录，设为空值则关闭目录查询。

### Command Code（`command-code`）

接入 Command Code 的 Provider API 请使用 `command-code` 类型
（`https://api.commandcode.ai/provider/v1`）。同一个根路径提供 Chat Completions
（`/chat/completions`）、OpenAI Responses（`/responses`）、Anthropic Messages
（`/messages`）、System One（`/systemone`）和模型列表（`/models`）。API 访问需要包含
Provider API 权限的付费套餐：Go 套餐仅限 CLI，GOAT、Pro 和 Max 才包含 Provider API。

`/models` 的每个条目都带有 `supported_endpoints` 字段，代理会缓存 6 小时，并把它作为
该模型支持哪些协议的权威依据：Claude 模型只应答 `/messages`，GLM-5.3 Flash 同时应答
Chat 与 Messages，大多数开源模型和 GPT 模型应答 Chat 与 Responses。代理按客户端协议
在模型支持的协议中选择：Anthropic 客户端优先走 Messages，OpenResponses 客户端走
Responses，OpenAI Chat 客户端走 Chat；客户端协议不在支持列表中时，请求会被翻译到该模型
支持的最通用协议。当网关以与模型相关的 400 或 404 拒绝请求时，代理会在本次请求内改用
其余受支持的协议重试（Chat、Messages、Responses），不记住任何结果。`typesafe/jev` 模型
属于 System One：把这类模型发到 `/v1/systemone` 或 `/v1/decisions`，chat 请求会被拒绝
并给出提示。

Chat、Responses 与 Messages 请求都必须携带按对话固定的 `CommandCode-Session-Id` 请求头。
代理按顺序解析该值：客户端会话头（`commandcode-session-id`、`x-claude-code-session-id`、
Codex `session_id` / `thread-id`、`x-session-affinity`、`agent-session-id`、
`x-session-id`）、请求元数据（`session_id`、`conversation_id`、`thread_id`、Anthropic
`metadata.user_id`、`prompt_cache_key`）、首条用户消息的确定性指纹。在**自定义请求头**
中设置固定值可关闭按对话亲和。空值、超过 256 个字符、非 ASCII 值以及字面量 `null` /
`undefined` 会被忽略并替换为推导出的 ID，避免上游以 `session_id_required` 拒绝请求。
各处鉴权均为 `Authorization: Bearer`；Anthropic 方言的请求会附带
`anthropic-version: 2023-06-01`，除非被自定义请求头覆盖。

### OpenDesign Router（`open-design`）

接入 OpenDesign Cloud API 请使用 `open-design` 类型
（`https://amr-link.open-design.ai/v1`，Bearer 鉴权）。它提供 Chat Completions
（`/chat/completions`）、OpenAI Responses（`/responses`）和 Anthropic Messages
（`/messages`）；Claude Code 使用的基础地址 `https://amr-link.open-design.ai` 会在
Anthropic SDK 后接 `/v1/messages` 时到达同一个 Messages 路由。Anthropic 与
OpenResponses 客户端原样转发，其余协议走 Chat Completions。该 API 没有 System One 或
Google 路由。`/models` 列出当前工作空间密钥可用的模型，上游的提示缓存会透传。

### OpenRouter 专属说明

OpenRouter 路由到多个上游，代理会保留它的请求形态：

- Responses 与 Messages 透传：`/v1/responses` 和 `/v1/messages` 请求原样转发，保留 `reasoning.mode`、`reasoning.context`、`thinking` 预算、`context_management`、`provider` 路由偏好、`plugins`、`models` 回退和 `usage` 计量。设置提供商元数据 `native_passthrough: false` 可回退到 Chat Completions 翻译。
- 统一 `reasoning` 对象：代理发送 `reasoning: {effort, mode, context, summary, max_tokens, exclude, enabled}` 代替裸 `reasoning_effort`，以保留 `mode: "pro"` 等 Responses 专属字段。OpenRouter 仅在路由到 OpenAI 或 Azure 的 GPT-5.6 及更新模型时支持 `mode: "pro"`。
- 应用归属：提供商对话框中的**应用归属**用于设置 `HTTP-Referer`、`X-OpenRouter-Title`、市场分类（最多两个）和榜单可见性。未填项归功于 LLM Proxy；**自定义请求头**优先于这两者。取值须为可打印 ASCII，URL 须为绝对 `http(s)` 地址。
- 转发的客户端请求头：转发 `X-OpenRouter-Metadata`、`X-OpenRouter-Cache`、`X-OpenRouter-Cache-TTL`、`X-OpenRouter-Cache-Clear`、`x-session-id` 以及 `x-anthropic-beta`（如 `structured-outputs-2025-11-13`）。客户端 Codex / Claude Code 指纹头会被移除。
- 按端点的透传字段：聊天保留 `provider`、`models`、`plugins`、`session_id`、`trace`、`preset`、`structured_outputs`、`cache_control`、`min_p`、`top_k`、`top_a`、`repetition_penalty` 以及旧字段 `route`、`transforms`、`usage`、`include_reasoning`；embedding 保留 `input_type`、`session_id`、`trace`、`provider`、`user`；图像保留 `resolution`、`aspect_ratio`、`seed`、`input_references`、`provider`（并规整为 `output_format`、`background`、`output_compression`）；TTS 保留 `input_references`、`provider`；STT 保留 `provider`。
- 响应元数据：`X-Generation-Id` 和 `X-OpenRouter-Cache-*` 会转发给客户端；`usage` 中的 `cost`、`cost_details` 和 `is_byok` 用于成本记录。
- 模型选择器：目录以 `output_modalities=all` 拉取，图像、视频、音频和 embedding 模型会与文本模型一同显示，并附带上下文长度、模态、支持的参数和定价。
- 音频：语音（`mp3`/`pcm`）和转写（`json`/`verbose_json`）格式在代理侧校验。OpenRouter 没有音频翻译端点，`/v1/audio/translations` 会在本地直接拒绝。
- 模型变体：`:free`、`:nitro`、`:floor`、`:online`、`:thinking` 及 `*-pro` 变体原样透传。模型查找为精确匹配，需将要暴露的变体注册为独立模型或通过别名路由。

### Qwen（Model Studio / DashScope）专属说明

`qwen`（北京，`dashscope.aliyuncs.com`）和 `qwen-intl`（新加坡，`dashscope-intl.aliyuncs.com`）分别对应两个区域域名。API 密钥绑定区域，国际版密钥仅适用于 `qwen-intl`，反之亦然。业务空间专属域名（`https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/…`）可通过 **Base URL** 配置。

- 原生协议：Anthropic Messages（`{host}/apps/anthropic/v1/messages`）和 OpenAI Responses（`{base_url}/responses`）原样转发。Anthropic 端点只暴露 `/v1/messages`，请求 `/v1/models` 会返回 404。
- 聊天厂商字段：未识别的聊天字段直接透传给 DashScope，可在 `extra_body` 中使用 `enable_thinking`、`thinking_budget`、`enable_search`、`search_options`、`tool_stream` 和 `enable_code_interpreter`。
- 图像：Wan 和 Qwen-Image 走 DashScope 异步任务 API。扩展字段（`image`、`negative_prompt`、`seed`、`prompt_extend`、`prompt_extend_mode`、`enable_thinking`、`watermark`，编辑时还有 `bbox_list`、`color_palette`、`enable_sequential`、`thinking_mode`）平铺在请求体中转发。DashScope 没有遮罩概念，改传 `bbox_list`。
- Embedding：`text-embedding-v1..v4` 和 `qwen3.7-text-embedding` 走 `{base_url}/embeddings`。`dimensions` 和单请求行数上限（`qwen3.7-text-embedding` 为 20，v3/v4 为 10，v1/v2 为 25）在代理侧校验。
- 没有音频：对 `qwen` 提供商请求 `/v1/audio/*` 会返回 `400`。语音合成走 DashScope 原生多模态端点，ASR（`qwen3-asr-flash`）走带 `input_audio` 的 `/chat/completions`。
- 联网搜索：设置 `native_web_search: true` 可将 `web_search` 工具交给 DashScope Responses API（`web_search`、`web_extractor`、`code_interpreter`）。Chat Completions 上代理会发送 `enable_search: true` 并使用默认 `search_options`。Anthropic 兼容端点要求请求在 `system` 块中携带计费头（`x-anthropic-billing-header: cc_entrypoint=cli;`），否则 `web_search_20250305` 会被上游忽略。

### DeepSeek 专属说明

DeepSeek 在同一主机提供三种协议：Chat Completions（`https://api.deepseek.com/v1`）、Anthropic Messages（`https://api.deepseek.com/anthropic/v1/messages`）和 OpenAI Responses（`https://api.deepseek.com/responses`）。

- 原生联网搜索：开启**原生联网搜索**（`native_web_search: true`）后，`deepseek-v4-pro` 可在 Responses 端点上在服务端执行 `{"type": "web_search"}` 或 `{"type": "web_search_2025_08_26"}`；`deepseek-flash`（V4.1）支持在 Chat Completions、Responses 和 Anthropic Messages 端点上声明 `deepseek_web_search` 与 `deepseek_read_url`（代理会原样转发），Chat Completions 会返回 `annotations`（`url_citation`）和 `server_tool_calls`。未声明专属工具类型的通用 `web_search` 在 Chat Completions 上回退为代理侧搜索。
- Anthropic 端点：`server_tool_use`、`web_search_tool_result` 和 `web_fetch_tool_result` 块在重放时会被保留。使用 DeepSeek 原生联网工具时请声明 `{"type": "deepseek_web_search", "name": "deepseek_web_search"}` 与 `{"type": "deepseek_read_url", "name": "deepseek_read_url"}`；DeepSeek 不会原生执行 `web_search_20250305`。
- 无状态 Responses：DeepSeek 不支持 `previous_response_id`。代理会把已存储轮次展开为 `input` 条目并回退到 Chat Completions 翻译，因此展开后的续写无法使用服务端 `web_search`。

### MiniMax 专属说明

MiniMax 提供 Chat Completions（`https://api.minimax.io/v1/chat/completions`）、Anthropic Messages（`https://api.minimax.io/anthropic/v1/messages`）和 OpenAI Responses（`https://api.minimax.io/v1/responses`）。两个原生端点原样转发。

- 思考参数：原生 Messages 和 Responses 透传时，`thinking`、`output_config`、`reasoning_effort` 和 `reasoning` 原样发往 MiniMax（`MiniMax-M3.1-Flash` 拒绝关闭思考时由上游直接报错）。Chat Completions 上转发翻译后的思考字段与 `reasoning_split`。
- `reasoning_split`：关闭时，思考内容留在 `content` 中并以 `<think>` 标签包裹，不移至 `reasoning_content`。
- 视频输入：M 系列模型支持图像和视频（Chat Completions 用 `video_url`，Messages 用 `video` 块）。
- 服务层级：MiniMax 支持 `standard` 和 `priority`（1.5 倍价格，`MiniMax-M3.1-Flash` 不支持）。客户端的 `standard_only` 和 `default` 映射为 `standard`，`priority` 保持不变，`auto`、`flex` 等不支持的值会被丢弃。
- 响应体错误：Chat Completions 返回 HTTP 200 并在 `base_resp.status_code` 中携带错误码（1002 限流、1004 认证、1008 余额、1026/1027 敏感内容、2013 参数无效）。代理会将其转为标准 HTTP 错误码（429/401/402/400）。
- Token 计数：`POST /v1/messages/count_tokens` 和 `POST /v1/responses/input_tokens` 直接转发到 MiniMax 自己的计数器，不做本地估算。

### Cohere 专属说明

`cohere` 类型使用 Cohere 原生 v2 API（`https://api.cohere.com`）：`POST /v2/chat`、`/v2/embed`、`/v2/rerank` 和 `/v2/audio/transcriptions`。Cohere 没有 Anthropic Messages 或 OpenAI Responses 端点，所有请求均经翻译。

- 聊天消息：所有 system 和 developer 轮次都会合并到开头的单条 system 消息中。工具输出转为以 `tool_call_id` 为键的 `role: "tool"` 消息。
- 采样：`top_p` 映射为 `p`，`stop` 映射为 `stop_sequences`（最多 5 个），`temperature`、`max_tokens`、`frequency_penalty`、`presence_penalty`、`seed` 一一对应。`n > 1` 会被拒绝，避免计费请求翻倍。
- 结构化输出：`json_schema` 类型的 `response_format` 映射为 `{"type": "json_object", "json_schema": <schema>}`（无 strict 标志）。v2 不能将 `response_format` 与 `documents` 或 `tools` 同时使用。
- 思考：映射为 `{"type": "enabled"|"disabled", "token_budget": N}`。支持推理的模型默认开启；`disabled` 或 `none` 会显式关闭，仅在显式提供时才设置 `token_budget`。
- 工具：函数工具要求 `parameters`（缺失时补 `{}`）。`tool_choice` 映射为 `REQUIRED` 或 `NONE`（具名选择变为 `REQUIRED`，`auto` 省略该字段）。托管工具会被丢弃并给出警告。
- Cohere 专属字段：`documents`、`citation_options`、`safety_mode`、`strict_tools`、`priority`、`k` 和 `logprobs` 通过 `extra` 透传。RAG 引用附着在对应的文本块上。
- Embedding：v2 要求 `input_type`（默认 `search_document`，可通过 `extra.input_type` 指定 `search_query`、`classification`、`clustering`、`image`）。`dimensions` 映射为 `output_dimension`，`encoding_format: "base64"` 映射为 `embedding_types: ["base64"]`。超过 96 条输入的批量会被拒绝。
- Rerank：v2 只返回索引和分数，代理会自动把请求中的文档回填到结果中（除非客户端只要求索引和分数）。纯图像文档会被拒绝。`max_tokens_per_doc`、`relevant_spans` 和 `priority` 通过 `extra` 透传。
- 音频：`/v2/audio/transcriptions` 要求 `language`（ISO-639-1）。`prompt`、`response_format`、时间戳粒度和 `include` 在上游被丢弃，响应格式由代理按客户端要求生成。不支持流式转写、TTS 和音频翻译。
- 模型列表：使用 `GET /v1/models`。

### Gemini 专属说明

`gemini` 类型默认走 `generateContent`，开启 **Gemini Interactions** 后走 Interactions API。请求形状由模型版本决定（见上表模型系列覆盖一行）。

- 丢弃的参数：`n > 1` 和 `logprobs` / `top_logprobs` 会被省略并记录日志，因为当前 Gemini 模型会直接返回 400。
- 结构化输出：`response_format: {"type": "json_schema", …}` 在 Gemini 3 及以后映射为 `generationConfig.responseFormat.text`（保留完整 JSON Schema），更早版本使用清洗后的 `responseMimeType` + `responseSchema`。
- Gemini 原生字段：可通过模型映射的 `parameter_overrides` 注入 `generationConfig`、`cachedContent`、`safetySettings` 等字段。注入的 `generationConfig` 会整体替换代理构建的对象，需把所有需要的字段写全。
- 批量模式：`models/{model}:batchGenerateContent` 通过 OpenAI 兼容的批量接口代理（见[批量模式](/zh/api/batch)）。请求内联发送（上限 20 MB），开启 Interactions API 时不支持批量模式。如需在实时请求上获得同样的 50% 折扣，使用 `service_tier: "flex"`。

## 联网搜索：原生还是代理侧

应答 `web_search` 工具的机制有两套，每个请求只运行其中一套：

- 代理侧（默认）：在**设置 → 网络搜索**配置搜索提供商后，代理把托管工具改写为普通函数工具，自己执行搜索并注入结果。适用于所有提供商，包括纯 Chat Completions 上游。可选的提供商见[网络搜索](/zh/admin/settings#web-search)。
- 原生（按提供商）：开启提供商的**使用原生联网搜索**，让上游自行执行搜索。代理会按该上游的格式转发工具声明（例如 Qwen 的 `enable_search`、NanoGPT 的 `web_search` 请求体对象、Z.ai 的 `web_search.search_engine`）并转发结果。

两者都配置时，以提供商的**使用原生联网搜索**开关为准。

当上游在当前协议上不支持服务端搜索时，代理会丢弃该工具并记录警告，不向客户端返回意外的函数调用。对于自定义 `openai-compatible` 端点，Chat Completions 仍保留函数桥接回退，Responses 原样转发。

### 哪些上游真的会搜索

| 提供商 | 原生服务端搜索 | 通过什么到达上游 |
| --- | --- | --- |
| `openai` | Responses `web_search`；Chat `web_search_options`（搜索模型） | 任意客户端协议（经翻译） |
| `anthropic` | `web_search_20260318` / `20260209` / `20250305` 服务端工具 | Messages（原样）、Chat `web_search_options`，或任何声明了 `web_search` 的客户端 |
| `gemini` | `google_search` grounding（`url_context` / `google_maps` 是独立工具） | 任意客户端协议 |
| `deepseek` | Responses `web_search`（`deepseek-v4-pro`）；Chat、Responses、Messages 均支持 `deepseek_web_search` / `deepseek_read_url`（`deepseek-flash`） | Responses（原样）；声明 `deepseek_web_search` / `deepseek_read_url` 时走 Chat 与 Messages |
| `xai` | Responses `web_search`（`filters.allowed_domains` / `filters.excluded_domains`）和 `x_search` | Responses（原样） |
| `qwen`、`qwen-intl` | Responses `web_search` / `web_extractor`；Chat `enable_search` + `search_options`；Anthropic 服务端工具 | Responses 与 Anthropic（原样），客户端发送 `enable_search` 时的 Chat |
| `openrouter` | 服务端工具 `openrouter:web_search`（`parameters.*`）；Responses 会把普通 `web_search` 提升为它 | Responses 与 Messages（原样），客户端发送服务端工具类型或旧 `plugins: [{"id": "web"}]` 时的 Chat |
| `zai`、`zai-coding` | Chat `{"type": "web_search", "web_search": {"search_engine": ...}}`（`search_pro_jina`） | Chat Completions（原样） |
| `zhipu`、`zhipu-coding` | 相同的 Chat 形态（`search_std` / `search_pro` / `search_pro_sogou` / `search_pro_quark`）；Responses `{"type": "web_search"}` | Chat（原样） |
| `minimax` | Responses `{"type": "web_search"}`；Anthropic `{"type": "web_search_20250305", "name": "web_search"}` | Responses 与 Messages（原样）；Chat 没有服务端工具 |
| `nanogpt` | Responses `web_search`；Chat 请求体 `web_search: {"enabled": true, ...}` | Responses（原样）、Chat 请求体字段 |
| `moonshot` | Responses `{"type": "web_search"}`；Chat `$web_search`（`type: "builtin_function"`，已废弃，2026-10-20 停用） | Chat（`$web_search`，旧式）；Messages 只接受客户端工具 |
| `mistral` | Chat Completions 上没有 | 仅代理侧 |
| `vllm`、`sglang`、`ollama`、`ollama-cloud`、`chutes`、`cohere`、`opencode-zen`、`opencode-go`、`command-code`、`open-design` | 没有 | 仅代理侧 |

代理会把 Anthropic 的 `web_search_20250305` 系列、OpenAI 的 `web_search` / `web_search_preview`、带日期的变体（`web_search_2025_08_26`）以及 Chat Completions 的 `web_search_options` 统一转换为所选提供商的格式。显式声明的 `web_search` 函数工具始终优先于 `web_search_options`。

提供商专属的托管工具会转发到支持它的协议，在其他协议上则丢弃并记录警告：

### 托管工具 {#hosted-tools}

| 声明 | 转发到 | 在其他所有地方（带警告）丢弃 |
| --- | --- | --- |
| `google_search` / `google_search_retrieval` | Gemini（`{"google_search": {...}}`；搜索类型和过滤条件会透传，`search_types` / `searchTypes` 按协议归一化） | 是 |
| `url_context`、`google_maps` | Gemini（裸工具键） | 是 |
| `code_execution`（Anthropic）/ `code_interpreter`（OpenAI） | Gemini（`{"code_execution": {}}`）；原生 Responses 请求 | 是 |
| `computer_use`、`file_search`（Gemini） | Gemini（`computer_use` 默认 `ENVIRONMENT_BROWSER`；`file_search` 需要 `fileSearchStoreNames`） | 是 |
| `x_search`（+ `allowed_x_handles`、日期范围、图像/视频标志） | xAI Responses（原样） | 是 |
| `web_extractor` | Qwen Responses（原样；需同时带上 `web_search`） | 是 |
| `deepseek_web_search`、`deepseek_read_url` | DeepSeek Chat Completions、Responses、Messages（原样） | 是 |
| `retrieval`（`knowledge_id`） | Z.ai / BigModel Chat Completions | 是 |
| `$web_search`（`type: "builtin_function"`） | Kimi Chat Completions（上游已废弃，2026-10-20 停用） | 是 |
| `file_search`（OpenAI，`vector_store_ids`） | 支持它的原生 Responses 请求 | 是 |
| 未知工具类型 | Responses 或 Gemini 请求（原样） | 在聊天请求上丢弃 |

在 Gemini 3+ 模型上，将内置工具与函数声明混用时会自动开启 `toolConfig.includeServerSideToolInvocations`，使内置工具的调用和结果与对话共享。

## 验证提供商

- 在模型编辑器的提供商模型选择器中点击刷新按钮（↻），或调用 `GET /api/config/providers/{name}/models` 拉取上游模型列表以验证连通性。`ollama`、`vllm` 和 `sglang` 不需要 API 密钥，其他类型需要；遇到 `401`/`429` 时会依次尝试下一个密钥。
- 配置好模型映射后，从**聊天游乐场**或 `curl` 发送测试请求，然后在[日志](/zh/admin/observability)中确认记录。

## 已知限制

- 上游调用固定使用 600 秒读超时（10 秒连接超时）。速率限制为全局或按密钥生效，不按提供商生效；多密钥轮换通过 `429` 冷却被动切换，不主动执行每密钥 RPM 或并发上限。
- 回退顺序在每个模型 → 提供商映射上设置，不在提供商本身设置（见[模型与定价](/zh/admin/models#provider-priority-and-fallback)）。
- 要让某个提供商退出轮转，请删除它的模型映射或提高其他提供商映射的优先级。
- Gemini 没有 Vertex、region 或 project 字段。需要客户端指纹头的上游只能通过原生透传工作。
- 没有按提供商的健康检查，熔断器是唯一的自动保护。

## 相关

- [模型与定价](/zh/admin/models)：把客户端看到的名字映射到这个提供商
- [服务器设置](/zh/admin/settings#retry-fallback)：重试、回退、熔断器
