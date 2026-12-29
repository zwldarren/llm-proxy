---
pageClass: api-reference kicker-advanced
aside: false
title: 工具调用、推理与网络搜索
description: 跨协议工具调用、思考/推理参数映射，以及通过 SearXNG、Ollama、Brave、Exa、Firecrawl 或 DeepSeek 拦截 web_search。
---

# 工具、推理与网络搜索

## 工具调用

工具调用可以跨协议使用：OpenAI 客户端能调用 Anthropic 上游提供的工具，反过来也一样。

| 方面 | 行为 |
| --- | --- |
| 工具类型 | `function`、`custom`（语法/格式），以及内置的 `web_search`/`web_search_preview` 定义 |
| `tool_choice` | `auto` / `none` / `required`，或 `{"type":"function","name":…}`；Responses 风格的 `allowed_tools` 会折算成对应模式并过滤工具列表；还接受带类型对象的写法：托管工具（`{"type":"web_search_preview"}`、`file_search`、`code_interpreter`、`image_generation`、computer use）、`mcp`、`custom`、`shell`、`apply_patch`。上游原生支持 Responses 协议时原样转发，其它上游没有对应的托管工具，降级为 `auto` |
| 并行调用 | 支持；`parallel_tool_calls: false` 关闭并行工具调用 |
| 未知工具类型 | 校验阶段接受，构建上游请求时丢弃 |
| 结果回传 | 照常发送 `tool` 消息（Chat）/ `tool_result` 块（Anthropic）/ `function_call_output` 条目（Responses） |
| 自定义工具调用 | 返回时重新包装为 `type: "function"`，`arguments = {"content": <input>}` |

上游支持时，代理会保留协议特有的附加信息，例如工具的 `strict` 标志、语法定义和
思考签名。

## 推理

各协议的思考控制参数都会被接受并归一化：

| 客户端 | 输入字段 |
| --- | --- |
| OpenAI Chat | `reasoning_effort`（`none`…`max`）、`thinking`（布尔值或 `{type, budget_tokens, effort, display}`），以及 Responses 形态的 `reasoning: {effort}` / `output_config: {effort}` |
| Anthropic | `thinking: {"type":"enabled","budget_tokens":N}` 或 effort 形式 |
| Responses | `reasoning: {effort, mode, context, summary}` |

提供商侧的行为细节：

- 跨协议请求发往 Anthropic 目标时，`reasoning_effort` 会转换为
  `thinking: {"type": "adaptive"}` 加 `output_config.effort`（`none` 转为
  `thinking: {"type": "disabled"}`）。代理侧不做 `budget_tokens` 范围校验，也不会在
  开启思考或使用强制 `tool_choice` 时自动隐藏采样参数或改写思考配置，非法组合由上游
  按模型规则报错返回。
- OpenAI Chat 出站时，存在明确 effort、`disabled` 或 `budget_tokens` 时发送
  `reasoning_effort`（同时保留如 `clear_thinking` 这类提供商专属的 `thinking` 字段）；
  OpenRouter 和 NanoGPT 会将其汇总进 `reasoning` 对象；仅含 `type` 的裸 `thinking`
  配置保留为 `thinking` 对象。MiniMax 保留 `reasoning_content`，透传 `reasoning_split`，
  回放时保留 `reasoning_details`。
- 明确关闭思考（`reasoning_effort: "none"` 或 `thinking: {"type":"disabled"}`）时，若
  提供商有官方开关则转换为对应字段：DeepSeek、MiniMax 和 Kimi K2.x 收到
  `thinking: {"type":"disabled"}`，Qwen 收到 `enable_thinking: false`。Mistral、xAI 和
  通用 OpenAI 兼容上游保留 `reasoning_effort: "none"`；Kimi K3 始终开启思考，会拒绝
  关闭请求。
- 重建的 Anthropic 请求若使用旧式 `thinking: {"type":"enabled"}`，会补上
  `interleaved-thinking-2025-05-14` beta 头；adaptive 思考不需要 beta。

推理内容如何返回：

| 协议 | 字段 |
| --- | --- |
| Chat Completions | `reasoning_content`（不是 `reasoning`），外加 `reasoning_signature`；被隐去的块 → `reasoning_content: "[redacted]"` + `reasoning_is_redacted: true` + `encrypted_content: <不透明数据>`；交错的多轮还会带 `reasoning_segments` |
| Anthropic | 带 `signature` 的 `thinking` 块，以及 `redacted_thinking` 块 |
| Responses | 推理输出条目，流式期间还有 `response.reasoning_summary_text.delta` 事件；Token 计数在 `output_tokens_details.reasoning_tokens` |

多轮推理的回传：把你收到的原样传回来。Chat Completions 输入侧，代理会读取
`reasoning_content`，或 OpenRouter/NanoGPT 的 `reasoning` 写法（两者同时出现时以
`reasoning_content` 为准），以及 `reasoning_signature`、`reasoning_is_redacted`、
`encrypted_content` 和 `reasoning_segments`。

### Prompt 前缀稳定性

从 GPT-6.2 起，对话中途改动前缀时，Responses API 会丢弃推理条目。改动更早的 developer
消息或工具调用、降级模型、更换终端用户，都算改动前缀。另外，匹配前缀时顶层 `instructions`
排在 `input` 之后。因此可复用的指令应写成 `input` 里第一条 `developer` 消息，顶层
`instructions` 只留给仅对本次请求生效的说明。

续接时代理的行为：

- 上游原生支持 Responses 协议时，代理原样转发客户端的请求体。代理手上没有可重放的已存副本时，
  `previous_response_id` 也一并转发。
- 代理重放已存响应时，依次发出上一轮输入、上一轮输出（含推理条目）和新的一轮。`instructions`
  作为 `input` 的第一条发出，而不是顶层字段。前缀保持不变，但原响应里的条目 id 不保留。
- 改写更早的一轮仍然算改动前缀。回退或重写历史后，模型会丢失先前的推理，token 用量随之增加。

::: warning 混合提供商的推理负载
推理凭据（Anthropic 的 `signature`、Responses 的 `encrypted_content`、Gemini 的
`thoughtSignature`、被隐去块的负载）只能回放给签发它的提供商，而且各端点的规则并不相同：
真正的 Anthropic 会拒绝不是自己签发的 thinking 块；DeepSeek 与 Kimi 的 Anthropic 兼容
端点相反，会拒绝“缺少”thinking 块的工具轮，但不校验签名值；DeepSeek 的 `/responses`
只读取明文推理内容。

代理会记录解析到的每个凭据的签发方，并为桥接到其他提供商载体上的凭据打标记，因此会话在
提供商之间切换时仍能工作：

- 不是目标提供商签发的凭据会被丢弃，绝不回放。真正的 Anthropic 会因此丢掉该轮的 thinking
  块（API 接受这种省略并继续），DeepSeek 与 Kimi 则保留该块和其中的文本、去掉过期签名。
- 能在回退后存活的是明文推理。代理会补回它已经为该轮记录下来的推理——工具轮按
  tool-call id 索引，普通 assistant 轮按回答文本索引；没有记录时按客户端发来的内容原样
  转发，由上游决定接受还是报错。
- OpenAI Chat 线上，Gemini 思考签名同时使用代理的 `tool_calls[].thought_signature`
  和 Google 文档中的 `tool_calls[].extra_content.google.thought_signature`，输入侧两者
  都接受。`reasoning_details` 对 OpenRouter、NanoGPT 和 MiniMax 保留。
- Responses 线上，代理把明文同时写入 `summary` 和 `content`（`reasoning_text` 部分）：
  OpenAI 读前者，DeepSeek 只读后者。

尽量让特定提供商的推理留在同一个提供商内部：换到其他提供商的那一轮无法把自己的校验负载
交给新提供商，模型能拿回的只有推理文本。
:::

## 网络搜索 {#web-search}

代理可以自己处理 `web_search` 工具调用，所以配合你自己的搜索提供商，**每个**模型都能
联网。

### 启用

1. 设置 → 网络搜索：打开拦截并配置一个搜索提供商。各提供商可填的字段见
   [网络搜索](/zh/admin/settings#web-search)。查询长度上限因提供商而异：SearXNG
   超过 4000 字符、DeepSeek 超过 128 字符、Brave 超过 600 字符或 75 个词、
   Firecrawl 超过 500 字符都会被拒绝。
2. 保存设置。改动会热加载。

### 拦截的工作方式

- 只拦截**没有原生网络搜索**的提供商（由提供商的*原生网络搜索*标志决定）。有原生支持
  时，你的工具会原样传下去。
- 在 Chat Completions 中，`web_search_options` 字段（或 `web_search` 工具定义）会
  触发拦截；代理把该工具替换成一个名为 `web_search` 的普通函数，只接受一个 `query`
  字符串，然后拿模型的调用去执行你的搜索提供商。
- 代理带着搜索结果重新调用模型，直到模型不再搜索，再把**最终答案**返回给客户端：
  非流式路径不会暴露中间的调用杂音；多次调用的用量会累加。
- 工具定义上的 `max_uses` 按请求生效。
- 走原生透传层的请求会在该请求上关闭拦截。

拦截器还会读取工具的其他选项，但只有一部分会传给搜索提供商：

| 选项 | 行为 | 不支持的提供商 |
| --- | --- | --- |
| `allowed_domains`、`blocked_domains` | 把结果限定在这些域名内/外 | Ollama |
| `user_location` | 作为 `location`（城市/地区/国家）传入，`language` 由 `timezone` 推导 | Ollama、DeepSeek、Brave、Exa、Firecrawl |
| `search_context_size`、`external_web_access`、`return_token_budget`、`search_content_types` | 从工具定义中读取，但没有任何搜索提供商执行 | 全部提供商 |

### 客户端看到什么

- Anthropic 协议的客户端会收到原生的 `server_tool_use` + `web_search_tool_result`
  块，以及计费计数 `provider_info.server_tool_use.web_search_requests`。
- 其他协议收到结果块：`{"type":"web_search_result", "url", "title",
  "encoded_content": <base64 片段>, "encoded_index": <base64 sha256>, "page_age"?}`。
  注意这是 base64 编码，**不是** Anthropic 的加密。
- 搜索失败**不会**让 HTTP 请求失败：模型会收到带错误码的
  `web_search_tool_result_error`，错误码包括：
  `too_many_requests`（429/超时）、`invalid_input`（400/413）、`query_too_long`、
  `unavailable`（5xx 与 408）、`invalid_api_key`（搜索提供商返回 401，或 Brave 的
  422 订阅 token 错误）、`max_uses_exceeded`。
  同一个错误码和搜索提供商的错误消息会体现在客户端可见的
  `web_search_call.action` 上（`error_code` / `error_message`，条目的 `status` 为
  `failed`）；Anthropic 协议的客户端则在 `web_search_tool_result_error` 对象里拿到
  错误码，该对象没有消息字段。

### 可观测性

每次被拦截的搜索都会记录（日志 → **网络搜索**）：查询语句、提供商、状态、结果数量，
以及当前使用次数与上限。查询语句按原文存储，属于内容字段，因此**日志输入/输出**总
开关会连同其他请求体一起把它擦除。`provider` 列里是搜索提供商的协议名称
（`searxng` / `ollama` / `deepseek` / `brave` / `exa` / `firecrawl`）。

## MCP 是另一回事

MCP 服务器不会被注入模型请求。它们以 `/servers/<name>/mcp` 的形式暴露给 MCP
客户端，沿用同一套 API 密钥、预算和日志。参见 [MCP 服务器](/zh/admin/mcp)。
