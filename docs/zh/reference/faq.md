---
title: 常见问题 (FAQ)
description: LLM Proxy 常见问题解答：API 密钥与控制台登录区别、回退优先级与权重、多模态媒体转换、MCP 端点、多副本部署与密码重置。
---

# 常见问题

## 控制台登录能当 API 密钥用吗？

不能。控制台 JWT 仅在 `/api/*` 上有效，客户端在 `/v1/*` 和 `/servers/*` 上使用 API 密钥（`sk-…`），但 `GET /v1/models` 默认公开。反过来，API 密钥在 `/api/*` 上也会被拒绝。

## 能把现有的 SQLite 数据库迁移到 PostgreSQL 吗？

可以。先停止代理、备份 SQLite 文件，创建一个空的 PostgreSQL 数据库，然后运行 `llm-proxy-migrate --source /path/to/config.db --target postgresql://user:pass@host:5432/llmproxy`。它会复制所有表（包括密钥、API 密钥、提供商和用量历史）、重置序列，并拒绝写入非空目标库。见 [PostgreSQL 与 Redis → 从 SQLite 迁移到 PostgreSQL](/zh/deployment/databases#migrating-from-sqlite-to-postgresql)。

## 密钥丢了还能找回吗？

不能。密钥以 SHA-256 摘要存储，只在创建时显示一次。要不停机轮换，请新建替代密钥、切换客户端，再删除旧密钥。

## 同一个模型名能映射到多个提供商吗？

可以。一个模型映射可以指向多个提供商。为每个映射设置 `priority`，优先级高的先用，失败后按链条向下回退。同优先级的映射还可以设置 `weight`（默认 `1`）分配流量（例如 `2` 和 `1` 并存时，前者接收两倍请求）。见[模型与定价](/zh/admin/models#provider-priority-and-fallback)。

## 为什么 `cost_usd` 显示为 null？

`null` 表示未知，不是免费：可能是模型或映射没有配置费率，也可能是请求没有可计费内容。手动配置定价或通过 models.dev 同步即可正常计费。见[成本控制](/zh/guides/cost-control#1-prices)。

## 为什么返回 HTTP 200，响应体里却是错误 JSON？

非流式请求的[保活心跳](/zh/deployment/reverse-proxy#cloudflare-and-other-impatient-cdns)在故障出现前就已经发送了 HTTP 200。完整错误记录在日志里，响应体包含错误 JSON。这种情况只发生在超过宽限期（默认 60 秒）的非流式请求上。

## 请求返回 403 `model_not_allowed`，该去哪里改？

白名单有两处：**用户**和**密钥**，实际可访问的模型是两者的交集。检查[用户与角色](/zh/admin/users#model-allowlists)和[API 密钥](/zh/admin/api-keys)。显式为空的白名单会拒绝所有模型。

## 代理支持视觉 / 工具 / 推理 / JSON 模式吗？

都支持，前提是所选上游支持；代理会在协议之间转换。模型记录上的能力标记用于路由和模型目录，不会拦截非聊天端点。见[创建聊天补全](/zh/api/chat/create-completion)和[工具与推理](/zh/api/tools)。

## 路由到其他提供商时，文件和媒体是怎么映射的？ {#how-are-files-and-media-mapped-when-i-route-to-another-provider}

代理会把每个媒体部分转换成目标上游接受的格式，可能是内联字节、远程 URI 或已上传文件引用：

- `file_id` 原样传递。代理没有 `/v1/files` 存储，因此该 ID 必须由接收请求的上游签发。把 OpenAI Files API 的 ID 发给 Gemini（或反过来）会在上游失败。
- HTTP(S) 图像 URI 在上游支持原生 URL 时按 URL 源发送（Anthropic 的 `image` URL 源、Gemini 的 `file_data.file_uri`、OpenAI / OpenRouter 的 `image_url`）；否则由代理先下载再内联转发，并受 SSRF 防护约束。
- Chat Completions 的文档 URL 因提供商而异：OpenRouter 用 `file.file_data`，智谱 / Z.AI（GLM）用 `file.file_url`，Mistral 用 `document_url`。OpenAI 和通用的 `openai-compatible` 提供商类型不接受文件 URL，因此路由到那里的 URL 文档会**下载并以 base64 内联**（受 SSRF 防护约束）。PDF 会转为 `file` 部分，非 PDF 会降级（OpenAI 的 `file` 部分仅支持 PDF）。DeepSeek 的 `file` 部分只支持图像和 Files API ID，文档路由过去会降级。
- 智谱 / Z.AI（GLM）不能在同一条消息里混用 `file` 和图像/视频部分。同时包含两者的消息会被拆成两条（一条放 `file`，另一条放 `image_url` / `video_url`），文本部分和顺序保持不变。
- 视频 URI 不会由代理下载。Gemini 自行抓取视频，且只可靠支持 YouTube URL、File API URI 或 `gs://` URI，任意 `https://…/v.mp4` 会被上游拒绝。
- Anthropic 没有 `file` 内容块。Responses 的 `input_file` 会映射到 Anthropic 原生块：`application/pdf`（base64 或 URL）和纯文本（`.txt`、`.md`、`.csv` 等）转为 `document` 块，图像转为 `image` 块，`file_id` 转为 `document` 或 `image` 文件源。不支持的媒体类型（`.docx`、`.xlsx` 等）遵循 `unsupported_block_policy`。
- Anthropic 没有音频内容块。路由过去的音频会降级为 `[Audio: …]` 文本占位符；设置 `unsupported_block_policy: error` 时则以 `400` 失败。
- OpenAI Responses 的消息接受 `input_text`、`input_image`、`input_file`、`input_audio`（Files API 的 `file_id` 或内联 `audio_url` data URL，原始 PCM 还可带 `format` 对象）以及 `input_video_reference`（由 `video_read` 工具读取：服务端执行用上传的 `file_id`，客户端执行用 `video_id`）。Responses 不支持远程音频 URL。Chat Completions 上游没有 `file_id` 或 URL 音频源，容器名默认只认 `wav`/`mp3`（OpenRouter 另外接受 `aiff`、`aac`、`ogg`、`flac`、`m4a` 和 `pcm16`/`pcm24`），其余音频降级为 `[Audio: …]` 文本占位符；目标无法安全命名的原始 PCM（没有位深的 `audio/pcm`、大端的 `audio/L16`/`L24`）同样降级，而不是发出会被误读的容器名。
- 由 `file` 部分承载的图像（Responses 的 `input_file`、Chat Completions 的 `file` 部分），在目标上游没有可放图像的 `file` 部分时，会改用它自己的图像部分：Chat Completions 的 `image_url`、Gemini Interactions 的 `image` 内容项、Cohere 的 `image` 块。DeepSeek 的 `file` 部分能放图像但没有 URL 字段，因此只有 URL 的图像会转为 `image_url`。
- Responses 的 `input_video` 会转为视频块：接受视频的上游（Gemini）会收到视频，不支持视频输入的上游则降级为文本。`input_video_reference` 的 `file_id` / `video_id` 和 `execution` 对 Responses 上游原样保留，其余上游降级。托管引用本身不含字节，因此发给 Gemini 的 `file_data` 不带猜测的 MIME 类型。
- 多模态工具结果在支持的上游保持结构化（Responses 的 `function_call_output.output`、Gemini 3 的 `functionResponse.parts`）。工具消息里没有媒体位置的协议（Chat Completions 的 `role: "tool"`、Ollama、Cohere 的 `ToolContent`）会把可表示的媒体放进紧随其后的 user 轮次，而不是降级成文本占位符；文档、音频和视频同时会在工具消息中保留文本占位符。
- 目标提供商完全无法表示的块遵循 `unsupported_block_policy`。**提供商默认**目前对所有提供商均解析为 `drop`，`degrade` 则保留文本占位符（`[Image: …]`、`[File: …]` 或 `[<TypeName> block]`）。若块类型本身受支持、但该协议格式无法寻址其中的媒体载荷（Chat Completions 上的音频 URL、视频引用，Anthropic 上的音频，无法表示的图像/文档源，工具结果里的音频或视频），`drop`/`degrade` 保留占位符，`error` 则以 `400` 失败；块不会被静默丢弃。
- 生成媒体在输出侧保留客户端仍能使用的内容：URL，或引用（`file_id=…`、`video_id=…`），两者都没有时才退回媒体类型。这与降级的请求提示刻意不同：后者只报媒体类型，因为对读取提示的模型而言句柄毫无意义。Chat Completions 用 `message.audio` 返回音频、用 markdown 返回图像，视频块变成 `[Video: …]` 文本占位。Responses 以原生的 `output_audio` 条目承载音频（流式为 `response.audio.delta` / `response.audio.transcript.delta`）；规范没有视频输出项，也没有模型生成的图像输出项，因此这两类（以及 `file_id` 图像）会变成 `output_text` 项，流式路径发出同样的占位符。Anthropic Messages 原生支持图像和文档，音频、视频以及流式媒体则以文本占位符呈现。

## 能把日志导出到自己的系统吗？

没有批量导出端点。可以用游标分页的 `GET /api/logs`（每页最多 200 条）拉取，或采集容器 stdout。发往 Langfuse、OpenTelemetry 或 LangSmith 的按用户追踪提供 LLM 级可观测性。

## 有 OpenAPI/Swagger 页面吗？

运行时没有：服务器上的 `/docs`、`/redoc` 和 `/openapi.json` 默认关闭。覆盖 `/v1` 接口的 OpenAPI 3.1 文档发布在[OpenAPI 规范](/zh/api/openapi)，与服务器实际校验的请求结构一致，可配合[端点索引](/zh/api/endpoints)查阅。

## 能跑多个副本吗？

可以，需要 PostgreSQL 并开启 `REDIS_ENABLED=true` 和 `REDIS_RATE_LIMIT_ENABLED=true`。未启用 Redis 时，速率限制、熔断状态和提供商统计都只存在于单进程内。迁移会在每个进程启动时执行，扩容前请先完成一次迁移。见[PostgreSQL 与 Redis](/zh/deployment/databases)。

## 响应保活默认开启吗？

开启。没有保存覆盖配置时，运行时默认**开启、60 秒宽限期、15 秒间隔**，与设置表单显示一致。如果客户端无法处理空白保活心跳，可在设置中关闭。

## 代理会把 MCP 工具注入模型请求吗？

不会。MCP 服务器以 `/servers/<name>/mcp` 暴露给 MCP 客户端，不会注入到 `/v1/*` 模型请求中。见 [MCP 服务器](/zh/admin/mcp)。

## 客户端断开连接后，请求会怎样？

上游调用会被取消，请求以状态码 **499** 记入日志，预算按断开前已产生的用量计算。

## 我被锁在控制台外面了，怎么进去？

- 登录锁定**默认关闭**，密码输错通常只返回 401。如果开启了锁定并被锁住，等待 15 分钟窗口结束，或重启代理（锁定计数器保存在进程内存中）。
- 其他管理员可以在**团队**页面重置你的密码（下次登录强制改密）。
- 如果你是**最后一个管理员**且忘了密码，在有数据库访问权限的主机上运行离线恢复命令：

  ```bash
  uv run llm-proxy-reset-password --username admin --config /path/to/config.db
  ```

  密码通过交互式输入读取，不会留在 shell 历史中。该账户下次登录必须改密，现有的所有 JWT 和会话 API 密钥都会被撤销。数据库在默认路径时可省略 `--config`；执行前请先停掉代理，避免多进程写入。

## 控制台支持哪些语言？

英文和中文，可在**账户 → 偏好**中按用户切换（保存在浏览器本地）。

## 功能请求和 bug 应该提在哪里？

请在 [GitHub issues](https://github.com/zwldarren/llm-proxy/issues) 提交。
