---
title: LLM Proxy 对比 LiteLLM
description: 从吞吐量、延迟、内存占用、控制台热更新、MCP 托管和编程代理兼容性对比 LLM Proxy 与 LiteLLM，并说明迁移步骤。
---

# LLM Proxy 对比 LiteLLM

LLM Proxy 和 LiteLLM 解决的是同一类问题：在多个 LLM 提供商前面放一个统一网关，集中处理 API 密钥、预算、重试和回退。两者在运行架构、配置方式和单核吞吐上的取舍不同。

这一页对比两个项目的差异，并给出从 LiteLLM 切换到 LLM Proxy 的步骤。

## 快速对比

| 维度 | LLM Proxy | LiteLLM |
| --- | --- | --- |
| 产品形态 | 独立自托管网关 + Vue 3 管理控制台 | Python SDK（`litellm.completion`）+ 代理服务 |
| 网关吞吐（8 核、1200 并发） | 1251 请求/秒，p50 159 ms | 295 请求/秒，p50 1475 ms |
| 峰值内存（8 工作进程） | 1.2 GiB | 5.0–5.6 GiB |
| 每请求 CPU 开销 | 3.3–3.8 ms | 24.6–27.2 ms |
| 配置方式 | 数据库持久化，管理控制台修改后立即生效，无需重启 | YAML 配置文件（`config.yaml`）或数据库 |
| 客户端协议 | OpenAI Chat Completions、OpenAI Responses（SSE 与 WebSocket）、Anthropic Messages、Cohere rerank | OpenAI 兼容端点及部分透传端点 |
| 本地智能路由 | 内置 `auto` / `fast` / `best` 本地分类器（不调用 LLM） | 需额外配置路由组件 |
| MCP 托管 | 内置 stdio/HTTP MCP 代理（`/servers/<name>/mcp`），复用同一套密钥、预算与日志 | 独立或网关级 MCP 配置 |
| 编程代理支持 | 提供 Claude Code、Codex、OpenCode、Pi、OMP、Hermes Agent 现成配置 | 通用 base URL 接入 |
| 开源协议 | MIT | MIT（部分企业特性受限） |

## 性能与资源占用

2026-11-24 在同一台机器上对 `LiteLLM 1.108.15 LTS` 做了可复现压测（8 核 CPU、8 工作进程、共享 PostgreSQL 18 与 Redis 8、零延迟假上游、流式与非流式 `/v1/chat/completions` 各占一半）：

| 并发用户 | LLM Proxy | LiteLLM 1.108.15 LTS |
| --- | --- | --- |
| 400 | 527 请求/秒 · p50 5.8 ms · 1.2 GiB | 303 请求/秒 · p50 360 ms · 5.0 GiB |
| 800 | 1029 请求/秒 · p50 18.2 ms · 1.2 GiB | 313 请求/秒 · p50 1100 ms · 5.5 GiB |
| 1200 | 1251 请求/秒 · p50 159 ms · 1.2 GiB | 295 请求/秒 · p50 1475 ms · 5.6 GiB |

LiteLLM 在 8 核上大约 300 请求/秒就会吃满 CPU（每请求约 25 ms），并发继续升高后排队时间快速拉长。LLM Proxy 每请求 CPU 保持在 3.3–3.8 ms，三个并发档位峰值内存都稳定在 1.2 GiB。

接公网商业模型时，真实上游的秒级推理耗时占主导，网关延迟的相对比例会变小；但在高并发、本地高速推理（vLLM / SGLang / Ollama）或内存受限的机器上，网关本身的开销差异非常明显。完整方法论与复现命令见[性能与基准测试](/zh/guides/performance)。

## 什么时候选 LLM Proxy

- **看重低内存占用和高并发。** 8 个工作进程只占约 1.2 GiB，省下 4 GiB 以上内存给其他服务。
- **习惯在控制台里实时改配置。** 提供商、按优先级排序的模型映射、批量导入模型、`models.dev` 一键同步定价、美元预算和按账户追踪都存在数据库里，改完即刻生效。
- **团队同时用多种 AI 编程代理。** Claude Code（`/v1/messages`）、OpenAI Codex（`/v1/responses`）和 OpenCode（`/v1/chat/completions`）可以共用同一套上游配额，后端接 Anthropic、OpenAI、Gemini、DeepSeek、Qwen、Ollama 或 vLLM。
- **需要集中托管内部 MCP 服务器。** 把 stdio 或 HTTP MCP 服务器挂到 `/servers/<name>/mcp`，直接复用网关的 API 密钥、白名单、速率限制和日志。

## 什么时候继续用 LiteLLM

- **你需要进程内调用 Python SDK。** LLM Proxy 是独立的 HTTP/WebSocket 网关进程，不提供类似 `litellm.completion()` 的进程内调用封装。
- **你依赖特定冷门提供商或回调插件。** LiteLLM 覆盖了更多长尾提供商与第三方回调集成。

## 从 LiteLLM 迁移

1. **用 Docker Compose 启动 LLM Proxy：**

   ```bash
   git clone https://github.com/zwldarren/llm-proxy.git
   cd llm-proxy
   echo "POSTGRES_PASSWORD=$(openssl rand -hex 16)" > .env
   docker compose up -d
   ```

2. **在控制台添加提供商与模型：** 打开 `http://localhost:8080`，创建首个管理员账户，在 **提供商** 页面配置上游，在 **模型** 页面批量导入或配置模型映射。
3. **生成密钥并替换客户端地址：** 在 **访问 → API 密钥** 创建密钥，把客户端里的 LiteLLM 地址（例如 `http://your-host:4000/v1`）替换为 `http://your-host:8080/v1`（Claude Code 等 Anthropic 协议客户端填 `http://your-host:8080`）。

各类 SDK 和编程代理的粘贴可用配置见[接入客户端](/zh/getting-started/connect-a-client)与[接入 AI 编程代理](/zh/getting-started/connect-an-agent)。
