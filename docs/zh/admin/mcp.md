---
title: 自托管 MCP 网关与服务器代理
description: "在 /servers/<name>/mcp 托管与代理 stdio 或 HTTP MCP 服务器，共享同一套 API 密钥、白名单、速率限制与审计日志。"
---

# MCP 服务器

LLM Proxy 可以在网关后托管 [Model Context Protocol](https://modelcontextprotocol.io) 服务器。每个配置好的服务器都会在固定 URL 上对外提供：

```
https://your-proxy/servers/<server-name>/mcp
```

MCP 客户端（Claude Code、Codex、Cursor、自研 agent 等）使用代理 API 密钥连接该 URL，原样获取后端服务器的工具、资源和提示词（`tools/list`、`tools/call`、`resources/*`、`prompts/*`）。工具名不会被重命名。

::: info 两类流量
`/servers/*` 是 MCP 端点，代理不会把 MCP 工具注入 `/v1/*` 模型请求。请将 MCP 客户端连接到 `/servers/<name>/mcp`，并使用 [API 密钥](/zh/admin/api-keys) 鉴权；同一套密钥、预算、速率限制和日志均适用。
:::

![MCP 服务器界面](../../screenshots/mcp-servers.png)

## 添加服务器

**MCP 服务器 → 添加服务器**：

| 字段 | 适用类型 | 说明 |
| --- | --- | --- |
| **名称** | 两者 | 必须唯一，作为 URL 路径段，可包含斜杠 |
| **类型** | 两者 | `stdio` 或 `streamableHttp` |
| **命令** | stdio | 必填，须通过[安全策略](#security-policy)检查 |
| **参数** | stdio | 自由格式列表；包含 shell 元字符（`;`、`&&`、`\|\|`、`\|`、`$(`、反引号、`>`、`<`）会被拒绝 |
| **环境变量** | stdio | 键必须在白名单内，其余键会被丢弃 |
| **基础 URL** | streamableHttp | 必填，须为 `http`/`https` 并通过 SSRF 检查 |

已启用的服务器会立即启动，并在代理每次启动时自动拉起（启动失败会记日志，不中断启动流程）。

::: warning 不支持自定义 HTTP 头
访问远程（`streamableHttp`）服务器时不附带额外请求头。请使用可控的网络路径，或通过 URL 认证的后端。
:::

## 谁可以管理服务器

MCP 服务器会在主机上执行进程并发起对外请求，因此**创建和管理服务器仅限管理员**。普通成员无法创建、编辑、启停或删除服务器。

成员可以通过代理使用管理员创建的服务器，并通过单密钥白名单控制自己的哪些 API 密钥可访问哪些服务器（见[限制访问](#restricting-access)）。

## 连接客户端

将 MCP 客户端指向代理 URL 并提供 API 密钥：

```json
{
  "mcpServers": {
    "github": {
      "type": "streamableHttp",
      "url": "https://llm.example.com/servers/github/mcp",
      "headers": { "Authorization": "Bearer sk-your-proxy-key" }
    }
  }
}
```

- 认证接受 `Authorization: Bearer sk-…` 或 `x-api-key: sk-…`，不接受控制台登录会话。
- 请求经过与模型流量相同的保护：无效密钥的 IP 锁定、单密钥 RPM 限制和预算上限（无法确认预算时返回 **503**，失败关闭）。

## 限制访问 {#restricting-access}

**单密钥白名单**（API 密钥上的 `allowed_mcp_servers`）：

| 取值 | 含义 |
| --- | --- |
| 未设置 | 允许所有 MCP 服务器 |
| 空列表 | 拒绝所有 MCP 服务器 |
| 名称列表 | 仅允许列出的服务器 |

每个密钥所有者都可在自己的密钥上设置该白名单，策略变更最多缓存 60 秒。在 **设置 → 常规 → MCP 安全** 中关闭**要求密钥 MCP 权限**后，任何有效密钥都可使用所有服务器。

## 安全策略 {#security-policy}

MCP 服务器会代你执行进程和发起对外 HTTP 请求，因此代理默认拒绝所有命令和自定义环境变量。在 **设置 → 常规 → MCP 安全** 中配置：

| 设置 | 默认值 | 行为 |
| --- | --- | --- |
| 要求密钥 MCP 权限 | 开 | 关闭后任何有效密钥都可使用任何服务器 |
| 允许的命令 | *（空）* | 为空表示不允许任何 stdio 命令。可填命令名（`npx`）或完整调用（`npx mcp-searxng`） |
| 禁止的命令 | `bash`、`sh`、`zsh`、`cmd.exe`、`powershell.exe`、`python`、`python3`、`node`、`perl`、`ruby` | 始终拒绝，即使在允许列表中 |
| 允许的环境变量键 | *（空）* | 为空表示不传递任何自定义环境变量 |
| 禁止的环境变量键 | `PATH`、`LD_PRELOAD`、`DYLD_INSERT_LIBRARIES`、`PYTHONPATH`、`NODE_OPTIONS`、`SHELL`、`HOME`、`USER` | 始终剥离 |
| 禁止的 URL 主机 | *（空）* | `streamableHttp` 的主机名拒绝列表 |
| 禁止的 URL IP | loopback、RFC1918、link-local、`169.254.169.254`、CGNAT 及其 IPv6 对应段 | SSRF 防护；主机名经 DNS 解析后，任一解析地址命中即拒绝 |

单次工具调用、提示词或资源响应的内容块合计上限为 8 MiB（`MCP_MAX_RESULT_BYTES`）；超出部分会被截断并在日志中标记 `truncated: true`。

策略在创建或更新服务器时检查（违规返回 HTTP 422），后端启动时再次检查。不在白名单内的环境变量键会被直接丢弃，保存后的配置只保留生效项。

全新安装的默认允许列表为空，会拒绝所有 stdio 服务器。表单会在输入时实时校验命令、参数和环境变量键，并在被拦截时提供前往 **MCP 安全** 的链接。

::: tip 典型的允许列表条目
对于基于 Node 的服务器，放行 `npx`（或精确的 `npx @scope/server`）并只添加必需的环境变量。容器镜像自带 `bunx` 和 `uvx`，Python 和 Node MCP 服务器无需额外安装。
:::

## 生命周期与限制

- **启用 / 禁用**：禁用会停止服务器进程，启用会启动进程。
- **编辑运行中的服务器**：修改命令、参数、环境变量或基础 URL 会自动重启服务器使新配置生效。
- **状态**：列表显示 `running` 或 `stopped`。没有周期性健康检查，后端在连接出错时会尝试一次性重连。
- **能力**：点击服务器行的**查看详情**可查看运行中服务器暴露的工具、提示词和资源。
- **超时**：每个后端操作固定 **30 秒**超时（不可配置），超时会返回 MCP 超时错误。

## 可观测性

每次 MCP 操作都会记录在 **日志 → MCP 调用** 中，包括服务器、操作、资源类型/名称、状态、耗时以及脱敏后的参数和结果。服务器启停事件也会记录。
