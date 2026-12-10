---
description: 在 LLM Proxy 前配置 Nginx、Caddy 或 Cloudflare 实现 TLS 终止、关闭流式缓冲并支持 WebSocket 升级。
---

# 反向代理与 TLS

LLM Proxy 只监听纯 HTTP，TLS 终止交给前置反向代理处理。

## 应用要求

- TLS 终止：服务启动时不带证书参数，HTTPS 由 nginx、Caddy、Traefik 或 Cloudflare Tunnel 等反向代理负责。
- 转发头：只有 `TRUSTED_PROXIES` 中的对端才能设置 `X-Forwarded-For` 或 `X-Real-IP`。默认包含 RFC1918、回环和链路本地网段：

  ```
  10.0.0.0/8,172.16.0.0/12,192.168.0.0/16,127.0.0.0/8,169.254.0.0/16,::1/128,fc00::/7,fe80::/10
  ```

  客户端 IP 解析会从右往左遍历 `X-Forwarded-For`，取第一个**不在**可信网段内的地址（最多 50 跳）。仅在缺少 `X-Forwarded-For` 时才使用 `X-Real-IP`。不可信对端伪造的头不会影响速率限制、账户锁定或审计归属。

  ::: warning `TRUSTED_PROXIES` 会替换默认列表
  设置 `TRUSTED_PROXIES` 会覆盖内置网段，请务必把本地和 Docker 网络一并写入。设为空值表示不信任任何代理，直接使用 TCP 对端地址。CIDR 格式非法会导致启动失败。
  :::

- 到应用使用 HTTP/1.1（HTTP/2 在反向代理处终止）：透传 `/v1/responses` 和 `/v1/realtime` 的 WebSocket 升级请求，并关闭 SSE 流式响应的缓冲。
- Keep-alive：`UVICORN_TIMEOUT_KEEPALIVE` 默认 600 秒。

## Cloudflare 这类短超时 CDN {#cloudflare-and-other-impatient-cdns}

Cloudflare 的免费和 Pro 套餐会在代理请求约 100 秒无响应时中断连接（错误 524），长推理请求很容易触发。代理提供两种缓解机制，均可在 **设置 → 高级 → 响应保活** 中热重载：

| 场景 | 机制 |
| --- | --- |
| 非流式请求耗时超过 `grace_seconds`（默认 60 秒） | 立即返回 `200 application/json`，并每隔 `interval_seconds`（默认 15 秒）写入一个空格字节，直到真实响应体就绪 |
| 流式请求上游长时间无输出 | 按间隔发送 SSE 注释帧（`: keep-alive`），SSE 客户端会自动忽略注释 |

需要注意的取舍：

- 进入保活模式后，HTTP 状态码已经确定为 **200**。后续发生的错误会以 `200` 加错误 JSON 的形式返回，只检查状态码的客户端会误判为成功。内层响应头（包括部分用量头）也会丢失。
- `audio/speech` 端点返回二进制内容，不启用保活。
- 如果客户端或 CDN 先断开连接，代理会取消上游调用，并将该请求记为 **499**。

::: note 保活默认值
未保存配置时，运行时默认为 **已启用、60 秒宽限、15 秒间隔**。设置表单会显示同样的默认值，保存后即按表单内容生效。
:::

## 示例：nginx

```nginx
server {
    listen 443 ssl;
    server_name llm.example.com;

    ssl_certificate     /etc/letsencrypt/live/llm.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/llm.example.com/privkey.pem;

    client_max_body_size 64m;   # 与 max_request_body_size_bytes 保持一致

    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_http_version 1.1;

        proxy_set_header Host              $host;
        proxy_set_header X-Forwarded-For   $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # 流式：关闭缓冲，调高读写超时
        proxy_buffering off;
        proxy_read_timeout 600s;
        proxy_send_timeout 600s;

        # WebSocket (/v1/responses, /v1/realtime)
        proxy_set_header Upgrade    $http_upgrade;
        proxy_set_header Connection "upgrade";
    }
}
```

将 `TRUSTED_PROXIES` 设为反向代理发起连接的网段（上面的示例对应 `127.0.0.1/32`），否则所有客户端都会被识别为反向代理的 IP，共用同一个速率限制桶。

## 安全响应头

应用会自动为每个响应添加以下安全头：

- `X-Content-Type-Options: nosniff`
- `X-Frame-Options: DENY`
- `X-XSS-Protection: 1; mode=block`
- `Referrer-Policy: strict-origin-when-cross-origin`
- `Permissions-Policy: geolocation=(), microphone=(), camera=()`
- `Content-Security-Policy`：
  `default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data: https:; font-src 'self' data:; connect-src 'self'; frame-ancestors 'none'`
- 当 `hsts_enabled` 开启时附带 `Strict-Transport-Security: max-age=31536000; includeSubDomains`（默认 **true**，可在 [服务器设置](/zh/admin/settings#security-rate-limiting) 中关闭，仅建议本地 HTTP 开发时关闭）

无需在反向代理上重复添加这些头，但建议在边缘层配置 HTTP 到 HTTPS 的重定向。

## CORS {#cors}

仅当管理界面与 API 处于**不同源**时才需要配置 CORS。允许的源在 **设置 → 高级 → CORS 源** 中配置，保存后热重载；列表为空则关闭 CORS。

对于允许列表中的源，预检响应会校验并动态回显客户端请求的头名称（最多 64 个）。SDK 发送 `x-api-key`、`anthropic-beta`、`x-stainless-*` 或提供商标识头时不会在预检阶段被拦截。

::: warning CORS 在鉴权、请求体大小和速率限制之后执行
被鉴权、请求体大小或速率限制拒绝的请求会在添加 CORS 头**之前**返回，因此浏览器会显示笼统的 CORS 失败，看不到真实的 401、413 或 429。排查跨源问题时，请查看代理日志或用 `curl` 复现。
:::

## 请求体大小

`max_request_body_size_bytes` 默认 **64 MiB**，可满足多模态和批处理负载（base64 图片、音频、PDF），同时限制单次请求的内存占用。带 `Content-Length` 的请求会直接按头检查；分块传输或未声明长度的 HTTP/2 请求体会在流式读取时计数，超过上限立即中止。请在 [服务器设置](/zh/admin/settings#security-rate-limiting) 中调整，并确保反向代理的请求体上限不低于该值。
