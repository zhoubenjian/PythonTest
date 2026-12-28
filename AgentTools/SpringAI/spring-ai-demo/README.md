# Spring AI 最小接入（Java + AI 混合岗专项）

一个最小可运行的 Spring Boot 3.4 + Spring AI 1.0 工程，验证两件事：

1. **Java 侧用 Spring AI 调大模型**：`ChatClient` + DeepSeek + SSE 流式
2. **Java 后端调 Python RAG 服务**：`RestClient` + 超时 + 503 兜底

## 运行

```bash
# 1. 启动 Python RAG 服务（另一个终端，:8000）
cd RAG/app && python -m uvicorn api:app --port 8000

# 2. 启动本工程（需要 JDK 17，密钥从环境变量读）
set DEEPSEEK_API_KEY=sk-...
mvn spring-boot:run
```

或先打包再运行：

```bash
mvn -DskipTests package
java -jar target/spring-ai-demo-0.1.0.jar
```

密钥不写进配置文件：`application.yml` 用 `${DEEPSEEK_API_KEY}` 读环境变量。

## 测试

三层：

1. **单测（不依赖网络/密钥，可进 CI）**：`mvn test`
   - `DemoControllerTest`：mock `ChatClient` / `RagClient`，MockMvc 测 Controller
   - 覆盖：流式 token 透传、`/ask` 字段序列化、RAG 不可用返回 503
2. **手工冒烟**：起服务后 curl `/chat/stream` 和 `/ask`（见下）
3. **联调**：真 RAG + 真 DeepSeek（只跑一次确认，不进 CI）

单测结果：`Tests run: 3, Failures: 0, Errors: 0`。

> 排障提醒：`rag.base-url` 不能等于 `server.port`，否则 `/ask` 会调自己，
> 线程池被打满（200 线程）、请求 30s 超时、日志暴涨。
> 之前把两者都改成 10240 时踩过这个坑。

## 两个端点

### 1) `GET /chat/stream?q=...` — Spring AI 直连 DeepSeek（SSE 流式）

```bash
curl -N "http://127.0.0.1:8080/chat/stream?q=用一句话介绍RAG"
```

实测输出（逐 token 推送）：

```
data:R
data:AG
data:（
data:检索
data:增强
data:生成
```

### 2) `POST /ask` — Java 调 Python RAG 服务

请求体：`{"question": "重写equals之后还必须重写哪个方法？"}`

实测可答：

```json
{
  "answer": "重写equals之后，还必须重写hashCode [1]。",
  "citations": [{"index":1, "page":12, "id":"6f711a24dda6", "text":"..."}],
  "refused": false,
  "latency_ms": 490,
  "top1_score": 0.032786883
}
```

实测不可答：`{"answer":"资料中未找到。","citations":[],"refused":true,...}`

RAG 服务没启动时返回 `503 {"code":"RAG_UNAVAILABLE", ...}`。

## 三个关键点

| 概念 | 说明 |
|---|---|
| `ChatClient.Builder` | Spring AI 的统一入口；`defaultSystem(...)` 配系统提示，`prompt().user().stream().content()` 拿流式 token |
| `spring-ai-starter-model-deepseek` | 自动装配 `DeepSeekChatModel` + `ChatClient.Builder`，只需配 `spring.ai.deepseek.*` |
| `RestClient` | Spring 6 的同步 HTTP 客户端；配连接/读超时，`ResourceAccessException` 用 `@ExceptionHandler` 转 503 |

## 面试 2 分钟讲稿

> 这个 demo 验证 Java 侧怎么接 AI。
> 第一块是 Spring AI：通过 `spring-ai-starter-model-deepseek`
> 自动装配 ChatClient，Controller 里 `chatClient.prompt().user(q)
> .stream().content()` 返回 Flux，配合 `text/event-stream`
> 就是 SSE 流式，首字延迟低。
>
> 第二块是 Java 后端调我自己的 Python RAG 服务：
> 用 Spring 6 的 RestClient，post `/ask`，配了 2 秒连接超时、
> 30 秒读超时，RAG 挂了统一返回 503，不让异常直接抛给前端。
>
> 为什么要做这个：生产里 AI 服务通常是 Python，
> 业务后端是 Java——Java 侧负责鉴权、限流、编排，
> 这一层用 Spring AI + RestClient 就能接起来。

## 高频追问

- **Spring AI 的 ChatClient 是什么？**
  对 ChatModel 的一层流式 API 封装：Builder 配系统提示/Advisor，
  prompt() 发消息，call() 同步拿结果，stream() 流式拿 Flux。
- **Advisor 是什么？**
  请求/响应链路里的拦截器（类似 Filter），
  官方有记忆 Advisor（ChatMemory）、RAG Advisor 等；
  这个 demo 没用，因为 RAG 我是在 Python 侧自己做的。
- **和直接用 requests 调 OpenAI 兼容接口有什么区别？**
  写起来省掉 JSON 拼装、流式解析、重试；代价是多一个抽象层，
  出问题要能定位到 Spring AI 内部。
- **流式怎么落地的？**
  后端返回 Flux + `text/event-stream`，
  Tomcat 走 Servlet 异步响应逐段 flush；前端用 EventSource/fetch 读流。
- **超时和重试怎么配？**
  连接 2 秒、读取 30 秒；重试要小心，
  `/ask` 会消耗模型 token，非幂等，一般只对连接失败重试一次。
- **单体和微服务怎么选？**
  这个 demo 是同进程 Controller + 独立 RAG 服务；
  生产里 Java 网关与 Python 推理拆开部署、按团队边界拆更常见。
