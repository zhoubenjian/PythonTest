package com.benjamin.springaidemo;

import java.util.Map;

import org.springframework.ai.chat.client.ChatClient;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.client.ResourceAccessException;

import reactor.core.publisher.Flux;

@RestController
public class DemoController {

    private final ChatClient chatClient;
    private final RagClient ragClient;

    public DemoController(ChatClient chatClient, RagClient ragClient) {
        this.chatClient = chatClient;
        this.ragClient = ragClient;
    }

    /**
     * 1) Spring AI 直连 DeepSeek：SSE 流式输出。
     * 浏览器/curl 加 ?q=问题，边生成边返回，首字延迟低。
     */
    @GetMapping(value = "/chat/stream", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    public Flux<String> chatStream(@RequestParam("q") String question) {
        return chatClient.prompt()
                .user(question)
                .stream()
                .content();
    }

    /**
     * 2) Spring 的 RestClient 调 Python RAG 服务的 /ask。
     * 返回答案 + 引用页码；RAG 服务不可用时走 503。
     */
    @PostMapping("/ask")
    public RagResponse ask(@RequestBody AskRequest request) {
        return ragClient.ask(request.question());
    }

    @ExceptionHandler(ResourceAccessException.class)
    public ResponseEntity<Map<String, String>> onRagDown(ResourceAccessException e) {
        return ResponseEntity.status(503).body(Map.of(
                "code", "RAG_UNAVAILABLE",
                "message", "RAG 服务不可用，请确认 127.0.0.1:8000 已启动"
        ));
    }
}
