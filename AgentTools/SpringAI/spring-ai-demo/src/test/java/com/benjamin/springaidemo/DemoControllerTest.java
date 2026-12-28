package com.benjamin.springaidemo;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import java.util.List;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;
import org.springframework.web.client.ResourceAccessException;

import reactor.core.publisher.Flux;

/**
 * Controller 层单测：mock ChatClient / RagClient，不调真实 API、不依赖网络。
 *
 * 验收点：
 * 1) /chat/stream 把模型返回的 token 原样流转出去；
 * 2) /ask 正确序列化 answer / citations / refused / latency_ms；
 * 3) RAG 服务连不上时返回 503，而不是 500。
 */
@ExtendWith(MockitoExtension.class)
class DemoControllerTest {

    @Mock
    private ChatClient chatClient;

    @Mock
    private RagClient ragClient;

    private DemoController controller;
    private MockMvc mockMvc;

    @BeforeEach
    void setUp() {
        controller = new DemoController(chatClient, ragClient);
        mockMvc = MockMvcBuilders.standaloneSetup(controller).build();
    }

    @Test
    void chatStream_returnsModelTokens() {
        // ChatClient 是链式 API，逐层 mock：prompt() → user() → stream() → content()
        ChatClient.ChatClientRequestSpec requestSpec = mock(ChatClient.ChatClientRequestSpec.class);
        ChatClient.StreamResponseSpec streamSpec = mock(ChatClient.StreamResponseSpec.class);
        when(chatClient.prompt()).thenReturn(requestSpec);
        when(requestSpec.user("用一句话介绍 RAG")).thenReturn(requestSpec);
        when(requestSpec.stream()).thenReturn(streamSpec);
        when(streamSpec.content()).thenReturn(Flux.just("R", "AG", "是", "检索增强生成"));

        List<String> tokens = controller.chatStream("用一句话介绍 RAG").collectList().block();

        assertThat(tokens).containsExactly("R", "AG", "是", "检索增强生成");
    }

    @Test
    void ask_returnsAnswerAndCitations() throws Exception {
        RagResponse resp = new RagResponse(
                "重写equals之后，还必须重写hashCode [1]。",
                List.of(new Citation(1, 12, "chunk-1", "只要重写 equals，就必须重写 hashCode。")),
                false, 490, 0.0328f);
        when(ragClient.ask("重写equals之后还必须重写哪个方法？")).thenReturn(resp);

        mockMvc.perform(post("/ask")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"question\":\"重写equals之后还必须重写哪个方法？\"}"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.answer").value("重写equals之后，还必须重写hashCode [1]。"))
                .andExpect(jsonPath("$.citations[0].page").value(12))
                .andExpect(jsonPath("$.refused").value(false))
                .andExpect(jsonPath("$.latency_ms").value(490));
    }

    @Test
    void ask_whenRagServiceDown_returns503() throws Exception {
        when(ragClient.ask(anyString())).thenThrow(new ResourceAccessException("Connection refused"));

        mockMvc.perform(post("/ask")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"question\":\"任意问题\"}"))
                .andExpect(status().isServiceUnavailable())
                .andExpect(jsonPath("$.code").value("RAG_UNAVAILABLE"));
    }
}
