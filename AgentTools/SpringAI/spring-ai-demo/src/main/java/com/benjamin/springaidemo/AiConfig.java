package com.benjamin.springaidemo;

import org.springframework.ai.chat.client.ChatClient;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration
public class AiConfig {

    /**
     * ChatClient 是 Spring AI 的统一入口：Builder 负责配置，build 后作为 Bean 注入。
     * 把构建过程挪到配置类里，Controller 直接注入 ChatClient，单测时 mock 更简单。
     */
    @Bean
    public ChatClient chatClient(ChatClient.Builder builder) {
        return builder
                .defaultSystem("你是一个简洁的助手，用中文回答。")
                .build();
    }
}
