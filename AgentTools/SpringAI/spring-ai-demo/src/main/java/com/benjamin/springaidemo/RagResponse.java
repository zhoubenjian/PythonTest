package com.benjamin.springaidemo;

import java.util.List;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;

@JsonIgnoreProperties(ignoreUnknown = true)
public record RagResponse(
        String answer,
        List<Citation> citations,
        boolean refused,
        @JsonProperty("latency_ms") int latencyMs,
        @JsonProperty("top1_score") float top1Score) {
}
