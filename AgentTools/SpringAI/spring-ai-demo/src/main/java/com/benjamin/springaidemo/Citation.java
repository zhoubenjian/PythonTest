package com.benjamin.springaidemo;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;

@JsonIgnoreProperties(ignoreUnknown = true)
public record Citation(int index, int page, String id, String text) {
}
