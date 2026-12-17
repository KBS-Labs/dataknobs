# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""LLM utilities for DataKnobs."""

from dataknobs_llm.llm import (
    LLMProvider,
    LLMConfig,
    EmbeddingOverflow,
    EMBEDDING_OVERFLOW_POLICIES,
    PromptOverflow,
    PROMPT_OVERFLOW_POLICIES,
    LLMMessage,
    LLMResponse,
    LLMStreamResponse,
    CompletionMode,
    ModelCapability,
    ModelConstraints,
    ModelProfile,
    ModelPricing,
    ModelMetadataSource,
    LayeredModelProfileResolver,
    model_metadata_sources,
    normalize_llm_config,
    OpenAIProvider,
    AnthropicProvider,
    BedrockProvider,
    OllamaProvider,
    HuggingFaceProvider,
    EchoProvider,
    CachingEmbedProvider,
    EmbeddingCache,
    MemoryEmbeddingCache,
    LLMProviderFactory,
    create_llm_provider,
    create_embedding_provider,
    FLAT_EMBEDDING_PASSTHROUGHS,
    reads_nested_embedding,
    create_text_embedder,
    LLMProviderEmbedder,
    create_caching_provider,
    TemplateStrategy,
    MessageTemplate,
    MessageBuilder,
    ResponseParser,
    TokenCounter,
    CostCalculator,
    render_conditional_template,
)

from dataknobs_llm.tools import (
    Tool,
    ToolRegistry,
)

# Conversation summarization seam (shared by compact_history + SummaryMemory)
from dataknobs_llm.summarization import (
    DEFAULT_SUMMARIZATION_PROMPT,
    LLMSummarizer,
    Summarizer,
    format_messages_for_summary,
    summarize_messages,
)

# Intent classification
from dataknobs_llm.intent import (
    CompositeIntentClassifier,
    DEFAULT_AFFIRMATIVE_SIGNALS,
    DEFAULT_LLM_PROMPT_TEMPLATE,
    DEFAULT_NEGATION_KEYWORDS,
    DEFAULT_NEGATIVE_SIGNALS,
    DEFAULT_VOCABULARY,
    IntentClassifier,
    IntentClassifierFactory,
    IntentMatchResult,
    IntentSpec,
    KeywordIntentClassifier,
    LLMIntentClassifier,
    NegationFilter,
    create_intent_classifier,
    default_word_boundary_tokenizer,
    intent_classifier_backends,
    word_in_text,
)

# Execution utilities
from dataknobs_llm.execution.parallel import (
    DeterministicTask,
    LLMTask,
    ParallelLLMExecutor,
    TaskResult,
)

# Exceptions
from dataknobs_llm.exceptions import (
    ContextLengthExceededError,
    ResponseQueueExhaustedError,
    ToolsNotSupportedError,
)

# Testing utilities (for test code)
from dataknobs_llm.testing import (
    CallTracker,
    CapturedCall,
    CapturingProvider,
    ErrorResponse,
    ResponseSequenceBuilder,
    extraction_response,
    llm_message_from_dict,
    llm_message_to_dict,
    llm_response_from_dict,
    llm_response_to_dict,
    multi_tool_response,
    text_response,
    tool_call_from_dict,
    tool_call_response,
    tool_call_to_dict,
)

__version__ = "0.10.0"

__all__ = [
    # Base classes
    "LLMProvider",
    "LLMConfig",
    "EmbeddingOverflow",
    "EMBEDDING_OVERFLOW_POLICIES",
    "PromptOverflow",
    "PROMPT_OVERFLOW_POLICIES",
    "LLMMessage",
    "LLMResponse",
    "LLMStreamResponse",
    "CompletionMode",
    "ModelCapability",
    "ModelConstraints",
    "ModelProfile",
    "ModelPricing",
    "ModelMetadataSource",
    "LayeredModelProfileResolver",
    "model_metadata_sources",
    "normalize_llm_config",
    # Providers
    "OpenAIProvider",
    "AnthropicProvider",
    "BedrockProvider",
    "OllamaProvider",
    "HuggingFaceProvider",
    "EchoProvider",
    "CachingEmbedProvider",
    "EmbeddingCache",
    "MemoryEmbeddingCache",
    "LLMProviderFactory",
    "create_llm_provider",
    "create_embedding_provider",
    "reads_nested_embedding",
    "FLAT_EMBEDDING_PASSTHROUGHS",
    "create_text_embedder",
    "LLMProviderEmbedder",
    "create_caching_provider",
    # Utils
    "TemplateStrategy",
    "MessageTemplate",
    "MessageBuilder",
    "ResponseParser",
    "TokenCounter",
    "CostCalculator",
    "render_conditional_template",
    # Tools
    "Tool",
    "ToolRegistry",
    # Summarization seam
    "Summarizer",
    "LLMSummarizer",
    "summarize_messages",
    "format_messages_for_summary",
    "DEFAULT_SUMMARIZATION_PROMPT",
    # Intent classification
    "IntentClassifier",
    "IntentClassifierFactory",
    "IntentSpec",
    "IntentMatchResult",
    "KeywordIntentClassifier",
    "LLMIntentClassifier",
    "CompositeIntentClassifier",
    "NegationFilter",
    "intent_classifier_backends",
    "create_intent_classifier",
    "DEFAULT_VOCABULARY",
    "DEFAULT_LLM_PROMPT_TEMPLATE",
    "DEFAULT_NEGATION_KEYWORDS",
    "DEFAULT_AFFIRMATIVE_SIGNALS",
    "DEFAULT_NEGATIVE_SIGNALS",
    "word_in_text",
    "default_word_boundary_tokenizer",
    # Execution
    "ParallelLLMExecutor",
    "LLMTask",
    "DeterministicTask",
    "TaskResult",
    # Exceptions
    "ContextLengthExceededError",
    "ResponseQueueExhaustedError",
    "ToolsNotSupportedError",
    # Testing utilities
    "CallTracker",
    "CapturedCall",
    "CapturingProvider",
    "ErrorResponse",
    "ResponseSequenceBuilder",
    "extraction_response",
    "llm_message_from_dict",
    "llm_message_to_dict",
    "llm_response_from_dict",
    "llm_response_to_dict",
    "multi_tool_response",
    "text_response",
    "tool_call_from_dict",
    "tool_call_response",
    "tool_call_to_dict",
]
