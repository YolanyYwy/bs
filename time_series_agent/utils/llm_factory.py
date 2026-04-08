"""
LLM Factory — returns a LangChain-compatible chat model.

Supported providers:
  - "openai"       : ChatOpenAI (default, requires OPENAI_API_KEY)
  - "local_qwen"   : LocalQwenLLM (loads Qwen3-4B from local path, no API key needed)

Usage:
    from utils.llm_factory import get_llm
    llm = get_llm(provider="local_qwen", model_path="path/to/model")
    llm = get_llm(provider="openai", model="gpt-4o")
"""

import logging
from typing import Any, Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Local Qwen wrapper
# ─────────────────────────────────────────────────────────────────────────────

class LocalQwenLLM:
    """
    LangChain BaseChatModel-compatible wrapper for a local HuggingFace Qwen model.
    Loads the model once (singleton per model_path) and exposes .invoke() so it
    can be used as a drop-in replacement for ChatOpenAI.
    """

    _instances: Dict[str, "LocalQwenLLM"] = {}

    def __new__(cls, model_path: str, **kwargs):
        # Singleton: reuse loaded model across agents
        if model_path not in cls._instances:
            instance = super().__new__(cls)
            instance._initialized = False
            cls._instances[model_path] = instance
        return cls._instances[model_path]

    def __init__(
        self,
        model_path: str,
        temperature: float = 0.1,
        max_new_tokens: int = 1024,
        load_in_4bit: bool = True,
        device_map: str = "auto",
        **kwargs,
    ):
        if self._initialized:
            return
        self.model_path = model_path
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._tokenizer = None
        self._device = None
        self._load_in_4bit = load_in_4bit
        self._initialized = True
        logger.info(f"LocalQwenLLM created (model will be loaded on first call): {model_path}")

    def _load(self):
        """Lazy-load the model on first use."""
        if self._model is not None:
            return
        logger.info(f"Loading Qwen model from {self.model_path} ...")
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)

        cuda_available = torch.cuda.is_available()
        load_kwargs: Dict[str, Any] = {"low_cpu_mem_usage": True}

        # Try 4-bit quantization on GPU; fall back to fp16
        if self._load_in_4bit and cuda_available:
            try:
                from transformers import BitsAndBytesConfig
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
                load_kwargs["device_map"] = "auto"
                logger.info("Using 4-bit quantization on GPU")
            except Exception as e:
                logger.warning(f"4-bit quant unavailable ({e}), falling back to fp16 on GPU")
                load_kwargs["torch_dtype"] = torch.float16
                load_kwargs["device_map"] = "auto"
        elif cuda_available:
            load_kwargs["torch_dtype"] = torch.float16
            load_kwargs["device_map"] = "auto"
            logger.info("Using fp16 on GPU")
        else:
            load_kwargs["torch_dtype"] = torch.float16
            logger.info("CUDA not available — loading fp16 on CPU")

        self._model = AutoModelForCausalLM.from_pretrained(self.model_path, **load_kwargs)
        self._device = next(self._model.parameters()).device
        logger.info(f"Qwen model loaded on {self._device}")

    # ── LangChain-compatible interface ────────────────────────────────────

    def invoke(self, messages, **kwargs) -> "_FakeAIMessage":
        """
        Accept the same message format as ChatOpenAI.invoke():
          messages = [SystemMessage(...), HumanMessage(...)]
        Returns an object with a .content attribute.
        """
        import torch
        self._load()

        prompt = self._messages_to_prompt(messages)
        inputs = self._tokenizer(prompt, return_tensors="pt")
        # Move inputs to same device as model
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": self._tokenizer.eos_token_id,
        }
        if self.temperature > 0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = self.temperature
        else:
            gen_kwargs["do_sample"] = False

        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **gen_kwargs)

        # Decode only the newly generated tokens
        new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        text = self._tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        return _FakeAIMessage(text)

    def with_structured_output(self, schema):
        """
        Minimal shim for structured output.
        Returns a wrapper that calls invoke() and tries to parse JSON matching schema.
        """
        return _StructuredOutputWrapper(self, schema)

    # ── Helpers ───────────────────────────────────────────────────────────

    def _messages_to_prompt(self, messages) -> str:
        """
        Convert a list of LangChain messages to a chat-template prompt.
        Falls back to simple concatenation if the tokenizer has no chat template.
        """
        self._load()
        tokenizer = self._tokenizer

        # Build message dicts for apply_chat_template
        msg_dicts = []
        for m in messages:
            role = _get_role(m)
            content = m.content if hasattr(m, "content") else str(m)
            msg_dicts.append({"role": role, "content": content})

        try:
            prompt = tokenizer.apply_chat_template(
                msg_dicts,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,   # Qwen3 thinking mode off for structured output
            )
            return prompt
        except Exception:
            # Fallback: plain concatenation
            parts = []
            for d in msg_dicts:
                parts.append(f"[{d['role'].upper()}]\n{d['content']}")
            parts.append("[ASSISTANT]")
            return "\n\n".join(parts)


class _FakeAIMessage:
    """Minimal stand-in for langchain_core AIMessage."""
    def __init__(self, content: str):
        self.content = content

    def __repr__(self):
        return f"AIMessage(content={self.content[:80]!r})"


class _StructuredOutputWrapper:
    """
    Wraps LocalQwenLLM.invoke() and tries to parse the response as JSON
    matching the requested TypedDict schema.
    """
    def __init__(self, llm: LocalQwenLLM, schema):
        self._llm = llm
        self._schema = schema

    def invoke(self, messages, **kwargs):
        response = self._llm.invoke(messages, **kwargs)
        import json, re
        text = response.content
        # Try to extract JSON from the response
        m = re.search(r'\{.*\}', text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass
        # Return raw text wrapped in a dict so callers don't crash
        return {"raw_response": text}


def _get_role(message) -> str:
    """Infer role string from a LangChain message object."""
    cls_name = type(message).__name__.lower()
    if "system" in cls_name:
        return "system"
    if "human" in cls_name or "user" in cls_name:
        return "user"
    if "ai" in cls_name or "assistant" in cls_name:
        return "assistant"
    return "user"


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def get_llm(
    provider: str = "openai",
    model: str = "gpt-4o",
    temperature: float = 0.1,
    model_path: str = None,
    load_in_4bit: bool = True,
    config: dict = None,
    **kwargs,
):
    """
    Return a LangChain-compatible LLM instance.

    Can be called directly with explicit args, or by passing a config dict
    (as agents do).  Config keys take precedence over positional defaults.

    Args:
        provider:     "openai" | "local_qwen"  (overridden by config["llm_provider"])
        model:        OpenAI model name         (overridden by config["llm_model"])
        temperature:  Sampling temperature      (overridden by config["llm_temperature"])
        model_path:   Local model directory     (overridden by config["llm_model_path"])
        load_in_4bit: 4-bit quantization flag   (overridden by config["llm_load_in_4bit"])
        config:       Optional full config dict — values override the above defaults.
    """
    if config:
        provider    = config.get("llm_provider",    provider)
        model       = config.get("llm_model",       model)
        temperature = config.get("llm_temperature", temperature)
        model_path  = config.get("llm_model_path",  model_path)
        load_in_4bit = config.get("llm_load_in_4bit", load_in_4bit)

    if provider == "local_qwen":
        if not model_path:
            raise ValueError(
                "llm_model_path is required when llm_provider='local_qwen'. "
                "Set it in your config dict or pass model_path= directly."
            )
        return LocalQwenLLM(
            model_path=model_path,
            temperature=temperature,
            load_in_4bit=load_in_4bit,
        )

    # Default: OpenAI-compatible
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=model, temperature=temperature, **kwargs)
