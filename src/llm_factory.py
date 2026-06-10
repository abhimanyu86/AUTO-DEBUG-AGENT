"""One place that builds the LLM and the embedding model from config.yaml.

This is the 'swap backend in one config line' piece. Nothing else in the
codebase imports a concrete provider — they all call get_llm() / get_embeddings().
"""
from __future__ import annotations

import functools
import pathlib

import yaml
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

_CONFIG_PATH = pathlib.Path(__file__).resolve().parent.parent / "config.yaml"


@functools.lru_cache(maxsize=1)
def load_config() -> dict:
    with open(_CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def get_llm(streaming: bool = False) -> BaseChatModel:
    cfg = load_config()["llm"]
    provider = cfg["provider"].lower()

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=cfg["model"],
            temperature=cfg["temperature"],
            max_tokens=cfg["max_tokens"],
            streaming=streaming,
        )
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=cfg["model"],
            temperature=cfg["temperature"],
            max_tokens=cfg["max_tokens"],
            streaming=streaming,
        )
    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=cfg["model"],
            temperature=cfg["temperature"],
            max_tokens=cfg["max_tokens"],
            streaming=streaming,
        )
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=cfg["model"],
            temperature=cfg["temperature"],
            num_predict=cfg["max_tokens"],
        )
    raise ValueError(f"Unknown LLM provider: {provider}")


@functools.lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    cfg = load_config()["embeddings"]
    provider = cfg["provider"].lower()

    if provider == "huggingface":
        # Local model — runs on CPU, no API key, no cost.
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name=cfg["model"],
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=cfg["model"])
    raise ValueError(f"Unknown embeddings provider: {provider}")
