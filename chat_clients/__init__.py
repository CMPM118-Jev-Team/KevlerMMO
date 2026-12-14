"""Shared HTTP chat/embed adapters for Memory and future System 2."""

from chat_clients.http import AnthropicChat, HttpEmbedder, OpenAIChat, make_chat_client

__all__ = ["AnthropicChat", "HttpEmbedder", "OpenAIChat", "make_chat_client"]
