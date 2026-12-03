from __future__ import annotations
import time, uuid
from openai import OpenAI, AsyncOpenAI
from .metrics import calculate_timing

def sync_client(endpoint):
    return OpenAI(base_url=endpoint["base_url"], api_key=endpoint.get("api_key","none"), timeout=1800)

def async_client(endpoint):
    return AsyncOpenAI(base_url=endpoint["base_url"], api_key=endpoint.get("api_key","none"), timeout=1800, max_retries=0)

def timed_chat(client, model, messages, max_tokens, request_id=None, condition=None,
               ignore_eos=True, temperature=0.0, seed=0, extra_body=None):
    request_id = request_id or str(uuid.uuid4())
    t0 = time.perf_counter()
    stream = client.chat.completions.create(
        model=model, messages=messages, max_tokens=max_tokens, temperature=temperature,
        top_p=1.0, seed=seed, stream=True, stream_options={"include_usage": True},
        extra_body={**(extra_body or {}), "ignore_eos": ignore_eos,
                    "min_tokens": max_tokens if ignore_eos else 0},
    )
    first = last = None
    chunks, usage, finish_reason = [], None, None
    for chunk in stream:
        if chunk.usage is not None:
            usage = chunk.usage
        if chunk.choices:
            choice = chunk.choices[0]
            if choice.delta.content:
                now = time.perf_counter()
                if first is None: first = now
                last = now
                chunks.append(choice.delta.content)
            if choice.finish_reason:
                finish_reason = choice.finish_reason
    if usage is None:
        raise RuntimeError("Server did not return usage; check stream_options.include_usage.")
    if first is None or last is None:
        raise RuntimeError("No text chunks received from server.")
    timing = calculate_timing(t0, first, last, usage.completion_tokens)
    return {
        "request_id": request_id, "condition": condition,
        "prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
        **timing, "finish_reason": finish_reason, "status": "completed",
        "error": None, "text": "".join(chunks),
        "started_at_epoch": t0,
    }

async def async_timed_chat(client, model, messages, max_tokens, request_id, condition,
                           ignore_eos=True, temperature=0.0, seed=0, extra_body=None):
    import asyncio
    t0 = time.perf_counter()
    stream = await client.chat.completions.create(
        model=model, messages=messages, max_tokens=max_tokens, temperature=temperature,
        top_p=1.0, seed=seed, stream=True, stream_options={"include_usage": True},
        extra_body={**(extra_body or {}), "ignore_eos": ignore_eos,
                    "min_tokens": max_tokens if ignore_eos else 0},
    )
    first = last = None
    chunks, usage, finish_reason = [], None, None
    async for chunk in stream:
        if chunk.usage is not None: usage = chunk.usage
        if chunk.choices:
            choice = chunk.choices[0]
            if choice.delta.content:
                now = time.perf_counter()
                if first is None: first = now
                last = now
                chunks.append(choice.delta.content)
            if choice.finish_reason: finish_reason = choice.finish_reason
    if usage is None or first is None or last is None:
        raise RuntimeError("Missing usage or streamed text.")
    timing = calculate_timing(t0, first, last, usage.completion_tokens)
    return {"request_id": request_id, "condition": condition,
            "prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
            **timing, "finish_reason": finish_reason, "status": "completed",
            "error": None, "text": "".join(chunks), "started_at_epoch": t0}
