#!/usr/bin/env python3
"""Gemini API 并行压力测试脚本
作者: mkx
日期: 2026-02-27
说明: 支持 Chat Completions、Responses、Gemini 原生三种 API
  - chat:      /v1/chat/completions (OpenAI 格式)
  - responses: /v1/responses (OpenAI Responses 格式)
  - gemini:    /v1beta/models/{model}:generateContent (Gemini 原生格式)
"""

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import aiohttp


# ── .env 加载 ─────────────────────────────────────────────
def _load_dotenv():
    """从脚本同目录的 .env 文件加载环境变量（不覆盖已有值） - mkx 2026-02-28"""
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()

# ── 默认常量 ──────────────────────────────────────────────
DEFAULT_URL = os.environ.get("PRESS_API_URL", "")
DEFAULT_KEY = os.environ.get("PRESS_API_KEY", "")
DEFAULT_MODEL = os.environ.get("PRESS_MODEL", "gemini-3.1-pro-preview")
DEFAULT_CONCURRENCY = 10
DEFAULT_TOTAL = 100
DEFAULT_TIMEOUT = 60
DEFAULT_PROMPT = "Hello"
DEFAULT_API = "gemini"
DEFAULT_STREAM = True


# ── 数据结构 ──────────────────────────────────────────────
@dataclass
class RequestResult:
    status_code: int = 0
    latency: float = 0.0
    ttft: float = 0.0
    tokens: int = 0
    success: bool = False
    error: Optional[str] = None


@dataclass
class Stats:
    total: int = 0
    success: int = 0
    failed: int = 0
    success_rate: float = 0.0
    wall_time: float = 0.0
    rps: float = 0.0
    latency_avg: float = 0.0
    latency_min: float = 0.0
    latency_max: float = 0.0
    latency_p50: float = 0.0
    latency_p90: float = 0.0
    latency_p95: float = 0.0
    latency_p99: float = 0.0
    ttft_avg: float = 0.0
    ttft_p50: float = 0.0
    ttft_p90: float = 0.0
    total_tokens: int = 0
    avg_tokens: float = 0.0
    token_throughput: float = 0.0
    errors: dict = field(default_factory=dict)


class StatsCollector:
    def __init__(self):
        self.results: List[RequestResult] = []
        self.wall_start: float = 0.0
        self.wall_end: float = 0.0

    def add(self, result: RequestResult):
        self.results.append(result)

    def report(self) -> Stats:
        s = Stats()
        s.total = len(self.results)
        s.wall_time = self.wall_end - self.wall_start

        ok = [r for r in self.results if r.success]
        s.success = len(ok)
        s.failed = s.total - s.success
        s.success_rate = (s.success / s.total * 100) if s.total else 0.0
        s.rps = s.total / s.wall_time if s.wall_time > 0 else 0.0

        # 延迟统计（仅成功请求）
        if ok:
            lats = sorted(r.latency for r in ok)
            s.latency_avg = sum(lats) / len(lats)
            s.latency_min = lats[0]
            s.latency_max = lats[-1]
            s.latency_p50 = _percentile(lats, 50)
            s.latency_p90 = _percentile(lats, 90)
            s.latency_p95 = _percentile(lats, 95)
            s.latency_p99 = _percentile(lats, 99)

        # TTFT 统计（仅流式且成功的请求）
        ttfts = sorted(r.ttft for r in ok if r.ttft > 0)
        if ttfts:
            s.ttft_avg = sum(ttfts) / len(ttfts)
            s.ttft_p50 = _percentile(ttfts, 50)
            s.ttft_p90 = _percentile(ttfts, 90)

        # Token 统计
        s.total_tokens = sum(r.tokens for r in ok)
        s.avg_tokens = s.total_tokens / s.success if s.success else 0.0
        s.token_throughput = s.total_tokens / s.wall_time if s.wall_time > 0 else 0.0

        # 错误分布
        for r in self.results:
            if not r.success and r.error:
                s.errors[r.error] = s.errors.get(r.error, 0) + 1

        return s


def _percentile(sorted_data: List[float], p: int) -> float:
    """从已排序列表中取百分位值"""
    n = len(sorted_data)
    idx = (p / 100) * (n - 1)
    lo = int(idx)
    hi = min(lo + 1, n - 1)
    frac = idx - lo
    return sorted_data[lo] * (1 - frac) + sorted_data[hi] * frac


# ── 进度显示 ──────────────────────────────────────────────
class Progress:
    def __init__(self, total: int):
        self.total = total
        self.done = 0
        self.ok = 0
        self.fail = 0
        self.start = time.monotonic()
        self._lock = asyncio.Lock()

    async def update(self, success: bool):
        async with self._lock:
            self.done += 1
            if success:
                self.ok += 1
            else:
                self.fail += 1
            elapsed = time.monotonic() - self.start
            rps = self.done / elapsed if elapsed > 0 else 0
            sys.stderr.write(
                f"\r[进行中] 完成: {self.done}/{self.total}"
                f" | 成功: {self.ok} | 失败: {self.fail}"
                f" | 速率: {rps:.1f} req/s"
            )
            sys.stderr.flush()

    def finish(self):
        sys.stderr.write("\n")
        sys.stderr.flush()


# ── Payload 构造 ──────────────────────────────────────────
def build_payload(api: str, model: str, prompt: str, stream: bool) -> dict:
    """根据 API 类型构造请求体"""
    if api == "chat":
        return {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": stream,
        }
    if api == "gemini":
        # Gemini 原生格式，与 new-api 渠道测试一致 - mkx 2026-02-27
        return {
            "contents": [
                {"role": "user", "parts": [{"text": prompt}]}
            ],
            "generationConfig": {
                "maxOutputTokens": 3000,
            },
            "safetySettings": [
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "OFF"},
                {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "OFF"},
                {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "OFF"},
                {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "OFF"},
            ],
        }
    # responses API
    payload = {"model": model, "input": prompt}
    if stream:
        payload["stream"] = True
    return payload


# ── 响应解析: Chat Completions ────────────────────────────
def parse_chat_response(data: dict) -> int:
    """从 chat completions 响应中提取 output token 数"""
    usage = data.get("usage", {})
    return usage.get("completion_tokens", 0)


def parse_chat_stream_chunk(chunk: dict):
    """从 chat completions 流式 chunk 中提取 content delta，返回内容或 None"""
    choices = chunk.get("choices", [])
    if choices:
        delta = choices[0].get("delta", {})
        return delta.get("content")
    return None


# ── 响应解析: Gemini 原生 ─────────────────────────────────
def parse_gemini_response(data: dict) -> int:
    """从 Gemini 原生响应中提取 output token 数"""
    usage = data.get("usageMetadata", {})
    return usage.get("candidatesTokenCount", 0)


def parse_gemini_stream_chunk(data: dict):
    """从 Gemini 流式 chunk 中提取文本内容，返回内容或 None"""
    candidates = data.get("candidates", [])
    if candidates:
        parts = candidates[0].get("content", {}).get("parts", [])
        for part in parts:
            text = part.get("text")
            if text:
                return text
    return None


# ── 响应解析: Responses API ───────────────────────────────
def parse_responses_response(data: dict) -> int:
    """从 responses API 响应中提取 output token 数"""
    usage = data.get("usage", {})
    return usage.get("output_tokens", 0)


def parse_responses_stream_event(event_type: str, event_data: dict):
    """从 responses API 流式事件中提取文本 delta，返回内容或 None"""
    # 文本增量事件
    if event_type == "response.output_text.delta":
        return event_data.get("delta", "")
    # content_part delta 也可能携带文本
    if event_type == "response.content_part.delta":
        return event_data.get("delta", "")
    return None


# ── 单次请求 ──────────────────────────────────────────────
async def execute_request(
    session: aiohttp.ClientSession,
    url: str,
    headers: dict,
    payload: dict,
    stream: bool,
    api: str,
) -> RequestResult:
    result = RequestResult()
    t0 = time.monotonic()

    try:
        async with session.post(url, headers=headers, json=payload) as resp:
            result.status_code = resp.status

            if not stream:
                body = await resp.text()
                result.latency = time.monotonic() - t0
                if resp.status == 200:
                    data = json.loads(body)
                    if api == "chat":
                        result.tokens = parse_chat_response(data)
                    elif api == "gemini":
                        result.tokens = parse_gemini_response(data)
                    else:
                        result.tokens = parse_responses_response(data)
                    result.success = True
                else:
                    result.error = f"{resp.status} {resp.reason}"
            else:
                # 流式 SSE 解析
                first_token = False
                token_count = 0

                if api == "chat":
                    # Chat Completions 流式: data: {...}\n
                    async for raw_line in resp.content:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        content = parse_chat_stream_chunk(chunk)
                        if content:
                            if not first_token:
                                result.ttft = time.monotonic() - t0
                                first_token = True
                            token_count += 1
                elif api == "gemini":
                    # Gemini 原生流式: data: {...}\n (alt=sse) - mkx 2026-02-27
                    async for raw_line in resp.content:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        # 从 usageMetadata 中提取最终 token 数
                        usage_meta = chunk.get("usageMetadata", {})
                        tok = usage_meta.get("candidatesTokenCount", 0)
                        if tok:
                            token_count = tok

                        content = parse_gemini_stream_chunk(chunk)
                        if content:
                            if not first_token:
                                result.ttft = time.monotonic() - t0
                                first_token = True
                else:
                    # Responses API 流式: event: type\ndata: {...}\n
                    current_event = ""
                    async for raw_line in resp.content:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if line.startswith("event:"):
                            current_event = line[6:].strip()
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            event_data = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        # 完成事件中可能包含 usage
                        if current_event == "response.completed":
                            usage = event_data.get("response", {}).get("usage", {})
                            tok = usage.get("output_tokens", 0)
                            if tok:
                                token_count = tok
                            continue

                        content = parse_responses_stream_event(current_event, event_data)
                        if content:
                            if not first_token:
                                result.ttft = time.monotonic() - t0
                                first_token = True
                            token_count += 1

                result.latency = time.monotonic() - t0
                result.tokens = token_count
                if resp.status == 200:
                    result.success = True
                else:
                    result.error = f"{resp.status} {resp.reason}"

    except asyncio.TimeoutError:
        result.latency = time.monotonic() - t0
        result.error = "Timeout"
    except aiohttp.ClientError as e:
        result.latency = time.monotonic() - t0
        result.error = str(e)
    except Exception as e:
        result.latency = time.monotonic() - t0
        result.error = f"Unexpected: {e}"

    return result


# ── 调度器 ────────────────────────────────────────────────
async def run_press(
    url: str,
    key: str,
    model: str,
    concurrency: int,
    total: int,
    stream: bool,
    prompt: str,
    timeout: int,
    api: str,
) -> StatsCollector:
    # 拼接 API endpoint 路径，按 new-api 渠道测试逻辑 - mkx 2026-02-27
    base = url.rstrip("/")
    if api == "gemini":
        # Gemini 原生: /v1beta/models/{model}:{action}
        if stream:
            action = "streamGenerateContent?alt=sse"
        else:
            action = "generateContent"
        endpoint = f"{base}/v1beta/models/{model}:{action}"
    elif api == "chat":
        endpoint = f"{base}/v1/chat/completions"
    else:
        endpoint = f"{base}/v1/responses"

    if api == "gemini":
        # Gemini 原生使用 x-goog-api-key 认证
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": key,
        }
        if stream:
            headers["Accept"] = "text/event-stream"
    else:
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
    payload = build_payload(api, model, prompt, stream)

    connector = aiohttp.TCPConnector(limit=concurrency)
    client_timeout = aiohttp.ClientTimeout(total=timeout)
    collector = StatsCollector()
    progress = Progress(total)
    sem = asyncio.Semaphore(concurrency)

    async def task():
        async with sem:
            result = await execute_request(
                session, endpoint, headers, payload, stream, api
            )
            collector.add(result)
            await progress.update(result.success)

    async with aiohttp.ClientSession(
        connector=connector, timeout=client_timeout
    ) as session:
        collector.wall_start = time.monotonic()
        await asyncio.gather(*(task() for _ in range(total)))
        collector.wall_end = time.monotonic()

    progress.finish()
    return collector


# ── 报告输出 ──────────────────────────────────────────────
def print_report(s: Stats, model: str, concurrency: int, stream: bool, api: str):
    print()
    print("============ 压测报告 ============")
    print(f"模型:           {model}")
    print(f"API:            {api}")
    print(f"并发数:         {concurrency}")
    print(f"流式:           {'是' if stream else '否'}")
    print(f"总请求数:       {s.total}")
    print(f"成功数:         {s.success}")
    print(f"失败数:         {s.failed}")
    print(f"成功率:         {s.success_rate:.2f}%")
    print(f"总耗时:         {s.wall_time:.2f}s")
    print(f"RPS:            {s.rps:.2f} req/s")

    if s.success:
        print()
        print("--- 延迟统计 (秒) ---")
        print(f"平均:           {s.latency_avg:.2f}")
        print(f"最小:           {s.latency_min:.2f}")
        print(f"最大:           {s.latency_max:.2f}")
        print(f"P50:            {s.latency_p50:.2f}")
        print(f"P90:            {s.latency_p90:.2f}")
        print(f"P95:            {s.latency_p95:.2f}")
        print(f"P99:            {s.latency_p99:.2f}")

    if s.ttft_avg > 0:
        print()
        print("--- TTFT 统计 (秒) ---")
        print(f"平均:           {s.ttft_avg:.2f}")
        print(f"P50:            {s.ttft_p50:.2f}")
        print(f"P90:            {s.ttft_p90:.2f}")

    if s.success:
        print()
        print("--- Token 统计 ---")
        print(f"总输出 Token:   {s.total_tokens}")
        print(f"平均 Token/req: {s.avg_tokens:.1f}")
        print(f"Token 吞吐:     {s.token_throughput:.1f} token/s")

    if s.errors:
        print()
        print("--- 错误分布 ---")
        for err, cnt in sorted(s.errors.items(), key=lambda x: -x[1]):
            print(f"{err}: {cnt}")

    print("=================================")


# ── CLI 入口 ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Gemini API 并行压力测试",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-u", "--url", default=DEFAULT_URL, help="API 地址")
    parser.add_argument("-k", "--key", default=DEFAULT_KEY, help="API Key")
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL, help="模型名")
    parser.add_argument(
        "-c", "--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="并发数"
    )
    parser.add_argument(
        "-n", "--total", type=int, default=DEFAULT_TOTAL, help="总请求数"
    )
    parser.add_argument(
        "-s", "--stream", action=argparse.BooleanOptionalAction,
        default=DEFAULT_STREAM, help="启用流式请求"
    )
    parser.add_argument("-p", "--prompt", default=DEFAULT_PROMPT, help="测试 prompt")
    parser.add_argument(
        "-t", "--timeout", type=int, default=DEFAULT_TIMEOUT, help="单请求超时(秒)"
    )
    parser.add_argument(
        "-a", "--api", default=DEFAULT_API,
        choices=["chat", "responses", "gemini"],
        help="API 类型: chat | responses | gemini (原生 /v1beta/models)"
    )

    args = parser.parse_args()

    api_labels = {"chat": "Chat Completions", "responses": "Responses", "gemini": "Gemini Native"}
    api_label = api_labels[args.api]
    print(f"开始压测: {args.model} @ {args.url}")
    print(f"API: {api_label} | 并发: {args.concurrency} | 总数: {args.total} | 流式: {args.stream}")
    print()

    collector = asyncio.run(
        run_press(
            url=args.url,
            key=args.key,
            model=args.model,
            concurrency=args.concurrency,
            total=args.total,
            stream=args.stream,
            prompt=args.prompt,
            timeout=args.timeout,
            api=args.api,
        )
    )

    stats = collector.report()
    print_report(stats, args.model, args.concurrency, args.stream, args.api)


if __name__ == "__main__":
    main()
