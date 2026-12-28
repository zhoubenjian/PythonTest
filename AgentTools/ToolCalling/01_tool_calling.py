"""Tool Calling 最小 demo：模型自己选工具、传参数、拿结果再回答。

流程（一次完整的「工具循环」）：
  1. 把 tools 定义（JSON Schema）和问题一起发给模型
  2. 模型返回 tool_calls：选哪个函数、传什么参数
  3. 本地执行函数，把结果包成 role=tool 的消息回填
  4. 再问模型，直到它给出最终回答

用法（仓库根目录）：
    python AgentTools/ToolCalling/01_tool_calling.py

零额外依赖：只用 requests 直连 DeepSeek（和 RAG/app/answer.py 同一套写法）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
MAX_ROUNDS = 5


def _load_env(path: Path = ROOT / '.env') -> dict:
    """只读仓库根 .env，不打印密钥。"""
    env = {}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            k, v = line.split('=', 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


ENV = _load_env()
API_KEY = ENV.get('DEEPSEEK_API_KEY', '')
API_BASE = ENV.get('DEEPSEEK_BASE_URL', 'https://api.deepseek.com').rstrip('/')
MODEL = ENV.get('DEEPSEEK_MODEL', 'deepseek-chat')
CHAT_URL = f'{API_BASE}/chat/completions'

if not API_KEY:
    raise SystemExit(f'未找到 DEEPSEEK_API_KEY，请确认 {ROOT / ".env"}')


# ---------------- 工具定义（给模型看的 JSON Schema） ----------------

TOOLS = [
    {
        'type': 'function',
        'function': {
            'name': 'get_weather',
            'description': '查询指定城市的天气（模拟数据）',
            'parameters': {
                'type': 'object',
                'properties': {
                    'city': {
                        'type': 'string',
                        'description': '城市名，例如 南京、北京',
                    },
                },
                'required': ['city'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'get_order_status',
            'description': '按订单号查询订单状态（模拟数据库）',
            'parameters': {
                'type': 'object',
                'properties': {
                    'order_id': {
                        'type': 'string',
                        'description': '订单号，例如 A1001',
                    },
                },
                'required': ['order_id'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'count_word',
            'description': '统计文本中某个词（子串）出现的次数',
            'parameters': {
                'type': 'object',
                'properties': {
                    'text': {
                        'type': 'string',
                        'description': '要统计的文本',
                    },
                    'word': {
                        'type': 'string',
                        'description': '要统计的词（子串）',
                    },
                },
                'required': ['text', 'word'],
            },
        },
    },
]


# ---------------- 工具实现（本地执行） ----------------

FAKE_ORDERS = {
    'A1001': {'order_id': 'A1001', 'status': '已发货', 'courier': '顺丰', 'eta': '明天'},
    'A1002': {'order_id': 'A1002', 'status': '已签收', 'courier': '中通', 'eta': '已送达'},
}


def get_weather(city: str) -> dict:
    return {'city': city, 'temperature': '26℃', 'condition': '晴', 'wind': '3级'}


def get_order_status(order_id: str) -> dict:
    order = FAKE_ORDERS.get(order_id.upper())
    if not order:
        return {'error': f'订单 {order_id} 不存在'}
    return order


def count_word(text: str, word: str) -> dict:
    return {'word': word, 'count': text.count(word)}


def execute_tool(name: str, args: dict) -> dict:
    """执行工具并做参数校验；不认识的工具返回 error 而不是抛异常。"""
    if name == 'get_weather':
        city = (args.get('city') or '').strip()
        if not city:
            return {'error': '参数 city 不能为空'}
        return get_weather(city)

    if name == 'get_order_status':
        order_id = (args.get('order_id') or '').strip()
        if not order_id:
            return {'error': '参数 order_id 不能为空'}
        return get_order_status(order_id)

    if name == 'count_word':
        text = args.get('text') or ''
        word = (args.get('word') or '').strip()
        if not word:
            return {'error': '参数 word 不能为空'}
        return count_word(text, word)

    return {'error': f'未知工具：{name}'}


# ---------------- 工具循环 ----------------

def _post(messages: list[dict]) -> dict:
    resp = requests.post(
        CHAT_URL,
        headers={
            'Authorization': f'Bearer {API_KEY}',
            'Content-Type': 'application/json',
        },
        json={
            'model': MODEL,
            'messages': messages,
            'tools': TOOLS,
            'tool_choice': 'auto',
            'stream': False,
        },
        timeout=60,
    )
    if not resp.ok:
        raise RuntimeError(f'HTTP {resp.status_code}: {resp.text[:300]}')
    choices = resp.json().get('choices') or []
    if not choices:
        raise RuntimeError(f'空响应: {resp.text[:300]}')
    return choices[0]['message']


def run(question: str) -> str:
    messages = [
        {
            'role': 'system',
            'content': '你是一个助手。需要外部数据时调用工具；回答简洁，用中文。',
        },
        {'role': 'user', 'content': question},
    ]

    for turn in range(1, MAX_ROUNDS + 1):
        msg = _post(messages)
        tool_calls = msg.get('tool_calls') or []

        if not tool_calls:
            return msg.get('content', '')

        # 1) 把助手的 tool_calls 消息原样放回对话
        messages.append(msg)

        # 2) 逐个执行并把结果包成 role=tool 消息回填
        for tc in tool_calls:
            name = tc['function']['name']
            raw_args = tc['function'].get('arguments') or '{}'
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {}
            result = execute_tool(name, args)
            print(f'  [第 {turn} 轮] 模型选工具 {name} args={args} -> {result}')
            messages.append({
                'role': 'tool',
                'tool_call_id': tc['id'],
                'content': json.dumps(result, ensure_ascii=False),
            })

    return '达到最大轮次，仍未得到最终回答'


if __name__ == '__main__':
    cases = [
        '南京今天天气怎么样？',      # 应选 get_weather
        '订单 A1001 到哪了？',     # 应选 get_order_status
        '你好，你是谁？',          # 不该调工具，应直接回答
        '这段文字里"的"出现几次：今天的天真好，蓝天白云。',    # 应选 count_word
    ]
    for q in cases:
        print(f'\nQ: {q}')
        print(f'A: {run(q)}')
