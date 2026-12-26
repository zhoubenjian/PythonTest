"""api.py 的测试：不依赖网络，也不消耗真实 API 调用。

做法是用 patch 替换 api.answer_question，把 HTTP 层和业务层隔开。
这样测的是「路由、校验、响应结构」，而不是模型回答得好不好。

运行：pytest test_api.py -v（cwd 必须是 RAG/app）
"""
from unittest.mock import patch

from fastapi.testclient import TestClient

import api

client = TestClient(api.app)

FAKE_OK = {
    'answer': '重写 equals 必须重写 hashCode。[1]',
    'citations': [{
        'index': 1,
        'page': 12,
        'id': 'chunk-abc',
        'doc_id': 'ali_java_manual',
        'doc_name': 'AlibabaJavaDevelopmentManual.pdf',
        'text': '重写 equals 时…',
    }],
    'invalid': [],
    'refused': False,
    'latency_ms': 123,
    'top1_score': 0.392,
}

FAKE_REFUSED = {
    'answer': '资料中未找到相关内容。',
    'citations': [],
    'invalid': [],
    'refused': True,
    'latency_ms': 0,
    'top1_score': 0.0875,
}


def test_health():
    r = client.get('/health')
    assert r.status_code == 200
    assert r.json()['status'] == 'ok'


def test_ask_ok():
    """正常问答：200、答案透传、引用页码正确、refused=False。"""
    with patch.object(api, 'answer_question', return_value=FAKE_OK):
        r = client.post('/ask', json={'question': '重写 equals 必须重写什么'})

    assert r.status_code == 200
    data = r.json()
    assert data['answer'] == FAKE_OK['answer']
    assert data['citations'][0]['page'] == 12
    assert data['citations'][0]['doc_name'] == 'AlibabaJavaDevelopmentManual.pdf'
    assert data['refused'] is False


def test_ask_blank_422():
    """空白问题：422 + code=VALIDATION_ERROR。"""
    r = client.post('/ask', json={'question': '   '})

    assert r.status_code == 422
    data = r.json()
    assert data['code'] == 'VALIDATION_ERROR'
    assert '不能为空' in data['message']


def test_ask_refused():
    """拒答透传：refused=True 时 citations 必须为空。"""
    with patch.object(api, 'answer_question', return_value=FAKE_REFUSED):
        r = client.post('/ask', json={'question': 'Kafka 消费积压怎么处理'})

    assert r.status_code == 200
    data = r.json()
    assert data['refused'] is True
    assert data['citations'] == []
    assert data['latency_ms'] == 0
