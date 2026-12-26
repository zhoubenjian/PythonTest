"""RAG 问答 HTTP 端点。

职责边界：本文件只做 HTTP 层——参数校验、调用 answer_question、结构化返回、日志。
检索、生成、拒答的逻辑一律在 answer.py，这一层不重复实现。

为什么路由函数用 def 而不是 async def：
answer_question 内部是同步阻塞的（sklearn 检索 + requests 调用）。写成
async def 会占住事件循环，并发请求只能排队；用 def 让 FastAPI 自动放进
线程池，这是官方推荐的写法。

启动：uvicorn api:app --reload --port 8000
验收：pytest test_api.py -v
"""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from answer import answer_question

WEB_DIR = Path(__file__).resolve().parents[1] / 'web'

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(name)s %(message)s',
)
logger = logging.getLogger('rag.api')

app = FastAPI(title='Java 手册问答', version='0.1.0')


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)

    @field_validator('question')
    @classmethod
    def not_blank(cls, v: str) -> str:
        # min_length 只能挡住空串，'   ' 这种纯空白必须单独判断
        if not v.strip():
            raise ValueError('question 不能为空')
        return v.strip()


class Citation(BaseModel):
    index: int
    page: int
    id: str
    text: str
    doc_id: str = ''
    doc_name: str = ''


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    refused: bool
    latency_ms: int
    top1_score: float


@app.exception_handler(RequestValidationError)
async def on_validation_error(request: Request, exc: RequestValidationError):
    errors = exc.errors()
    msg = errors[0].get('msg', '参数校验失败') if errors else '参数校验失败'
    return JSONResponse(status_code=422, content={
        'code': 'VALIDATION_ERROR',
        'message': msg,
    })


@app.get('/health')
def health():
    return {'status': 'ok', 'service': 'rag-qa'}


# 前端与接口同源托管，省去 CORS 配置；直接访问 http://127.0.0.1:8000 即可
app.mount('/static', StaticFiles(directory=WEB_DIR), name='static')


@app.get('/')
def index():
    return FileResponse(WEB_DIR / 'index.html')


@app.post('/ask', response_model=AskResponse)
def ask(req: AskRequest):
    """问答入口。"""
    result = answer_question(req.question)

    logger.info(
        'ask q_len=%d refused=%s citations=%d latency=%dms top1=%.4f',
        len(req.question),
        result['refused'],
        len(result['citations']),
        result['latency_ms'],
        result['top1_score'],
    )

    return AskResponse(
        answer=result['answer'],
        citations=result['citations'],
        refused=result['refused'],
        latency_ms=result['latency_ms'],
        top1_score=result['top1_score'],
    )
