# RAG 问答服务镜像
#
# 构建（在 RAG 目录下执行）：
#   docker build -t rag-qa:0.1 .
#
# 运行（API Key 只在运行时注入，不写入镜像）：
#   docker run --rm -p 8000:8000 -e DEEPSEEK_API_KEY=sk-xxx rag-qa:0.1
#   或：docker run --rm -p 8000:8000 --env-file ../.env rag-qa:0.1
#
# 访问：http://127.0.0.1:8000

# 基础镜像默认走国内可用源（docker.io 在部分网络环境不可达）；
# 海外或可直连时可覆盖：
#   docker build --build-arg BASE_IMAGE=python:3.11-slim -t rag-qa:0.1 .
ARG BASE_IMAGE=hub.rat.dev/library/python:3.11-slim
FROM ${BASE_IMAGE}

# 无缓冲输出便于 docker logs 实时看日志；不写 pyc 保持镜像干净
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /repo/RAG

# 依赖单独一层，代码改动时不必重装。
# pip 源可覆盖：--build-arg PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
ARG PIP_INDEX=https://pypi.org/simple
COPY requirements.txt ./
RUN pip install --no-cache-dir -i ${PIP_INDEX} -r requirements.txt

COPY . .

# 构建期生成索引：容器启动即用，不依赖外部卷。
# 依赖版本已锁定，产出的索引与仓库基线同源。
RUN python app/build_index.py

WORKDIR /repo/RAG/app
EXPOSE 8000

CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
