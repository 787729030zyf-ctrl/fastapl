import json

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from agent.react_agent import ReactAgent

app = FastAPI()

# 允许跨域请求，前端 Vue 才能访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

agent = ReactAgent()

class ChatRequest(BaseModel):
    query: str
    session_id: str = "user"

@app.post("/api/chat")
async def chat(request: ChatRequest):
    """
    流式对话接口
    """
    def generate():
        try:
            # 遍历 Agent yield 出来的每一个文本增量
            for chunk in agent.execute_stream(request.query, session_id=request.session_id):
                # 遵循 SSE 规范格式：以 "data: {JSON}\n\n" 的形式向客户端推送
                payload = json.dumps({"type": "chunk", "content": chunk}, ensure_ascii=False)
                yield f"data: {payload}\n\n"

            # 生成结束后，发送一个 done 事件告知前端停止等待
            payload = json.dumps({"type": "done"}, ensure_ascii=False)
            yield f"data: {payload}\n\n"
            
        except Exception as exc:
            # 捕获异常并以 SSE 错误事件形式返回
            payload = json.dumps({"type": "error", "content": str(exc)}, ensure_ascii=False)
            yield f"event: error\ndata: {payload}\n\n"

    # 【核心】：使用 StreamingResponse 维持长连接，并将 generator 传递给它
    return StreamingResponse(
        generate(),
        media_type="text/event-stream; charset=utf-8", # SSE 必须的 Content-Type
        headers={
            "Cache-Control": "no-cache", # 禁用缓存
            "Connection": "keep-alive",  # 保持连接不断开
            "X-Accel-Buffering": "no",   # 禁用 Nginx 等反代服务器的缓存缓冲，确保实时输出
        },
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)