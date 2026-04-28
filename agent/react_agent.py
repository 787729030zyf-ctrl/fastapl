from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage

from agent.tools.agent_tools import (
    football_news_crawler,
    football_realtime_api,
    historical_archive_search,
    player_performance_db,
    rag_summary,
    tactical_analysis_engine,
)
from agent.tools.middleware import monitor_tool, log_before_model, report_prompt_switch
from history.file_history import FileChatMessageHistory
from model.factory import chat_model
from utils.prompt_loader import load_system_prompts


class ReactAgent:
    def __init__(self):
        # 初始化 Agent，注意：这里的 chat_model 必须在底层支持流式输出 
        # (例如初始化 ChatOpenAI 时需要传入 streaming=True)
        self.agent = create_agent(
            model=chat_model,
            system_prompt=load_system_prompts(),
            tools=[
                football_realtime_api,
                player_performance_db,
                tactical_analysis_engine,
                historical_archive_search,
                football_news_crawler,
                rag_summary,
            ],
            middleware=[monitor_tool, log_before_model, report_prompt_switch],
        )
        self.history_path = "./history"

    def _extract_text_content(self, content) -> str:
        """从模型内容中提取纯文本，兼容多种内容格式（字符串、列表、字典）"""
        if isinstance(content, str):
            return content

        if isinstance(content, list):
            text_parts = []
            for item in content:
                if isinstance(item, str) and item:
                    text_parts.append(item)
                elif isinstance(item, dict):
                    text_value = item.get("text", "")
                    if text_value:
                        text_parts.append(text_value)
            return "".join(text_parts)

        if isinstance(content, dict):
            return content.get("text", "")

        return ""

    def _message_kind(self, message) -> str:
        """获取消息的类型，用于过滤非 AI 的回复"""
        message_type = getattr(message, "type", "")
        if isinstance(message_type, str) and message_type:
            return message_type.lower()
        return message.__class__.__name__.lower()

    def _extract_delta_text(self, text: str, current_full_text: str) -> str:
        """
        【流式核心机制】：计算文本增量
        LangChain 有时会返回全量累加文本，有时返回片段。
        这个方法通过对比当前的完整文本，只截取出最新的片段（Delta），用于前端打字机效果。
        """
        if not text:
            return ""
        if not current_full_text:
            return text
        if text == current_full_text:
            return ""
        # 如果新文本包含了旧文本（说明模型返回的是全量文本），则截取多出来的那部分
        if text.startswith(current_full_text):
            return text[len(current_full_text):]
        # 处理异常情况：旧文本包含新文本，说明没有新内容
        if current_full_text.endswith(text):
            return ""
        
        # 默认当做全新的 chunk 增量直接返回
        return text

    def _extract_text_from_invoke_result(self, result) -> str:
        """兜底方法：当流式输出失败时，尝试从完整结果中提取文本"""
        if hasattr(result, "content"):
            return self._extract_text_content(result.content)
        if isinstance(result, dict):
            messages = result.get("messages")
            if isinstance(messages, list):
                for message in reversed(messages):
                    if self._message_kind(message) in {"ai", "aimessage", "aimessagechunk"}:
                        text = self._extract_text_content(getattr(message, "content", ""))
                        if text:
                            return text
            return result.get("output", "")
        if isinstance(result, str):
            return result
        return ""

    def execute_stream(self, query: str, session_id: str = "user"):
        """
        【流式生成器】：处理用户查询并以 generator 形式逐字返回响应
        """
        history = FileChatMessageHistory(session_id, self.history_path)
        history.add_message(HumanMessage(content=query))

        input_dict = {"messages": history.messages}
        full_ai_response = ""

        # 使用 agent.stream 开始流式调用模型
        for message, metadata in self.agent.stream(
            input_dict, stream_mode="messages", context={"report": False}
        ):
            if not metadata:
                continue
            
            # 过滤掉系统消息、用户消息和工具调用的中间过程
            message_kind = self._message_kind(message)
            if message_kind in {"human", "system", "tool"}:
                continue

            # 提取当前 chunk 中的文本内容
            cleaned_text = self._extract_text_content(getattr(message, "content", ""))
            if not cleaned_text:
                continue

            # 计算增量：只获取新生成的字
            delta_text = self._extract_delta_text(cleaned_text, full_ai_response)
            if not delta_text:
                continue

            # 累加完整响应，并通过 yield 抛给 FastAPI 形成流
            full_ai_response += delta_text
            yield delta_text

        # 兜底：如果没能流式返回内容，尝试调用 invoke 拿到完整内容
        if not full_ai_response:
            result = self.agent.invoke(input_dict, context={"report": False})
            fallback_text = self._extract_text_from_invoke_result(result)
            if fallback_text:
                full_ai_response = fallback_text
                yield fallback_text

        # 会话结束后，将完整的 AI 响应写入本地历史记录
        if full_ai_response:
            history.add_message(AIMessage(content=full_ai_response))

if __name__ == "__main__":
    agent = ReactAgent()
    # 终端测试流式输出
    for chunk in agent.execute_stream("给我讲一下伪9号", session_id="user"):
        print(chunk, end="", flush=True)