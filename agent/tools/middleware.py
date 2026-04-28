from langchain.agents.middleware import wrap_tool_call,before_model
from langchain.tools.tool_node import ToolCallRequest
from typing import Callable
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from utils.logger_handler import logger
from langgraph.runtime import Runtime
from langchain.agents import AgentState
from langchain.agents.middleware import dynamic_prompt,ModelRequest
from utils.prompt_loader import load_system_prompts,load_report_prompts
#工具执行监控中间件
@wrap_tool_call
def monitor_tool(
    #请求的数据封装
    request:ToolCallRequest,
    #执行的函数本身
    handler:Callable[[ToolCallRequest],ToolMessage|Command]
) -> ToolMessage|Command:
    logger.info(f"[tool monitor]执行工具：{request.tool_call['name']}")
    logger.info(f"[tool monitor]传入参数：{request.tool_call['args']}")
    try:
        result= handler(request)
        logger.info(f"[tool monitor]工具{request.tool_call['name']}调用成功")
        if request.tool_call['name'] == "file_context_for_repo":
            request.runtime.context["report"] = True
        return result
    except Exception as e:
        logger.error(f"工具{request.tool_call['name']}调用失败，原因:{str(e)}")
        raise e
    

@before_model
def log_before_model(
    state:AgentState,#agent智能体状态记录
    runtime:Runtime,#记录执行过程上下文信息
):
    logger.info(f"[log_before_model]即将调用模型，有{len(state['messages'])}条消息")
    logger.debug(f"即将调用模型{state['messages'][-1].content.strip()}")

#每一次生成提示词前调用此函数
@dynamic_prompt
def report_prompt_switch(request:ModelRequest):#动态切换提示词
    is_report = request.runtime.context.get("report",False)
    if is_report:
        return load_report_prompts()
    return load_system_prompts()