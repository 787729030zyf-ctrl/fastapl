import os,json
import sys
# 强制让 Windows 终端使用 UTF-8 输出，防止打印时报错
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
from langchain_core.messages import message_to_dict,messages_from_dict
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import PromptTemplate,ChatPromptTemplate,MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
#message_to_dict单个basemessage对象转字典
#message_from_dict字典转basemessage对象
#aimessage,humanmessage,systemmessage都是basemessage的子类
class FileChatMessageHistory(BaseChatMessageHistory):
    def __init__(self, sesion_id, file_path):
        self.session_id = sesion_id
        self.file_path = file_path
        self.full_path = os.path.join(self.file_path, f"{self.session_id}.json")
        
        # 确保目录存在
        os.makedirs(self.file_path, exist_ok=True)
        
        # 如果文件不存在，初始化为一个空的 JSON 列表
        if not os.path.exists(self.full_path):
            self.clear()

    def add_message(self, message):
        # 即使读取失败，也保证能添加新消息
        messages = self._load_json()
        messages.append(message_to_dict(message))
        
        with open(self.full_path, "w", encoding="utf-8") as f:
            json.dump(messages, f, ensure_ascii=False, indent=4)

    def _load_json(self):
        """内部方法：稳健地读取 JSON 文件"""
        try:
            if not os.path.exists(self.full_path):
                return []
            with open(self.full_path, "r", encoding="utf-8") as f:
                content = f.read().strip()#读取文件内容去空格
                if not content: # 如果文件是空的
                    return []
                return json.loads(content)#JSON转为python列表/字典
        except (json.JSONDecodeError, Exception):
            # 如果文件损坏或格式不对，返回空列表
            return []

    @property
    def messages(self):
        messages = self._load_json()#读取文件内容，返回一个列表，如果文件不存在或内容无效，则返回空列表
        if not messages:
            return []
        # 【核心修改】直接传入整个列表，不要循环调用
        try:
            return messages_from_dict(messages)
        except Exception as e:
            print(f"解析历史消息失败: {e}")
            return []

    def clear(self):
        with open(self.full_path, "w", encoding="utf-8") as f:
            json.dump([], f, ensure_ascii=False, indent=4)


def get_history(session_id):
    return FileChatMessageHistory(session_id, file_path="./history")