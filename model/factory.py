from abc import ABC, abstractmethod
from typing import Optional, Union
# 建议从 langchain_core 导入基类，这样更标准
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.embeddings import Embeddings
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.chat_models.tongyi import ChatTongyi
from utils.config_handler import rag_conf

# 创建抽象类工厂，定义模型创建的标准接口
class BasemodelFactory(ABC):
    @abstractmethod
    def generator(self) -> Optional[Union[Embeddings, BaseChatModel]]:
        """子类必须实现此方法来返回具体的模型实例"""
        pass

class ChatModelFactory(BasemodelFactory):
    def generator(self) -> Optional[BaseChatModel]:
        """
        创建并返回聊天模型实例
        【关键改进】：增加 model_kwargs 确保通义千问 API 返回增量片段
        """
        return ChatTongyi(
            model=rag_conf["chat_model_name"],
            streaming=True,  # 开启 LangChain 层的流式支持
            # incremental_output=True 是通义千问实现“打字机”效果的关键
            # 它确保每次流式返回的是新生成的字，而不是已经生成的全部文字
            model_kwargs={"incremental_output": True} 
        )

class EmbeddingFactory(BasemodelFactory):
    def generator(self) -> Optional[Embeddings]:
        """创建并返回向量化模型实例"""
        return DashScopeEmbeddings(model=rag_conf["embedding_model_name"])

# 实例化全局模型对象供其他模块调用
chat_model = ChatModelFactory().generator()
embedding_model = EmbeddingFactory().generator()