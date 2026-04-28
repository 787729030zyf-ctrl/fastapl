from rag.vector_store import VectorStoreService
from utils.prompt_loader import load_rag_prompts
from langchain_core.prompts import PromptTemplate
from model.factory import chat_model
from langchain_core.documents import Document


class RagSummaryService(object):
    def __init__(self):
        self.vector_store = VectorStoreService()#实例化向量存储
        self.retriever = self.vector_store.get_retriever()#获取检索器对象
        self.prompt_text = load_rag_prompts()
        self.prompt_template = PromptTemplate.from_template(self.prompt_text)
        self.model = chat_model
        self.chain = self._init_chain()


    def _init_chain(self):
        chain = self.prompt_template | self.model 
        return chain
    #解锁文档函数
    def retriever_docs(self,query:str)->list[Document]:
        return self.retriever.invoke(query)

    #总结函数
    def rag_summarize(self,query:str)->str:
        context_docs = self.retriever_docs(query)
        context=""
        counter = 0
        for doc in context_docs:
            counter +=1
            context += f"【参考资料{counter}】：参考资料：{doc.page_content}|参考源数据:{doc.metadata}\n"
        return self.chain.invoke(
            {
                "input": query,
                "context":context
            }
        )


if __name__ == '__main__':
    rag = RagSummaryService()

    print(rag.rag_summarize("给我讲一下梅西").content)

