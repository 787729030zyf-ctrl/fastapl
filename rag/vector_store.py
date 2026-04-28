import os

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from model.factory import embedding_model
from utils.config_handler import chroma_conf
from utils.file_handler import (
    get_file_md5_hex,
    listdir_with_allowed_type,
    pdf_loader,
    txt_loader,
)
from utils.logger_handler import logger
from utils.path_tool import get_abs_path


class VectorStoreService:
    def __init__(self):
        self.vector_store = Chroma(
            collection_name=chroma_conf["collection_name"],
            embedding_function=embedding_model,
            persist_directory=get_abs_path(chroma_conf["persist_directory"]),
        )

        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=chroma_conf["chunk_size"],
            chunk_overlap=chroma_conf["chunk_overlap"],
            separators=chroma_conf["separators"],
            length_function=len,
        )

    def get_retriever(self):
        return self.vector_store.as_retriever(search_kwargs={"k": chroma_conf["k"]})

    def load_document(self):
        md5_store_path = get_abs_path(chroma_conf["md5_hex_store"])
        data_path = get_abs_path(chroma_conf["data_path"])

        #确定MD5是否存在，存在返回True，不存在返回False
        def check_md5_hex(md5: str) -> bool:
            if not os.path.exists(md5_store_path):
                logger.warning(f"md5文件不存在，现在创建{md5_store_path}")
                open(md5_store_path, "w", encoding="utf-8").close()
                return False
            with open(md5_store_path, "r", encoding="utf-8") as f:
                return any(line.strip() == md5 for line in f)
            #写入md5
        def save_md5(md5: str):
            with open(md5_store_path, "a", encoding="utf-8") as f:
                f.write(md5 + "\n")
#确定哪些文件可以被写入
        def get_file_documents(read_path: str):
            if read_path.endswith(".txt"):
                return txt_loader(read_path)
            if read_path.endswith(".pdf"):
                return pdf_loader(read_path)
            return []
#获取文件的允许路径
        allow_file_path = listdir_with_allowed_type(
            data_path,
            tuple(chroma_conf["allow_knowledge_file_type"]),
        )

        for path in allow_file_path:
            md5_hex = get_file_md5_hex(path)
            if not md5_hex:
                logger.warning(f"跳过文件，文件 {path}无法读取")
                continue

            if check_md5_hex(md5_hex):
                logger.info(f"文件 {path}已经存在，跳过")
                continue

            try:
                #返回langchain标准Document对象
                documents: list[Document] = get_file_documents(path)
                if not documents:
                    logger.warning(f"文件内无内容{path}")
                    continue

                split_document: list[Document] = self.spliter.split_documents(documents)#用文本分割器把长文本切为chunk
                if not split_document:
                    logger.warning(f"没有有效文本块 {path}")
                    continue

                self.vector_store.add_documents(split_document)#将切好的文本存入向量库
                save_md5(md5_hex)#将文件的MD5保存到记录
                logger.info(f"添加成功{path}")
            except Exception as e:
                logger.error(f"添加失败 {path}, error: {str(e)}", exc_info=True)
                continue


if __name__ == "__main__":
    vs = VectorStoreService()
    vs.load_document()
    retriever = vs.get_retriever()
    res = retriever.invoke("2026年3月的新闻")
    for r in res:
        print(r.page_content)
        print("--------------")
