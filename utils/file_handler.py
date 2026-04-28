import hashlib
import os

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader,TextLoader

from utils.logger_handler import logger


def get_file_md5_hex(filepath):
    """
    计算文件的MD5哈希值（十六进制字符串），用于校验文件唯一性或完整性
    
    参数:
        filepath (str): 文件的绝对路径或相对路径
    
    返回:
        str | None: 成功返回文件的MD5十六进制字符串；文件不存在/非文件/计算失败时返回None
    
    异常处理:
        捕获文件读取过程中的所有异常，记录错误日志并返回None
    """
    # 检查文件是否存在
    if not os.path.exists(filepath):
        logger.error(f"{filepath} 文件不存在")
        return None
    
    # 检查路径是否为文件（而非目录）
    if not os.path.isfile(filepath):
        logger.error(f"{filepath} 不是文件")
        return None
    
    # 创建MD5哈希对象
    md5_obj = hashlib.md5()
    # 分块读取大小（4KB），避免大文件占用过多内存
    chunk_size = 4096
    
    try:
        # 以二进制只读模式打开文件
        with open(filepath, "rb") as f:
            # 循环分块读取文件内容（海象运算符：先赋值再判断）
            while chunk := f.read(chunk_size):
                # 更新MD5哈希对象
                md5_obj.update(chunk)
            # 将MD5哈希值转换为十六进制字符串
            md5_hex = md5_obj.hexdigest()
            return md5_hex
    except Exception as e:
        logger.error(f"计算文件MD5失败, 错误信息: {str(e)}")
        return None


def listdir_with_allowed_type(path, allow_type: tuple[str]):
    """
    遍历指定目录，返回符合指定后缀类型的文件路径列表
    
    参数:
        path (str): 目标目录路径
        allow_type (tuple[str]): 允许的文件后缀元组（例如: ('.pdf', '.txt')）
    
    返回:
        tuple: 符合条件的文件绝对路径元组（不可修改）；目录不存在时返回空元组
    
    注意:
        1. 仅检查文件后缀，不递归遍历子目录
        2. 返回结果为元组，防止外部修改
    """
    files = []
    
    # 检查路径是否为有效目录
    if not os.path.isdir(path):
        logger.error(f"{path} 不是文件夹目录")
        return tuple()
    
    # 遍历目录下的所有文件/目录
    for f in os.listdir(path):
        # 筛选符合指定后缀的文件
        if f.endswith(allow_type):
            # 拼接完整文件路径并加入列表
            files.append(os.path.join(path, f))
    
    # 转换为元组返回（不可变类型）
    return tuple(files)


def _load_text_document(filepath):
    """
    内部辅助函数：加载文本文件，自动尝试多种编码格式解码
    
    支持的编码顺序: utf-8 → utf-8-sig → gb18030 → gbk
    覆盖常见的中文/英文文本编码场景
    
    参数:
        filepath (str): 文本文件路径
    
    返回:
        list[Document]: 包含单个Document对象的列表，Document属性：
            - page_content: 文件文本内容
            - metadata: 包含source（文件路径）和encoding（使用的编码）
    
    异常:
        RuntimeError: 所有编码尝试失败时抛出，包含原始解码错误信息
    """
    # 待尝试的编码格式列表（优先级从高到低）
    encodings = ("utf-8", "utf-8-sig", "gb18030", "gbk")
    last_error = None
    
    # 依次尝试不同编码解码文件
    for encoding in encodings:
        try:
            with open(filepath, "r", encoding=encoding) as f:
                text = f.read()
            # 成功解码后返回Document对象列表
            return [
                Document(
                    page_content=text,
                    metadata={"source": filepath, "encoding": encoding},
                )
            ]
        except UnicodeDecodeError as e:
            # 记录最后一次解码错误，用于最终异常提示
            last_error = e
    
    # 所有编码尝试失败，抛出运行时异常
    raise RuntimeError(f"无法解码文本文件: {filepath}") from last_error


def pdf_loader(filepath, password=None):
    """
    PDF文件加载器：优先使用PyPDFLoader加载，非标准PDF则降级为文本加载
    
    参数:
        filepath (str): PDF文件路径
        password (str | None): PDF文件密码（如有），默认None
    
    返回:
        list[Document]: 加载后的Document对象列表：
            - 标准PDF: 每页对应一个Document对象
            - 非标准PDF: 降级为文本加载，返回单个Document对象
    
    日志:
        非标准PDF时记录警告日志，提示降级为文本加载
    """
    # 读取文件前5个字节，验证是否为标准PDF文件
    with open(filepath, "rb") as f:
        header = f.read(5)
    
    # 标准PDF文件头应为b"%PDF-"，否则降级为文本加载
    if header != b"%PDF-":
        logger.warning(f"文件不是标准PDF格式，降级为文本加载: {filepath}")
        return _load_text_document(filepath)
    
    # 使用PyPDFLoader加载标准PDF文件（支持密码）
    return PyPDFLoader(filepath, password).load()


def txt_loader(filepath):
    """
    文本文件加载器：封装内部文本加载逻辑，对外提供统一的文本加载接口
    
    参数:
        filepath (str): 文本文件路径
    
    返回:
        list[Document]: 包含单个Document对象的列表（同_load_text_document返回格式）
    
    异常:
        继承_load_text_document的RuntimeError异常
    """
    return TextLoader(filepath,encoding="utf-8").load()