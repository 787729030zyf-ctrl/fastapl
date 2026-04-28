from utils.path_tool import get_abs_path
import os
import logging
from datetime import datetime
#日志保存的根目录
LOG_ROOT = get_abs_path("logs")

#确保日志的目录存在
os.makedirs(LOG_ROOT,exist_ok=True)

#日志的格式配置
DEFAULT_LOG_FORMAT = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'#时间，姓名，级别，文件名，文件哪一行，文件正文
)


def get_logger(
        name:str = 'agent',
        console_level:int = logging.INFO,
        file_level:int = logging.DEBUG,
        log_file = None#传参
) -> logging.Logger:#返回logger对象
    logger=logging.getLogger(name)#得到logger对象
    logger.setLevel(logging.DEBUG)#设置日志级别
    #避免重复添加handler
    if logger.handlers:
        return logger
    console_handle = logging.StreamHandler()#控制台处理器设置
    console_handle.setLevel(console_level)#设置控制台级别
    console_handle.setFormatter(DEFAULT_LOG_FORMAT)#设置控制台格式
    logger.addHandler(console_handle)#添加控制台handler

    if not log_file:
        log_file = os.path.join(LOG_ROOT,f"{name}_{datetime.now().strftime('%Y%m%d%H%M%S')}.log")#配置日志文件存放路径
    file_handler = logging.FileHandler(log_file,encoding='utf-8')#设置存放文件
    file_handler.setLevel(console_level)#设置文件日志级别
    file_handler.setFormatter(DEFAULT_LOG_FORMAT)#设置格式
    logger.addHandler(file_handler)#添加文件handler
    return logger

#快捷获取日志管理器
logger = get_logger()