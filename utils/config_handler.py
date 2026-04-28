#批量加载项目中多个yaml文件，并将他们解析为python变量，后续代码直接使用
#yaml用来写配置文件，使用时候可以直接导入，避免配置写在代码中
import yaml
from utils.path_tool import get_abs_path

#安全加载rag相关yaml配置文件
def load_rag_config(config_path:str=get_abs_path("config/rag.yml"),encoding="utf-8"):#确保都是绝对路径
    with open(config_path,"r",encoding=encoding) as f:
        return yaml.load(f,Loader=yaml.FullLoader)#解析yaml文件内容，fullloader表示全加载


def load_chroma_config(config_path:str=get_abs_path("config/chroma.yml"),encoding="utf-8"):#确保都是绝对路径
    with open(config_path,"r",encoding=encoding) as f:
        return yaml.load(f,Loader=yaml.FullLoader)#解析yaml文件内容，fullloader表示全加载


def load_prompts_config(config_path:str=get_abs_path("config/prompts.yml"),encoding="utf-8"):#确保都是绝对路径
    with open(config_path,"r",encoding=encoding) as f:
        return yaml.load(f,Loader=yaml.FullLoader)#解析yaml文件内容，fullloader表示全加载


def load_agent_config(config_path:str=get_abs_path("config/agent.yml"),encoding="utf-8"):#确保都是绝对路径
    with open(config_path,"r",encoding=encoding) as f:
        return yaml.load(f,Loader=yaml.FullLoader)#解析yaml文件内容，fullloader表示全加载


rag_conf = load_rag_config()
chroma_conf = load_chroma_config()
prompts_conf = load_prompts_config()
agent_conf = load_agent_config()