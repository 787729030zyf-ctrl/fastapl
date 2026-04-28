import os
def get_project_root():
    #获取当前文件绝对路径
    current_file = os.path.abspath(__file__)
    #获取文件所在文件夹绝对路径
    current_dir = os.path.dirname(current_file)
    #获取工程根目录
    project_root = os.path.dirname(current_dir)
    return project_root


def get_abs_path(relative_path):
    project_root = get_project_root()#得到工程更目录
    return os.path.join(project_root,relative_path)
