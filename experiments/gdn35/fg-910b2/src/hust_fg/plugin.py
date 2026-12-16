import os
import sys
from importlib.machinery import PathFinder,SourceFileLoader

RUNNER="vllm_ascend.worker.model_runner_v1"

def register():
    if os.getenv("HUST_FG_ENABLE")!="1":
        return
    if os.getenv("HUST_FG_ADMISSION")=="1":
        from . import admission
        admission.install()
    if RUNNER in sys.modules:
        from .runtime import install
        install(sys.modules[RUNNER])
    elif not any(isinstance(x,Hook) for x in sys.meta_path):
        sys.meta_path.insert(0,Hook())

class Loader(SourceFileLoader):
    def exec_module(self,module):
        super().exec_module(module)
        from .runtime import install
        install(module)

class Hook:
    def find_spec(self,fullname,path,target=None):
        if fullname!=RUNNER:
            return None
        spec=PathFinder.find_spec(fullname,path)
        if spec and isinstance(spec.loader,SourceFileLoader):
            spec.loader=Loader(fullname,spec.origin)
            return spec
        return None
