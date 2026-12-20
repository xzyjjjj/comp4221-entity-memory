"""Opt-in import adapter; applies only to this experiment's subprocesses.

The installed SGLang package and model source files are never edited.
"""
import importlib.abc
import importlib.machinery
import os
import sys

TARGETS = {
    'sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.decoding': 'install_decode',
    'sglang.multimodal_gen.runtime.models.dits.minimax_h3': 'install_model',
    'sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop': 'install_loop',
}


class AdapterLoader(importlib.abc.Loader):
    def __init__(self, loader, callback):
        self.loader, self.callback = loader, callback

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        self.loader.exec_module(module)
        import car_hooks
        getattr(car_hooks, self.callback)(module)


class AdapterFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in TARGETS:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec and spec.loader:
                spec.loader = AdapterLoader(spec.loader, TARGETS[fullname])
            return spec


if os.environ.get('CAR_CAPTURE_CONTROL'):
    sys.meta_path.insert(0, AdapterFinder())
