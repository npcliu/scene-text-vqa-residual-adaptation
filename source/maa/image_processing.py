"""Disambiguate the known layout of RGB PIL inputs for the official processor.

An RGB PIL image becomes an HWC array. Transformers 4.46 can instead infer CHW
when height is 1 or 3; no pixels, files, resize rules, or samples are changed here.
"""
from PIL import Image


class RGBChannelLastProcessor:
    def __init__(self, processor):
        self.processor=processor

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self,'processor'),name)

    @staticmethod
    def _layout(images,kwargs):
        items=images if isinstance(images,(list,tuple)) else [images]
        if items and all(isinstance(item,Image.Image) and item.mode=='RGB' for item in items):
            kwargs.setdefault('input_data_format','channels_last')
        return kwargs

    def __call__(self,images,*args,**kwargs):
        return self.processor(images,*args,**self._layout(images,kwargs))

    def preprocess(self,images,*args,**kwargs):
        return self.processor.preprocess(images,*args,**self._layout(images,kwargs))


def explicit_rgb_layout(processor):
    if processor is None or isinstance(processor,RGBChannelLastProcessor):return processor
    return RGBChannelLastProcessor(processor)
