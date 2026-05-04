from .wavelet_fusion import WaveletFusion
from .densefuse import DenseFuse
from .swin_fusion import SwinFusion

def get_model(name, **kwargs):
    models = {
        'wavelet': WaveletFusion,
        'densefuse': DenseFuse,
        'swin_fusion': SwinFusion,
    }
    if name not in models:
        raise ValueError(f"Unknown model: {name}. Available: {list(models.keys())}")
    return models[name](**kwargs)
