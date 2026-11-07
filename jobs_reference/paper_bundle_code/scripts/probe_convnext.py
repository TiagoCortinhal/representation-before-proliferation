import torch
from representation_analysis.config import Config
from representation_analysis.encoders import loading, registry
for name in ('ConvNeXt-B','RAD-DINO'):
    spec = registry.get(name)
    print('==', name, 'family', spec.family.name, 'side', spec.side, 'identifier', spec.identifier)
    try:
        loaded = loading.load(spec, 'cpu')
    except Exception as exc:
        print('   load failed:', type(exc).__name__, str(exc)[:200]); continue
    m = loaded.module
    print('   module', type(m).__name__)
    print('   has layer3:', hasattr(m,'layer3'), ' has stages:', hasattr(m,'stages'))
    if hasattr(m,'stages'):
        print('   n stages', len(m.stages))
    if hasattr(m,'forward_features'):
        with torch.no_grad():
            out = m.forward_features(torch.zeros(1,3,spec.side,spec.side))
        print('   forward_features out', tuple(out.shape))
