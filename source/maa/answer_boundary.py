"""Late decoder adapters for a fixed, matched answer-boundary study."""
from maa.semantic_evidence import EvidenceLoRA


def install_late_adapters(model, layers=4, rank=8, alpha=16):
    model.requires_grad_(False)
    modules = {}
    decoder = model.get_model().layers
    for i in range(len(decoder)-layers,len(decoder)):
        block = decoder[i]
        for parent, names in [(block.self_attn,('q_proj','k_proj','v_proj','o_proj')),
                              (block.mlp,('gate_proj','up_proj','down_proj'))]:
            for name in names:
                base = getattr(parent,name)
                module = EvidenceLoRA(base,rank=rank,alpha=alpha)
                setattr(parent,name,module)
                modules[f'{i}.{name}'] = module
    head = EvidenceLoRA(model.lm_head,rank=rank,alpha=alpha)
    model.lm_head = head
    modules['lm_head'] = head
    return modules
