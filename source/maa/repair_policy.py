"""Degraded image/question -> repair decision -> exactly one native LLM answer."""
import torch

from maa.answer_utility import utility_decision
from maa.token_repair import anyres_patch_layout, action_features


@torch.inference_mode()
def generate_with_policy(engine, image, question, refiner, controller, actions,
                         kappa, threshold, identity_fallback=False):
    inputs = engine.inputs(image, question + '\nAnswer the question using a single word or short phrase.')
    pixels = inputs['pixels']
    pixels = torch.cat(pixels) if isinstance(pixels, list) else pixels.flatten(0, 1) if pixels.ndim == 5 else pixels
    features = engine.model.get_vision_tower()(pixels)
    # Identity fallback has no need to execute R/U. For a certified nonidentity
    # policy, only degraded features and question IDs reach either module.
    if identity_fallback:
        chosen, maximum = 0, None
        selected = features
    else:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            delta, damage, hidden = refiner(features.float())
        _, valid = anyres_patch_layout(inputs['image'].size, engine.model.config, features.shape[0], 'cuda')
        ids = torch.tensor(engine.tokenizer.encode(question, add_special_tokens=True), device='cuda')[None]
        controller_inputs = {'question_ids': ids, 'question_mask': torch.ones_like(ids, dtype=torch.bool),
            'low_features': hidden[valid][None], 'visual_mask': torch.ones(1, int(valid.sum()), device='cuda', dtype=torch.bool),
            'damage': damage[valid].sigmoid()[None].float(),
            'delta_rms': delta[valid].float().square().mean(-1).sqrt()[None]}
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = controller(**controller_inputs)
        index, value = utility_decision(logits.float(), kappa=kappa, threshold=threshold)
        chosen, maximum = int(index.item()), float(value.item())
        selected = action_features(features, delta, damage, valid, actions[chosen])
    budget_before = __import__('json').loads((engine.run.run / 'generation_budget.json').read_text())['attempted_calls']
    answer = engine.generate(inputs, features=selected)
    budget_after = __import__('json').loads((engine.run.run / 'generation_budget.json').read_text())['attempted_calls']
    if budget_after - budget_before != 1:
        raise RuntimeError('The selected deployment path did not issue exactly one LLM generation')
    return {'action_id': chosen, 'maximum_utility': maximum, 'answer': answer,
            'actual_LLM_generation_calls': budget_after - budget_before}
