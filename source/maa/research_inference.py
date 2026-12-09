"""Native LLaVA inference with a temporary, reversible pre-Projector interface."""
from contextlib import contextmanager
from pathlib import Path
from types import MethodType

import torch
from PIL import Image

from maa.generation import extract_generated_tokens
from maa.image_processing import explicit_rgb_layout


def patch_generation_compatibility():
    # Same narrow Transformers 4.46 compatibility used by the existing MAA
    # evaluator. These bookkeeping kwargs are absent from old LLaVA.forward.
    from llava.model.language_model.llava_mistral import LlavaMistralForCausalLM
    if getattr(LlavaMistralForCausalLM, '_research_forward_patch', False):
        return
    original = LlavaMistralForCausalLM.forward
    def forward(self, *args, **kwargs):
        kwargs.pop('cache_position', None)
        kwargs.pop('num_logits_to_keep', None)
        return original(self, *args, **kwargs)
    LlavaMistralForCausalLM.forward = forward
    LlavaMistralForCausalLM._research_forward_patch = True


@contextmanager
def visual_override(model, transform=None, features=None):
    original = model.encode_images
    def encode(this, pixels):
        value = this.get_vision_tower()(pixels) if features is None else features
        if transform is not None:
            value = transform(value)
        return this.get_model().mm_projector(value)
    model.encode_images = MethodType(encode, model)
    try:
        yield
    finally:
        model.encode_images = original


class ResearchInference:
    def __init__(self, base):
        from llava.model.builder import load_pretrained_model
        patch_generation_compatibility()
        self.tokenizer, self.model, processor, _ = load_pretrained_model(
            model_path=str(base), model_base=None, model_name=Path(base).name,
            device_map='cuda')
        self.model.eval().requires_grad_(False)
        # The wrapped legacy forward has a generic signature; the provided
        # generation kwargs below are fixed, explicit and independently checked.
        self.model._validate_model_kwargs = lambda kwargs: None
        self.processor = explicit_rgb_layout(processor)
        from maa.research_runtime import ResearchRun
        self.run = ResearchRun()

    def inputs(self, image, question):
        from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from llava.conversation import conv_templates
        from llava.mm_utils import process_images, tokenizer_image_token
        if not isinstance(image, Image.Image):
            image = Image.open(image).convert('RGB')
        image = image.convert('RGB')
        tensors = process_images([image], self.processor, self.model.config)
        if isinstance(tensors, list):
            tensors = [item.to('cuda', dtype=torch.float16) for item in tensors]
        else:
            tensors = tensors.to('cuda', dtype=torch.float16)
        conv = conv_templates['mistral_instruct'].copy()
        conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + '\n' + question)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
        return {'image': image, 'pixels': tensors, 'ids': ids,
                'image_sizes': [image.size], 'prompt': prompt}

    @torch.inference_mode()
    def generate(self, inputs, transform=None, features=None, max_new_tokens=32, native=False):
        from contextlib import nullcontext
        context = nullcontext() if native else visual_override(self.model, transform=transform, features=features)
        self.run.reserve_generation({'kind': 'native' if native else 'pre_projector_override',
                                     'max_new_tokens': max_new_tokens})
        with context:
            output = self.model.generate(inputs['ids'], images=inputs['pixels'],
                        image_sizes=inputs['image_sizes'], attention_mask=torch.ones_like(inputs['ids']),
                        do_sample=False, num_beams=1, temperature=None, top_p=None,
                        max_new_tokens=max_new_tokens, use_cache=True,
                        pad_token_id=self.tokenizer.eos_token_id)
        generated = extract_generated_tokens(output, inputs['ids'])
        return {'answer': self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip(),
                'token_ids': generated[0].tolist(), 'generated_tokens': generated.shape[-1],
                'at_length_limit': generated.shape[-1] >= max_new_tokens}
