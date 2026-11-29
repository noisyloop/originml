import math
import random
from .tokenizer import BOS, EOS, PAD

def generate(model, ids, max_new_tokens=50, temperature=1.0, top_k=None,
             top_p=1.0, repetition_penalty=1.0, seed=None):
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("Invalid token limit")
    if not math.isfinite(temperature) or temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("Invalid sampling settings")
    if not math.isfinite(repetition_penalty) or repetition_penalty < 1:
        raise ValueError("Invalid repetition penalty")
    if top_k is not None and (type(top_k) is not int or top_k < 1):
        raise ValueError("Invalid top_k")
    result = list(ids) or [BOS]
    if any(type(i) is not int or not 0 <= i < model.vocab_size for i in result):
        raise ValueError("Invalid prompt token")
    rng = random.Random(seed)
    for _ in range(max_new_tokens):
        context = result[-model.config.context_length:]
        scores = model(context).data[-1]
        for i in set(result):
            scores[i] = scores[i]/repetition_penalty if scores[i]>=0 else scores[i]*repetition_penalty
        candidates = sorted((i for i in range(model.vocab_size) if i not in (PAD,BOS)),key=lambda i:scores[i],reverse=True)
        if top_k is not None:
            candidates = candidates[:top_k]
        if temperature == 0:
            token = candidates[0]
        else:
            peak = scores[candidates[0]]
            weights = [math.exp((scores[i]-peak)/temperature) for i in candidates]
            total = sum(weights)
            cumulative = 0.0
            n = 0
            for w in weights:
                n += 1
                cumulative += w/total
                if cumulative >= top_p:
                    break
            token = rng.choices(candidates[:n],weights=weights[:n],k=1)[0]
        result.append(token)
        if token == EOS:
            break
    return result
