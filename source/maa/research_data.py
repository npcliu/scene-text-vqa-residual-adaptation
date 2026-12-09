"""Image-group separation, deterministic corruptions and exact QA scoring."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import io
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def image_signature(path):
    with Image.open(path) as original:
        image = original.convert('RGB')
    # Matches the already completed dataset audit's RGB-byte convention.
    rgb = hashlib.sha256(image.tobytes()).hexdigest()
    gray = np.asarray(image.resize((8, 8), Image.Resampling.BILINEAR).convert('L'))
    bits = (gray >= gray.mean()).ravel()
    ahash = sum(int(value) << i for i, value in enumerate(bits))
    return {'path': str(path), 'size': list(image.size), 'rgb_sha256': rgb, 'ahash64': f'{ahash:016x}'}


class UnionFind:
    def __init__(self, n): self.parent = list(range(n))
    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i
    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        self.parent[max(a, b)] = min(a, b)


class BKTree:
    def __init__(self): self.root = None
    def add(self, value):
        if self.root is None:
            self.root = (value, {})
            return
        node = self.root
        while True:
            distance = (value ^ node[0]).bit_count()
            if distance == 0:
                return
            if distance not in node[1]:
                node[1][distance] = (value, {})
                return
            node = node[1][distance]
    def query(self, value, radius=4):
        stack = [self.root] if self.root is not None else []
        while stack:
            node = stack.pop()
            distance = (value ^ node[0]).bit_count()
            if distance <= radius:
                yield node[0]
            stack.extend(child for gap, child in node[1].items() if distance - radius <= gap <= distance + radius)


def duplicate_groups(rows, progress=None):
    uf = UnionFind(len(rows))
    exact = {}
    buckets = defaultdict(list)
    tree = BKTree()
    thumbs = {}
    edges = []
    def thumb(i):
        if i not in thumbs:
            with Image.open(rows[i]['path']) as image:
                thumbs[i] = np.asarray(image.convert('RGB').resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
        return thumbs[i]
    for i, row in enumerate(rows):
        key = (tuple(row['size']), row['rgb_sha256'])
        if key in exact:
            uf.union(i, exact[key])
            edges.append({'a': i, 'b': exact[key], 'type': 'RGB_exact'})
        else:
            exact[key] = i
            value = int(row['ahash64'], 16)
            for candidate in tree.query(value):
                for j in buckets[candidate]:
                    if uf.find(i) == uf.find(j):
                        continue
                    w, h = row['size']
                    other_w, other_h = rows[j]['size']
                    if abs((w / h) / (other_w / other_h) - 1) > .01:
                        continue
                    mse = float(np.square(thumb(i) - thumb(j)).mean())
                    if mse <= 64:  # <=8 RGB levels RMS plus <=4 average-hash bits.
                        uf.union(i, j)
                        edges.append({'a': i, 'b': j, 'type': 'perceptual_confirmed', 'thumbnail_mse': mse})
            buckets[value].append(i)
            tree.add(value)
        if progress and i % 1000 == 0:
            progress(i, len(rows))
    components = defaultdict(list)
    for i in range(len(rows)):
        components[uf.find(i)].append(i)
    mapping = {}
    for members in components.values():
        group = hashlib.sha256('\n'.join(sorted(str(rows[i]['size']) + ':' + rows[i]['rgb_sha256'] for i in members)).encode()).hexdigest()[:24]
        for i in members:
            mapping[rows[i]['path']] = group
    return mapping, edges


CORRUPTIONS = {
    'gaussian_noise': [10, 25, 50],
    'gaussian_blur': [1, 2, 4],
    'jpeg': [50, 20, 5],
    'brightness': [.8, .5, .25],
}


def corrupt(image, recipe):
    image = image.convert('RGB')
    name = recipe['name']
    if name == 'clean':
        return image.copy()
    parameter = CORRUPTIONS[name][recipe['severity'] - 1]
    if name == 'gaussian_noise':
        rng = np.random.default_rng(recipe['seed'])
        value = np.asarray(image, dtype=np.float32) + rng.normal(0, parameter, (*np.asarray(image).shape,))
        return Image.fromarray(np.clip(value, 0, 255).astype(np.uint8))
    if name == 'gaussian_blur':
        return image.filter(ImageFilter.GaussianBlur(parameter))
    if name == 'brightness':
        return ImageEnhance.Brightness(image).enhance(parameter)
    if name == 'jpeg':
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG', quality=parameter, subsampling=2)
        buffer.seek(0)
        return Image.open(buffer).convert('RGB')
    raise ValueError(name)


def normalize_gqa_prediction(answer):
    # Fixed submission preprocessing, independent of the reference answer.
    # Keep punctuation: "red." does not receive credit for "red".
    return str(answer).strip().lower()


def score_gqa(answer, target):
    # Official eval.py line 350: correct = (predicted == gold). Normalization
    # happens before submission; neither substring nor reference-aware parsing.
    return int(normalize_gqa_prediction(answer) == str(target))
