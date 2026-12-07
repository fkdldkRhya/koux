"""팀 탐지기: 이 팀이 과거에 고친 문구(양성)와 고치지 않고 둔 문구(음성)를 가르는 작은 분류기.

일반 게이트(encoder)는 번역투 같은 보편 결함만 안다. 팀이 무엇을 고치는지는 그 팀의 커밋 기록에만 있다.
글자 n-그램 로지스틱 회귀: 학습 수 초, CPU만, 저장소마다 하나. 모델 파일은 로컬(~/.koux/teamgate)에만 둔다.
실측(emma, 컷오프 이전 기록으로 학습, 길이를 맞춘 음성): AUC 0.88, 기준 0.7에서 양성 58/150 · 음성 5/150.
"""

import bisect
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np

MIN_POSITIVES = 200  # 이보다 적으면 배우지 않는다: 기록이 적은 저장소는 프로필(말투·끝맺음)만 쓴다
NEG_PER_POS = 2
MIN_DF = 2
MAX_FEATURES = 20000


def _grams(text: str) -> Counter:
    c: Counter = Counter()
    for word in text.split():
        w = f" {word} "
        for n in (1, 2, 3):
            for i in range(len(w) - n + 1):
                c[w[i : i + n]] += 1
    return c


def length_matched(targets: list[str], pool: list[str], per: int = NEG_PER_POS, seed: int = 1) -> list[str]:
    """targets와 길이가 비슷한(±2자) 문구를 pool에서 뽑는다: 탐지기가 '긴 문구면 고칠 것'이라는 쉬운 단서를 배우지 않게."""
    rnd = random.Random(seed)
    ordered = sorted(set(pool), key=lambda t: (len(t), t))
    lengths = [len(t) for t in ordered]
    used: set[int] = set()
    out: list[str] = []
    for t in targets:
        lo, hi = bisect.bisect_left(lengths, len(t) - 2), bisect.bisect_right(lengths, len(t) + 2)
        free = [i for i in range(lo, hi) if i not in used]
        rnd.shuffle(free)
        for i in free[:per]:
            used.add(i)
            out.append(ordered[i])
    return out


class TeamGate:
    def __init__(self, vocab: dict[str, int], weights: np.ndarray, bias: float, meta: dict | None = None) -> None:
        self.vocab, self.weights, self.bias, self.meta = vocab, weights, bias, meta or {}

    def _matrix(self, texts: list[str]) -> np.ndarray:
        x = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for r, t in enumerate(texts):
            for g, n in _grams(t).items():
                j = self.vocab.get(g)
                if j is not None:
                    x[r, j] = 1.0 + math.log(n)
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.where(norm == 0, 1.0, norm)

    def score(self, texts: list[str]) -> list[float]:
        if not texts:
            return []
        z = self._matrix(texts) @ self.weights + self.bias
        return [round(float(p), 4) for p in 1.0 / (1.0 + np.exp(-z))]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        grams = sorted(self.vocab, key=self.vocab.get)
        path.write_text(json.dumps({"grams": grams, "weights": [round(float(w), 5) for w in self.weights], "bias": self.bias, "meta": self.meta},
                                   ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TeamGate | None":
        try:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
            return cls({g: i for i, g in enumerate(d["grams"])}, np.array(d["weights"], dtype=np.float32), float(d["bias"]), d.get("meta"))
        except (OSError, ValueError, KeyError):
            return None


def train(positives: list[str], negatives: list[str], *, epochs: int = 300, lr: float = 2.0, l2: float = 1e-4) -> TeamGate | None:
    positives, negatives = sorted(set(positives)), sorted(set(negatives) - set(positives))
    if len(positives) < MIN_POSITIVES or not negatives:
        return None
    texts = positives + negatives
    df: Counter = Counter()
    for t in texts:
        df.update(set(_grams(t)))
    grams = [g for g, n in df.most_common(MAX_FEATURES) if n >= MIN_DF]
    gate = TeamGate({g: i for i, g in enumerate(sorted(grams))}, np.zeros(len(grams), dtype=np.float32), 0.0,
                    {"positives": len(positives), "negatives": len(negatives)})
    x = gate._matrix(texts)
    y = np.array([1.0] * len(positives) + [0.0] * len(negatives), dtype=np.float32)
    weight = np.where(y == 1, len(texts) / (2 * len(positives)), len(texts) / (2 * len(negatives))).astype(np.float32)  # 양성·음성 균형
    w, b = np.zeros(x.shape[1], dtype=np.float32), 0.0
    for _ in range(epochs):  # 전체 배치 경사 하강: 문서 수천 개라 수 초
        p = 1.0 / (1.0 + np.exp(-(x @ w + b)))
        g = (p - y) * weight
        w -= lr * (x.T @ g / len(y) + l2 * w)
        b -= lr * float(g.mean())
    gate.weights, gate.bias = w, float(b)
    return gate


def gate_path(home: Path, root: Path) -> Path:
    return Path(home) / "teamgate" / (hashlib.sha1(str(Path(root).resolve()).encode()).hexdigest()[:16] + ".json")


def build(root: Path, cfg, rev: str = "HEAD", current: list[str] | None = None) -> TeamGate | None:
    """저장소 기록에서 학습: 양성 = 고쳐진 문구의 '고치기 전', 음성 = 지금 문구 중 한 번도 고쳐지지 않은 것(길이 맞춤)."""
    from koux.history import edit_pairs
    from koux.profile import collect_strings

    pairs = edit_pairs(root, cfg, rev)
    positives = sorted({a for a, _ in pairs})
    if len(positives) < MIN_POSITIVES:
        return None
    touched = set(positives) | {b for _, b in pairs}
    pool = [t for t in (current if current is not None else [t for t, _ in collect_strings(root, cfg)]) if t not in touched]
    return train(positives, length_matched(positives, pool))
