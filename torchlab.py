"""torchlab — 「파이토치 입문」 실습 도우미

이 과정의 교시 코드는 이 파일의 함수 몇 개를 함께 씁니다.
코랩에서는 노트북 첫 칸이 이 파일을 내려받습니다.

  seed(n)                       난수 씨앗을 한 번에 고정합니다(파이썬 · 넘파이 · 파이토치)
  pick_device()                 쓸 수 있는 장치 이름('cuda' · 'mps' · 'cpu')
  make_line / make_house / make_moons / make_sine   연습용으로 만들어 내는 작은 자료
  load_fashion(n_train, n_test) 패션 MNIST 옷 그림(28×28 흑백, 10가지)을 텐서로
  load_reviews()                지어낸 한국어 한 줄 리뷰(긍정 1 · 부정 0)
  accuracy(model, X, y)         정확도(0 ~ 1)
  count_params(model)           학습되는 파라미터 수
  fit(model, loader, ...)       학습 루프(1부 7교시에서 손으로 쓴 다섯 줄을 묶은 것)
  show_images / plot_curves     그림 저장과 보여 주기

자료는 모두 학습용입니다. make_* 와 load_reviews 의 자료는 지어낸 것입니다.
"""
import csv
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

__version__ = '1.0.0'

# 패션 MNIST 의 10가지 옷 — 번호(0 ~ 9) 순서. 그래프에는 영어 이름을 씁니다(코랩에 한글 글꼴이 없습니다).
FASHION_CLASSES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
FASHION_KO = ['티셔츠', '바지', '스웨터', '원피스', '코트', '샌들', '셔츠', '운동화', '가방', '발목 부츠']

_HERE = Path(__file__).resolve().parent


# ── 1. 씨앗과 장치 ───────────────────────────────────────────────────────
def seed(n=7):
    """난수 씨앗을 고정합니다. 같은 환경에서 다시 실행하면 같은 결과가 나옵니다.

    파이토치 버전이나 장치(CPU · GPU)가 다르면 숫자가 조금 다를 수 있습니다.
    """
    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)
    return n


def pick_device():
    """쓸 수 있는 장치 이름을 돌려줍니다. GPU 가 없으면 'cpu' 입니다.

    환경 변수 TORCHLAB_DEVICE 에 이름을 적어 두면 그 장치를 씁니다(예: cpu).
    """
    if os.environ.get('TORCHLAB_DEVICE'):
        return os.environ['TORCHLAB_DEVICE']
    if torch.cuda.is_available():
        return 'cuda'
    mps = getattr(torch.backends, 'mps', None)
    if mps is not None and mps.is_available():
        return 'mps'
    return 'cpu'


def _gen(n):
    g = torch.Generator()
    g.manual_seed(n)
    return g


# ── 2. 만들어 내는 작은 자료(지어낸 값) ──────────────────────────────────
def make_line(n=100, w=2.0, b=1.0, noise=0.3, seed=7):
    """y = w·x + b 에 잡음을 얹은 점 n개. 돌려주는 모양: x [n, 1], y [n, 1]"""
    g = _gen(seed)
    x = torch.rand(n, 1, generator=g) * 4 - 2
    y = w * x + b + noise * torch.randn(n, 1, generator=g)
    return x, y


def make_house(n=400, seed=7):
    """지어낸 집값 자료. 입력 3칸(넓이 ㎡ · 지은 지 몇 년 · 역까지 분), 정답 1칸(값, 단위 없음).

    돌려주는 모양: X [n, 3], y [n, 1]. 값은 학습용으로 만든 것이며 실제 집값이 아닙니다.
    """
    g = _gen(seed)
    area = torch.rand(n, 1, generator=g) * 100 + 30      # 30 ~ 130
    age = torch.rand(n, 1, generator=g) * 40             # 0 ~ 40
    walk = torch.rand(n, 1, generator=g) * 25 + 1        # 1 ~ 26
    y = 3.0 * area - 2.0 * age - 4.0 * walk + 100 + 15 * torch.randn(n, 1, generator=g)
    return torch.cat([area, age, walk], dim=1), y


def make_moons(n=400, noise=0.15, seed=7):
    """반달 두 개가 맞물린 2차원 점. 직선 하나로는 나눌 수 없습니다.

    돌려주는 모양: X [n, 2] (float32), y [n] (int64, 0 또는 1)
    """
    g = _gen(seed)
    half = n // 2
    t1 = torch.rand(half, generator=g) * math.pi
    t2 = torch.rand(n - half, generator=g) * math.pi
    a = torch.stack([torch.cos(t1), torch.sin(t1)], dim=1)
    b = torch.stack([1 - torch.cos(t2), 0.5 - torch.sin(t2)], dim=1)
    X = torch.cat([a, b]) + noise * torch.randn(n, 2, generator=g)
    y = torch.cat([torch.zeros(half), torch.ones(n - half)]).long()
    order = torch.randperm(n, generator=g)
    return X[order], y[order]


def make_sine(n=600, noise=0.05, seed=7):
    """잡음이 조금 섞인 물결(사인) 값 n개를 차례대로. 돌려주는 모양: [n]"""
    g = _gen(seed)
    t = torch.arange(n, dtype=torch.float32)
    return torch.sin(t * 0.1) + 0.5 * torch.sin(t * 0.031) + noise * torch.randn(n, generator=g)


def make_windows(series, size=20):
    """차례가 있는 값에서 (앞의 size 개 → 바로 다음 값) 쌍을 만듭니다.

    돌려주는 모양: X [개수, size, 1], y [개수, 1]
    """
    xs, ys = [], []
    for i in range(len(series) - size):
        xs.append(series[i:i + size])
        ys.append(series[i + size])
    return torch.stack(xs).unsqueeze(-1), torch.stack(ys).unsqueeze(-1)


# ── 3. 패션 MNIST ────────────────────────────────────────────────────────
def data_dir():
    """자료를 내려받아 두는 폴더. 환경 변수 TORCHLAB_DATA 로 바꿀 수 있습니다."""
    return os.environ.get('TORCHLAB_DATA') or 'data'


def load_fashion(n_train=6000, n_test=1000, seed=7):
    """패션 MNIST 를 받아 앞에서부터 고른 일부를 텐서로 돌려줍니다.

    전체는 학습 60,000장 · 시험 10,000장입니다. CPU 에서도 금방 끝나도록 일부만 씁니다.
    n_train=None 이면 전체를 씁니다.
    돌려주는 것: X_train [n, 1, 28, 28] float32(0 ~ 1), y_train [n] int64, X_test, y_test
    """
    import contextlib
    import io
    from torchvision import datasets
    root = data_dir()
    # 처음 한 번만 내려받습니다(약 30MB). 내려받는 동안 나오는 긴 진행 표시는 숨깁니다.
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        train = datasets.FashionMNIST(root, train=True, download=True)
        test = datasets.FashionMNIST(root, train=False, download=True)

    def pick(ds, n, s):
        X = ds.data.float().div(255).unsqueeze(1)
        y = ds.targets.long()
        if n is None or n >= len(X):
            return X, y
        order = torch.randperm(len(X), generator=_gen(s))[:n]
        return X[order], y[order]

    Xtr, ytr = pick(train, n_train, seed)
    Xte, yte = pick(test, n_test, seed + 1)
    return Xtr, ytr, Xte, yte


# ── 4. 한 줄 리뷰(지어낸 자료) ───────────────────────────────────────────
def find_data(name):
    """예제 자료 파일의 경로를 찾습니다(현재 폴더의 data/ → 이 파일 옆의 data/)."""
    for p in (Path('data') / name, _HERE / 'data' / name, Path(name)):
        if p.exists():
            return p
    raise FileNotFoundError('예제 자료를 찾지 못했습니다: ' + name + ' — 노트북의 준비 칸을 먼저 실행하세요')


def load_reviews():
    """지어낸 한국어 한 줄 리뷰를 읽습니다. 돌려주는 것: (글 목록, 라벨 목록) — 긍정 1 · 부정 0"""
    texts, labels = [], []
    with open(find_data('reviews.csv'), encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            texts.append(row['text'])
            labels.append(int(row['label']))
    return texts, labels


def build_vocab(texts, min_count=1):
    """띄어쓰기로 나눈 낱말에 번호를 붙인 사전을 만듭니다. 0 = 빈칸(<pad>), 1 = 모르는 낱말(<unk>)"""
    counts = {}
    for t in texts:
        for w in t.split():
            counts[w] = counts.get(w, 0) + 1
    vocab = {'<pad>': 0, '<unk>': 1}
    for w in sorted(counts):
        if counts[w] >= min_count:
            vocab[w] = len(vocab)
    return vocab


def encode(texts, vocab, max_len=12):
    """글 목록을 번호 텐서로 바꿉니다. 짧으면 0 으로 채우고 길면 자릅니다. 모양: [글 수, max_len] int64"""
    out = torch.zeros(len(texts), max_len, dtype=torch.long)
    for i, t in enumerate(texts):
        ids = [vocab.get(w, 1) for w in t.split()][:max_len]
        if ids:
            out[i, :len(ids)] = torch.tensor(ids)
    return out


# ── 5. 평가와 학습 ───────────────────────────────────────────────────────
def count_params(model):
    """학습되는(requires_grad=True) 파라미터의 개수"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def predict(model, X, batch_size=500):
    """모델의 출력(로짓)을 묶음으로 나누어 계산합니다. 평가 모드 · 기울기 계산 끔."""
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            outs.append(model(X[i:i + batch_size].to(dev)).cpu())
    model.train(was_training)
    return torch.cat(outs)


def accuracy(model, X, y, batch_size=500):
    """분류 정확도(0 ~ 1). 가장 큰 로짓의 자리를 예측으로 봅니다."""
    pred = predict(model, X, batch_size).argmax(dim=1)
    return (pred == y.cpu()).float().mean().item()


def fit(model, loader, epochs=3, lr=0.001, loss_fn=None, optimizer=None, val=None, verbose=True):
    """학습 루프. 1부 7교시의 다섯 줄(비우기 → 예측 → 손실 → 기울기 → 갱신)을 에포크만큼 되풀이합니다.

    loader     (입력, 정답) 묶음을 주는 DataLoader
    val        (X, y) 를 주면 에포크마다 정확도를 함께 기록합니다(분류일 때)
    돌려주는 것: {'loss': [에포크별 평균 손실], 'val_acc': [에포크별 검증 정확도]}
    """
    loss_fn = loss_fn or nn.CrossEntropyLoss()
    optimizer = optimizer or torch.optim.Adam(model.parameters(), lr=lr)
    dev = next(model.parameters()).device
    hist = {'loss': [], 'val_acc': []}
    for ep in range(1, epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
            seen += len(xb)
        hist['loss'].append(total / seen)
        line = '에포크 {:2d}  손실 {:.4f}'.format(ep, hist['loss'][-1])
        if val is not None:
            hist['val_acc'].append(accuracy(model, val[0], val[1]))
            line += '  검증 정확도 {:.3f}'.format(hist['val_acc'][-1])
        if verbose:
            print(line)
    return hist


# ── 6. 그림 ──────────────────────────────────────────────────────────────
def show_images(X, labels=None, preds=None, n=8, path='images.png', names=None):
    """그림 n장을 한 줄로 그려 파일로 저장하고 보여 줍니다. 제목은 영어 이름(정답 / 예측)입니다."""
    import matplotlib.pyplot as plt
    names = names or FASHION_CLASSES
    n = min(n, len(X))
    fig, axes = plt.subplots(1, n, figsize=(1.6 * n, 2.1))
    axes = [axes] if n == 1 else list(axes)
    for i, ax in enumerate(axes):
        ax.imshow(X[i].detach().cpu().squeeze(), cmap='gray')
        ax.axis('off')
        title = ''
        if labels is not None:
            title = names[int(labels[i])]
        if preds is not None:
            title += '\n-> ' + names[int(preds[i])]
        ax.set_title(title, fontsize=7)
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.show()
    plt.close(fig)
    return path


def plot_curves(curves, path='curve.png', xlabel='epoch', ylabel='loss', title=''):
    """이름표가 붙은 곡선 여러 개를 한 그림에. curves = {'train': [...], 'valid': [...]}"""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(6, 3.6))
    for name, ys in curves.items():
        plt.plot(range(1, len(ys) + 1), ys, marker='o', markersize=3, label=name)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if title:
        plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.show()
    plt.close(fig)
    return path
