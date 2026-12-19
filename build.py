# 페이지 이미지(pages/pNN.webp)로 index.html과 챕터 제목 이미지를 만든다.
# 실행: python3 build.py
#
# PDF 구성: 1~69쪽 본문, 70쪽 뒤표지, 71쪽 앞표지.
# STACK에 든 쪽은 넘길 때마다 앞선 이미지 위에 겹쳐 쌓인다.

import json
from pathlib import Path
from collections import deque

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

ROOT = Path(__file__).parent
LAST_BODY = 69
FRONT, BACK = 71, 70
STACK = list(range(4, 65, 2))  # 4쪽 인물 사진부터 64쪽까지의 이미지 쪽

# 본문 순서. 목차(3쪽)의 칠/팔과 본문 순서가 다르므로 본문 쪽 번호를 따른다.
CHAPTERS = [
    (5, "Surprise"), (13, "Joy"), (21, "Love"), (27, "Anxiety"), (33, "Fear"),
    (41, "Disillusionment"), (47, "Sorrow"), (53, "Loneliness"), (59, "Resignation"),
]
NUMERALS = "일이삼사오육칠팔구"


def src(n):
    return f"pages/p{n:02d}.webp"


def img(n, cls="sheet"):
    return f'<img class="{cls}" src="{src(n)}" alt="">'


def page(inner, label, hard=False, n=None, lift=None):
    dens = ' data-density="hard"' if hard else ""
    if lift:
        dens += f' data-lift="{lift}"'
    num = f' data-page="{n}"' if n else ""
    # 겹침이 시작되는 첫 장(4쪽)은 바탕이 되는 흰 종이라 아래 장과 곱하지 않는다(뒤 장이 비치지 않게)
    cls = "page" + (" page--hard" if hard else "") + (" page--img" if n in STACK[1:] else "")
    return f'<div class="{cls}"{dens}{num} aria-label="{label}">{inner}</div>'


# 각 책장(index)에 들어갈 내용: ("img", [쪽...]) 또는 ("blank", [])
leaves = [("img", [FRONT]), ("blank", [])]
for n in range(1, LAST_BODY + 1):
    leaves.append(("img", [s for s in STACK if s <= n] if n in STACK else [n]))
leaves += [("blank", []), ("blank", []), ("img", [BACK])]

labels = ["앞표지", "앞 면지"] + [f"{n}쪽" for n in range(1, LAST_BODY + 1)] + ["빈 쪽", "뒤 면지", "뒤표지"]
nums = [None, None] + list(range(1, LAST_BODY + 1)) + [None, None, None]
hard = {0, 1, len(leaves) - 2, len(leaves) - 1}

# 겹친 결과를 미리 한 장으로 합성해 둔다 (넘길 때 수십 장을 실시간 합성하면 버벅인다).
# 이미 검게 쌓인 자리에 놓여 보이지 않게 되는 요소는 그 모양 안쪽에만 흰 바탕(WHITE)을 깔아
# 명암이 드러나게 한다: 결과 = (아래 * (1 - a) + a) * 자기 쪽, a = 요소 모양 * WHITE.
# 넘기는 도중에도 같게 보이도록 그 요소만 담은 층(fNN.webp, 알파 = a)을 따로 만든다.
WHITE = 0.7   # 흰 바탕 불투명도
DARK = 0.22   # 요소 아래 평균 밝기가 이보다 어두우면 '보이지 않는 요소'
MAX_AREA = 0.3  # 쪽 전체를 덮는 면(예: 64쪽 검은 쪽)은 요소가 아니라 바탕이므로 제외
STACK_VERSION = "white-0.7-dark-0.22-area-0.3"
LIFT = {}


def _holes_filled(mask):
    im = Image.fromarray((mask * 255).astype(np.uint8))
    pad = Image.new("L", (im.width + 2, im.height + 2), 0)
    pad.paste(im, (1, 1))
    ImageDraw.floodfill(pad, (0, 0), 128)
    return np.asarray(pad)[1:-1, 1:-1] != 128


def _elements(own):
    """자기 쪽에서 흰 배경이 아닌 덩어리들(구멍 메움): 라벨 배열과 개수."""
    h, w = own.shape[:2]
    k = 4
    small = Image.fromarray(((own.mean(2) < 0.94) * 255).astype(np.uint8)).resize((w // k, h // k), Image.BOX)
    small = small.point(lambda v: 255 if v > 20 else 0).filter(ImageFilter.MaxFilter(3))
    filled = _holes_filled(np.asarray(small) > 0)
    lab = np.zeros(filled.shape, np.int32)
    n = 0
    H, W = filled.shape
    for y, x in zip(*np.nonzero(filled)):
        if lab[y, x]:
            continue
        n += 1
        q = deque([(y, x)])
        lab[y, x] = n
        while q:
            cy, cx = q.popleft()
            for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                if 0 <= ny < H and 0 <= nx < W and filled[ny, nx] and not lab[ny, nx]:
                    lab[ny, nx] = n
                    q.append((ny, nx))
    return np.asarray(Image.fromarray(lab).resize((w, h), Image.NEAREST)), n


def build_stack():
    stamp = ROOT / "pages/.stack-version"
    newest = max((ROOT / src(s)).stat().st_mtime for s in STACK)
    fresh = (stamp.exists() and stamp.read_text() == STACK_VERSION and stamp.stat().st_mtime >= newest
             and all((ROOT / f"pages/s{s:02d}.webp").exists() for s in STACK))
    acc = None
    for n in STACK:
        lift = ROOT / f"pages/f{n:02d}.webp"
        if fresh:
            if lift.exists():
                LIFT[n] = f"pages/f{n:02d}.webp"
            continue
        own = np.asarray(Image.open(ROOT / src(n)).convert("RGB"), dtype=np.float32) / 255
        if acc is None:
            acc = own
        else:
            lab, k = _elements(own)
            tight = _holes_filled(own.mean(2) < 0.985)
            lum = acc.mean(2)
            fill = np.zeros(lum.shape, np.float32)
            for i in range(1, k + 1):
                m = lab == i
                if 400 <= m.sum() <= MAX_AREA * m.size and lum[m].mean() < DARK:
                    fill[m & tight] = 1
            a = Image.fromarray((fill * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(0.8))
            a = np.asarray(a, dtype=np.float32)[..., None] / 255 * WHITE
            acc = (acc * (1 - a) + a) * own
            if a.max() > 0:
                rgba = np.dstack([own, a[..., 0]])
                Image.fromarray((rgba * 255 + 0.5).astype(np.uint8), "RGBA").save(lift, quality=86, method=6)
                LIFT[n] = f"pages/f{n:02d}.webp"
            elif lift.exists():
                lift.unlink()
        Image.fromarray((acc * 255 + 0.5).astype(np.uint8)).save(ROOT / f"pages/s{n:02d}.webp", quality=86, method=6)
    if not fresh:
        stamp.write_text(STACK_VERSION)


def composite(n):
    return f"pages/s{n:02d}.webp"


build_stack()

EAGER_FIRST = 6
pages = []
for i, ((kind, srcs), label) in enumerate(zip(leaves, labels)):
    n = nums[i]
    if kind == "blank":
        inner = ""
    elif n in STACK:
        # 평소엔 완성된 겹침(full), 넘기는 동안엔 자기 이미지(own)만 들고 움직이며 아래 쪽과 곱해진다
        inner = ('<div class="stack">'
                 f'<img class="layer full" src="{composite(n)}" alt="">'
                 f'<img class="layer own" src="{src(n)}" alt="">'
                 "</div>")
    else:
        inner = img(srcs[0])
    # 처음 보이는 앞쪽 몇 장과 뒤표지 말고는 미뤄 읽는다: 새로고침을 연달아 눌러도 백여 장의 큰 이미지를
    # 매번 한꺼번에 읽다가 사파리가 메모리 부족으로 페이지를 멈추지 않게. 넘길 장은 스크립트가 미리 깨운다.
    if EAGER_FIRST <= i < len(leaves) - 2:
        inner = inner.replace("<img ", '<img loading="lazy" ')
    pages.append(page(inner, label, hard=i in hard, n=n, lift=LIFT.get(n)))

# 펼침면 목록 (가로 펼침: 0 = 앞표지, s = 책장 2s-1과 2s, 마지막 = 뒤표지)
last = len(leaves) - 1
spreads = [[0]] + [[2 * s - 1, 2 * s] for s in range(1, (last + 1) // 2)] + [[last]]
spread_data = []
for k, idxs in enumerate(spreads):
    shown = [nums[i] for i in idxs if nums[i]]
    spread_data.append({"first": idxs[0], "label": "–".join(map(str, shown))})

# 챕터 제목 글자(각 챕터 첫 쪽 왼쪽 위)를 잘라 낸다
(ROOT / "chapters").mkdir(exist_ok=True)
chap_data = []
for k, (n, name) in enumerate(CHAPTERS):
    im = Image.open(ROOT / src(n)).convert("L")
    top = im.crop((0, 0, im.width, round(im.height * 0.2)))
    mask = ImageOps.invert(top).point(lambda v: 255 if v > 40 else 0)
    box = mask.getbbox()
    pad = 6
    box = (max(box[0] - pad, 0), max(box[1] - pad, 0), box[2] + pad, box[3] + pad)
    Image.open(ROOT / src(n)).convert("RGB").crop(box).save(ROOT / "chapters" / f"c{k + 1}.webp", quality=88)
    chap_data.append({"page": n, "index": n + 1, "name": name, "numeral": NUMERALS[k], "src": f"chapters/c{k + 1}.webp"})

data = {"total": LAST_BODY, "spreads": spread_data, "chapters": chap_data}
tpl = (ROOT / "template.html").read_text(encoding="utf-8")
out = (tpl.replace("<!--PAGES-->", "\n      ".join(pages))
          .replace("/*DATA*/null", json.dumps(data, ensure_ascii=False)))
(ROOT / "index.html").write_text(out, encoding="utf-8")
print(f"{len(pages)} pages, {len(spread_data)} spreads, {len(chap_data)} chapters")
