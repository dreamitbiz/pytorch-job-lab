"""예제 자료 만들기 — data/reviews.csv (지어낸 한국어 한 줄 리뷰)

    python make_data.py

낱말 조각을 정해진 차례로 이어 붙여 만듭니다(씨앗 고정 — 다시 돌려도 같은 파일).
실제 사람이 쓴 리뷰가 아니며, 가게 · 상품도 지어낸 것입니다.
"""
import csv
import random
from pathlib import Path

THINGS = ['배송이', '포장이', '색감이', '재질이', '크기가', '마감이', '디자인이', '착용감이', '가격이', '상담이',
          '바느질이', '신발 밑창이', '지퍼가', '사진과 실물이', '교환 절차가']
GOOD = ['정말 좋아요', '마음에 들어요', '기대보다 훌륭해요', '아주 만족스러워요', '깔끔해요', '빠르고 친절해요',
        '튼튼해요', '딱 맞아요', '고급스러워요', '부드러워요']
BAD = ['너무 별로예요', '실망스러워요', '기대에 못 미쳐요', '불편해요', '엉망이에요', '느리고 불친절해요',
       '금방 망가졌어요', '맞지 않아요', '허술해요', '거칠어요']
GOOD_TAIL = ['또 살게요', '주변에 추천할게요', '다음에도 이용할게요', '잘 쓰고 있어요', '선물용으로도 좋아요',
             '재구매 의사 있어요', '']
BAD_TAIL = ['다시는 안 사요', '환불하고 싶어요', '추천하지 않아요', '돈이 아까워요', '반품했어요',
            '재구매는 없을 것 같아요', '']
# 뒤집는 말 — 낱말 하나로는 판단하기 어려운 문장(차례를 읽어야 한다)
TWIST_GOOD = ['처음엔 걱정했는데', '후기가 나빠서 망설였지만', '별 기대 없었는데']
TWIST_BAD = ['사진은 좋아 보였는데', '후기가 좋아서 샀지만', '기대가 컸는데']


def main():
    rng = random.Random(7)
    rows, seen = [], set()
    while len(rows) < 800:
        label = len(rows) % 2            # 긍정 · 부정을 번갈아(같은 수)
        thing = rng.choice(THINGS)
        if label == 1:
            body = thing + ' ' + rng.choice(GOOD)
            tail = rng.choice(GOOD_TAIL)
            head = rng.choice(TWIST_GOOD) if rng.random() < 0.25 else ''
        else:
            body = thing + ' ' + rng.choice(BAD)
            tail = rng.choice(BAD_TAIL)
            head = rng.choice(TWIST_BAD) if rng.random() < 0.25 else ''
        text = ' '.join(x for x in (head, body, tail) if x)
        if text in seen:
            continue
        seen.add(text)
        rows.append({'id': len(rows) + 1, 'label': label, 'text': text})
    out = Path(__file__).resolve().parent / 'data' / 'reviews.csv'
    out.parent.mkdir(exist_ok=True)
    with open(out, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'label', 'text'])
        w.writeheader()
        w.writerows(rows)
    print('reviews.csv', len(rows), '줄 · 긍정', sum(r['label'] for r in rows))


if __name__ == '__main__':
    main()
