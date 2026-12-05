"""方向の地図（M8）。見回しの写真を 1 枚ずつ受け取り、「変化」と「未知」を出す。

考え方（plan/novelty_design.md の 4 章・案 2）：
- 部屋を「スタックチャンから見た方向」で表した 1 枚の大きな写真（パノラマ）を地図にする。
  横は左右の角度（yaw）、縦は上下の角度（pitch）。1 度 ≒ 6 ピクセルで、写真と同じ細かさ（M7-2 で測った）。
- 地図を 5 度ずつのマスに分け、マスごとに次を覚えておく：
    見た回数（古いほど薄れる）、最後に見た時刻、ふだんの差の平均とばらつき
- 写真が来たら：
    1. 首の角度から、地図のどこに来るかを計算する
    2. 地図と照らし合わせて位置を合わせる（首は ±1〜2 度ずれるので）
    3. 地図の同じ場所と色を比べて、マスごとの「差」を出す
    4. 変化 =（差 − ふだんの差）÷ ふだんのばらつき。見たことのないマスは「変化」ではなく「未知」
    5. 地図を更新する（写真を少しずつ混ぜる。ふだんの差の統計も更新）

使い方：
    m = DirectionMap()                      # または DirectionMap.load(パス)
    r = m.observe(写真(BGR), yaw, pitch, 時刻(秒))
    r.change_max, r.change_at, r.unknown    # 一番大きい変化、その方向 (yaw, pitch)、未知の度合い(0〜1)
    cv2.imwrite("map.jpg", m.render(r))     # 地図に、今の写真の変化（赤）と未知（青）を重ねた絵
    m.save(パス)

numpy と opencv-python-headless が要る（呼ぶ側のスクリプトの dependencies に書く）。
"""

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

# ---- カメラと地図の大きさ（M7-2 で測った値）
PX_PER_DEG_X = 5.9          # 横：1 度 = 5.9 ピクセル
PX_PER_DEG_Y = 6.4          # 縦：1 度 = 6.4 ピクセル
PHOTO_W, PHOTO_H = 320, 240

YAW_MIN, YAW_MAX = -145, 145      # 地図の範囲（度）。首は ±128、写真は横に ±27 度写る
PITCH_MIN, PITCH_MAX = -25, 40    # 首は 3〜87 だが、今は下の段だけ見るので 40 まで。写真は縦に ±19 度写る
PANO_W = round((YAW_MAX - YAW_MIN) * PX_PER_DEG_X)      # 地図の幅（ピクセル）
PANO_H = round((PITCH_MAX - PITCH_MIN) * PX_PER_DEG_Y)  # 地図の高さ（ピクセル）

CELL_DEG = 5                         # マスの大きさ（度）。2026-12-05 決定
CELL_W = CELL_DEG * PX_PER_DEG_X     # マスの幅（ピクセル、29.5）
CELL_H = CELL_DEG * PX_PER_DEG_Y     # マスの高さ（ピクセル、32）
NX = math.ceil(PANO_W / CELL_W)      # 横のマスの数
NY = math.ceil(PANO_H / CELL_H)      # 縦のマスの数

# ---- 調整する数字（M8-2 で溜まった写真を流して決める）
ALIGN_MARGIN = 20        # 位置合わせで探す範囲（ピクセル。20 ≒ 3 度）
ALIGN_MIN_SCORE = 0.3    # 位置合わせの「重なり具合」がこれより低ければ、首の角度のまま使う
PANO_ALPHA = 0.2         # 地図に写真を混ぜる割合（大きいほど新しい写真をすぐ覚える＝早く飽きる）
STATS_BETA = 0.1         # ふだんの差の統計を更新する割合
MIN_STATS = 5            # 差を何回見たら「変化」を出してよいか（それまでは様子見）
VAR_FLOOR = 9.0          # ばらつきの下限（ばらつきが 0 に近いマスで、割り算が大きくなりすぎないように）
BIG_CHANGE = 3.0         # これ以上の変化は「ふだん」の統計に混ぜない
UNKNOWN_K = 2.0          # 未知の減り方（見た回数がこのくらいで、未知が 1 → 約 0.37 に）
HALF_LIFE_H = 6.0        # 見た回数が半分に薄れるまでの時間（時間）
MIN_COVER = 0.3          # マスの面積のうち、これだけ写っていればそのマスを数える


def yaw_pitch_to_px(yaw: float, pitch: float) -> tuple[float, float]:
    """方向（度）→ 地図のピクセルの位置 (u, v)。u は右へ、v は下へ増える。"""
    # TODO 20：方向を地図のピクセルの位置に直す。
    #   u（横）：地図の左端が YAW_MIN 度。そこから何度右か × PX_PER_DEG_X
    #   v（縦）：地図の上端が PITCH_MAX 度。そこから何度下か × PX_PER_DEG_Y
    #            （上を向くほど pitch が大きい＝地図では上＝v が小さい、に注意）
    #   例：yaw = YAW_MIN, pitch = PITCH_MAX なら (0, 0)。yaw = 0, pitch = 0 なら (855.5, 256.0)
    return ((yaw - YAW_MIN) * PX_PER_DEG_X, (PITCH_MAX - pitch) * PX_PER_DEG_Y)


def px_to_yaw_pitch(u: float, v: float) -> tuple[float, float]:
    """地図のピクセルの位置 → 方向（度）。yaw_pitch_to_px の逆。"""
    return u / PX_PER_DEG_X + YAW_MIN, PITCH_MAX - v / PX_PER_DEG_Y


def prepare(bgr: np.ndarray) -> np.ndarray:
    """写真を比べやすい形にする：Lab 色空間（L＝明るさ、a・b＝色み）の小数にして、少しぼかす（細かいノイズを消す）。"""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    return cv2.GaussianBlur(lab, (7, 7), 0)


def edges(img: np.ndarray) -> np.ndarray:
    """明るさが急に変わる所（物の輪郭）を強くした画像。位置合わせに使う。"""
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


@dataclass
class Result:
    """1 枚の写真を見た結果。"""
    time: float                  # 時刻（秒）
    yaw: float                   # 首の角度（指示した値）
    pitch: float
    shift_deg: tuple             # 位置合わせで見つけたずれ (横, 縦)（度）。実際の向き＝指示＋ずれ
    status: str                  # 位置合わせの結果："ok"（合った）／"no_map"（地図がまだない）／"failed"（地図はあるのに合わない）
    align_score: float           # 重なり具合（0〜1）
    unknown: float               # 未知の度合い（写ったマスの平均、0〜1）
    change_max: float            # 一番大きい変化（何も変わらなければ 0〜2 くらい）
    change_at: tuple | None      # その方向 (yaw, pitch)
    cells: list = field(default_factory=list)  # 写ったマスごとの (cx, cy, 差, 変化 or None, 未知)


class DirectionMap:
    def __init__(self):
        self.pano = np.zeros((PANO_H, PANO_W, 3), np.float32)   # 地図の写真（Lab）
        self.seen = np.zeros((PANO_H, PANO_W), bool)             # ピクセルごとに、一度でも写ったか
        self.count = np.zeros((NY, NX), np.float32)             # マスごとの見た回数（最後に見た時点）
        self.last = np.zeros((NY, NX), np.float64)              # マスごとの最後に見た時刻（秒、0 は未見）
        self.stats_n = np.zeros((NY, NX), np.float32)           # ふだんの差を何回数えたか
        self.d_mean = np.zeros((NY, NX), np.float32)            # ふだんの差の平均
        self.d_var = np.zeros((NY, NX), np.float32)             # ふだんの差のばらつき（分散）
        # 地図のピクセル → マスの番号（cy * NX + cx）の早見表
        cu = (np.arange(PANO_W) / CELL_W).astype(int)
        cv = (np.arange(PANO_H) / CELL_H).astype(int)
        self.cell_index = cv[:, None] * NX + cu[None, :]

    # ---- 見た回数は時間とともに薄れる
    def effective_count(self, now: float) -> np.ndarray:
        """今の時刻での「見た回数」（マスごと）。最後に見てから時間がたつほど少なくなる。"""
        age_h = np.where(self.last > 0, (now - self.last) / 3600, 0)  # 最後に見てから何時間か
        # TODO 21：見た回数を、HALF_LIFE_H 時間ごとに半分になるように薄める。
        #   薄れた回数 = self.count × 0.5 の（age_h ÷ HALF_LIFE_H）乗
        #   （age_h = 0 ならそのまま、HALF_LIFE_H 時間なら半分、その 2 倍の時間なら 4 分の 1）
        #   self.count も age_h も「マスの数だけ並んだ数字」（numpy の配列）なので、1 行の式で全部のマスを計算できる。
        #   numpy の配列どうしの × は、同じ場所の数字どうしを掛ける。べき乗は **
        return self.count * (0.5 ** (age_h / HALF_LIFE_H))

    # ---- 位置合わせ
    def align(self, L: np.ndarray, x0: int, y0: int) -> tuple[int, int, str, float]:
        """写真（明るさ L）を、地図の予想位置 (x0, y0) のまわり ±ALIGN_MARGIN でずらして比べ、一番重なるずれを返す。

        輪郭の画像どうしをテンプレート照合（cv2.matchTemplate）する。平均してぼやけた地図では、
        特徴点（ORB）がほとんど見つからなかったため（2026-12-05 に試した）。
        戻り値：(横のずれ, 縦のずれ（ピクセル）, 結果, 重なり具合)。結果は "ok"／"no_map"／"failed"（Result.status と同じ）

        TODO 26：今は 4 か所の return が「成功したか」を True/False で返している（3 番目の値）。
          これを、結果の文字列 "ok"／"no_map"／"failed" に書き換える。どの return がどれかは、
          そのすぐ上の if が何を調べているかで決まる：
            ・写真＋探す余白が地図の外にはみ出す           → 比べられない
            ・地図のその辺りを、まだほとんど見ていない     → 比べられない
            ・比べたが、重なり具合が ALIGN_MIN_SCORE 未満  → 合わない
            ・最後まで来た                                 → 合った
        """
        m = ALIGN_MARGIN
        if x0 - m < 0 or y0 - m < 0 or x0 + PHOTO_W + m > PANO_W or y0 + PHOTO_H + m > PANO_H:
            return 0, 0, "no_map", 0.0
        area = (slice(y0 - m, y0 + PHOTO_H + m), slice(x0 - m, x0 + PHOTO_W + m))
        crop, seen = self.pano[area][..., 0], self.seen[area]
        if seen[m:-m, m:-m].mean() < 0.6:          # 地図にまだほとんどない場所
            return 0, 0, "no_map", 0.0
        crop = np.where(seen, crop, crop[seen].mean())               # まだ見ていない所は平らに
        e_crop = edges(crop)
        e_crop[~cv2.erode(seen.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)] = 0
        k = 40                                      # 写真の端は使わない（ずらしても地図からはみ出さないように）
        tpl = edges(L)[k:-k, k:-k]
        res = cv2.matchTemplate(e_crop, tpl, cv2.TM_CCOEFF_NORMED)
        res = res[k:k + 2 * m + 1, k:k + 2 * m + 1]   # ずれ ±m の範囲だけ（res の [k+m, k+m] が「ずれ 0」）
        _, score, _, (bx, by) = cv2.minMaxLoc(res)
        if score < ALIGN_MIN_SCORE:
            return 0, 0, "failed", float(score)
        return bx - m, by - m, "ok", float(score)

    # ---- 1 枚見る
    def observe(self, bgr: np.ndarray, yaw: float, pitch: float, now: float) -> Result:
        # 1. 首の角度から、写真の左上が地図のどこに来るか
        u, v = yaw_pitch_to_px(yaw, pitch)
        x0, y0 = round(u - PHOTO_W / 2), round(v - PHOTO_H / 2)
        # 2. 位置合わせ
        lab = prepare(bgr)
        dx, dy, status, score = self.align(lab[..., 0], x0, y0)
        # TODO 27：status が "failed"（地図はあるのに合わない）の写真の扱いを、下の 4. の中に書く。
        #   決まり（2026-12-05 に試して決めた）：
        #     ・地図には首の角度のまま貼る（align は failed のときずれ 0 を返すので、ここは何もしなくてよい）
        #       → 捨てると地図が育たず、次も合わない、が続いてしまった（226 枚中 136 枚が failed になった）
        #     ・ただし、位置が確かでないので「変化」は出さない（ch は None のまま）
        #     ・同じ理由で、ふだんの差の統計（update_stats）にも混ぜない
        #     ・見た回数（count）と最後に見た時刻（last）は、今までどおり更新する
        #   4. の中の 2 つの if（変化を計算するか／統計に混ぜるか）に、「status が failed でないとき」という条件を足す。
        #   条件を 2 つともに満たすときは and でつなぐ。（ ）で囲むと、どこまでが 1 つの条件かがはっきりする。
        x0, y0 = x0 + dx, y0 + dy
        # 写真のうち、地図の範囲に入る部分
        px0, py0 = max(-x0, 0), max(-y0, 0)
        px1, py1 = min(PANO_W - x0, PHOTO_W), min(PANO_H - y0, PHOTO_H)
        photo = lab[py0:py1, px0:px1]
        area = (slice(y0 + py0, y0 + py1), slice(x0 + px0, x0 + px1))
        pano, seen, idx = self.pano[area], self.seen[area], self.cell_index[area]  # 地図の同じ場所（書き換えると地図も変わる）

        # 3. ピクセルごとの差（全体の明るさの違いは先に引く：カメラの自動の明るさ調整に負けないように）
        d = np.zeros(seen.shape, np.float32)
        if seen.sum() > 100:
            a = photo - photo[seen].mean(0)
            b = pano - pano[seen].mean(0)
            d = np.linalg.norm(a - b, axis=-1)

        # マスごとに集める（bincount：マスの番号ごとに数を数える／足し合わせる）
        ncell = NX * NY
        n_all = np.bincount(idx.ravel(), minlength=ncell)                          # 写ったピクセル数
        n_seen = np.bincount(idx.ravel(), weights=seen.ravel(), minlength=ncell)   # そのうち地図にあったピクセル数
        d_sum = np.bincount(idx.ravel(), weights=(d * seen).ravel(), minlength=ncell)
        cover = MIN_COVER * CELL_W * CELL_H

        # 4. マスごとに 変化 と 未知
        eff = self.effective_count(now)
        cells, unknowns = [], []
        best, best_at = 0.0, None
        for c in np.nonzero(n_all >= cover)[0]:
            cy, cx = divmod(int(c), NX)
            unk = self.unknown_of(eff[cy, cx])
            unknowns.append(unk)
            dc, ch = None, None
            if n_seen[c] >= cover:                  # 前にも見たマス：差がある
                dc = float(d_sum[c] / n_seen[c])
                if self.stats_n[cy, cx] >= MIN_STATS and status != "failed":
                    ch = self.change_of(dc, self.d_mean[cy, cx], self.d_var[cy, cx])
                    if ch > best:
                        best = ch
                        best_at = px_to_yaw_pitch((cx + 0.5) * CELL_W, (cy + 0.5) * CELL_H)
                if status != "failed" and (ch is None or ch < BIG_CHANGE):   # 大きな変化は「ふだん」に混ぜない
                    self.update_stats(cy, cx, dc)
            cells.append((cx, cy, dc, ch, unk))
            self.count[cy, cx] = eff[cy, cx] + 1
            self.last[cy, cx] = now

        # 5. 地図の写真を更新
        self.update_pano(pano, seen, photo)
        seen[:] = True

        return Result(now, yaw, pitch, (dx / PX_PER_DEG_X, -dy / PX_PER_DEG_Y), status, score,
                      float(np.mean(unknowns)) if unknowns else 1.0, best, best_at, cells)

    # ---- 式（TODO）
    @staticmethod
    def unknown_of(count: float) -> float:
        """見た回数（薄れた後）→ 未知の度合い（0〜1）。一度も見ていなければ 1、たくさん見るほど 0 に近づく。"""
        # TODO 22：math.exp(-count / UNKNOWN_K) を返す。
        #   count = 0 → 1、count = UNKNOWN_K → 約 0.37、その 2 倍 → 約 0.14
        return math.exp(-count / UNKNOWN_K)

    @staticmethod
    def change_of(d: float, mean: float, var: float) -> float:
        """このマスの差 d が、ふだんよりどれだけ大きいか（ふだんのばらつき何個分か）。"""
        # TODO 23：変化 =（d − mean）÷ √(var + VAR_FLOOR) を返す。
        #   ふだんと同じなら 0 くらい、ふだんのばらつきの 3 個分大きければ 3。
        #   √ は math.sqrt。VAR_FLOOR を足すのは、ばらつきが 0 に近いマスで割り算が爆発しないように。
        return (d - mean) / ((var + VAR_FLOOR) ** 0.5)

    def update_stats(self, cy: int, cx: int, d: float):
        """マス (cx, cy) の「ふだんの差」の平均とばらつきに、今回の差 d を少し混ぜる。"""
        if self.stats_n[cy, cx] == 0:            # 初めて：そのまま覚える
            self.d_mean[cy, cx] = d
            self.d_var[cy, cx] = 0
        else:
            # TODO 24：平均とばらつきを STATS_BETA の割合で更新する（指数移動平均：古いものほど影響が小さくなる平均）。
            #   ずれ = d − 今の平均（self.d_mean[cy, cx]）
            #   平均 に STATS_BETA × ずれ を足す
            #   ばらつき に STATS_BETA ×（ずれ × ずれ − 今のばらつき（self.d_var[cy, cx])）を足す
            #   （+= を使うと「足し込む」を 1 行で書ける）
            zure = d - self.d_mean[cy, cx]
            self.d_mean[cy, cx] += STATS_BETA * zure
            self.d_var[cy, cx] += STATS_BETA * (zure * zure - self.d_var[cy, cx])
        self.stats_n[cy, cx] += 1

    @staticmethod
    def update_pano(pano: np.ndarray, seen: np.ndarray, photo: np.ndarray):
        """地図の写真（pano）に今の写真（photo）を混ぜる。pano は地図の一部をそのまま指しているので、書き換えると地図が変わる。

        seen：ピクセルごとに、前にも写ったか（True/False の配列）
        """
        # TODO 25：2 つの場合に分けて pano を書き換える。
        #   初めて写ったピクセル（~seen。~ は True/False の反転）：photo をそのまま入れる
        #       pano[~seen] = photo[~seen]
        #   前にも写ったピクセル（seen）：今の値に PANO_ALPHA の割合だけ photo を混ぜる
        #       pano[seen] に PANO_ALPHA ×（photo[seen] − pano[seen]）を足す
        #   配列[True/False の配列] は「True の所だけ」を取り出す／書き換える書き方。
        pano[~seen] = photo[~seen]
        pano[seen] += PANO_ALPHA * (photo[seen] - pano[seen])


    # ---- 見えるようにする
    def render(self, result: Result | None = None) -> np.ndarray:
        """地図の写真（BGR）。result を渡すと、写真の枠（白）、変化（赤、濃いほど大きい）、まだ様子見のマス（青）を重ねる。"""
        img = cv2.cvtColor(np.clip(self.pano, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
        img[~self.seen] = (40, 40, 40)
        if result is None:
            return img
        for cx, cy, dc, ch, unk in result.cells:
            if ch is None:
                color, a = (255, 128, 0), 0.4 * unk + 0.1
            else:
                color, a = (0, 0, 255), float(np.clip(ch / 5, 0, 1)) * 0.7
            x0, y0 = int(cx * CELL_W), int(cy * CELL_H)
            x1, y1 = int((cx + 1) * CELL_W), int((cy + 1) * CELL_H)
            img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * (1 - a) + np.array(color) * a).astype(np.uint8)
        u, v = yaw_pitch_to_px(result.yaw + result.shift_deg[0], result.pitch + result.shift_deg[1])
        cv2.rectangle(img, (int(u - PHOTO_W / 2), int(v - PHOTO_H / 2)),
                      (int(u + PHOTO_W / 2), int(v + PHOTO_H / 2)), (255, 255, 255), 1)
        return img

    # ---- 保存と読み込み（体サーバーを起動し直しても続きから）
    KEYS = ("pano", "seen", "count", "last", "stats_n", "d_mean", "d_var")

    def save(self, path):
        np.savez_compressed(path, **{k: getattr(self, k) for k in self.KEYS})

    @classmethod
    def load(cls, path) -> "DirectionMap":
        m = cls()
        z = np.load(path)
        for k in cls.KEYS:
            setattr(m, k, z[k])
        return m
