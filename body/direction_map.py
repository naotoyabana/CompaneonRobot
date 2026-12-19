"""方向の地図（M8）。見回しの写真を 1 枚ずつ受け取り、「変化」と「未知」を出す。

考え方（plan/novelty_design.md の 4 章・案 2）：
- 部屋を「スタックチャンから見た方向」で表した 1 枚の大きな写真（パノラマ）を地図にする。
  横は左右の角度（yaw）、縦は上下の角度（pitch）。1 度 ≒ 6 ピクセルで、写真と同じ細かさ（M7-2 で測った）。
- 地図を 5 度ずつのマスに分け、マスごとに次を覚えておく：
    見た回数（古いほど薄れる）、最後に見た時刻、
    **見た目を最大 MODES 個**（例：席なら「誰もいない」と「人が座っている」）。見た目ごとに
      粗い見た目（マスを DESC×DESC の色にしたもの）とその揺れ、細かい写真（ピクセル）とピクセルごとのふだんの揺れ
- 写真が来たら：
    1. 首の角度から、地図のどこに来るかを計算する
    2. 地図と照らし合わせて位置を合わせる（首は ±1〜2 度ずれるので）
    3. マスごとに 2 段で比べる（M8-2 の b、2026-12-17 に決定）：
       1 段目（match_mode）：粗い見た目で、覚えた見た目のどれに当たるかを決める
         → "same"（前と同じ見た目＝ふだんどおり。座ったまま動く人）
           "switch"（前と違う、知っている見た目に切り替わった＝人が来た・いなくなった）
           "new"（どれにも近くない＝知らない見た目）、"first"（そのマスを初めてちゃんと見た）
       2 段目（compare_mode）：当たった見た目の細かい写真と、ピクセルごとに色を比べる（2026-12-19 から）
         ピクセルごとに「ふだんの揺れ」を覚えておき、その PIX_K 倍より大きく変わったピクセルを「変わった」とする
         変化 = マスの中の「変わった」ピクセルの割合 × 10（0〜10。置かれた缶のような小さな物）
         （人が動く所は揺れが大きく、壁や机は小さく覚えるので、マスの平均で比べるより小さな物が埋もれにくい）
       見たことのないマスは「変化」ではなく「未知」
    4. 地図を更新する（見た目ごとの写真と統計、位置合わせ用の 1 枚の地図）

使い方：
    m = DirectionMap()                      # または DirectionMap.load(パス)
    r = m.observe(写真(BGR), yaw, pitch, 時刻(秒))
    r.change_max, r.change_at, r.unknown    # 一番大きい変化、その方向 (yaw, pitch)、未知の度合い(0〜1)
    r.cells                                 # マスごとの (cx, cy, 差, 変化, 未知, 見た目の判定)
    cv2.imwrite("map.jpg", m.render(r))     # 地図に、今の写真の変化（赤）・未知（青）・切り替わり（S）・知らない見た目（N）を重ねた絵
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
ALIGN_MARGIN = 40        # 位置合わせで探す範囲（ピクセル。40 ≒ 7 度）。20 だと、12/19 の写真の 24% が範囲の端に張り付いた
                         # （首は指示から上位 1 割で 17 ピクセル以上ずれる）。広げたので、1/4 に縮めて大まかに合わせてから細かく合わせる
ALIGN_COARSE = 4         # 大まかに合わせるときに縮める割合
ALIGN_FINE = 4           # 大まかなずれのまわり、何ピクセルを細かく探すか
ALIGN_MIN_SCORE = 0.3    # 位置合わせの「重なり具合」がこれより低ければ、首の角度のまま使う
PANO_ALPHA = 0.2         # 地図に写真を混ぜる割合（大きいほど新しい写真をすぐ覚える＝早く飽きる）
MIN_STATS = 5            # その見た目と何回比べたら「変化」を出してよいか（それまでは様子見）
PIX_K = 3.0              # ピクセルの色の差が、そのピクセルのふだんの揺れの何倍より大きければ「変わった」
PIX_VAR_FLOOR = 8.0 ** 2 # ピクセルの揺れ（の 2 乗）の下限（ほとんど揺れないピクセルで、少しの差を「変わった」にしないように）
PIX_VAR_INIT = 25.0 ** 2 # 初めて写ったピクセルの揺れ（の 2 乗）。最初は大きめに見ておく
PIX_BETA = 0.1           # ピクセルの揺れを更新する割合（「変わった」ピクセルは混ぜない＝置かれた物を「ふだん」にしない）
UNKNOWN_K = 2.0          # 未知の減り方（見た回数がこのくらいで、未知が 1 → 約 0.37 に）
HALF_LIFE_H = 6.0        # 見た回数が半分に薄れるまでの時間（時間）
MIN_COVER = 0.3          # マスの面積のうち、これだけ写っていればそのマスを数える

# ---- 見た目を複数覚える（M8-2 の b。2026-12-17 に 12/03・12/05 の写真で試して決めた数字）
MODES = 3                # マスごとに覚える見た目の数
DESC = 4                 # 粗い見た目：マスを DESC×DESC に縮めた色（4×4×3＝48 個の数字）
MODE_K = 3.0             # 粗い見た目が、その見た目の揺れの何倍より離れていたら「別の見た目」
MODE_ALPHA = 0.1         # 粗い見た目とその揺れを更新する割合
MIN_SPREAD = 40.0        # 粗い見た目の揺れの下限（ほとんど揺れない見た目で、少しの違いを「別の見た目」にしないように）
INIT_SPREAD = 100.0      # 新しい見た目の最初の揺れ
FULL_COVER = 0.9         # 1 段目は、マスがほぼ全部写っているときだけ（端だけ写ったマスで見た目を決めない）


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
    change_max: float            # 一番大きい変化（0〜10。マスの中の変わったピクセルの割合 × 10）
    change_at: tuple | None      # その方向 (yaw, pitch)
    cells: list = field(default_factory=list)  # 写ったマスごとの (cx, cy, 変わったピクセルの割合, 変化 or None, 未知, 見た目の判定 or None)


class DirectionMap:
    def __init__(self):
        self.pano = np.zeros((PANO_H, PANO_W, 3), np.float32)   # 地図の写真（Lab）
        self.seen = np.zeros((PANO_H, PANO_W), bool)             # ピクセルごとに、一度でも写ったか
        self.count = np.zeros((NY, NX), np.float32)             # マスごとの見た回数（最後に見た時点）
        self.last = np.zeros((NY, NX), np.float64)              # マスごとの最後に見た時刻（秒、0 は未見）
        # 見た目ごと（最後の次元が見た目の番号 0〜MODES-1）
        self.mode_desc = np.zeros((NY, NX, MODES, DESC * DESC * 3), np.float32)  # 粗い見た目
        self.mode_spread2 = np.zeros((NY, NX, MODES), np.float32)  # 粗い見た目の揺れ（の 2 乗）
        self.mode_weight = np.zeros((NY, NX, MODES), np.float32)   # その見た目に何回当たったか。0 は空き
        self.mode_now = np.full((NY, NX), -1, np.int8)             # 前回当たった見た目（-1 はまだない）
        self.mode_pano = np.zeros((MODES, PANO_H, PANO_W, 3), np.float32)  # 見た目ごとの細かい写真（全体の明るさを引いた Lab）
        self.mode_seen = np.zeros((MODES, PANO_H, PANO_W), bool)   # その見た目の写真がある所
        self.mode_pvar = np.zeros((MODES, PANO_H, PANO_W), np.float32)    # 見た目ごと・ピクセルごとのふだんの揺れ（の 2 乗）
        self.stats_n = np.zeros((NY, NX, MODES), np.float32)       # その見た目と何回比べたか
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
        # (1) 大まかに：1/ALIGN_COARSE に縮めて ±m を探す（細かい輪郭に惑わされにくい）
        sc = ALIGN_COARSE
        ec = cv2.resize(e_crop, None, fx=1 / sc, fy=1 / sc, interpolation=cv2.INTER_AREA)
        tc = cv2.resize(tpl, None, fx=1 / sc, fy=1 / sc, interpolation=cv2.INTER_AREA)
        rc = cv2.matchTemplate(ec, tc, cv2.TM_CCOEFF_NORMED)
        o, mc = k // sc, m // sc
        rc = rc[o:o + 2 * mc + 1, o:o + 2 * mc + 1]
        _, _, _, (cx_, cy_) = cv2.minMaxLoc(rc)
        gx, gy = (cx_ - mc) * sc, (cy_ - mc) * sc            # 大まかなずれ（ピクセル）
        # (2) 細かく：元の大きさで、大まかなずれのまわり ±ALIGN_FINE を探す
        res = cv2.matchTemplate(e_crop, tpl, cv2.TM_CCOEFF_NORMED)   # res の [k+m, k+m] が「ずれ 0」
        r = ALIGN_FINE
        lo_x, lo_y = max(k + m + gx - r, k), max(k + m + gy - r, k)
        hi_x, hi_y = min(k + m + gx + r + 1, k + 2 * m + 1), min(k + m + gy + r + 1, k + 2 * m + 1)
        _, score, _, (bx, by) = cv2.minMaxLoc(res[lo_y:hi_y, lo_x:hi_x])
        if score < ALIGN_MIN_SCORE:
            return 0, 0, "failed", float(score)
        return bx + lo_x - k - m, by + lo_y - k - m, "ok", float(score)

    # ---- 1 枚見る
    def observe(self, bgr: np.ndarray, yaw: float, pitch: float, now: float) -> Result:
        # 1. 首の角度から、写真の左上が地図のどこに来るか
        u, v = yaw_pitch_to_px(yaw, pitch)
        x0, y0 = round(u - PHOTO_W / 2), round(v - PHOTO_H / 2)
        # 2. 位置合わせ
        lab = prepare(bgr)
        dx, dy, status, score = self.align(lab[..., 0], x0, y0)
        # 位置合わせに失敗した（"failed"）写真の決まり（TODO 27、2026-12-05）：地図には首の角度のまま貼るが、
        # 位置が確かでないので「変化」は出さず、見た目も決めず（1 段目をしない）、ふだんの差の統計にも混ぜない。
        # 捨てると地図が育たず、次も合わない、が続いた（226 枚中 136 枚が failed になった）
        x0, y0 = x0 + dx, y0 + dy
        # 写真のうち、地図の範囲に入る部分
        px0, py0 = max(-x0, 0), max(-y0, 0)
        px1, py1 = min(PANO_W - x0, PHOTO_W), min(PANO_H - y0, PHOTO_H)
        photo = lab[py0:py1, px0:px1]
        area = (slice(y0 + py0, y0 + py1), slice(x0 + px0, x0 + px1))
        pano, seen, idx = self.pano[area], self.seen[area], self.cell_index[area]  # 地図の同じ場所（書き換えると地図も変わる）

        # 写真全体の明るさ・色みを引いておく（カメラの自動の明るさ調整に負けないように）
        photo_n = photo - photo.reshape(-1, 3).mean(0)

        # マスごとに集める（bincount：マスの番号ごとに数を数える）
        ncell = NX * NY
        n_all = np.bincount(idx.ravel(), minlength=ncell)          # 写ったピクセル数
        cell_area = CELL_W * CELL_H

        # 3. マスごとに 2 段で比べる。あわせて未知
        eff = self.effective_count(now)
        cells, unknowns = [], []
        best, best_at = 0.0, None
        for c in np.nonzero(n_all >= MIN_COVER * cell_area)[0]:
            cy, cx = divmod(int(c), NX)
            unk = self.unknown_of(eff[cy, cx])
            unknowns.append(unk)
            mask = idx == c                          # 写真のうち、このマスのピクセル
            prev = int(self.mode_now[cy, cx])         # 前回当たった見た目
            kind = None
            # 1 段目：どの見た目か（マスがほぼ全部写っていて、位置合わせに失敗していないときだけ）
            if status != "failed" and n_all[c] >= FULL_COVER * cell_area:
                ys, xs = np.nonzero(mask)
                block = photo_n[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                desc = cv2.resize(block, (DESC, DESC), interpolation=cv2.INTER_AREA).ravel()
                j, kind = self.match_mode(cy, cx, desc)
            else:
                j = prev                             # 1 段目をしないときは、前回の見た目と比べる
            # 2 段目：その見た目の細かい写真と比べる
            dc, ch = None, None
            if j >= 0:
                dc, ch = self.compare_mode(cy, cx, j, kind, prev, status, mask, photo_n, area)
                if ch is not None and ch > best:
                    best = ch
                    best_at = px_to_yaw_pitch((cx + 0.5) * CELL_W, (cy + 0.5) * CELL_H)
            cells.append((cx, cy, dc, ch, unk, kind))
            self.count[cy, cx] = eff[cy, cx] + 1
            self.last[cy, cx] = now

        # 4. 位置合わせ用の地図（1 枚）を更新
        self.update_pano(pano, seen, photo)
        seen[:] = True

        return Result(now, yaw, pitch, (dx / PX_PER_DEG_X, -dy / PX_PER_DEG_Y), status, score,
                      float(np.mean(unknowns)) if unknowns else 1.0, best, best_at, cells)

    # ---- 2 段で比べる
    def match_mode(self, cy: int, cx: int, desc: np.ndarray) -> tuple[int, str]:
        """1 段目：マス (cx, cy) の粗い見た目 desc が、覚えた見た目のどれに当たるかを決め、覚えた見た目を更新する。

        戻り値：(当たった見た目の番号, 判定)。判定は "first"／"same"／"switch"／"new"
        """
        # このマスの見た目の記憶（地図の配列のその部分を指す。書き換えると地図も変わる）
        w = self.mode_weight[cy, cx]     # 見た目ごとの「当たった（＝選ばれた）回数」。0 は空き
        s2 = self.mode_spread2[cy, cx]   # 見た目ごとの揺れの 2 乗
        md = self.mode_desc[cy, cx]      # 見た目ごとの粗い見た目（MODES 行 × 48 個）
        cur = int(self.mode_now[cy, cx]) # 前回選ばれた見た目の番号（-1 はまだない）

        # (1) まだ何も覚えていない → 番号 0 に覚えて "first"
        if not (w > 0).any():
            md[0], w[0], s2[0] = desc, 1, INIT_SPREAD ** 2
            self.mode_now[cy, cx] = 0
            return 0, "first"

        # (2) 覚えた見た目それぞれとの距離と、揺れの何倍か（空きは無限大にして選ばれないように）
        dist = np.linalg.norm(md - desc, axis=1)
        z = np.where(w > 0, dist / np.sqrt(np.maximum(s2, 1e-6)), np.inf)

        # (3) どの見た目を選ぶか：前回の見た目に十分近ければそのまま（行ったり来たりしない）、そうでなければ一番近い見た目
        if cur >= 0 and z[cur] < MODE_K:
            j = cur
        else:
            j = int(np.argmin(z))

        # (4) 揺れの MODE_K 倍より近い → 知っている見た目。前回と同じなら "same"、違えば "switch"
        if z[j] < MODE_K:
            kind = "same" if j == cur else "switch"
            md[j] += MODE_ALPHA * (desc - md[j])                                       # 粗い見た目を少し今に近づける
            s2[j] = max(s2[j] + MODE_ALPHA * (dist[j] ** 2 - s2[j]), MIN_SPREAD ** 2)  # 揺れを少し更新（下限あり）
            w[j] += 1
        # どれにも近くない → 知らない見た目 "new"。空き（なければ一番選ばれた回数の少ない見た目）に覚える
        else:
            kind = "new"
            j = int(np.argmin(np.where(w > 0, w, -1)))
            md[j], w[j], s2[j] = desc, 1, INIT_SPREAD ** 2

        # (5) 今回選ばれた見た目を覚えておく
        self.mode_now[cy, cx] = j
        return j, kind

    def compare_mode(self, cy, cx, j, kind, prev, status, mask, photo_n, area):
        """2 段目：マス (cx, cy) を、見た目 j の細かい写真とピクセルごとに比べて (変わったピクセルの割合, 変化) を返し、
        見た目 j の写真とピクセルの揺れを更新する。area は写真が地図のどこに当たるか（地図の切り出し方）。"""
        mp = self.mode_pano[j][area]      # 見た目 j の細かい写真（地図の写真の範囲の分。書き換えると地図も変わる）
        ms = self.mode_seen[j][area]      # その写真がある所
        pv = self.mode_pvar[j][area]      # ピクセルごとのふだんの揺れ（の 2 乗）
        cover = MIN_COVER * CELL_W * CELL_H

        # (1) 新しい見た目を覚えたばかり：細かい写真を今の写真で作る。比べる相手がまだないので変化は出さない
        if kind in ("first", "new"):
            mp[mask] = photo_n[mask]
            ms[mask] = True
            if kind == "new" and prev >= 0:
                # 揺れは場所（輪郭、机の上など）で決まる部分が大きいので、前の見た目のピクセルの揺れと比べた回数を引き継ぐ
                # （0 から数え直すと揺れを小さく見積もり、誤報が増えた。2026-12-17）
                pv[mask] = self.mode_pvar[prev][area][mask]
                self.stats_n[cy, cx, j] = self.stats_n[cy, cx, prev]
            else:
                pv[mask] = PIX_VAR_INIT
                self.stats_n[cy, cx, j] = 0
            return None, None

        # (2) 見た目 j の細かい写真と、ピクセルごとに比べる
        both = mask & ms                  # このマスで、見た目 j の写真がある所
        frac, ch = None, None
        changed = None
        if both.sum() >= cover:
            diff2 = ((photo_n[both] - mp[both]) ** 2).sum(-1)          # 色の差の 2 乗（ピクセルごと）
            changed = diff2 > PIX_K ** 2 * (pv[both] + PIX_VAR_FLOOR)  # 揺れの PIX_K 倍より大きく変わったか
            frac = float(changed.mean())
            if status != "failed" and self.stats_n[cy, cx, j] >= MIN_STATS:
                ch = 10 * frac
            if status != "failed":
                # ピクセルの揺れを更新：変わったピクセルは混ぜない（置かれた物を「ふだんの揺れ」にしない）
                v = pv[both]
                v[~changed] += PIX_BETA * (diff2[~changed] - v[~changed])
                pv[both] = v
                self.stats_n[cy, cx, j] += 1

        # (3) 見た目 j の細かい写真に今の写真を混ぜる（位置が確かでない failed のときは混ぜない）
        if status != "failed":
            new = mask & ~ms                  # まだ写真がない所はそのまま入れる
            mp[new] = photo_n[new]
            ms[new] = True
            pv[new] = PIX_VAR_INIT
            mp[both] += PANO_ALPHA * (photo_n[both] - mp[both])   # 変わった物も少しずつ混ざる（何度も見ると飽きる）

        return frac, ch

    # ---- 式（TODO）
    @staticmethod
    def unknown_of(count: float) -> float:
        """見た回数（薄れた後）→ 未知の度合い（0〜1）。一度も見ていなければ 1、たくさん見るほど 0 に近づく。"""
        # TODO 22：math.exp(-count / UNKNOWN_K) を返す。
        #   count = 0 → 1、count = UNKNOWN_K → 約 0.37、その 2 倍 → 約 0.14
        return math.exp(-count / UNKNOWN_K)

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
        for cx, cy, dc, ch, unk, kind in result.cells:
            if ch is None:
                color, a = (255, 128, 0), 0.4 * unk + 0.1
            else:
                color, a = (0, 0, 255), float(np.clip(ch / 5, 0, 1)) * 0.7
            x0, y0 = int(cx * CELL_W), int(cy * CELL_H)
            x1, y1 = int((cx + 1) * CELL_W), int((cy + 1) * CELL_H)
            img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * (1 - a) + np.array(color) * a).astype(np.uint8)
            if kind in ("switch", "new"):           # 切り替わり（S）、知らない見た目（N）
                cv2.putText(img, "S" if kind == "switch" else "N", (x0 + 8, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 255), 2)
        u, v = yaw_pitch_to_px(result.yaw + result.shift_deg[0], result.pitch + result.shift_deg[1])
        cv2.rectangle(img, (int(u - PHOTO_W / 2), int(v - PHOTO_H / 2)),
                      (int(u + PHOTO_W / 2), int(v + PHOTO_H / 2)), (255, 255, 255), 1)
        return img

    # ---- 保存と読み込み（体サーバーを起動し直しても続きから）
    KEYS = ("pano", "seen", "count", "last", "mode_desc", "mode_spread2", "mode_weight", "mode_now",
            "mode_pano", "mode_seen", "mode_pvar", "stats_n")

    def save(self, path):
        np.savez_compressed(path, **{k: getattr(self, k) for k in self.KEYS})

    @classmethod
    def load(cls, path) -> "DirectionMap":
        m = cls()
        z = np.load(path)
        for k in cls.KEYS:
            setattr(m, k, z[k])
        return m
