"""
Lambert W — nelinearno mapiranje skorova za loto (ne „W bira 7 brojeva“).

Lambert_v2 — korak 2: prag / balans.

Primena: skorovi koji rastu kao x * e^x; inverz je W.

Primeri:
  1) Zasićenje skorova — empirijska distribucija (udeo) raste neujednačeno;
     W vraća „efektivnu“ vrednost da top brojevi ne pregaze ostatak.
  2) Prag / balans — iz jednačine „dobit × rast = fiksni budžet“
     (x * e^x = a) sledi x = W(a); prag za ulazak broja u tiket.
  3) Dve grane — W_0 i W_{-1} kao dva režima
     („blizu nule“ vs „duboko negativno“) kad skorovi ulaze u [-1/e, 0).
  4) Integral — ∫₁³⁹ W = budžet; a=∫/39; prag=W(a); 7 najbližih pragu.

Tok za 7/39: distribucija → budžet a → prag=W(a) → balans oko praga → jedna next.
Nije dokaz dobitka — samo drugačiji nelinearni filter.

Uvek empirijska distribucija (udeo); nikad sirova frekvencija kao skor.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import lambertw

SEED = 39
MIN_BROJ = 1
MAX_BROJ = 39
BROJEVA_U_KOMBINACIJI = 7
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CSV_LOTO = DATA_DIR / "loto7_4656_k59_loto_2950.csv"
CSV_PLUS = DATA_DIR / "loto7_4656_k59_loto_plus_1706.csv"
CSV_PATH = CSV_LOTO
NUM_COLS = ["Num1", "Num2", "Num3", "Num4", "Num5", "Num6", "Num7"]


def csv_jobs():
    """Odvojeno: LOTO i LOTO PLUS."""
    return [
        (CSV_LOTO, "LOTO", "loto", "next_loto"),
        (CSV_PLUS, "LOTO PLUS", "loto_plus", "next_loto_plus"),
    ]


def ucitaj_distribuciju(csv_path=CSV_PATH):
    """Empirijska distribucija udeo[b] = p(b) nad 1..39 (suma = 1)."""
    peek = pd.read_csv(csv_path, nrows=0)
    if all(c in peek.columns for c in NUM_COLS):
        df = pd.read_csv(csv_path)[NUM_COLS].astype(int)
    else:
        df = pd.read_csv(csv_path, header=None).iloc[:, :7].astype(int)
    flat = df.to_numpy().ravel()
    pojave = {b: 0 for b in range(MIN_BROJ, MAX_BROJ + 1)}
    for v in flat:
        if MIN_BROJ <= int(v) <= MAX_BROJ:
            pojave[int(v)] += 1
    ukupno = float(sum(pojave.values()))
    if ukupno <= 0:
        ukupno = 1.0
    udeo = {b: pojave[b] / ukupno for b in pojave}
    n_kola = int(ukupno) // BROJEVA_U_KOMBINACIJI
    return udeo, n_kola


def relativne_tezine(udeo):
    """s(b) = p(b) / uniform; dobit×rast = s*e^s."""
    brojevi = list(range(MIN_BROJ, MAX_BROJ + 1))
    n_brojeva = float(MAX_BROJ - MIN_BROJ + 1)
    uniform = 1.0 / n_brojeva
    return {b: float(udeo[b] / uniform) for b in brojevi}


def prag_balans_lambert_w(udeo):
    """2) Prag/balans: a = mean(s*e^s), prag = W_0(a); biraj 7 najbližih pragu (iznad)."""
    s = relativne_tezine(udeo)
    brojevi = list(range(MIN_BROJ, MAX_BROJ + 1))
    budzet = np.array([s[b] * np.exp(s[b]) for b in brojevi], dtype=float)
    a = float(np.mean(budzet))
    prag = float(np.real(lambertw(a, k=0)))

    # iznad praga prvo; balans = najbliži pragu (ne vrhovi)
    iznad = [b for b in brojevi if s[b] >= prag]
    ispod = [b for b in brojevi if s[b] < prag]

    def kljuc_balans(b):
        return (abs(s[b] - prag), b)

    iznad_sort = sorted(iznad, key=kljuc_balans)
    ispod_sort = sorted(ispod, key=kljuc_balans)

    izabrani = list(iznad_sort[:BROJEVA_U_KOMBINACIJI])
    if len(izabrani) < BROJEVA_U_KOMBINACIJI:
        treba = BROJEVA_U_KOMBINACIJI - len(izabrani)
        izabrani.extend(ispod_sort[:treba])

    skorovi = {b: float(s[b]) for b in brojevi}
    return skorovi, prag, a, tuple(sorted(izabrani))


def main(csv_path=None, label="LOTO", tag="loto", next_key="next_loto"):
    csv_path = Path(csv_path) if csv_path is not None else CSV_PATH
    udeo, n_kola = ucitaj_distribuciju(csv_path)
    skorovi, prag, a, nxt = prag_balans_lambert_w(udeo)
    top = list(nxt)

    print(f"Lambert_v2 — 2) prag/balans (W_0) | {label}")
    print(f"SEED={SEED} | CSV={csv_path.name} | kola={n_kola}")
    print(f"budzet a={a:.6f} | prag W(a)={prag:.6f}")
    print()
    print("broj | udeo | s=p/u | >=prag")
    for b, s in sorted(skorovi.items(), key=lambda kv: (-kv[1], kv[0])):
        mark = "da" if s >= prag else "ne"
        print(f"{b:4d} | {udeo[b]:.6f} | {s:.6f} | {mark}")
    print()
    print(f"{next_key}: {top}")
    return top


if __name__ == "__main__":
    for _csv_path, _label, _tag, _next_key in csv_jobs():
        print(f"=== {_label} ===")
        main(csv_path=_csv_path, label=_label, tag=_tag, next_key=_next_key)
        print()



"""
RUN:

=== LOTO ===
Lambert_v2 — 2) prag/balans (W_0) | LOTO
SEED=39 | CSV=loto7_4656_k59_loto_2950.csv | kola=2950
budzet a=2.726298 | prag W(a)=1.001473

broj | udeo | s=p/u | >=prag
   8 | 0.028620 | 1.116174 | da
  23 | 0.027506 | 1.072736 | da
  22 | 0.027409 | 1.068959 | da
  35 | 0.026780 | 1.044407 | da
  16 | 0.026731 | 1.042518 | da
  21 | 0.026586 | 1.036852 | da
  24 | 0.026586 | 1.036852 | da
  34 | 0.026538 | 1.034964 | da
  38 | 0.026538 | 1.034964 | da
  33 | 0.026489 | 1.033075 | da
  39 | 0.026441 | 1.031186 | da
  26 | 0.026344 | 1.027409 | da
   9 | 0.026199 | 1.021743 | da
  37 | 0.026150 | 1.019855 | da
  32 | 0.026053 | 1.016077 | da
  13 | 0.026005 | 1.014189 | da
  29 | 0.025956 | 1.012300 | da
  19 | 0.025811 | 1.006634 | da
  10 | 0.025763 | 1.004746 | da
   3 | 0.025714 | 1.002857 | da
   7 | 0.025666 | 1.000969 | ne
  25 | 0.025666 | 1.000969 | ne
  28 | 0.025569 | 0.997191 | ne
   5 | 0.025521 | 0.995303 | ne
  11 | 0.025521 | 0.995303 | ne
  15 | 0.025375 | 0.989637 | ne
  31 | 0.025327 | 0.987748 | ne
   6 | 0.025230 | 0.983971 | ne
  12 | 0.024843 | 0.968862 | ne
  14 | 0.024746 | 0.965085 | ne
  30 | 0.024552 | 0.957530 | ne
  18 | 0.024455 | 0.953753 | ne
   1 | 0.024262 | 0.946199 | ne
  17 | 0.024213 | 0.944310 | ne
   4 | 0.024116 | 0.940533 | ne
  36 | 0.023826 | 0.929201 | ne
   2 | 0.023729 | 0.925424 | ne
  20 | 0.023632 | 0.921646 | ne
  27 | 0.023535 | 0.917869 | ne

next_loto: [3, 10, 13, 19, 29, 32, 37]

=== LOTO PLUS ===
Lambert_v2 — 2) prag/balans (W_0) | LOTO PLUS
SEED=39 | CSV=loto7_4656_k59_loto_plus_1706.csv | kola=1706
budzet a=2.731227 | prag W(a)=1.002377

broj | udeo | s=p/u | >=prag
  23 | 0.028638 | 1.116898 | da
   2 | 0.028136 | 1.097304 | da
  11 | 0.028136 | 1.097304 | da
  26 | 0.027466 | 1.071177 | da
  34 | 0.027466 | 1.071177 | da
   8 | 0.027299 | 1.064646 | da
   7 | 0.027047 | 1.054848 | da
  32 | 0.027047 | 1.054848 | da
  37 | 0.027047 | 1.054848 | da
  18 | 0.026964 | 1.051583 | da
   4 | 0.026712 | 1.041785 | da
  29 | 0.026712 | 1.041785 | da
  10 | 0.026545 | 1.035254 | da
  25 | 0.026210 | 1.022191 | da
  31 | 0.026043 | 1.015659 | da
  33 | 0.025959 | 1.012393 | da
   9 | 0.025708 | 1.002596 | da
  39 | 0.025708 | 1.002596 | da
  27 | 0.025624 | 0.999330 | ne
   5 | 0.025540 | 0.996064 | ne
  12 | 0.025373 | 0.989533 | ne
  14 | 0.025373 | 0.989533 | ne
   3 | 0.025289 | 0.986267 | ne
   6 | 0.025121 | 0.979735 | ne
  28 | 0.024954 | 0.973204 | ne
  38 | 0.024954 | 0.973204 | ne
  13 | 0.024786 | 0.966672 | ne
  36 | 0.024786 | 0.966672 | ne
   1 | 0.024703 | 0.963406 | ne
  24 | 0.024619 | 0.960141 | ne
  35 | 0.024535 | 0.956875 | ne
  16 | 0.024200 | 0.943812 | ne
  20 | 0.024117 | 0.940546 | ne
  22 | 0.024117 | 0.940546 | ne
  19 | 0.023865 | 0.930749 | ne
  30 | 0.023782 | 0.927483 | ne
  15 | 0.023530 | 0.917685 | ne
  21 | 0.023447 | 0.914420 | ne
  17 | 0.022442 | 0.875230 | ne

next_loto_plus: [4, 9, 10, 25, 31, 33, 39]
"""



"""
BackTest:

Backtest Lambert_v2 prag/balans W_0 (n−500):

Loto (2450 → actual 2451)

pred: [5, 11, 13, 28, 32, 33, 37]
actual: [1, 6, 7, 14, 29, 33, 34]
HIT: False
· 1/7 (33)


Loto Plus (1206 → actual 1207)

pred: [5, 6, 8, 12, 32, 33, 38]
actual: [7, 21, 22, 25, 29, 31, 38]
HIT: False
· 1/7 (38)


Backtest Lambert_v2 prag/balans W_0 (n−1000):

Loto (1950 → actual 1951)

pred: [3, 12, 13, 22, 32, 37, 39]
actual: [8, 14, 16, 22, 27, 29, 37]
HIT: False
· 2/7 (22, 37)


Loto Plus (706 → actual 707)

pred: [5, 7, 10, 12, 25, 29, 34]
actual: [7, 12, 16, 25, 26, 34, 37]
HIT: False
· 4/7 (7, 12, 25, 34)


Backtest Lambert_v2 prag/balans W_0 (n−1500):

Loto (1450 → actual 1451)

pred: [7, 9, 11, 12, 17, 31, 39]
actual: [15, 17, 24, 26, 33, 36, 39]
HIT: False
· 2/7 (17, 39)


Loto Plus (206 → actual 207)

pred: [5, 19, 20, 22, 23, 27, 29]
actual: [5, 9, 16, 18, 21, 31, 35]
HIT: False
· 1/7 (5)
"""



"""
ANALIZA — Lambert_v2.py:

1. Ulaz — dva CSV-a odvojeno: Loto (2950) i Plus (1706), bez miksa.

2. Empirijska distribucija — udeo[b] = p(b) nad {1..39}, suma = 1.
   Nikad sirova frekvencija kao skor.

3. Prag / balans — s = p/uniform; budžet a = mean(s·e^s);
   prag = W_0(a). Ulaze brojevi sa s ≥ prag; bira se 7 najbližih pragu
   (balans oko praga, ne vrhovi kao u v1).

4. next — ta sedmica, sortirano. Izlaz: next_loto i next_loto_plus.
   Razlikuje se od v1 (≥1 broj).

5. Backtest (pred n−k → actual n−k+1), k=500,1000,1500:
   Loto: 1/7, 2/7, 2/7
   Plus: 1/7, 4/7, 1/7
   Pred različiti kroz prozore. Najbolji: Plus n−1000 (4/7).
"""



"""
Beleske:

distribucija p → s = p/uniform
budžet a = mean(s·e^s) → prag = W_0(a)
ulaze ≥ prag; bira se 7 najbližih pragu (balans, ne vrhovi)
"""
