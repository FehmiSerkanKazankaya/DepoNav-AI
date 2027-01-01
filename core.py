"""Ortak fonksiyonlar: veri okuma, koridor mesafesi, rota ve özellikler."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from warehouse_core import access_y, distance_matrix, solve_exact_tsp

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'

def read(name, sep=';'):
    d = pd.read_csv(DATA / name, sep=sep, encoding='utf-8-sig')
    d.columns = d.columns.str.strip()
    if 'Size (US)' in d:  # sipariş dosyasında ondalık virgül kaybolmuş: 85 -> 8.5, 105 -> 10.5
        d['Size (US)'] = d['Size (US)'].where(~d['Size (US)'].isin(range(35, 126, 10)), d['Size (US)'] / 10)
    return d

def clean(s):
    return s.astype(str).str.strip().str.upper()

def geometry():
    g = json.loads((DATA / 'tsp_geometri_varsayimlari.json').read_text(encoding='utf-8'))
    return np.array(g['spines'], float), np.array(g['aisles'], float), np.array(g['IO'], float)

def route(points):
    """points: [(x,y)] raflar. En yakın komşu + 2-opt ile kapalı tur ve uzunluğu."""
    spines, aisles, io = geometry()
    p = np.array([io] + [(x, aisles[np.abs(aisles - y).argmin()]) for x, y in points], float)
    x, y = p[:, 0], p[:, 1]
    via = np.min([np.abs(x[:, None] - s) + np.abs(x[None, :] - s) for s in spines], axis=0)
    dy = np.abs(y[:, None] - y[None, :])
    D = np.where(np.isclose(dy, 0), np.abs(x[:, None] - x[None, :]), via + dy).tolist()
    left, tour = set(range(1, len(p))), [0]
    while left:
        nxt = min(left, key=lambda j: D[tour[-1]][j]); tour.append(nxt); left.remove(nxt)
    tour.append(0)
    better = True
    while better:
        better = False
        for i in range(1, len(tour) - 2):
            for j in range(i + 1, len(tour) - 1):
                a, b, c, d = tour[i-1], tour[i], tour[j], tour[j+1]
                if D[a][c] + D[b][d] < D[a][b] + D[c][d] - 1e-9:
                    tour[i:j+1] = tour[i:j+1][::-1]; better = True
    return tour, p, sum(D[a][b] for a, b in zip(tour, tour[1:]))

ORDER_F = ['lines', 'units', 'refs', 'ref_size', 'max_qty']
HIST_F = ['known_share', 'est_locs', 'x_mean', 'x_std', 'y_min', 'y_max', 'y_std', 'aisle_count', 'est_route']
SIZE_F = ['sz_known', 'sz_route', 'sz_stops', 'sz_far', 'sz_meandist', 'sz_xmin', 'sz_xmax', 'sz_ymin', 'sz_ymax', 'sz_aisles']
HIST_F = HIST_F + SIZE_F

def order_features(g):
    return dict(lines=len(g), units=g.units.sum(), refs=g.Reference.nunique(),
                ref_size=(g.Reference + '|' + g.size_).nunique(), max_qty=g.units.max())

def ref_features(refs, lookup):
    """lookup: referans -> GEÇMİŞTE en sık toplandığı (x,y)."""
    u = set(refs); pts = [lookup[r] for r in u if r in lookup]
    uniq = sorted(set(pts))
    if not pts:
        return dict.fromkeys(HIST_F, np.nan) | {'known_share': 0.0}
    a = np.array(pts)
    return dict(known_share=len(pts)/len(u), est_locs=len(uniq), x_mean=a[:, 0].mean(), x_std=a[:, 0].std(),
                y_min=a[:, 1].min(), y_max=a[:, 1].max(), y_std=a[:, 1].std(),
                aisle_count=len(set(a[:, 1])), est_route=route(uniq)[2])

def exact(points):
    """Projedeki Exact TSP (warehouse_core). points: benzersiz [(x,y)] raflar."""
    spines, aisles, io = geometry()
    p = [tuple(io)] + [(x, access_y(y, aisles)) for x, y in points]
    r = solve_exact_tsp(distance_matrix(p, spines, 10), 10, 20.0, prefer_cp_sat=False)
    return r['distance'], r['status']

def size_features(keys, lookup):
    """Ürün+beden için GEÇMİŞTE en son toplanan konum (yoksa ürünün son konumu)."""
    ks = set(keys)
    pts = [lookup.get('L:' + k) or lookup.get('L:' + k.split('|')[0]) for k in ks]
    u = sorted({tuple(q) for q in pts if q})
    out = dict.fromkeys(SIZE_F, np.nan) | {'sz_known': float(np.mean(['L:' + k in lookup for k in ks]))}
    if not u:
        return out
    a = np.array(u); far = np.abs(a - geometry()[2]).sum(1)
    return out | dict(sz_route=route(u)[2], sz_stops=len(u), sz_far=far.max(), sz_meandist=far.mean(),
                      sz_xmin=a[:, 0].min(), sz_xmax=a[:, 0].max(), sz_ymin=a[:, 1].min(), sz_ymax=a[:, 1].max(),
                      sz_aisles=len(set(a[:, 1])))

def history_features(g, lookup):
    """g: Reference ve size_ sütunlu sipariş satırları."""
    return ref_features(g.Reference, lookup) | size_features(g.Reference.fillna('?') + '|' + g.size_.fillna('nan'), lookup)

def base_route(x):
    """Geçmiş konumlardan hesaplanan rota (modelin başlangıç değeri)."""
    return x['sz_route'].fillna(x['est_route']).fillna(2600.0).to_numpy(float)
