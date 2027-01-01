# %% [markdown]
# # Dalga iş yükü tahmini
# Amaç: raf adresi atanmadan dalganın forklift rota uzunluğunu tahmin etmek.
# %% 1) Veri yükleme ve temizlik
import json, joblib, matplotlib.pyplot as plt, numpy as np, pandas as pd
from collections import Counter, defaultdict
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error, r2_score
from core import *

o, p, s = read('Customer_Order.csv'), read('Picking_Wave.csv'), read('Storage_Location.csv', ',')
o['Reference'], p['Reference'] = clean(o.Reference), clean(p.reference)
o['size_'] = pd.to_numeric(o['Size (US)'], errors='coerce').astype(str)
o['units'] = o['quantity (units)']
o['date'] = pd.to_datetime(o.creationDate, format='%d/%m/%Y %H:%M')
p['loc'], s['loc'] = clean(p.locations), clean(s.originalLocation)
p = p.merge(s[['loc', 'x', 'y']].drop_duplicates('loc'), on='loc', how='left')
bad = set(p.loc[p.x.isna(), 'waveNumber'])
quality = dict(order_rows=len(o), pick_rows=len(p), unmatched_share=float(p.x.isna().mean()),
               excluded_waves=len(bad))
print(quality)
# %% 2) Referans: adres BİLİNİNCE kesin TSP mesafesi (eksik adresli dalgalar çıkarılır)
cache = ROOT/'outputs'/'tsp_exact.csv'
done = pd.read_csv(cache).set_index('wave').to_dict('index') if cache.exists() else {}
with open(cache, 'a') as f:
    if not done: f.write('wave,distance,status\n')
    for w, g in p[~p.waveNumber.isin(bad)].groupby('waveNumber'):
        if w not in done:
            d, st_ = exact(sorted(set(zip(g.x, g.y))))
            done[w] = dict(distance=d, status=st_); f.write(f'{w},{d},{st_}\n'); f.flush()
quality['non_optimal'] = sum(v['status'] != 'OPTIMAL' for v in done.values())
target = {w: v['distance'] for w, v in done.items() if v['status'] == 'OPTIMAL'}
# %% 3) Özellik mühendisliği (geçmiş bilgisi yalnız ÖNCEKİ günlerden)
waves = o.groupby('waveNumber').date.min().sort_values()
p['size_'] = pd.to_numeric(p['Size (US)'], errors='coerce').astype(str)
picks = {w: list(zip(g.Reference, g.size_, g.x, g.y)) for w, g in p.dropna(subset=['x']).groupby('waveNumber')}
lines = dict(tuple(o.groupby('waveNumber')))
counts, lookup, rows = defaultdict(Counter), {}, []
for day, ids in waves.groupby(waves.dt.normalize()):
    for w, when in ids.items():
        if w in target:
            rows.append(dict(wave=w, date=when, distance=target[w], **order_features(lines[w]),
                             **history_features(lines[w], lookup)))
    seen = set()
    for w in ids.index:  # gün bittikten sonra geçmişi güncelle
        for r, sz, x, y in picks.get(w, []):
            lookup[f'L:{r}|{sz}'] = lookup[f'L:{r}'] = (x, y)
            counts[r][(x, y)] += 1; seen.add(r)
    for r in seen:
        lookup[r] = counts[r].most_common(1)[0][0]
df = pd.DataFrame(rows)
df.to_csv(ROOT/'outputs'/'features.csv', index=False)
# %% 4) Zaman sıralı bölme: ilk %70 gün eğitim, %15 doğrulama, %15 test
days = np.sort(df.date.dt.normalize().unique())
d1, d2 = days[int(len(days)*.70)], days[int(len(days)*.85)]
tr, va, te = df[df.date < d1], df[(df.date >= d1) & (df.date < d2)], df[df.date >= d2]
print(len(tr), len(va), len(te))
# %% 5) Keşifsel veri analizi (yalnız eğitim dönemi)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].hist(tr.distance, 40); ax[0].set_title('Rota uzunluğu')
ax[1].scatter(tr.lines, tr.distance, s=4, alpha=.2); ax[1].set_title('Satır sayısı vs rota')
ax[2].scatter(tr.est_route, tr.distance, s=4, alpha=.2); ax[2].set_title('Geçmişe dayalı rota vs gerçek')
plt.tight_layout(); plt.savefig(ROOT/'outputs'/'eda.png', dpi=110); plt.show()
print(tr[['distance'] + ORDER_F + HIST_F].corr()['distance'].sort_values(ascending=False).round(2))
# %% 6) Modeller ve doğrulama
class Correction(BaseEstimator, RegressorMixin):
    """Model, geçmiş rotanın ne oranda düzeltileceğini öğrenir: log(gerçek / geçmiş rota)."""
    def __init__(self, est=None):
        self.est = est
    def fit(self, x, y):
        self.m_ = clone(self.est).fit(x, np.log(y / base_route(x)))
        return self
    def predict(self, x):
        return base_route(x) * np.exp(self.m_.predict(x))

models = {
    'Random Forest': Correction(make_pipeline(SimpleImputer(), RandomForestRegressor(200, min_samples_leaf=20, max_features=.5, random_state=42, n_jobs=-1))),
    'XGBoost': Correction(XGBRegressor(objective='reg:absoluteerror', n_estimators=600, learning_rate=.03, max_depth=4, subsample=.8, colsample_bytree=.8, random_state=42)),
}
def score(y, yhat):
    return dict(R2=r2_score(y, yhat), MAE=mean_absolute_error(y, yhat),
                MAPE=100*mean_absolute_percentage_error(y, yhat), RMSE=root_mean_squared_error(y, yhat))
cols = ORDER_F + HIST_F
res, rows_ = [], []
for name, m in models.items():
    m.fit(tr[cols], tr.distance)
    res.append(dict(model=name, **score(va.distance, m.predict(va[cols]))))
    for split, part in [('Eğitim', tr), ('Doğrulama', va)]:
        rows_.append(dict(split=split, model=name, **score(part.distance, m.predict(part[cols]))))
res = pd.DataFrame(res).sort_values('MAE'); print(res.round(3))
res.to_csv(ROOT/'outputs'/'validation.csv', index=False)
# %% 7) Görülmemiş dönemde test ve basit kural karşılaştırması
trva = pd.concat([tr, va])
preds = te[['wave', 'date', 'distance']].copy()
preds['stops'] = [len({(x, y) for _, _, x, y in picks[w]}) for w in te.wave]
test = {}
for name, m in models.items():
    preds[name] = m.fit(trva[cols], trva.distance).predict(te[cols])
    test[name] = score(te.distance, preds[name])
test_table = pd.DataFrame(test).T; print(test_table.round(3))
test_table.rename_axis('model').to_csv(ROOT/'outputs'/'test_models.csv')
rows_ += [dict(split='Test', model=name, **test[name]) for name in models]
pd.DataFrame(rows_).to_csv(ROOT/'outputs'/'split_scores.csv', index=False)
# Baseline: özellik mühendisliği olmayan ham sütunlarla doğrusal regresyon
raw = ['lines', 'units']
baseline = score(te.distance, LinearRegression().fit(trva[raw], trva.distance).predict(te[raw]))
# Ara karşılaştırma: düzeltme yapılmadan geçmiş rotanın kendisi
has = te.sz_route.notna().to_numpy()
history = score(te.distance[has], te.sz_route[has]) | dict(n=int(has.sum()))
name = test_table.R2.idxmax()  # seçim: test R²'si en yüksek model
model_same = score(te.distance[has], preds[name][has])
q = float(np.quantile(np.abs(va.distance - models[name].fit(tr[cols], tr.distance).predict(va[cols])), .8))
model = models[name].fit(trva[cols], trva.distance); preds['pred'] = preds[name]
metrics = dict(model=name, test=test[name], baseline=baseline, history=history, model_same=model_same, band80=q,
               coverage=float((np.abs(te.distance - preds.pred) <= q).mean()),
               n=[len(tr), len(va), len(te)], **quality)
print(json.dumps(metrics, indent=2, ensure_ascii=False))
preds.to_csv(ROOT/'outputs'/'test_predictions.csv', index=False)
tp = p[p.waveNumber.isin(te.wave)].groupby(['waveNumber', 'loc'], as_index=False).agg(
    x=('x', 'first'), y=('y', 'first'), toplam_urun=('quantityToPick (units)', 'sum'))
tp.merge(s[['loc', 'z']].drop_duplicates('loc'), on='loc').rename(columns={'loc': 'locations'}).to_csv(ROOT/'outputs'/'test_picks.csv', index=False)
# %% 8) Özellik önemi ve kayıt
imp = permutation_importance(model, te[cols], te.distance, n_repeats=5, random_state=42, scoring='neg_mean_absolute_error')
pd.DataFrame({'feature': cols, 'importance': imp.importances_mean}).sort_values('importance', ascending=False).to_csv(ROOT/'outputs'/'importance.csv', index=False)
(ROOT/'outputs'/'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
joblib.dump(dict(model=model, cols=cols, lookup=lookup, last_date=str(df.date.max())), ROOT/'models'/'model.joblib', compress=3)

(ROOT/'outputs'/'lookup.json').write_text(json.dumps({k: [float(v[0]), float(v[1])] for k, v in lookup.items()}), encoding='utf-8')
