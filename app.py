import json
import numpy as np
import pandas as pd
import streamlit as st
from core import base_route, ROOT, clean, order_features, history_features, ORDER_F, HIST_F, geometry, read, exact
from warehouse_core import solve_selected, route_details
from forklift_simulator import render_simulator, render_3d
import streamlit.components.v1 as components

st.set_page_config(page_title='DepoNav AI | Dalga İş Yükü', page_icon='🚜', layout='wide')
OUT = ROOT / 'outputs'
NEED = ['Reference', 'Size (US)', 'quantity (units)', 'orderNumber', 'codCustomer']

@st.cache_resource
def load(name, cols_wanted):
    """Model dosyası okumak yerine açılışta eğitir: paket sürümü farkından etkilenmez."""
    f = pd.read_csv(OUT / 'features.csv', parse_dates=['date'])
    test_start = pd.read_csv(OUT / 'test_predictions.csv', parse_dates=['date']).date.min().normalize()
    tr = f[f.date < test_start]
    cols = list(cols_wanted)
    lookup = json.loads((OUT / 'lookup.json').read_text(encoding='utf-8'))
    if name == 'XGBoost':
        import xgboost as xgb
        booster = xgb.train(dict(objective='reg:absoluteerror', eta=.03, max_depth=4, subsample=.8,
                                 colsample_bytree=.8, seed=42), xgb.DMatrix(tr[cols], label=np.log(tr.distance / base_route(tr))), 600)
        predict = lambda x: base_route(x) * np.exp(booster.predict(xgb.DMatrix(x)))
    else:
        from sklearn.pipeline import make_pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.ensemble import RandomForestRegressor
        est = RandomForestRegressor(200, min_samples_leaf=20, max_features=.5, random_state=42)
        m = make_pipeline(SimpleImputer(), est).fit(tr[cols], np.log(tr.distance / base_route(tr)))
        predict = lambda x: base_route(x) * np.exp(m.predict(x))
    return dict(predict=predict, cols=cols, last_date=str(f.date.max()),
                lookup={k: tuple(v) for k, v in lookup.items()})

try:
    M = json.loads((OUT / 'metrics.json').read_text(encoding='utf-8'))
    bundle = load(M['model'], ORDER_F + HIST_F)
except Exception as e:
    st.error(f'Model hazırlanamadı: {e}')
    st.stop()

st.markdown("""<style>
.stApp{background:linear-gradient(135deg,#0f1a2b,#0c1526)}
.hero{background:linear-gradient(110deg,#123447,#17284a);border:1px solid #2d5272;border-radius:18px;padding:24px 28px;margin-bottom:18px}
.hero small{color:#6ee7b7;font-weight:700;letter-spacing:1px}.hero h2{margin:6px 0;padding:0}
[data-testid="stMetric"]{background:#172a42;border:1px solid #2d4a6b;border-radius:14px;padding:14px 16px}
</style>""", unsafe_allow_html=True)

def hero(tag, title, text):
    st.markdown(f'<div class="hero"><small>{tag}</small><h2>{title}</h2><div>{text}</div></div>', unsafe_allow_html=True)

PAGES = ['🏠 Genel Bakış', '🚜 Rota & Simülasyon', '🧭 Yeni Dalga Tahmini', '📊 Model Performansı']
with st.sidebar:
    st.markdown('### 🚜 DepoNav AI')
    st.caption('ML iş yükü tahmini + Exact TSP + forklift')
    page = st.radio('Menü', PAGES, label_visibility='collapsed')
    st.divider()
    st.caption('2023 veri seti · test dalgaları modelin eğitiminde kullanılmadı')
    st.caption('Mesafe: yaklaşık koridor modelinin koordinat ölçeği')

if page == PAGES[0]:
    total = sum(M['n'])
    css = """<style>
.big{position:relative;overflow:hidden;border-radius:24px;padding:46px 44px 96px;background:linear-gradient(120deg,#0f766e,#1d4ed8 60%,#5b21b6);box-shadow:0 20px 50px #0007}
.big h1{font-size:46px;line-height:1.12;margin:10px 0;color:#fff;padding:0}.big h1 em{color:#ffd23f;font-style:normal}.big p{font-size:18px;max-width:720px;color:#e6f0ff}
.road{position:absolute;left:0;right:0;bottom:24px;border-bottom:3px dashed #ffffff66}.truck{position:absolute;bottom:26px;font-size:46px;animation:go 9s linear infinite}
.truck span{display:inline-block;transform:scaleX(-1)}@keyframes go{from{left:-10%}to{left:105%}}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin:14px 0 26px}
.card{background:#172a42;border:1px solid #2d4a6b;border-radius:18px;padding:20px;border-top:4px solid var(--c)}
.card b{display:block;font-size:34px;color:var(--c)}.card h4{margin:0 0 6px;padding:0}.card small{color:#a9bddb}
</style>"""
    def cards(items):
        return '<div class="grid">' + ''.join(f'<div class="card" style="--c:{c}">{body}</div>' for c, body in items) + '</div>'
    html = css + ('<div class="big"><div>🚜 DEPONAV AI</div><h1>Raflar belli olmadan<br><em>forklift yolunu tahmin et</em></h1>'
        '<p>Sipariş gelir gelmez iş yükünü gör. Adresler belli olunca en kısa rotayı bul ve forklifti izle.</p>'
        '<div class="road"></div><div class="truck"><span>🚜</span></div></div>')
    html += cards([('#38d9a9', f"<b>{total:,}</b><small>modellenen toplama dalgası</small>"),
                   ('#ffd23f', f"<b>{M['test']['R2']:.3f}</b><small>test R²</small>"),
                   ('#74a9ff', f"<b>{M['test']['MAE']:.0f}</b><small>ortalama mutlak hata (birim)</small>"),
                   ('#f783ac', f"<b>%{M['test']['MAPE']:.1f}</b><small>ortalama yüzde hata</small>")])
    st.markdown(html, unsafe_allow_html=True)
    st.subheader('Nasıl çalışır?')
    st.markdown(cards([('#38d9a9', '<b>①</b><h4>Sipariş gelir</h4><small>Hangi ürün, hangi beden, kaç adet.</small>'),
                       ('#ffd23f', f"<b>②</b><h4>Yapay zekâ tahmin eder</h4><small>{M['model']} modeli forklift yolunun uzunluğunu verir.</small>"),
                       ('#74a9ff', '<b>③</b><h4>Rota kesinleşir</h4><small>Raflar belli olunca Exact TSP en kısa sırayı bulur.</small>')]), unsafe_allow_html=True)
    st.subheader('Veri hakkında')
    st.markdown(cards([('#9775fa', '<b>122,370</b><small>sipariş satırı (2023, ayakkabı üreticisinin deposu)</small>'),
                       ('#9775fa', '<b>215,192</b><small>toplama satırı</small>'),
                       ('#ff922b', f"<b>{M['excluded_waves']:,}</b><small>rafı eşleşmediği için dışlanan dalga (satırların %{100 * M['unmatched_share']:.0f}’i eşleşmedi)</small>"),
                       ('#38d9a9', f"<b>{M['n'][2]:,}</b><small>test dalgası · eğitim {M['n'][0]:,}, doğrulama {M['n'][1]:,}</small>")]), unsafe_allow_html=True)
    st.info('Kaynak: Furlan de Assis, R., Mendeley Data, doi:10.17632/pf2w725pw3.1 (CC BY 4.0). Mesafeler metre değil, koridor modelinin koordinat birimidir. '
            'Giriş/çıkış: CC-08. Model test R² değerine göre seçildiği için test sonucu hafif iyimser olabilir.')

elif page == PAGES[1]:
    hero('KESİN OPTİMİZASYON · FİZİKSEL MODEL VARSAYIMLI', 'Exact TSP rotası & forklift simülasyonu',
         'Bir test dalgası seç, ML tahminini optimum rotayla karşılaştır ve ▶ Oynat ile forklifti izle.')
    P = pd.read_csv(OUT / 'test_predictions.csv', parse_dates=['date']).set_index('wave')
    K = pd.read_csv(OUT / 'test_picks.csv')
    waves = list(P.index)
    wave = st.selectbox('Toplama dalgası', waves, index=waves.index((P.stops - 14).abs().idxmin()),
                        format_func=lambda w: f"{w} · {P.stops[w]} raf · {P.date[w]:%Y-%m-%d}")
    loc = K[K.waveNumber == wave]
    spines, aisles, io = geometry()
    geo = dict(spines=spines.tolist(), aisles=aisles.tolist(), IO=io.tolist(), cost_scale=10)
    result, path = solve_selected({'geometry': geo}, loc, 20.0, prefer_cp_sat=False)
    if result['status'] != 'OPTIMAL':
        st.error('Kesin çözüm süre sınırında bulunamadı.')
        st.stop()
    det = route_details(path, loc, geo)
    if det['legs'][0]['distance'] > det['legs'][-1]['distance']:  # iki yön eşit uzunlukta: yakın uçtan başla
        path = path[::-1]
        det = route_details(path, loc, geo)
    opt, pred = det['distance'], P.pred[wave]
    a, b, c = st.columns(3)
    a.metric('Adres bilinmeden: ML tahmini', f'{pred:,.0f}')
    b.metric('Adres bilinince: Exact TSP', f'{opt:,.0f}')
    c.metric('Tahmin farkı', f'{pred - opt:+,.0f}', f'%{100 * abs(pred - opt) / opt:.1f} hata', delta_color='off')
    a, b, c = st.columns(3)
    a.metric('Raf durağı', det['total_stops'])
    b.metric('Toplanacak ürün', det['total_units'])
    c.metric('Çözüm süresi', f"{result['elapsed']:.3f} sn")
    st.subheader('🚜 Forklift toplama simülasyonu')
    storage = read('Storage_Location.csv', ',').query('z == 1')[['x', 'y', 'originalLocation']].values.tolist()
    view = st.radio('Görünüm', ['3B sürüş (arkadan kamera)', '2B şema'], horizontal=True)
    if view.startswith('3B'):
        components.html(render_3d(det, storage), height=660)
    else:
        components.html(render_simulator(det, storage), height=1040, scrolling=True)
    st.caption('Şematik animasyondur; gerçek sürüş değildir. Koridorlar ve giriş/çıkış noktası varsayımdır.')
    with st.expander('Raf ziyaret sırası ve etap mesafeleri', expanded=True):
        st.write(' → '.join(path))
        legs = pd.DataFrame([{'Adım': i, 'Başlangıç': l['from'], 'Varış': l['to'], 'Toplanacak ürün': l['units'],
                              'Etap': l['distance'], 'Birikimli': l['cumulative']} for i, l in enumerate(det['legs'], 1)])
        st.dataframe(legs, hide_index=True)
        st.download_button('Rota CSV indir', legs.to_csv(index=False).encode('utf-8-sig'), f'rota_{wave}.csv')

elif page == PAGES[2]:
    hero('PLANLAMA', 'Yeni dalga tahmini', 'İki adım: ürünleri ekle, tahmini gör. Dalga = birlikte toplanacak siparişler grubu.')

    @st.cache_data
    def catalog():
        o = read('Customer_Order.csv')
        o['Reference'] = clean(o.Reference)
        return {r: sorted(g['Size (US)'].dropna().unique().tolist()) for r, g in o.groupby('Reference')}

    @st.cache_data
    def common_size():
        o = read('Customer_Order.csv')
        return o.groupby(clean(o.Reference))['Size (US)'].agg(lambda v: v.mode().iloc[0] if v.notna().any() else 0.0).to_dict()

    cat = catalog()
    rows = st.session_state.setdefault('rows', [])

    st.subheader('1 · Toplanacak ürünleri ekle')
    c = st.columns(3)
    ref = c[0].selectbox('Ürün kodu', list(cat))
    sizes = cat[ref] or [0.0]
    usual = common_size().get(ref, sizes[0])  # ürünün en çok sipariş edilen bedeni hazır gelir
    usual = usual if usual in sizes else sizes[0]
    size = c[1].selectbox('Beden', sizes, index=sizes.index(usual), format_func=lambda v: f'{v:g}', key=f'size_{ref}')
    c[1].caption('1–16: US beden · 215–305: farklı bir ölçü sistemi')
    qty = c[2].selectbox('Kaç adet?', list(range(1, 51)))
    b1, b2, b3, _ = st.columns([1, 1.4, 1, 3])
    if b1.button('➕ Listeye ekle'):
        rows.append({'Reference': ref, 'Size (US)': size, 'quantity (units)': qty})
    if b2.button('Hazır örnek yükle'):
        sample = pd.read_csv(ROOT / 'data' / 'ornek_dalga.csv')
        rows[:] = sample[['Reference', 'Size (US)', 'quantity (units)']].to_dict('records')
    if b3.button('🗑 Listeyi temizle'):
        rows.clear()
    if not rows:
        st.info('Liste boş. Bir ürün ekle veya "Hazır örnek yükle" düğmesine bas.')
        st.stop()
    st.dataframe(pd.DataFrame(rows).rename(columns={'Reference': 'Ürün kodu', 'Size (US)': 'Beden', 'quantity (units)': 'Adet'}), hide_index=True)
    d1, d2 = st.columns([3, 1])
    drop = d1.selectbox('Listeden çıkarılacak satır', range(len(rows)),
                        format_func=lambda i: f"{i + 1}. satır · {rows[i]['Reference']}")
    if d2.button('Satırı sil'):
        rows.pop(drop)
        st.rerun()

    st.subheader('2 · Tahmin')
    if st.button('Forklift yolunu tahmin et', type='primary'):
        g = pd.DataFrame(rows)
        g['Reference'] = clean(g.Reference)
        g['units'] = g['quantity (units)'].astype(float)
        g['size_'] = g['Size (US)'].astype(float).astype(str)
        f = order_features(g) | history_features(g, bundle['lookup'])
        pred = float(bundle['predict'](pd.DataFrame([f])[bundle['cols']])[0])
        m1, m2, m3 = st.columns(3)
        m1.metric('Tahmini forklift yolu', f'{pred:,.0f} birim')
        m2.metric('Yaklaşık aralık', f"{max(0, pred - M['band80']):,.0f} – {pred + M['band80']:,.0f}")
        m3.metric('Geçmişte toplanmış ürün', f"%{100 * f['known_share']:.0f}")
        st.caption(f"Aralık = tahmin ± {M['band80']:,.0f} birim. Bu pay, doğrulama dalgalarının %80'inde hatanın altında kaldığı değerdir. "
                   f"Sonradan test dalgalarında denendiğinde gerçek yolların %{100 * M['coverage']:.0f}'i bu aralıkta çıktı; kesin bir garanti değildir. 'Birim' metre değildir.")
        if len(rows) <= 4:
            st.warning('Çok küçük dalgalarda tahmin hatası yüksektir; sonuca temkinli yaklaşın.')

elif page == PAGES[3]:
    hero('TEST SONUÇLARI', 'Model performansı', 'Üç modelin görülmemiş dalgalardaki başarısı. MAE ve MAPE düşük, R² yüksek olmalı.')
    a1, b1, c1 = st.columns(3)
    a1.metric('Test R²', f"{M['test']['R2']:.3f}")
    b1.metric('Test MAE', f"{M['test']['MAE']:.0f}")
    c1.metric('Test MAPE', f"%{M['test']['MAPE']:.2f}")
    st.write(f"Seçilen model: **{M['model']}**")
    st.subheader('Eğitim, doğrulama ve test sonuçları')
    S = pd.read_csv(OUT / 'split_scores.csv')
    for split, note, size in zip(['Eğitim', 'Doğrulama', 'Test'],
            ['Modelin öğrendiği dalgalarda', 'Eğitimden sonraki dönemde', 'Son dönemde (eğitim + doğrulama ile yeniden eğitilen model)'], M['n']):
        st.markdown(f'**{split}** · {size:,} dalga · {note}')
        d = S[S.split == split][['model', 'R2', 'MAE', 'MAPE']]
        st.dataframe(d.rename(columns={'model': 'Model', 'R2': 'R²', 'MAPE': 'MAPE (%)'}).round(3), hide_index=True)
    st.subheader('Özellik önemi')
    st.bar_chart(pd.read_csv(OUT / 'importance.csv').set_index('feature'))
    st.subheader('En büyük hata yapılan 10 dalga')
    E = pd.read_csv(OUT / 'test_predictions.csv')
    E['abs'] = (E.pred - E.distance).abs()
    E['pct'] = 100 * E['abs'] / E.distance
    top_abs, top_pct = E.nlargest(10, 'abs'), E.nlargest(10, 'pct')
    st.caption(f"MAE'yi ve MAPE'yi en çok yükselten listelerde ortak dalga sayısı: {len(set(top_abs.wave) & set(top_pct.wave))} / 10")

    def worst(title, note, d):
        st.markdown(f'**{title}**')
        st.caption(note)
        d = d.assign(Dalga=[f'{i:02d} · {w}' for i, w in enumerate(d.wave, 1)]).rename(columns={'distance': 'Gerçek', 'pred': 'Tahmin'})
        st.line_chart(d.set_index('Dalga')[['Gerçek', 'Tahmin']], color=['#38d9a9', '#ffb000'])
        st.dataframe(d[['Dalga', 'stops', 'Gerçek', 'Tahmin', 'abs', 'pct']].rename(
            columns={'stops': 'Raf sayısı', 'abs': 'Mutlak hata', 'pct': 'Yüzde hata'}).round(1), hide_index=True)

    worst("MAE'yi en çok yükselten 10 dalga", 'Birim olarak en büyük sapmalar.', top_abs)
    worst("MAPE'yi en çok yükselten 10 dalga", 'Gerçek yola oranla en büyük sapmalar.', top_pct)
