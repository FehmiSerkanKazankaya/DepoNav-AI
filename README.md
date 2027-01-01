# Dalga İş Yükü Tahmini
Python 3.12+ gerekir.

    pip install -r requirements.txt
    python train.py          # isteğe bağlı: modeli yeniden üretir
    streamlit run app.py

- Dalga_Is_Yuku.ipynb: adım adım analiz (çıktılarıyla)
- core.py: rota hesabı ve özellikler; train.py: eğitim; app.py: arayüz

## Varsayımlar ve sınırlar
- I/O noktası CC-08 (401, 630); ayarlar data/tsp_geometri_varsayimlari.json dosyasından okunur.
- Koridorlar x=56, 401, 696; raflar en yakın destek noktası y değerine bağlandı.
- Hedef gerçek sürüş ölçümü değil, warehouse_core.py içindeki Exact TSP (SciPy MILP) ile hesaplanan rotadır. Yalnız bir özellik (est_route) yaklaşık 2-opt kullanır.
- z yüksekliği, dönüş yönü ve trafik yok sayıldı.
- Raf koordinatı bulunamayan adres içeren dalgalar eğitim ve testten çıkarıldı; sonuçlar onları temsil etmeyebilir.
- "Geçmiş" özellikleri, ürünün önceki günlerde en sık toplandığı konumdan gelir. Yerleşim düzeni değişirse model yeniden eğitilmelidir.

## Karşılaştırma
Uygulamanın ilk sekmesi test dalgalarında ML tahminini (adres yok) Exact TSP ile (adres var) karşılaştırır ve forklifti canlandırır.

Veri: Furlan de Assis, R. (2024), Mendeley Data, https://doi.org/10.17632/pf2w725pw3.1, CC BY 4.0.

## Uygulama linki

https://deponav-ai-project.streamlit.app/
