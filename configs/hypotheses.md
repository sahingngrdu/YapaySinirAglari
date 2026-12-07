# Önceden belirlenmiş deney hipotezleri

Bu hipotezler dış kat sonuçları görülmeden kayda alınmıştır. Adaylar ve arama alanı `manual_candidates.json` ile `random_search_candidates.json` dosyalarında sabittir.

1. **Ölçekleme:** M1 ve M4 arasındaki tek fark StandardScaler / MinMaxScaler seçimidir. Sayısal değişkenlerin farklı aralıkları ve uzun kuyrukları nedeniyle MinMaxScaler'ın iç CV AP'si değişebilir.
2. **Mimari:** M1 ve M5 arasındaki tek fark gizli katman düzenidir. (64, 32) yapısı daha karmaşık örüntüleri yakalayabilir; daha çok parametre erken durdurma izleme kaybında bozulma yaratabilir.
3. **Optimizer:** M1-M3 optimizer'ı karşılaştırır. Aynı 0,001 başlangıç öğrenme oranında SGD + momentum'un Adam/AdamW'den yavaş yakınsaması beklenebilir; rastgele aramada SGD'nin öğrenme oranı log ölçekte 0,001-0,1 aralığından örneklenir.
4. **Kırpma:** R1-R6 içindeki eğitim katında öğrenilmiş 1./99. yüzdelik kırpma, aşırı uç etkisini azaltabilir. Kayıtları silmez; `pdays=999` için ayrı bir anlama sahip özel değer olduğu raporda korunur.

Birincil metrik average precision'dır. Her seçim yalnızca ilgili iç CV doğrulama katlarındaki AP ile yapılır. Hipotezler dış/test sonuçları kullanılarak değiştirilmez.
