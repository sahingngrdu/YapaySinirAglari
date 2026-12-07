# Bank Marketing ile MLP Sınıflandırması

UCI Bank Marketing veri kümesinin yalnızca `bank-additional.csv` örneğini kullanan, PyTorch ile ikili MLP sınıflandırma ve nested cross-validation çalışmasıdır. Proje; keşifsel analiz, kat içi ön işleme, altı önceden tanımlı manuel ve altı tekrarlanabilir rastgele aday, bağımsız test kilidi, hata analizi ve Türkçe teknik rapor üretir.

## Önemli deney kararları

- Kaynak: [UCI Bank Marketing, DOI 10.24432/C5K306](https://doi.org/10.24432/C5K306). Yalnızca 4.119 satırlı `bank-additional.csv` kullanılır; `bank-additional-full.csv` ile birleştirilmez.
- Hedefte `yes=1`, `no=0` kabul edilir. `duration`, görüşme başlamadan önce bilinmediği için bütün modellerden çıkarılır.
- `unknown` değerleri ayrı kategoriler olarak korunur. Bu örnekte eksik hücre ve tam kopya satır yoktur. `pdays=999` özel “önceki kampanyada temas yok” kodudur; percentile clipper `pdays` sütununu korur ve silmez/kırpmaz.
- Temel seed **14037** olarak belirlenmiştir; alt seed'ler SHA-256 tabanlı sabit bir kuralla türetilir.
- Stratified %80 geliştirme / %20 bağımsız test ayrımı bir kez yapılır. EDA, iç içe CV, arama, eşik, scaler, imputer ve nihai model seçimi sadece geliştirme verisini kullanır.
- Her dış katta 3 katlı iç CV ile M1-M6 ve R1-R6 aynı katları kullanır. Seçim metriği AP'dir; 150 epoch üst sınırı, BCE izleme, patience=15 ve (M6 dışında) `ReduceLROnPlateau` uygulanır.
- Test tahminleri hedef etiketi olmadan yazılır. `evaluate-test`, bu CSV'nin önce ayrı bir Git commit'inde yer aldığını ve değiştirilmediğini doğrulamadan test etiketlerini açmaz.

## Kurulum

Python 3.10+ ve Jupyter önerilir. Kök klasörde sanal ortam oluşturup sabitlenmiş bağımlılıkları kurun:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux için: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Ham veri GitHub'a eklenmez. UCI sayfasından `bank+marketing.zip` arşivini `data/raw/` içine koyun; araç arşivdeki iç içe `bank-additional.zip` içinden yalnızca `bank-additional.csv` dosyasını bulup kullanır. Veri dosyası yoksa `prepare-split` resmi UCI arşivini indirir. UCI arşivinde bulunan diğer CSV'ler modele alınmaz.

## Çalıştırma sırası

Komutları depo kökünden ve sırayla çalıştırın. Nested CV ve final seçim CPU'da uzun sürebilir. Tamamlanmış depodan baştan yeniden üretim için `main` yerine geçmişteki ilk “Freeze experiment plan and search space” commit'inden yeni bir dal açın; `main` zaten test metriklerini içerdiği için test kapısı orada yeniden değerlendirmeyi bilerek durdurur. Commit'i bulup dal açın, ardından Windows'ta tahmin kilidini oluşturmadan önce satır sonu dönüşümünü kapatın:

```bash
git log --reverse --oneline origin/main
git switch -c rerun-from-plan <freeze-commit-sha>
git config core.autocrlf false
```

`<freeze-commit-sha>` yerine listede görünen ilk commit'in hash'ini yazın. Sonra aşağıdaki komutları sırayla çalıştırın.

```bash
python -m src.project prepare-split
python -m src.project eda
python -m src.project nested-cv
python -m src.project select-final
python -m src.project lock-test
```

İlk beş adım test etiketlerini kullanmaz. `results/test_predictions_locked.csv` içinde özgün satır indeksi ile üç MLP seed'i ve referans modellerin olasılık/tahmin sütunları bulunur; `y` sütunu yoktur. Tahminleri tek başına kaydedip GitHub'a gönderin:

```bash
git add 01_eda.ipynb 02_nested_cv.ipynb 03_final_test.ipynb configs figures results artifacts src README.md requirements.txt dataset_split.csv
git commit -m "Lock independent test predictions"
git push origin HEAD:main
```

Bu push tamamlandıktan sonra bağımsız değerlendirmeyi ve raporu üretin:

```bash
python -m src.project evaluate-test
python -m src.project report
```

Sonuç ve PDF'yi ayrı bir commit ile gönderin:

```bash
git add report.pdf results figures
git commit -m "Evaluate locked independent test"
git push origin HEAD:main
```

`03_final_test.ipynb` aynı kilit kontrolünü kullanır. Kilitli CSV commit edilmemişse, etiketi içeriyorsa veya test metrikleri kilit commit'inde varsa değerlendirme durur. GitHub'da tahmin dosyasının yayımlanması deney sırasını gösterir; veri kamusal olduğundan kör test garantisi sağlamaz.

## Notebook'lar

1. `01_eda.ipynb`: split manifestini ve yalnızca geliştirme kümesinde EDA tabloları/grafiklerini üretir.
2. `02_nested_cv.ipynb`: dış/iç stratified CV, M1-M6 ve R1-R6 aramaları, referanslar, tüm geliştirme araması, üç seed'li final model ve etiketsiz test tahmin kilidini üretir.
3. `03_final_test.ipynb`: kilit commit'i kontrol ettikten sonra test metrikleri, bootstrap güven aralıkları, hata analizi ve PDF raporunu üretir.

Notebook hücreleri `src/` içindeki aynı uygulama kodunu kullanır; `Runtime > Run All` ancak veri indirme ve komut sırası tamamlandıktan sonra uygundur. Google Colab'da önce depoyu klonlayıp depo klasörüne geçin.

## Üretilen teslimler

- `dataset_split.csv`: satır indeksleri ve her bölüm için toplu sınıf oranları; satır düzeyinde test etiketi içermez.
- `configs/`: sabit M1-M6, seed'li R1-R6, eğitim ayarları ve analiz öncesi hipotezler.
- `results/`: EDA tabloları, aday iç-CV skorları, nested dış-CV ham/özet sonuçları, optimizer bazında eğitim süreleri, epoch geçmişi, seed manifesti, kilitli tahminler, final model metaverisi, test metrikleri, bootstrap ve hata kayıtları.
- `artifacts/models/`: üç nihai MLP ağırlık dosyası ve her modele ait fit edilmiş ön işleme nesnesi.
- `figures/`: rapor şekilleri, kodla üretilmiş PNG dosyaları.
- `report.pdf`: kaynakça ve kapak dışında 8-12 sayfalık Türkçe bilimsel teknik rapor.

## Tekrarlanabilirlik ve sınırlamalar

Rastgele bölme, bu veri örneğinde aynı kişilerin farklı zamanlardaki kayıtlarına veya yeni kişilere genellemeyi kanıtlamaz; müşteri kimliği yoktur. Dış CV'nin üç katı bağımsız tekrar değildir ve ortalama ± SD güven aralığı değildir. AP, trapez PR-AUC'den farklı bir ölçüdür. Accuracy, dengesiz hedefte tek başına yeterli değildir. Sayısal tablolar ve görseller kayıtlı deney çıktılarından programlı olarak oluşturulur; test sonuçlarına bakılarak model veya karar eşiği değiştirilmez.

## Yazılım sürümleri

Deneyde kullanılan Python ve paket sürümleri `results/software_versions.csv` dosyasına yazılır. Bağımlılık sürümleri `requirements.txt` içinde sabitlenmiştir. Uygulama PyTorch CPU ile çalışacak biçimde deterministik ayarlanır.
