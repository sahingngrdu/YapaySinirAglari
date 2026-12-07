"""Generate the Turkish scientific report from the saved, reproducible outputs."""
from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch, mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from .data import ROOT


BLUE = colors.HexColor("#173B6C")
PALE = colors.HexColor("#EAF1F8")
ORANGE = colors.HexColor("#E97824")
GRAY = colors.HexColor("#5B6573")
LINE = colors.HexColor("#CCD5DF")


def _font_paths() -> tuple[Path, Path]:
    import matplotlib
    base = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    regular = base / "DejaVuSans.ttf"
    bold = base / "DejaVuSans-Bold.ttf"
    return regular, bold


def _register_fonts() -> None:
    regular, bold = _font_paths()
    pdfmetrics.registerFont(TTFont("ReportSans", str(regular)))
    pdfmetrics.registerFont(TTFont("ReportSans-Bold", str(bold)))


def _styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("TitleTR", parent=base["Title"], fontName="ReportSans-Bold", fontSize=22, leading=29, textColor=BLUE, alignment=TA_CENTER, spaceAfter=10),
        "subtitle": ParagraphStyle("SubtitleTR", parent=base["Normal"], fontName="ReportSans", fontSize=12, leading=17, textColor=GRAY, alignment=TA_CENTER, spaceAfter=6),
        "h1": ParagraphStyle("H1TR", parent=base["Heading1"], fontName="ReportSans-Bold", fontSize=14, leading=18, textColor=BLUE, spaceBefore=1, spaceAfter=6, keepWithNext=True),
        "h2": ParagraphStyle("H2TR", parent=base["Heading2"], fontName="ReportSans-Bold", fontSize=10, leading=13, textColor=BLUE, spaceBefore=4, spaceAfter=3, keepWithNext=True),
        "body": ParagraphStyle("BodyTR", parent=base["BodyText"], fontName="ReportSans", fontSize=8.5, leading=12, alignment=TA_JUSTIFY, spaceAfter=5),
        "small": ParagraphStyle("SmallTR", parent=base["BodyText"], fontName="ReportSans", fontSize=7.2, leading=9.2, textColor=GRAY, spaceAfter=3),
        "caption": ParagraphStyle("CaptionTR", parent=base["BodyText"], fontName="ReportSans", fontSize=7.2, leading=9, alignment=TA_CENTER, textColor=GRAY, spaceBefore=2, spaceAfter=4),
        "reference": ParagraphStyle("ReferenceTR", parent=base["BodyText"], fontName="ReportSans", fontSize=8.3, leading=11.5, alignment=TA_LEFT, spaceAfter=7),
        "table": ParagraphStyle("TableTR", parent=base["BodyText"], fontName="ReportSans", fontSize=6.6, leading=8.1, textColor=colors.HexColor("#172033")),
        "table_bold": ParagraphStyle("TableBoldTR", parent=base["BodyText"], fontName="ReportSans-Bold", fontSize=6.6, leading=8.1, textColor=colors.HexColor("#172033")),
        "cover_meta": ParagraphStyle("CoverMetaTR", parent=base["Normal"], fontName="ReportSans", fontSize=10, leading=15, textColor=GRAY, alignment=TA_CENTER),
    }


def _fmt(value, digits=3):
    if pd.isna(value):
        return "-"
    if isinstance(value, (int,)) or (isinstance(value, float) and value.is_integer()):
        return f"{int(value):,}".replace(",", " ")
    if isinstance(value, (float,)):
        return f"{value:.{digits}f}"
    return str(value)


def _paragraph(text: str, style):
    return Paragraph(text, style)


def _table(rows, widths=None, header=True, font_size=6.6, repeat=1):
    data = []
    for i, row in enumerate(rows):
        cells = []
        for value in row:
            if isinstance(value, Paragraph):
                cells.append(value)
            else:
                content = escape(str(value)).replace("\n", "<br/>")
                is_header = header and i == 0
                cells.append(Paragraph(content, ParagraphStyle(
                    f"table_{i}_{len(cells)}", fontName="ReportSans-Bold" if is_header else "ReportSans",
                    fontSize=font_size, leading=font_size+1.4,
                    textColor=colors.white if is_header else colors.HexColor("#172033"),
                )))
        data.append(cells)
    table = Table(data, colWidths=widths, repeatRows=repeat if header else 0, hAlign="LEFT")
    style = [
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("LEFTPADDING", (0,0), (-1,-1), 3), ("RIGHTPADDING", (0,0), (-1,-1), 3),
        ("TOPPADDING", (0,0), (-1,-1), 3), ("BOTTOMPADDING", (0,0), (-1,-1), 3),
        ("GRID", (0,0), (-1,-1), 0.35, LINE),
    ]
    if header:
        style += [("BACKGROUND", (0,0), (-1,0), BLUE), ("TEXTCOLOR", (0,0), (-1,0), colors.white)]
    for row in range(1 if header else 0, len(rows)):
        if row % 2 == 0:
            style.append(("BACKGROUND", (0,row), (-1,row), colors.HexColor("#F7F9FC")))
    table.setStyle(TableStyle(style))
    return table


def _image(filename: str, width=6.65*inch):
    path=ROOT/"figures"/filename
    if not path.exists():
        return Paragraph(f"Şekil oluşturulmamış: {escape(filename)}", _styles()["small"])
    img=Image(str(path))
    height=width*img.imageHeight/img.imageWidth
    # Set the Flowable's layout size as well as its draw size. Otherwise
    # ReportLab lays out the image at its pixel dimensions and clips it to the
    # frame, even though the bitmap itself is scaled during drawing.
    img.drawWidth=img.width=width
    img.drawHeight=img.height=height
    return img


def _page(canvas, doc):
    canvas.saveState()
    page=canvas.getPageNumber()
    if page>1:
        canvas.setStrokeColor(LINE); canvas.setLineWidth(0.5)
        canvas.line(18*mm, A4[1]-14*mm, A4[0]-18*mm, A4[1]-14*mm)
        canvas.setFont("ReportSans",7); canvas.setFillColor(GRAY)
        canvas.drawString(18*mm,A4[1]-11*mm,"Bank Marketing ile MLP sınıflandırması")
        canvas.drawRightString(A4[0]-18*mm,9*mm,f"{page}")
    canvas.restoreState()


def build_report(output: Path = ROOT/"report.pdf") -> Path:
    required=[ROOT/"results"/name for name in ["eda/eda_metadata.json","eda/class_distribution.csv","eda/numerical_summary.csv","eda/categorical_frequencies.csv","eda/selected_features_by_class.csv","eda/variable_quality.csv","eda/iqr_outlier_summary.csv","outer_cv_summary.csv","outer_cv_results.csv","final_search_results.csv","final_search_folds.csv","final_hyperparameters.json","test_metrics.csv","test_bootstrap_ci.csv","seed_stability_results.csv","seed_stability_summary.csv","test_error_profile.csv","training_warnings.csv","software_versions.csv","optimizer_runtime_summary.csv","seed_manifest.json"]]
    missing=[str(p.relative_to(ROOT)) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Rapor için gerekli sonuçlar henüz yok: "+", ".join(missing))
    _register_fonts(); s=_styles()
    eda=json.loads((ROOT/"results/eda/eda_metadata.json").read_text(encoding="utf-8"))
    selected=json.loads((ROOT/"results/final_hyperparameters.json").read_text(encoding="utf-8"))
    classes=pd.read_csv(ROOT/"results/eda/class_distribution.csv")
    numeric=pd.read_csv(ROOT/"results/eda/numerical_summary.csv",index_col=0)
    categories=pd.read_csv(ROOT/"results/eda/categorical_frequencies.csv")
    selected_features=pd.read_csv(ROOT/"results/eda/selected_features_by_class.csv")
    variable_quality=pd.read_csv(ROOT/"results/eda/variable_quality.csv")
    outlier_summary=pd.read_csv(ROOT/"results/eda/iqr_outlier_summary.csv")
    outer=pd.read_csv(ROOT/"results/outer_cv_summary.csv")
    outer_folds=pd.read_csv(ROOT/"results/outer_cv_results.csv")
    searches=pd.read_csv(ROOT/"results/final_search_results.csv")
    final_search_folds=pd.read_csv(ROOT/"results/final_search_folds.csv")
    best_epoch_summary=final_search_folds.groupby(["method","candidate_id"])["best_epoch"].agg(["mean","std"])
    test=pd.read_csv(ROOT/"results/test_metrics.csv")
    bootstrap=pd.read_csv(ROOT/"results/test_bootstrap_ci.csv")
    seeds=pd.read_csv(ROOT/"results/seed_stability_results.csv")
    seed_summary=pd.read_csv(ROOT/"results/seed_stability_summary.csv")
    error_profile=pd.read_csv(ROOT/"results/test_error_profile.csv")
    software=pd.read_csv(ROOT/"results/software_versions.csv")
    optimizer_runtime=pd.read_csv(ROOT/"results/optimizer_runtime_summary.csv")
    training_warnings=pd.read_csv(ROOT/"results/training_warnings.csv")
    seed_info=json.loads((ROOT/"results/seed_manifest.json").read_text(encoding="utf-8"))
    main_test=test.loc[test.model=="MLP seed 1"].iloc[0]
    logistic_test=test.loc[test.model=="Logistic Regression"].iloc[0]
    selected_outer=outer.loc[outer.model==("MLP_"+selected["primary_method"])].iloc[0]
    fp=int(main_test.fp); fn=int(main_test.fn)
    output.parent.mkdir(parents=True,exist_ok=True)
    doc=SimpleDocTemplate(str(output),pagesize=A4,rightMargin=18*mm,leftMargin=18*mm,topMargin=19*mm,bottomMargin=16*mm,
                          title="Bank Marketing ile MLP sınıflandırması",author="Yüksek Lisans Ara Sınav Projesi")
    story=[]

    # Cover page.
    story += [Spacer(1,34*mm),Paragraph("YAPAY SİNİR AĞLARI",s["subtitle"]),Spacer(1,7*mm),
              Paragraph("Bank Marketing Verisinde<br/>MLP ile İkili Sınıflandırma",s["title"]),
              Paragraph("Veri analizi, ön işleme, hiperparametre araması ve iç içe çapraz doğrulama",s["subtitle"]),
              Spacer(1,18*mm),_image("figure1_nested_cv_flow.png",5.9*inch),Spacer(1,15*mm),
              Paragraph("Yüksek Lisans Ara Sınav Projesi",s["cover_meta"]),
              Paragraph("UCI Bank Marketing, bank-additional.csv",s["cover_meta"]),
              Paragraph("7 Aralık 2026",s["cover_meta"]),PageBreak()]

    # Content page 1: abstract and question.
    story += [Paragraph("1. Özet ve araştırma sorusu",s["h1"]),
              Paragraph(f"Bu çalışma, Portekiz bankasının telefonla pazarlama kampanyalarında müşterinin vadeli mevduat aboneliğini tahmin eder. UCI veri kümesinin yalnızca {eda['source_rows']:,} satırlı bank-additional.csv örneği kullanılmış, `duration` tahmin anında bilinmediği için önceden model girdilerinden çıkarılmıştır. Geliştirme/test ayrımından sonra modelleme için {eda['model_input_columns_after_duration_drop']} girdi değişkeni kalmıştır.",s["body"]),
              Paragraph(f"Araştırma sorusu: Fit alt kümesinde öğrenilen ön işleme ve izleme tabanlı erken durdurma korunurken, altı kontrollü manuel MLP konfigürasyonu ile altı seed'li rastgele konfigürasyon arasındaki seçim, üç katlı nested CV ve AP ölçütünde nasıl değişir? Sonuç bağımsız testte nasıl genellenir?",s["body"]),
              Paragraph(f"Nihai seçim geliştirme kümesinin iç CV sonuçlarına göre {selected['primary_method']} aramasındaki {selected['primary_candidate_id']} adayıdır (ortalama AP={selected['primary_inner_cv_mean_ap']:.3f}, SD={selected['primary_inner_cv_sd_ap']:.3f}). Kilitli bağımsız testte ana MLP seed'i AP={main_test.average_precision:.3f}, ROC-AUC={main_test.roc_auc:.3f} ve F1={main_test.f1:.3f} üretmiştir. Bu test sonuçları seçim ölçütü yapılmamış, yalnızca kilit commit'inden sonra hesaplanmıştır.",s["body"]),
              Paragraph("Giriş",s["h2"]),
              Paragraph("MLP, doğrusal olmayan karar sınırlarını öğrenebilen ileri beslemeli bir sinir ağıdır. Eğitim davranışı gizli katman genişliği, aktivasyon, optimizer, öğrenme oranı, düzenlileştirme ve sayısal ölçeklemeden etkilenir. Bu çalışmanın amacı en yüksek tek skorun peşinden gitmek değil; bu seçimleri iç çapraz doğrulamayla karşılaştırıp dış katlarda ve saklı testte ayrı ölçmektir.",s["body"]),
              Paragraph("Sınıf dağılımı dengesizdir. Bu nedenle Average Precision (AP) birincil seçim metriği, ROC-AUC ve eşik 0,50'de duyarlılık, özgüllük, precision, F1 ve balanced accuracy tamamlayıcı ölçütlerdir. AP, trapez PR-AUC ile aynı metrik değildir.",s["body"]),PageBreak()]

    # Content page 2: data and numerical table.
    input_quality=variable_quality.loc[variable_quality.role=="input"]
    numeric_quality=input_quality.loc[input_quality.dtype.isin(["int64","float64"])]
    categorical_quality=input_quality.loc[~input_quality.dtype.isin(["int64","float64"])]
    target_quality=variable_quality.loc[variable_quality.role=="target"]
    story += [Paragraph("2. Veri seti ve ayrım",s["h1"]),
              Paragraph(f"Kaynak dosya bank-additional.csv'dir. UCI tanımında bu örnek bank-additional-full.csv'den rastgele seçilen 4.119 kaydı ve 20 girdi özelliğini içerir [1]. Ham CSV noktalı virgülle ayrılmıştır. `y=yes` pozitif sınıf (1), `y=no` negatif sınıftır (0). `duration` veri bölünmeden önce sabitlenen kararla çıkarılmış; `unknown` ayrı kategori olarak korunmuştur. Bu örnekte gerçek eksik hücre ve tam kopya kayıt bulunmamıştır.",s["body"]),
              Paragraph("Stratified split",s["h2"]),
              _table([["Bölüm","n","Pozitif","Negatif","Pozitif oranı"],
                      *[[r.partition,int(r.partition_size),int(r.positive_count),int(r.negative_count),f"{r.positive_rate:.2%}"] for r in pd.read_csv(ROOT/"results/split_summary.csv").itertuples()]],
                     widths=[1.5*inch,0.7*inch,0.9*inch,0.9*inch,1.1*inch]),Spacer(1,4),
              Paragraph("Değişken türleri ve benzersiz değer sayıları",s["h2"]),
              _table([["Grup","Değişken","n_unique aralığı","Eksik hücre"],
                      ["Sayısal girdi",len(numeric_quality),f"{int(numeric_quality.n_unique.min())}–{int(numeric_quality.n_unique.max())}",int(numeric_quality.missing_count.sum())],
                      ["Kategorik girdi",len(categorical_quality),f"{int(categorical_quality.n_unique.min())}–{int(categorical_quality.n_unique.max())}",int(categorical_quality.missing_count.sum())],
                      ["Hedef y",len(target_quality),str(int(target_quality.n_unique.max())),int(target_quality.missing_count.sum())]],
                     widths=[1.5*inch,1.0*inch,1.45*inch,1.0*inch],font_size=6.0),Spacer(1,4),
              Paragraph("Geliştirme kümesiyle sınırlı sayısal tanımlayıcılar",s["h2"]),
              _table([["Özellik","Ortalama","Medyan","SD","IQR","Min","Maks"],
                      *[[idx,*[_fmt(row[col],2) for col in ["mean","median","sd","iqr","minimum","maximum"]]] for idx,row in numeric.iterrows()]],
                     widths=[1.18*inch,0.72*inch,0.72*inch,0.72*inch,0.72*inch,0.7*inch,0.7*inch],font_size=6.1),Spacer(1,4),
              Paragraph(f"Geliştirme hedef oranı %{eda['development_positive_rate']*100:.2f} pozitiftir. `unknown` sayımları eksiklik yerine ayrı seviye olarak tutulmuştur; tüm değişken türü/benzersiz değer sayıları `results/eda/variable_quality.csv`, kategorik frekanslar `results/eda/categorical_frequencies.csv` içindedir. `dataset_split.csv` satır indekslerini ve bölüm bazında toplu sınıf oranlarını içerir, test hedeflerini satır düzeyinde açığa çıkarmaz.",s["small"]),PageBreak()]

    # Content page 3: class distribution and numeric distributions.
    story += [Paragraph("3. Keşifsel veri analizi: sınıf ve sayısal dağılımlar",s["h1"]),
              Paragraph("EDA yalnızca stratified geliştirme bölümünde yapılmıştır. Sınıf dağılımı, pozitif sınıfın görece az olduğunu ve accuracy'nin tek başına yanıltıcı olabileceğini gösterir. Sayısal değişkenler farklı ölçek ve kuyruk yapılarına sahip olduğundan histogram ve kutu grafikleri ön işlem seçimine rehberlik eder; test kümesi bu incelemede kullanılmamıştır.",s["body"]),
              _image("figure2_class_distribution.png",4.4*inch),Paragraph("Şekil 2. Geliştirme kümesinin hedef sınıf sayıları ve oranları.",s["caption"]),
              _image("figure3_numeric_histograms.png",6.3*inch),Paragraph("Şekil 3. Model girdisi sayısal özelliklerinin geliştirme kümesindeki histogramları.",s["caption"]),PageBreak()]

    # Content page 4: outliers / correlation.
    flagged=outlier_summary.loc[outlier_summary.flagged_count>0]
    no_flags=outlier_summary.loc[outlier_summary.flagged_count==0,"variable"].tolist()
    flagged_text=", ".join(f"{r.variable} {int(r.flagged_count)} ({r.flagged_share*100:.1f}%)" for r in flagged.itertuples())
    structural_999=int(outlier_summary.loc[outlier_summary.variable=="pdays","pdays_999_structural_count"].iloc[0])
    story += [Paragraph("4. Dağılım, aykırı değer ve korelasyon incelemesi",s["h1"]),
              Paragraph("IQR sınırlarının dışında kalan değerler işaretlenmiştir; gözlem silme uygulanmamıştır. Rastgele aramada kırpma kapalı/açık seçenekleri karşılaştırılır ve açık seçenekte 1. ve 99. yüzdelik eşikleri sadece ilgili fit alt kümesinden öğrenilir. `pdays=999`, geçmiş kampanyada temas kurulmadığını gösteren özel koddur; olağan bir uç değer gibi silinmez veya otomatik kırpılmaz. Kırpma açıkken de `pdays` sütunu koruma listesinde kalır.",s["body"]),
              Paragraph(f"Geliştirme kümesinde IQR ile işaretlenen sayılar (n, %): {flagged_text}; işaretlenmeyen özellikler: {', '.join(no_flags)}. Özel `pdays=999` kodu {structural_999:,} satırda korunmuştur. Tam özellik tablosu `results/eda/iqr_outlier_summary.csv` içindedir.",s["small"]),
              _image("figure4_numeric_boxplots.png",6.3*inch),Paragraph("Şekil 4. Sayısal özelliklerin kutu grafikleri. İşaretlenen uç noktalar gözlem olarak korunur.",s["caption"]),
              Paragraph("Sayısal değişkenlerin Pearson korelasyonları",s["h2"]),
              _image("figure5_numeric_correlation.png",5.35*inch),Paragraph("Şekil 5. Korelasyon matrisi yalnızca geliştirme bölümünde hesaplanmıştır; korelasyon nedensellik göstermez.",s["caption"]),PageBreak()]

    # Content page 5: categoricals and hypotheses.
    unknown_counts=categories.loc[categories.category=="unknown"].sort_values("count",ascending=False)
    story += [Paragraph("5. Kategorik özellikler ve önceden belirlenen hipotezler",s["h1"]),
              Paragraph("Kategorik dağılımlarda `unknown` seviyeleri turuncu ile gösterilmiştir. Örnekte en sık `unknown` kodları default, education, housing/loan ve job değişkenlerinde yer alır. Bunlar otomatik olarak NaN'e çevrilmemiştir. OneHotEncoder, fit'te öğrenilen seviye sözlüğünü kullanır ve görülmemiş seviyeleri hata vermeden yok sayar.",s["body"]),
              _image("figure6_categorical_frequencies.png",6.45*inch),Paragraph("Şekil 6. Geliştirme kümesindeki kategorik frekanslar; unknown turuncu renkte.",s["caption"]),
              _table([["Özellik","unknown sayısı","Geliştirme oranı"],*[[r["variable"],int(r["count"]),f"{r['count']/eda['development_rows']:.2%}"] for r in unknown_counts.to_dict("records")]],widths=[1.8*inch,1.1*inch,1.35*inch],font_size=6.4),
              Paragraph("Seçilmiş sayısal girdilerin hedef sınıfa göre betimsel karşılaştırması",s["h2"]),
              _table([["Özellik","Hayır ortalama","Evet ortalama","Hayır medyan","Evet medyan"],
                      *[[feature,
                         _fmt(selected_features.loc[(selected_features.variable==feature)&(selected_features["class"]=="no"),"mean"].iloc[0],2),
                         _fmt(selected_features.loc[(selected_features.variable==feature)&(selected_features["class"]=="yes"),"mean"].iloc[0],2),
                         _fmt(selected_features.loc[(selected_features.variable==feature)&(selected_features["class"]=="no"),"median"].iloc[0],2),
                         _fmt(selected_features.loc[(selected_features.variable==feature)&(selected_features["class"]=="yes"),"median"].iloc[0],2)]
                        for feature in ["age","campaign","pdays","previous","euribor3m"]]],
                     widths=[1.25*inch,1.15*inch,1.15*inch,1.15*inch,1.15*inch],font_size=5.9),
              Paragraph("Hipotezler",s["h2"]),
              Paragraph("H1: M1-M4 scaler farkı iç CV AP'sini değiştirir. H2: M5'in (64,32) mimarisi M1'in tek 32 birimli katmanından daha yüksek AP sağlayabilir; kapasite artışı aşırı uyum riskini de artırabilir. H3: M1-M3 optimizer karşılaştırmasında aynı 0,001 öğrenme oranı SGD yakınsamasını yavaşlatabilir; otomatik aramada SGD için daha geniş 0,001-0,1 log aralığı kullanılır. H4: fit katında öğrenilmiş yüzdelik kırpma, uç kuyruğa duyarlı ölçeklerde AP'yi değiştirebilir.",s["body"]),PageBreak()]

    # Content page 6: methodology.
    story += [Paragraph("6. Yöntem ve veri sızıntısını önleme",s["h1"]),
              Paragraph("Geliştirme verisinde 3 dış katlı StratifiedKFold, her dış eğitim bölümünde ayrıca 3 iç katlı StratifiedKFold kullanılmıştır. Her iç eğitim bölümü stratified biçimde fit (%85) ve erken durdurma izleme (%15) olarak ayrılır. Medyan/kategori imputasyonu, kodlama, ölçekleme ve varsa kırpma eşikleri yalnızca fit alt kümesinde öğrenilir; izleme ve doğrulama alt kümelerine sadece transform uygulanır. İzleme BCE'si scheduler ve erken durdurmayı kontrol eder; aday seçimi ayrı iç doğrulama AP'siyle yapılır.",s["body"]),
              Paragraph("StandardScaler z-skoru için ortalama ve standart sapmayı kullanır; MinMaxScaler değerleri belirli aralığa taşır; RobustScaler medyan ve IQR'a dayanır. Bu nedenle min–max normalization ile standardization aynı ölçekleme değildir.",s["body"]),
              _image("figure1_nested_cv_flow.png",6.6*inch),Paragraph("Şekil 1. Aynı dış ve iç katlarda ayrı yürütülen iki arama; saklı test seçim ve EDA dışındadır.",s["caption"]),
              Paragraph("Seed kaydı",s["h2"]),
              _table([["Bileşen","Deterministik seed"],
                      ["Temel seed",seed_info["base_seed"]],
                      ["%80/%20 stratified split",seed_info["data_split"]],
                      ["Dış CV random_state",seed_info["outer_cv_random_state"]],
                      ["İç CV random_state (dış kat 1-3)",", ".join(map(str,seed_info["inner_cv_random_states_by_outer_fold"]))],
                      ["Final iç CV random_state",seed_info["final_inner_cv_random_state"]],
                      ["Python / NumPy / PyTorch akışları",f"{seed_info['base_library_streams']['python']} / {seed_info['base_library_streams']['numpy']} / {seed_info['base_library_streams']['torch']}"]],
                     widths=[2.55*inch,3.75*inch],font_size=6.2),
              Paragraph("MLP tek bir logit üretir. Eğitimde BCEWithLogitsLoss kullanılması sigmoid ve BCE'yi sayısal olarak kararlı biçimde birleştirir [3]. Tahmin olasılığı için sigmoid, sınıf için önceden belirlenmiş 0,50 eşiği kullanılır. Gizli katmanlarda ReLU temel aktivasyondur; otomatik aramada tanh da denenir. Adam, AdamW ve momentum 0,9'lu SGD karşılaştırılır. Scheduler `ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-5)` olup M6'da kapalıdır [4].",s["body"]),PageBreak()]

    # Content page 7: configs.
    search_rows=[["ID","Optimizer / katman","Aktivasyon","Scaler / kırpma","LR / WD / batch","Mean AP ± SD","En iyi epoch","Süre (s)"]]
    for r in searches.sort_values(["method","candidate_id"]).itertuples():
        epoch=best_epoch_summary.loc[(r.method,r.candidate_id)]
        search_rows.append([r.candidate_id,
            f"{json.loads(r.hyperparameters_json)['optimizer']} / {tuple(json.loads(r.hyperparameters_json)['hidden_layers'])}",
            json.loads(r.hyperparameters_json)['activation'],
            f"{json.loads(r.hyperparameters_json)['scaler']} / {json.loads(r.hyperparameters_json)['clip_outliers']}",
            f"{json.loads(r.hyperparameters_json)['learning_rate']:.2g} / {json.loads(r.hyperparameters_json)['weight_decay']:.0e} / {json.loads(r.hyperparameters_json)['batch_size']}",
            f"{r.mean_ap:.3f} ± {r.sd_ap:.3f}",
            f"{epoch['mean']:.1f} ± {epoch['std']:.1f}",
            f"{r.total_fit_seconds:.1f}"])
    story += [Paragraph("7. Hiperparametre aramaları",s["h1"]),
              Paragraph("M1-M6 dış kat sonuçları görülmeden sabitlenmiştir; her çiftte tabloda belirtilen tek faktör değişir. Her iç eğitimde batch size=64, dropout=0, ReLU, weight decay=10⁻⁴ ve erken durdurma aynıdır. Random Search toplam altı aday üretir; SGD, Adam ve AdamW optimizer'larının her birinde tam iki aday vardır. R1-R6 konfigürasyonları base seed'den deterministik türetilip nested CV öncesinde `configs/random_search_candidates.json` içine kaydedilir.",s["body"]),
              Paragraph("Otomatik arama uzayı: 5 gizli katman seçeneği; ReLU/tanh; Adam ve AdamW için log ölçekte 10⁻⁴–10⁻², SGD için 10⁻³–10⁻¹ öğrenme oranı; 4 weight decay, 3 batch size, 3 scaler, 2 dropout ve kırpma açık/kapalı seçenekleri. Momentum 0,9 ve scheduler tüm otomatik adaylarda sabittir. Her adayın en iyi epoch'u üç iç katta ortalama ± SD olarak verilmiştir.",s["small"]),
              Paragraph("Geliştirme kümesindeki 12 adayın iç CV sonucu",s["h2"]),
              _table(search_rows,
                     widths=[0.36*inch,1.05*inch,0.58*inch,0.90*inch,0.99*inch,0.82*inch,0.93*inch,0.55*inch],font_size=5.4),
              Spacer(1,3),_image("figure7_final_search_comparison.png",6.5*inch),
              Paragraph("Şekil 7. Her adayın üç iç kat AP ortalaması ve örnek standart sapması; hata çubukları güven aralığı değildir.",s["caption"]),
              Paragraph("Optimizer süreleri (arama eğitimleri ve seçilmiş dış kat yeniden eğitimleri)",s["h2"]),
              _table([["Arama","Optimizer","Aday","Eğitim sayısı","Toplam saniye","Ortalama saniye"],
                      *[[r.method,r.optimizer,int(r.candidate_count),int(r.training_fits),_fmt(r.total_fit_seconds,1),_fmt(r.mean_fit_seconds,2)] for r in optimizer_runtime.itertuples()]],
                     widths=[0.85*inch,1.0*inch,0.55*inch,1.0*inch,1.1*inch,1.15*inch],font_size=5.9),
              PageBreak()]

    # Content page 8: outer CV.
    outer_metrics=[("AP","average_precision",3),("ROC-AUC","roc_auc",3),("Accuracy","accuracy",3),
                   ("Precision","precision",3),("Duyarlılık","sensitivity",3),("Özgüllük","specificity",3),
                   ("F1","f1",3),("Balanced Acc.","balanced_accuracy",3),("Süre (s)","fit_seconds",1)]
    outer_rows_table=[["Model / kat",*[name for name,_,_ in outer_metrics]]]
    for r in outer_folds.sort_values(["model","outer_fold"]).itertuples():
        outer_rows_table.append([f"{r.model} / {r.outer_fold}",*[_fmt(getattr(r,col),digits) for _,col,digits in outer_metrics]])
    outer_summary_table=[["Model",*[name for name,_,_ in outer_metrics]]]
    for r in outer.itertuples():
        values=[]
        for name,col,digits in outer_metrics:
            values.append(f"{_fmt(getattr(r,col+'_mean'),digits)}±{_fmt(getattr(r,col+'_sd'),digits)}")
        outer_summary_table.append([r.model,*values])
    outer_widths=[1.0*inch,0.62*inch,0.68*inch,0.56*inch,0.56*inch,0.65*inch,0.65*inch,0.50*inch,0.66*inch,0.58*inch]
    story += [Paragraph("8. Nested CV dış değerlendirme",s["h1"]),
              Paragraph("Aşağıdaki ham skorlar, her dış değerlendirme bölümünde ilgili dış eğitim verisi içinde seçilmiş adayın performansıdır. Her dış fold'ta M1-M6 ile R1-R6 ayrı seçilmiş, aynı katlarda iki arama yöntemi ve sabit referanslar ölçülmüştür. Dış değerlendirme katı hiperparametre seçimi için kullanılmamıştır.",s["body"]),
              _table(outer_rows_table,widths=outer_widths,font_size=5.0),
              Paragraph("Üç dış katın ortalaması ± örnek SD",s["h2"]),
              _table(outer_summary_table,widths=[0.95*inch,0.62*inch,0.65*inch,0.55*inch,0.55*inch,0.65*inch,0.65*inch,0.62*inch,0.68*inch,0.55*inch],font_size=4.8),
              _image("figure8_nested_cv_comparison.png",5.5*inch),
              Paragraph("Şekil 8. AP dış kat ortalaması ± örnek SD. Üç fold bağımsız tekrar değildir; SD güven aralığı olarak yorumlanmaz.",s["caption"]),PageBreak()]

    # Content page 9: selected model.
    meta=json.loads((ROOT/"results/final_model_metadata.json").read_text(encoding="utf-8"))
    pmeta=meta["models"][0]
    config=selected["primary_config"]
    final_seed_text=", ".join(str(x) for x in selected["weight_initialization_seeds"])
    story += [Paragraph("9. Nihai model ve eğitim davranışı",s["h1"]),
              Paragraph(f"Tüm geliştirme verisinde her iki arama tekrar edilmiş; manuel ve rastgele aramanın en iyi adayları yalnızca üç kat iç CV AP ortalamasıyla karşılaştırılmıştır. Seçim kuralı en yüksek ortalama AP, tam eşitlikte manuel aramadır. Seçilen yöntem {selected['primary_method']}, aday {selected['primary_candidate_id']} ve iç CV AP {selected['primary_inner_cv_mean_ap']:.3f} ± {selected['primary_inner_cv_sd_ap']:.3f}'tir. Nihai adayın ağırlık başlangıç seed'leri test açılmadan önce {final_seed_text} olarak kaydedilmiştir; ana modelde birinci seed {selected['primary_seed']} kullanılmıştır.",s["body"]),
              _image("figure9_final_mlp_architecture.png",6.2*inch),
              Paragraph(f"Şekil 9. Seçilen MLP. {pmeta['parameter_count']:,} öğrenilebilir parametre; giriş genişliği fit verisinde öğrenilen one-hot sözlüğüyle {pmeta['n_transformed_features']} özelliktir.",s["caption"]),
              _image("figure10_training_control.png",6.3*inch),
              Paragraph(f"Şekil 10. Birincil seed eğitim kaybı, izleme BCE'si ve epoch başına öğrenme oranı. En iyi epoch={pmeta['best_epoch']}; eğitim {pmeta['stopped_epoch']}. epoch'ta durdu ({pmeta['status']}).",s["caption"]),
              Paragraph(f"Ön işleme istatistikleri ve kategori sözlükleri `results/final_model_metadata.json` içinde; ağırlıklar ve fit edilmiş dönüşümler `artifacts/models/` altındadır. BCE izleme, hiperparametre seçen AP metriğinden ayrıdır. Kaydedilen MLP eğitim uyarısı: {len(training_warnings)}.",s["small"]),PageBreak()]

    # Content page 10: independent test.
    test_rows=[["Model","AP","ROC-AUC","Accuracy","Precision","Sensitivity","Specificity","F1","Balanced Acc."]]
    for r in test.itertuples():
        test_rows.append([r.model,*[_fmt(getattr(r,c),3) for c in ["average_precision","roc_auc","accuracy","precision","sensitivity","specificity","f1","balanced_accuracy"]]])
    story += [Paragraph("10. Kilitlenmiş bağımsız test",s["h1"]),
              Paragraph("Bağımsız test tahminleri hedef etiketi olmadan `test_predictions_locked.csv` dosyasına yazılmış, ayrı Git commit'i ile kaydedilip push edilmiştir. Bu commit'in hash'i ve tahmin dosyasının SHA-256 değeri `results/lock_manifest.json` içindedir. Test etiketleri yalnızca bundan sonra açılmıştır. Ana sonuç, önceden belirlenen seed 1'dir; diğer seed'ler kararlılık betimlemesi olarak ayrıca sunulur.",s["body"]),
              _table(test_rows,widths=[1.05*inch,0.57*inch,0.63*inch,0.65*inch,0.63*inch,0.72*inch,0.68*inch,0.48*inch,0.8*inch],font_size=5.45),
              Paragraph(f"Ana MLP'nin karışıklık matrisi: TN={int(main_test.tn)}, FP={int(main_test.fp)}, FN={int(main_test.fn)}, TP={int(main_test.tp)}. Logistic Regression'ın AP={logistic_test.average_precision:.3f}, ROC-AUC={logistic_test.roc_auc:.3f} değerleri aynı bağımsız testte sabit StandardScaler/OneHotEncoder ön işlemesiyle hesaplanmıştır.",s["body"]),
              _image("figure11_test_confusion_matrices.png",6.3*inch),
              Paragraph("Şekil 11. Ana MLP seed'i ve Logistic Regression için eşik 0,50 karışıklık matrisleri.",s["caption"]),PageBreak()]

    # Content page 11: test curves, uncertainty, error analysis.
    seed_metrics=[("AP","average_precision"),("ROC-AUC","roc_auc"),("Accuracy","accuracy"),
                  ("Precision","precision"),("Sensitivity","sensitivity"),("Specificity","specificity"),
                  ("F1","f1"),("Balanced Acc.","balanced_accuracy")]
    seed_rows=[["Seed",*[name for name,_ in seed_metrics]]]
    for r in seeds.itertuples():
        seed_rows.append([int(r.seed_number),*[_fmt(getattr(r,col),3) for _,col in seed_metrics]])
    seed_summary_index=seed_summary.set_index("metric")
    seed_rows.append(["Mean ± SD",*[f"{seed_summary_index.loc[col,'mean']:.3f} ± {seed_summary_index.loc[col,'sd']:.3f}" for _,col in seed_metrics]])
    story += [Paragraph("11. Test eğrileri, belirsizlik ve hata analizi",s["h1"]),
              _image("figure12_test_roc_pr.png",6.35*inch),Paragraph("Şekil 12. Ana MLP seed'i ve Logistic Regression'ın aynı kilitli test tahminlerinden ROC ve Precision-Recall eğrileri.",s["caption"]),
              Paragraph("Birincil test skorları için yüzdelik bootstrap",s["h2"]),
              _table([["Metrik","Gözlenen","%95 alt","%95 üst","Geçerli tekrar"],
                      *[[r.metric,_fmt(r.observed),_fmt(r.ci_95_lower),_fmt(r.ci_95_upper),int(r.valid_replicates)] for r in bootstrap.itertuples()]],
                     widths=[1.35*inch,0.95*inch,0.95*inch,0.95*inch,1.05*inch],font_size=6.5),
              Paragraph("Her yinelemede test satırları yerine koymalı örneklenmiş, iki sınıfı da içermeyen tekrarlar atlanmıştır. Sonuç, model seçimi için kullanılmayan test örneklemine koşullu belirsizliği gösterir.",s["small"]),
              Paragraph("Seed kararlılığı ve yanlış sınıflamalar",s["h2"]),
              _table(seed_rows,
                     widths=[0.72*inch,0.66*inch,0.66*inch,0.66*inch,0.66*inch,0.72*inch,0.72*inch,0.58*inch,0.78*inch],font_size=4.9),
              _table([["Hata grubu","n","Ortalama p(yes)","Ortalama yaş","Ort. kampanya teması"],
                      *[[r.error_type,int(r.count),_fmt(r.mean_probability),_fmt(r.mean_age,1),_fmt(r.mean_campaign,1)] for r in error_profile.itertuples()]],
                     widths=[1.45*inch,0.55*inch,1.05*inch,0.95*inch,1.45*inch],font_size=6.1),
              Paragraph(f"Ana modelde {fp} false positive ve {fn} false negative gözlem vardır. Hata profilleri betimseldir; yaş, iş veya kampanya teması olası neden olarak nedensel biçimde yorumlanmamıştır. Ayrıntılı örnekler ve iş dağılımları sonuç CSV'lerinde bulunur.",s["small"]),PageBreak()]

    # Content page 12: discussion/conclusion.
    story += [Paragraph("12. Tartışma ve sonuç",s["h1"]),
              Paragraph(f"Geliştirme iç CV'sinde seçilen {selected['primary_candidate_id']} adayının AP'si {selected['primary_inner_cv_mean_ap']:.3f}; üç dış fold'ta aynı arama yönteminin AP özeti {selected_outer.average_precision_mean:.3f} ± {selected_outer.average_precision_sd:.3f}; bağımsız test ana seed AP'si {main_test.average_precision:.3f}'tür. Bu sayılar farklı veri görevlerine aittir; doğrudan aynı tahmin başarısı gibi karşılaştırılmamalıdır. Fark; veri alt kümeleri, sınırlı örneklem ve arama uyumundan kaynaklanabilir.",s["body"]),
              Paragraph("Hedef dengesizliği nedeniyle AP, pozitif sınıf bulmayı ve precision-recall dengesini ROC-AUC'den farklı biçimde öne çıkarır. Eşik 0,50'de sensitivity ile specificity ve hata sayıları birlikte değerlendirilmelidir. Tek başına yüksek accuracy, çoğunluk sınıfını tahmin eden DummyClassifier'ı olduğundan iyi gösterebilir. Üç seed için test ortalaması ± SD betimleyicidir; en iyi seed seçilmemiştir.",s["body"]),
              Paragraph("Optimizer süreleri ve yakınsama geçmişleri `training_history.csv` ve arama tablolarında kaydedilmiştir. Early stopping ve scheduler aynı fit dışında kalan izleme BCE'sini kullanırken, model seçimi inner-validation AP ile yapılmıştır. M6 scheduler kapalıdır ama early stopping açıktır. Ölçekleme, OHE, imputation ve clipping'in fold-local olması sızıntıyı sınırlar [2].",s["body"]),
              Paragraph("Sınırlamalar",s["h2"]),
              Paragraph("Müşteri kimliği bulunmadığı için stratified rastgele split aynı kişinin farklı temaslarını ayırmayı garanti etmez ve gelecekteki zamanlara genellemeyi kanıtlamaz. Veri örneği küçüktür; dış değerlendirme yalnızca üç fold içerir. Fold'lar bağımsız tekrar değildir; SD güven aralığı değildir. UCI örneklemi Portekiz kurumu ve belirli kampanya dönemine aittir. Sonuçlar başka banka veya dönemlere doğrudan genellenemez. Kamuya açık test hedefleri, commit zaman sırasının kör değerlendirme garantisi sağlamadığı anlamına gelir.",s["body"]),
              Paragraph("Sonuç",s["h2"]),
              Paragraph("Bu deney, geliştirme verisiyle aday seçimini dış CV performansından ve kilitli bağımsız testten ayırmıştır. Son karar AP ile, sabit ve tekrar üretilebilir bir arama protokolünde verilmiştir. Sonuçların yorumu sınıf dengesizliği, küçük test boyutu, üç dış kat ve müşteri kimliği eksikliği ile sınırlıdır.",s["body"]),
              Paragraph("Yazılım ortamı",s["h2"]),
              _table([["Bileşen","Sürüm / ayrıntı"],*[[r.component," ".join(str(value) for value in (r.version,r.detail) if pd.notna(value) and str(value).strip())] for r in software.itertuples()]],widths=[1.35*inch,4.95*inch],font_size=6.1),PageBreak()]

    # References page.
    story += [Paragraph("Kaynakça",s["h1"]),
              Paragraph("[1] Moro, S., Rita, P. ve Cortez, P. (2014). <i>Bank Marketing</i>. UCI Machine Learning Repository. DOI: 10.24432/C5K306. https://doi.org/10.24432/C5K306",s["reference"]),
              Paragraph("[2] scikit-learn developers. <i>Common pitfalls and recommended practices: Data leakage</i>. https://scikit-learn.org/stable/common_pitfalls.html",s["reference"]),
              Paragraph("[3] PyTorch. <i>BCEWithLogitsLoss</i>. https://docs.pytorch.org/docs/stable/generated/torch.nn.modules.loss.BCEWithLogitsLoss.html",s["reference"]),
              Paragraph("[4] PyTorch. <i>ReduceLROnPlateau</i>. https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html",s["reference"]),
              Paragraph("[5] scikit-learn developers. <i>StratifiedKFold, average precision and classification metrics</i>. https://scikit-learn.org/stable/modules/cross_validation.html; https://scikit-learn.org/stable/modules/model_evaluation.html",s["reference"]),
              Spacer(1,7),Paragraph("Veri kümesi atfı ve deney kaynakları raporda ilk ilgili kullanımda belirtilmiştir. UCI veri lisansı CC BY 4.0'dır; bu proje ham CSV'yi GitHub'a eklemez.",s["small"])]

    doc.build(story,onFirstPage=_page,onLaterPages=_page)
    print(f"Rapor üretildi: {output}")
    return output


if __name__ == "__main__":
    build_report()
