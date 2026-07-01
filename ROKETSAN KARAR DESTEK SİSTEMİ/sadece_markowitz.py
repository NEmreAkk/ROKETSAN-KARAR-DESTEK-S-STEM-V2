# -*- coding: utf-8 -*-
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import scipy.stats as stats
from scipy.optimize import minimize
import warnings
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle
from matplotlib.lines import Line2D


warnings.filterwarnings('ignore')

ANA_DIZIN = Path(__file__).resolve().parent
file_path = ANA_DIZIN / "Random_Sentetik3.xlsx"

if not file_path.exists():
    print(f"[HATA] Excel dosyasi bulunamadi: {file_path}")
    sys.exit(1)

try:
    print("=" * 65)
    print(">>> ROKETSAN KDS - GECMIS vs MARKOWITZ RISK KARSILASTIRMASI <<<")
    print("=" * 65)


    if len(sys.argv) >= 3:
        print("[BILGI] Parametreler MS Access arayuzunden basariyla alindi.")
        secilen_is_emri = int(sys.argv[1])
        k_degeri = float(sys.argv[2])
    else:
        print("[UYARI] Access'ten veri gelmedi. Manuel giris moduna geciliyor...")
        secilen_is_emri_input = input("Lutfen analiz edilecek IS EMRI numarasini giriniz: ")
        secilen_is_emri = int(secilen_is_emri_input.strip())
        
        k_degeri_input = input("Lutfen hesaplanacak Yuzdebirlik (k) risk degerini giriniz (Orn: 0.01): ")
        k_degeri = float(k_degeri_input.strip().replace(',', '.'))
        
    if not (0 < k_degeri < 1):
        print("\nHATA: k degeri 0 ile 1 arasinda bir ondalik sayi olmalidir.")
        sys.exit()
        
    print(f"\nVeriler okunuyor ve {secilen_is_emri} numarali is emri analiz ediliyor, lutfen bekleyin...\n")
    

    df1 = pd.read_excel(str(file_path), sheet_name="Sentetik Veri 1")
    df2 = pd.read_excel(str(file_path), sheet_name="Sentetik Veri 2")
    
    df1.columns = df1.columns.str.strip()
    df2.columns = df2.columns.str.strip()
    
    is_emri_kolonu1 = 'IS_EMRI' if 'IS_EMRI' in df1.columns else 'İŞ EMRİ'
    is_emri_kolonu2 = 'IS_EMRI' if 'IS_EMRI' in df2.columns else 'İŞ EMRİ'
    df1.rename(columns={is_emri_kolonu1: 'IS_EMRI'}, inplace=True)
    df2.rename(columns={is_emri_kolonu2: 'IS_EMRI'}, inplace=True)
    
    df1['IS_EMRI'] = pd.to_numeric(df1['IS_EMRI'], errors='coerce').fillna(-1).astype(int)
    df2['IS_EMRI'] = pd.to_numeric(df2['IS_EMRI'], errors='coerce').fillna(-1).astype(int)


    df1['_IS_EMRI_SIRA'] = df1.groupby('IS_EMRI', sort=False).cumcount()
    df2['_IS_EMRI_SIRA'] = df2.groupby('IS_EMRI', sort=False).cumcount()


    df2['_ZAMAN_INDEX'] = np.arange(len(df2))
    

    df2_is_emri = df2[df2['IS_EMRI'] == secilen_is_emri].copy()
    
    if df2_is_emri.empty:
        print(f"HATA: {secilen_is_emri} numarali is emrine ait uretim verisi bulunamadi.")
        sys.exit()

    df2_is_emri['GERCEK_ISKO'] = 1 - (df2_is_emri['RED_SIRA_SERI_NO_TOPLAM'] / (df2_is_emri['IS_EMRI_BASLANGIC_MIKTARI'] - df2_is_emri['NOKSAN_MIKTARI']))
    df2_is_emri['ISKO_10'] = df2_is_emri['GERCEK_ISKO'] * 10
    df2_is_emri = df2_is_emri[df2_is_emri['ISKO_10'] > 0]
    df2_is_emri['LN_ISKO'] = np.log(df2_is_emri['ISKO_10'])

    sirali_ln_degerleri = df2_is_emri['LN_ISKO'].sort_values().reset_index(drop=True)
    eski_risk_siniri = sirali_ln_degerleri.quantile(k_degeri, interpolation='linear')
    

    eski_ortalama = df2_is_emri['LN_ISKO'].mean()
    eski_std = df2_is_emri['LN_ISKO'].std(ddof=1) if len(df2_is_emri) > 1 else 0.1


    df2['GERCEK_ISKO'] = 1 - (df2['RED_SIRA_SERI_NO_TOPLAM'] / (df2['IS_EMRI_BASLANGIC_MIKTARI'] - df2['NOKSAN_MIKTARI']))
    df2['ISKO_10'] = df2['GERCEK_ISKO'] * 10
    

    df_merged = pd.merge(
        df1[
            [
                'IS_EMRI',
                '_IS_EMRI_SIRA',
                'KSYM_SORUMLUSU',
                'PROSES_SORUMLUSU',
                'TASARIM_SORUMLUSU'
            ]
        ],
        df2[
            [
                'IS_EMRI',
                '_IS_EMRI_SIRA',
                'ISKO_10',
                'GERCEK_ISKO',
                '_ZAMAN_INDEX'
            ]
        ],
        on=['IS_EMRI', '_IS_EMRI_SIRA'],
        how='inner',
        validate='one_to_one'
    )
    df_merged = df_merged.dropna(subset=['KSYM_SORUMLUSU', 'PROSES_SORUMLUSU', 'TASARIM_SORUMLUSU'])
    df_merged = df_merged[df_merged['ISKO_10'] > 0]
    df_merged['LN_ISKO'] = np.log(df_merged['ISKO_10'])
    
    df_is_emri_merged = df_merged[df_merged['IS_EMRI'] == secilen_is_emri].copy()

    df1_is_emri_kayit = int((df1['IS_EMRI'] == secilen_is_emri).sum())
    df2_is_emri_kayit = int((df2['IS_EMRI'] == secilen_is_emri).sum())
    eslesen_is_emri_kayit = len(df_is_emri_merged)

    if df1_is_emri_kayit != df2_is_emri_kayit:
        print(
            f"[UYARI] {secilen_is_emri} is emrinde Sentetik Veri 1'de "
            f"{df1_is_emri_kayit}, Sentetik Veri 2'de {df2_is_emri_kayit} "
            f"kayit var. Yalnizca ilk {eslesen_is_emri_kayit} sira "
            "bire bir eslestirildi; fazla kayitlar kullanilmadi."
        )
    
    if df_is_emri_merged.empty:
        print(f"HATA: {secilen_is_emri} numarali is emrine ait takim eslesmesi bulunamadi.")
        sys.exit()



    rol_kolonlari_optimizasyon = {
        'KSYM': 'KSYM_SORUMLUSU',
        'PROSES': 'PROSES_SORUMLUSU',
        'TASARIM': 'TASARIM_SORUMLUSU'
    }

    rol_istatistikleri = {}

    for rol_adi, rol_kolonu in rol_kolonlari_optimizasyon.items():
        rol_df = (
            df_merged[[rol_kolonu, 'LN_ISKO', 'GERCEK_ISKO']]
            .dropna(subset=[rol_kolonu, 'LN_ISKO', 'GERCEK_ISKO'])
            .copy()
        )

        rol_df[rol_kolonu] = rol_df[rol_kolonu].astype(str).str.strip()
        rol_df = rol_df[rol_df[rol_kolonu] != '']

        istatistik = (
            rol_df.groupby(rol_kolonu)
            .agg(
                ln_mean=('LN_ISKO', 'mean'),
                ln_std=('LN_ISKO', 'std'),
                isko_mean=('GERCEK_ISKO', 'mean'),
                isko_std=('GERCEK_ISKO', 'std'),
                kayit_sayisi=('LN_ISKO', 'count')
            )
        )

        rol_tipik_std = float(istatistik['ln_std'].median())

        if not np.isfinite(rol_tipik_std) or rol_tipik_std <= 0:
            rol_tipik_std = float(df_merged['LN_ISKO'].std(ddof=1))

        if not np.isfinite(rol_tipik_std) or rol_tipik_std <= 0:
            rol_tipik_std = 0.1

        istatistik['ln_std'] = (
            pd.to_numeric(istatistik['ln_std'], errors='coerce')
            .replace([np.inf, -np.inf], np.nan)
            .fillna(rol_tipik_std)
            .clip(lower=1e-6)
        )


        guven = (istatistik['kayit_sayisi'] / 5.0).clip(upper=1.0)

        istatistik['duzeltilmis_varyans'] = (
            guven * (istatistik['ln_std'] ** 2) +
            (1.0 - guven) * (rol_tipik_std ** 2)
        )

        istatistik['duzeltilmis_std'] = np.sqrt(
            istatistik['duzeltilmis_varyans']
        )

        isko_tipik_std = float(istatistik['isko_std'].median())
        if not np.isfinite(isko_tipik_std) or isko_tipik_std <= 0:
            isko_tipik_std = float(df_merged['GERCEK_ISKO'].std(ddof=1))
        if not np.isfinite(isko_tipik_std) or isko_tipik_std <= 0:
            isko_tipik_std = 0.05

        istatistik['isko_std'] = (
            pd.to_numeric(istatistik['isko_std'], errors='coerce')
            .replace([np.inf, -np.inf], np.nan)
            .fillna(isko_tipik_std)
            .clip(lower=1e-6)
        )
        istatistik['isko_duzeltilmis_varyans'] = (
            guven * (istatistik['isko_std'] ** 2) +
            (1.0 - guven) * (isko_tipik_std ** 2)
        )
        istatistik['isko_duzeltilmis_std'] = np.sqrt(
            istatistik['isko_duzeltilmis_varyans']
        )

        rol_istatistikleri[rol_adi] = istatistik


    def is_emri_rol_adaylarini_getir(rol_kolonu, rol_adi):
        adaylar = (
            df_is_emri_merged[rol_kolonu]
            .dropna()
            .astype(str)
            .str.strip()
        )
        adaylar = sorted(
            kisi for kisi in adaylar.unique().tolist()
            if kisi and kisi.lower() != 'nan'
        )


        uygun_adaylar = [
            kisi for kisi in adaylar
            if kisi in rol_istatistikleri[rol_adi].index
        ]

        if not uygun_adaylar:
            raise RuntimeError(
                f"{secilen_is_emri} is emrinde {rol_adi} rolu icin "
                "Markowitz optimizasyonuna uygun calisan bulunamadi."
            )

        return uygun_adaylar

    ksym_adaylari = is_emri_rol_adaylarini_getir(
        'KSYM_SORUMLUSU',
        'KSYM'
    )
    proses_adaylari = is_emri_rol_adaylarini_getir(
        'PROSES_SORUMLUSU',
        'PROSES'
    )
    tasarim_adaylari = is_emri_rol_adaylarini_getir(
        'TASARIM_SORUMLUSU',
        'TASARIM'
    )


    korelasyon_katsayisi = 0.20


    hedef_isko = float(df_merged['GERCEK_ISKO'].quantile(0.75))
    hedef_isko = float(np.clip(hedef_isko, 0.0, 1.0))

    en_iyi_sonuc = None
    kombinasyon_sayisi = 0
    uygun_kombinasyon_sayisi = 0

    def hedef_isko_markowitz_agirliklari(C, isko_ortalamalari, hedef):
        """
        min w C w^T
        s.t. sum(w)=1, w@isko_ortalamalari=hedef, 0<=w_i<=1
        """
        C = np.asarray(C, dtype=float)
        isko_ortalamalari = np.asarray(isko_ortalamalari, dtype=float)

        if not np.all(np.isfinite(C)) or not np.all(np.isfinite(isko_ortalamalari)):
            return None

        alt = float(np.min(isko_ortalamalari))
        ust = float(np.max(isko_ortalamalari))
        if hedef < alt - 1e-10 or hedef > ust + 1e-10:
            return None

        def varyans_amaci(w):
            return float(w @ C @ w.T)

        sonuc = minimize(
            varyans_amaci,
            x0=np.array([1 / 3, 1 / 3, 1 / 3], dtype=float),
            method='SLSQP',
            bounds=[(0.0, 1.0)] * 3,
            constraints=[
                {'type': 'eq', 'fun': lambda w: float(np.sum(w) - 1.0)},
                {'type': 'eq', 'fun': lambda w: float(w @ isko_ortalamalari - hedef)}
            ],
            options={'ftol': 1e-12, 'maxiter': 1000, 'disp': False}
        )

        if not sonuc.success:
            return None

        w = np.clip(np.asarray(sonuc.x, dtype=float), 0.0, 1.0)
        toplam = float(w.sum())
        if not np.isfinite(toplam) or toplam <= 0:
            return None
        w = w / toplam

        if abs(float(w @ isko_ortalamalari) - hedef) > 1e-5:
            return None
        return w

    for ksym_kisi in ksym_adaylari:
        ksym_stat = rol_istatistikleri['KSYM'].loc[ksym_kisi]

        for proses_kisi in proses_adaylari:
            proses_stat = rol_istatistikleri['PROSES'].loc[proses_kisi]

            for tasarim_kisi in tasarim_adaylari:
                tasarim_stat = rol_istatistikleri['TASARIM'].loc[tasarim_kisi]
                kombinasyon_sayisi += 1

                takim_isko_ortalamalari = np.array([
                    float(ksym_stat['isko_mean']),
                    float(proses_stat['isko_mean']),
                    float(tasarim_stat['isko_mean'])
                ])
                takim_isko_stdleri = np.array([
                    float(ksym_stat['isko_duzeltilmis_std']),
                    float(proses_stat['isko_duzeltilmis_std']),
                    float(tasarim_stat['isko_duzeltilmis_std'])
                ])

                C_isko_aday = np.outer(takim_isko_stdleri, takim_isko_stdleri) * korelasyon_katsayisi
                np.fill_diagonal(C_isko_aday, takim_isko_stdleri ** 2)

                aday_agirliklar = hedef_isko_markowitz_agirliklari(
                    C_isko_aday, takim_isko_ortalamalari, hedef_isko
                )
                if aday_agirliklar is None:
                    continue

                uygun_kombinasyon_sayisi += 1
                aday_isko_varyans = float(aday_agirliklar @ C_isko_aday @ aday_agirliklar.T)
                aday_isko_std = float(np.sqrt(max(aday_isko_varyans, 0.0)))
                aday_isko_ortalama = float(aday_agirliklar @ takim_isko_ortalamalari)

                takim_ln_ortalamalari = np.array([
                    float(ksym_stat['ln_mean']),
                    float(proses_stat['ln_mean']),
                    float(tasarim_stat['ln_mean'])
                ])
                takim_ln_stdleri = np.array([
                    float(ksym_stat['duzeltilmis_std']),
                    float(proses_stat['duzeltilmis_std']),
                    float(tasarim_stat['duzeltilmis_std'])
                ])

                C_ln_aday = np.outer(takim_ln_stdleri, takim_ln_stdleri) * korelasyon_katsayisi
                np.fill_diagonal(C_ln_aday, takim_ln_stdleri ** 2)

                aday_ln_varyans = float(aday_agirliklar @ C_ln_aday @ aday_agirliklar.T)
                aday_ln_std = float(np.sqrt(max(aday_ln_varyans, 0.0)))
                aday_ln_ortalama = float(aday_agirliklar @ takim_ln_ortalamalari)
                aday_risk_siniri = float(
                    stats.norm.ppf(
                        k_degeri,
                        loc=aday_ln_ortalama,
                        scale=max(aday_ln_std, 1e-9)
                    )
                )

                aday_anahtar = (
                    round(aday_isko_varyans, 12),
                    str(ksym_kisi),
                    str(proses_kisi),
                    str(tasarim_kisi)
                )

                if en_iyi_sonuc is None or aday_anahtar < en_iyi_sonuc['anahtar']:
                    en_iyi_sonuc = {
                        'anahtar': aday_anahtar,
                        'ksym': str(ksym_kisi),
                        'proses': str(proses_kisi),
                        'tasarim': str(tasarim_kisi),
                        'ortalama': aday_isko_ortalama,
                        'varyans': aday_isko_varyans,
                        'std': aday_isko_std,
                        'risk_siniri': aday_risk_siniri,
                        'risk_ortalama': aday_ln_ortalama,
                        'risk_varyans': aday_ln_varyans,
                        'risk_std': aday_ln_std,
                        'C_takim': C_isko_aday,
                        'C_risk': C_ln_aday,
                        'agirliklar': aday_agirliklar
                    }

    if en_iyi_sonuc is None:
        raise RuntimeError(
            "Takim kombinasyonlari arasindan optimum sonuc bulunamadi."
        )

    secilen_ksym = en_iyi_sonuc['ksym']
    secilen_proses = en_iyi_sonuc['proses']
    secilen_tasarim = en_iyi_sonuc['tasarim']
    takim = [secilen_ksym, secilen_proses, secilen_tasarim]

    yeni_takim_ortalama = en_iyi_sonuc['ortalama']
    yeni_takim_varyans = en_iyi_sonuc['varyans']
    yeni_std_sapma = en_iyi_sonuc['std']
    yeni_risk_siniri = en_iyi_sonuc['risk_siniri']
    yeni_risk_ortalama = en_iyi_sonuc['risk_ortalama']
    yeni_risk_varyans = en_iyi_sonuc['risk_varyans']
    yeni_risk_std_sapma = en_iyi_sonuc['risk_std']
    C_takim = en_iyi_sonuc['C_takim']
    C_risk = en_iyi_sonuc['C_risk']
    W_takim = en_iyi_sonuc['agirliklar']


    secilen_kisi_gecmis_isko_ortalamalari_opt = [
        float(
            rol_istatistikleri['KSYM']
            .loc[secilen_ksym, 'isko_mean']
        ),
        float(
            rol_istatistikleri['PROSES']
            .loc[secilen_proses, 'isko_mean']
        ),
        float(
            rol_istatistikleri['TASARIM']
            .loc[secilen_tasarim, 'isko_mean']
        )
    ]

    print(
        "[BILGI] Takim ve ISKO kayitlari ayni is emri icindeki "
        "gorunme sirasina gore bire bir eslestirildi."
    )
    print(
        f"[BILGI] {kombinasyon_sayisi} takim kombinasyonu birlikte "
        f"degerlendirildi."
    )
    print(
        f"[BILGI] Hedef normal ISKO: %{hedef_isko * 100:.2f}; "
        f"bu hedefi saglayan {uygun_kombinasyon_sayisi} kombinasyon bulundu."
    )
    print(
        "[BILGI] Kisitli Markowitz agirliklari "
        f"(KSYM / Proses / Tasarim): "
        f"{W_takim[0]:.6f} / {W_takim[1]:.6f} / {W_takim[2]:.6f}"
    )


    def secilen_kisinin_kategorisini_bul(df_is_emri, rol_kolonu, secilen_kisi):
        seri = df_is_emri[rol_kolonu].dropna().astype(str).str.strip()
        seri = seri[seri != '']

        sayim = seri.value_counts().reset_index()
        sayim.columns = ['Kisi', 'Calisma_Sayisi']

        if sayim.empty:
            return "Bilinmiyor"

        sayim = sayim.sort_values(
            ['Calisma_Sayisi', 'Kisi'],
            ascending=[True, True]
        ).reset_index(drop=True)

        n = len(sayim)
        junior_bitis = int(np.ceil(n / 3))
        mid_bitis = int(np.ceil(2 * n / 3))

        juniorlar = sayim.iloc[:junior_bitis]['Kisi'].tolist()
        midler = sayim.iloc[junior_bitis:mid_bitis]['Kisi'].tolist()
        seniorlar = sayim.iloc[mid_bitis:]['Kisi'].tolist()

        secilen_kisi = str(secilen_kisi).strip()

        if secilen_kisi in juniorlar:
            return "Junior"
        if secilen_kisi in midler:
            return "Mid"
        if secilen_kisi in seniorlar:
            return "Senior"

        return "Bilinmiyor"

    secilen_ksym_kategori = secilen_kisinin_kategorisini_bul(
        df_is_emri_merged, 'KSYM_SORUMLUSU', secilen_ksym
    )
    secilen_proses_kategori = secilen_kisinin_kategorisini_bul(
        df_is_emri_merged, 'PROSES_SORUMLUSU', secilen_proses
    )
    secilen_tasarim_kategori = secilen_kisinin_kategorisini_bul(
        df_is_emri_merged, 'TASARIM_SORUMLUSU', secilen_tasarim
    )



    gecmis_varyans = float(eski_std ** 2)
    markowitz_takim_beklenen_varyans = float(yeni_risk_varyans)
    yeni_std_sapma = float(yeni_risk_std_sapma)
    varyans_farki = gecmis_varyans - markowitz_takim_beklenen_varyans
    varyans_azalis_orani = ((varyans_farki / gecmis_varyans) * 100) if gecmis_varyans > 0 else 0.0

    fark = yeni_risk_siniri - eski_risk_siniri


    gecmis_isko_ortalama = float(df2_is_emri['GERCEK_ISKO'].mean())


    secilen_kisi_gecmis_isko_ortalamalari = (
        secilen_kisi_gecmis_isko_ortalamalari_opt
    )
    markowitz_takim_gecmis_isko_ortalamasi = float(
        np.mean(secilen_kisi_gecmis_isko_ortalamalari)
    )


    takim_kayitlari = df1[
        [
            'IS_EMRI',
            '_IS_EMRI_SIRA',
            'KSYM_SORUMLUSU',
            'PROSES_SORUMLUSU',
            'TASARIM_SORUMLUSU'
        ]
    ].copy()

    ml_df = pd.merge(
        df2.copy(),
        takim_kayitlari,
        on=['IS_EMRI', '_IS_EMRI_SIRA'],
        how='left',
        validate='one_to_one'
    )

    ml_df = ml_df.replace([np.inf, -np.inf], np.nan)
    ml_df = ml_df[
        ml_df['GERCEK_ISKO'].notna() &
        (ml_df['GERCEK_ISKO'] >= 0) &
        (ml_df['GERCEK_ISKO'] <= 1)
    ].copy()


    egitim_df = ml_df[ml_df['IS_EMRI'] != secilen_is_emri].copy()
    tahmin_df = ml_df[ml_df['IS_EMRI'] == secilen_is_emri].copy()

    if tahmin_df.empty:
        tahmin_df = df2_is_emri.copy()
        tahmin_df['KSYM_SORUMLUSU'] = secilen_ksym
        tahmin_df['PROSES_SORUMLUSU'] = secilen_proses
        tahmin_df['TASARIM_SORUMLUSU'] = secilen_tasarim
    else:

        tahmin_df['KSYM_SORUMLUSU'] = secilen_ksym
        tahmin_df['PROSES_SORUMLUSU'] = secilen_proses
        tahmin_df['TASARIM_SORUMLUSU'] = secilen_tasarim

    kategorik_adaylar = [
        'Direktörlükler',
        'GMY',
        'IS_EMRI_TAMAMLANMA_ADRESI',
        'IS_EMRI_TIPI',
        'KALEM_REVIZYONU',
        'PROJE_ADI',
        'PROJE_KODU',
        'STOK_KODU',
        'STOK_TANIMI',
        'Tüm_Üretim_Hatları',
        'KSYM_SORUMLUSU',
        'PROSES_SORUMLUSU',
        'TASARIM_SORUMLUSU'
    ]


    sayisal_adaylar = [
        'IS_EMRI_BASLANGIC_MIKTARI'
    ]

    kategorik_kolonlar = [
        kolon for kolon in kategorik_adaylar
        if kolon in egitim_df.columns and kolon in tahmin_df.columns
    ]
    sayisal_kolonlar = [
        kolon for kolon in sayisal_adaylar
        if kolon in egitim_df.columns and kolon in tahmin_df.columns
    ]

    rol_kolonlari = [
        'KSYM_SORUMLUSU',
        'PROSES_SORUMLUSU',
        'TASARIM_SORUMLUSU'
    ]

    def takim_anahtari(df):
        return (
            df['KSYM_SORUMLUSU'].fillna('Bilinmiyor').astype(str).str.strip() + '|' +
            df['PROSES_SORUMLUSU'].fillna('Bilinmiyor').astype(str).str.strip() + '|' +
            df['TASARIM_SORUMLUSU'].fillna('Bilinmiyor').astype(str).str.strip()
        )

    def kucultulmus_gecmis_referansi(referans_df, hedef_df, alpha=5.0):
        """
        Az kaydi olan kisilerin ortalamasini genel ortalamaya yaklastirir.
        Boylece tek/az kayitli calisanlarin tesadufi yuksek veya dusuk ISKO
        degerleri tahmini asiri etkilemez.
        """
        referans_df = referans_df.copy()
        hedef_df = hedef_df.copy()

        genel_ortalama = float(referans_df['GERCEK_ISKO'].mean())
        if pd.isna(genel_ortalama):
            genel_ortalama = gecmis_isko_ortalama

        rol_referanslari = []
        rol_sayilari = []

        for rol in rol_kolonlari:
            istatistik = (
                referans_df.groupby(rol, dropna=False)['GERCEK_ISKO']
                .agg(['sum', 'count'])
            )

            kucultulmus_ortalama = (
                istatistik['sum'] + alpha * genel_ortalama
            ) / (
                istatistik['count'] + alpha
            )

            hedef_kisiler = hedef_df[rol].fillna('Bilinmiyor').astype(str).str.strip()
            rol_ort = hedef_kisiler.map(kucultulmus_ortalama).fillna(genel_ortalama)
            rol_sayi = hedef_kisiler.map(istatistik['count']).fillna(0)

            rol_referanslari.append(rol_ort.to_numpy(dtype=float))
            rol_sayilari.append(rol_sayi.to_numpy(dtype=float))

        rol_referansi = np.mean(np.vstack(rol_referanslari), axis=0)
        toplam_rol_kaydi = np.sum(np.vstack(rol_sayilari), axis=0)

        referans_df['_TAKIM_ANAHTARI'] = takim_anahtari(referans_df)
        hedef_takim_anahtari = takim_anahtari(hedef_df)

        takim_istatistik = (
            referans_df.groupby('_TAKIM_ANAHTARI')['GERCEK_ISKO']
            .agg(['sum', 'count'])
        )

        takim_kucultulmus_ortalama = (
            takim_istatistik['sum'] + alpha * genel_ortalama
        ) / (
            takim_istatistik['count'] + alpha
        )

        rol_referansi_serisi = pd.Series(
            rol_referansi,
            index=hedef_df.index,
            dtype=float
        )

        birebir_takim_ort = (
            hedef_takim_anahtari
            .map(takim_kucultulmus_ortalama)
            .fillna(rol_referansi_serisi)
            .to_numpy(dtype=float)
        )
        birebir_takim_sayi = (
            hedef_takim_anahtari
            .map(takim_istatistik['count'])
            .fillna(0)
            .to_numpy(dtype=float)
        )


        takim_guveni = birebir_takim_sayi / (birebir_takim_sayi + alpha)
        hibrit_referans = (
            takim_guveni * birebir_takim_ort +
            (1 - takim_guveni) * rol_referansi
        )

        return (
            np.clip(hibrit_referans, 0, 1),
            toplam_rol_kaydi,
            birebir_takim_sayi
        )

    def model_girdisi_hazirla(df, sayisal_doldurma=None):
        X = df[kategorik_kolonlar + sayisal_kolonlar].copy()

        for kolon in kategorik_kolonlar:
            X[kolon] = (
                X[kolon]
                .fillna('Bilinmiyor')
                .astype(str)
                .str.strip()
                .replace('', 'Bilinmiyor')
            )

        if sayisal_doldurma is None:
            sayisal_doldurma = {}

        for kolon in sayisal_kolonlar:
            X[kolon] = pd.to_numeric(X[kolon], errors='coerce')
            if kolon not in sayisal_doldurma:
                medyan = X[kolon].median()
                sayisal_doldurma[kolon] = (
                    float(medyan) if pd.notna(medyan) else 0.0
                )
            X[kolon] = X[kolon].fillna(sayisal_doldurma[kolon])

        return X, sayisal_doldurma

    def catboost_modeli_olustur():
        from catboost import CatBoostRegressor
        return CatBoostRegressor(
            iterations=180,
            depth=4,
            learning_rate=0.03,
            loss_function='RMSE',
            eval_metric='MAE',
            l2_leaf_reg=7,
            random_seed=42,
            random_strength=0.5,
            verbose=False,
            allow_writing_files=False
        )

    def yedek_model_olustur():
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import OrdinalEncoder
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.ensemble import RandomForestRegressor

        kategorik_pipeline = Pipeline([
            ('eksik', SimpleImputer(strategy='most_frequent')),
            ('kodla', OrdinalEncoder(
                handle_unknown='use_encoded_value',
                unknown_value=-1
            ))
        ])

        sayisal_pipeline = Pipeline([
            ('eksik', SimpleImputer(strategy='median'))
        ])

        on_isleme = ColumnTransformer([
            ('kategorik', kategorik_pipeline, kategorik_kolonlar),
            ('sayisal', sayisal_pipeline, sayisal_kolonlar)
        ])

        return Pipeline([
            ('on_isleme', on_isleme),
            ('model', RandomForestRegressor(
                n_estimators=250,
                max_depth=6,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1
            ))
        ])

    def modeli_uydur_ve_tahmin_et(X_train, y_train, X_test):
        try:
            model = catboost_modeli_olustur()
            kategorik_indeksler = [
                X_train.columns.get_loc(kolon)
                for kolon in kategorik_kolonlar
            ]
            model.fit(
                X_train,
                y_train,
                cat_features=kategorik_indeksler
            )
            tahmin = model.predict(X_test)
            return np.asarray(tahmin, dtype=float), model, "CatBoostRegressor"
        except ImportError:
            model = yedek_model_olustur()
            model.fit(X_train, y_train)
            tahmin = model.predict(X_test)
            return np.asarray(tahmin, dtype=float), model, "RandomForestRegressor (CatBoost yedegi)"

    def makine_ogrenmesi_isko_tahmini():
        from sklearn.model_selection import GroupKFold
        from sklearn.metrics import mean_absolute_error

        minimum_kayit = 25
        grup_sayisi = egitim_df['IS_EMRI'].nunique()

        if len(egitim_df) < minimum_kayit or grup_sayisi < 3:
            alt = max(0.0, markowitz_takim_gecmis_isko_ortalamasi - 0.10)
            ust = min(1.0, markowitz_takim_gecmis_isko_ortalamasi + 0.10)
            return {
                'tahmin': markowitz_takim_gecmis_isko_ortalamasi,
                'alt_sinir': alt,
                'ust_sinir': ust,
                'mae': np.nan,
                'model_adi': 'Yetersiz veri - gecmis takim ortalamasi',
                'hibrit_agirlik': 1.0,
                'egitim_kayit_sayisi': len(egitim_df),
                'egitim_is_emri_sayisi': grup_sayisi,
                'takim_referansi': markowitz_takim_gecmis_isko_ortalamasi,
                'rol_gecmis_kayit_sayisi': 0,
                'birebir_takim_kayit_sayisi': 0
            }

        y = egitim_df['GERCEK_ISKO'].astype(float).to_numpy()
        gruplar = egitim_df['IS_EMRI'].to_numpy()

        n_splits = min(4, grup_sayisi)
        group_kfold = GroupKFold(n_splits=n_splits)

        oof_model_tahmini = np.full(len(egitim_df), np.nan)
        oof_gecmis_referansi = np.full(len(egitim_df), np.nan)
        kullanilan_model_adlari = []

        for egitim_indeks, dogrulama_indeks in group_kfold.split(
            egitim_df,
            y,
            groups=gruplar
        ):
            fold_egitim = egitim_df.iloc[egitim_indeks].copy()
            fold_dogrulama = egitim_df.iloc[dogrulama_indeks].copy()

            X_egitim, doldurma = model_girdisi_hazirla(fold_egitim)
            X_dogrulama, _ = model_girdisi_hazirla(
                fold_dogrulama,
                sayisal_doldurma=doldurma
            )

            fold_tahmini, _, model_adi = modeli_uydur_ve_tahmin_et(
                X_egitim,
                fold_egitim['GERCEK_ISKO'].astype(float),
                X_dogrulama
            )

            fold_referansi, _, _ = kucultulmus_gecmis_referansi(
                fold_egitim,
                fold_dogrulama
            )

            oof_model_tahmini[dogrulama_indeks] = np.clip(fold_tahmini, 0, 1)
            oof_gecmis_referansi[dogrulama_indeks] = fold_referansi
            kullanilan_model_adlari.append(model_adi)

        gecerli = (
            np.isfinite(oof_model_tahmini) &
            np.isfinite(oof_gecmis_referansi)
        )

        if not np.any(gecerli):
            raise RuntimeError("Capraz dogrulama tahminleri olusturulamadi.")

        y_gecerli = y[gecerli]
        model_gecerli = oof_model_tahmini[gecerli]
        referans_gecerli = oof_gecmis_referansi[gecerli]


        aday_agirliklar = np.arange(0.0, 0.81, 0.10)
        en_iyi_agirlik = 0.0
        en_iyi_mae = np.inf
        en_iyi_oof = model_gecerli.copy()

        for gecmis_agirligi in aday_agirliklar:
            hibrit_oof = (
                (1 - gecmis_agirligi) * model_gecerli +
                gecmis_agirligi * referans_gecerli
            )
            mae = mean_absolute_error(y_gecerli, hibrit_oof)

            if mae < en_iyi_mae:
                en_iyi_mae = float(mae)
                en_iyi_agirlik = float(gecmis_agirligi)
                en_iyi_oof = hibrit_oof

        X_tam_egitim, tam_doldurma = model_girdisi_hazirla(egitim_df)
        X_tahmin, _ = model_girdisi_hazirla(
            tahmin_df,
            sayisal_doldurma=tam_doldurma
        )

        ham_tahminler, _, son_model_adi = modeli_uydur_ve_tahmin_et(
            X_tam_egitim,
            egitim_df['GERCEK_ISKO'].astype(float),
            X_tahmin
        )

        ham_model_tahmini = float(np.mean(np.clip(ham_tahminler, 0, 1)))

        (
            tahmin_referanslari,
            rol_gecmis_sayilari,
            birebir_takim_sayilari
        ) = kucultulmus_gecmis_referansi(
            egitim_df,
            tahmin_df
        )

        takim_referansi = float(np.mean(tahmin_referanslari))
        rol_gecmis_kayit_sayisi = int(np.max(rol_gecmis_sayilari))
        birebir_takim_kayit_sayisi = int(np.max(birebir_takim_sayilari))

        nihai_tahmin = float(np.clip(
            (1 - en_iyi_agirlik) * ham_model_tahmini +
            en_iyi_agirlik * takim_referansi,
            0,
            1
        ))

        mutlak_hatalar = np.abs(y_gecerli - en_iyi_oof)
        hata_marji = float(np.quantile(mutlak_hatalar, 0.90))
        alt_sinir = float(np.clip(nihai_tahmin - hata_marji, 0, 1))
        ust_sinir = float(np.clip(nihai_tahmin + hata_marji, 0, 1))

        return {
            'tahmin': nihai_tahmin,
            'alt_sinir': alt_sinir,
            'ust_sinir': ust_sinir,
            'mae': en_iyi_mae,
            'model_adi': son_model_adi,
            'hibrit_agirlik': en_iyi_agirlik,
            'egitim_kayit_sayisi': len(egitim_df),
            'egitim_is_emri_sayisi': grup_sayisi,
            'takim_referansi': takim_referansi,
            'rol_gecmis_kayit_sayisi': rol_gecmis_kayit_sayisi,
            'birebir_takim_kayit_sayisi': birebir_takim_kayit_sayisi
        }

    ml_sonuc = makine_ogrenmesi_isko_tahmini()

    tahmini_gelecek_isko = ml_sonuc['tahmin']
    ml_tahmin_alt_sinir = ml_sonuc['alt_sinir']
    ml_tahmin_ust_sinir = ml_sonuc['ust_sinir']
    ml_cv_mae = ml_sonuc['mae']
    ml_model_adi = ml_sonuc['model_adi']
    ml_hibrit_agirlik = ml_sonuc['hibrit_agirlik']
    ml_egitim_kayit_sayisi = ml_sonuc['egitim_kayit_sayisi']
    ml_egitim_is_emri_sayisi = ml_sonuc['egitim_is_emri_sayisi']
    ml_takim_referansi = ml_sonuc['takim_referansi']
    ml_rol_gecmis_kayit_sayisi = ml_sonuc['rol_gecmis_kayit_sayisi']
    ml_birebir_takim_kayit_sayisi = ml_sonuc['birebir_takim_kayit_sayisi']

    isko_tahmin_yontemi = (
        f"{ml_model_adi} + kucultulmus gecmis performans hibriti"
    )
    isko_fark = tahmini_gelecek_isko - gecmis_isko_ortalama


    grafik_yolu = ANA_DIZIN / "risk_grafik.png"

    fig = plt.figure(figsize=(16, 9), facecolor='#F3F5F8')
    ana = fig.add_axes([0, 0, 1, 1])
    ana.set_xlim(0, 1)
    ana.set_ylim(0, 1)
    ana.axis('off')

    lacivert = '#0B2545'
    mavi = '#174A7E'
    yesil = '#1F7A4D'
    altin = '#A87516'
    metin = '#172033'
    soluk = '#5F6B7A'
    cizgi = '#D7DDE5'
    beyaz = '#FFFFFF'
    panel = '#FFFFFF'
    yumusak = '#F7F9FC'

    def yuvarlak_kutu(x, y, w, h, dolgu=beyaz, kenar=cizgi, kalinlik=1.0, yaricap=0.012):
        parca = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f'round,pad=0.004,rounding_size={yaricap}',
            facecolor=dolgu,
            edgecolor=kenar,
            linewidth=kalinlik
        )
        ana.add_patch(parca)
        return parca

    def bolum_basligi(x, y, w, baslik, sira):
        ana.text(x, y, baslik, ha='left', va='center', fontsize=11.5,
                 fontweight='bold', color=lacivert)
        ana.text(x + w, y, sira, ha='right', va='center', fontsize=9, color=soluk)
        ana.add_line(Line2D([x, x + w], [y - 0.018, y - 0.018], color=cizgi, linewidth=1))

    def metrik_karti(x, y, w, h, baslik, deger, vurgu=lacivert):
        yuvarlak_kutu(x, y, w, h, dolgu=yumusak, kenar=cizgi, yaricap=0.009)
        ana.text(x + w / 2, y + h - 0.018, baslik,
                 ha='center', va='top', fontsize=7.4,
                 color=soluk, fontweight='bold')
        ana.text(x + w / 2, y + 0.020, deger,
                 ha='center', va='bottom', fontsize=15.2,
                 color=vurgu, fontweight='bold')

    ana.add_patch(Rectangle((0, 0.91), 1, 0.09, facecolor=lacivert, edgecolor='none'))
    ana.text(0.045, 0.957, 'ROKETSAN', color='white', fontsize=21,
             fontweight='bold', ha='left', va='center')
    ana.text(0.185, 0.957, 'KARAR DESTEK SISTEMI', color='#C7D7E8',
             fontsize=11.5, fontweight='bold', ha='left', va='center')
    ana.text(0.955, 0.957, 'KISITLI MARKOWITZ + MAKINE OGRENMESI', color='white',
             fontsize=12, fontweight='bold', ha='right', va='center')
    ana.text(0.955, 0.929, 'Model sonuc ozeti', color='#C7D7E8',
             fontsize=9, ha='right', va='center')

    yuvarlak_kutu(0.035, 0.855, 0.93, 0.042, dolgu=beyaz, kenar=cizgi, yaricap=0.006)
    ust_bilgiler = [
        ('IS EMRI', str(secilen_is_emri)),
        ('RISK DUZEYI', f'%{k_degeri * 100:.0f}'),
        ('MODEL', 'Kisitli Markowitz + CatBoost'),
        ('RAPOR', 'Kurumsal analiz ozeti')
    ]
    ust_x = [0.055, 0.285, 0.47, 0.72]
    for sira, ((etiket, deger), x) in enumerate(zip(ust_bilgiler, ust_x)):
        ana.text(x, 0.878, etiket, fontsize=7.7, color=soluk,
                 fontweight='bold', va='center')
        ana.text(x + 0.075, 0.878, deger, fontsize=9.7, color=metin,
                 fontweight='bold', va='center')
        if sira < 3:
            ana.add_line(Line2D([x + 0.19, x + 0.19], [0.863, 0.889], color=cizgi, linewidth=1))

    yuvarlak_kutu(0.035, 0.47, 0.39, 0.36, dolgu=panel, kenar=cizgi)
    yuvarlak_kutu(0.445, 0.47, 0.52, 0.36, dolgu=panel, kenar=cizgi)
    yuvarlak_kutu(0.035, 0.12, 0.56, 0.325, dolgu=panel, kenar=cizgi)
    yuvarlak_kutu(0.615, 0.12, 0.35, 0.325, dolgu=panel, kenar=cizgi)

    bolum_basligi(0.055, 0.79, 0.35, 'SECILEN OPTIMAL TAKIM', '01')
    takim_bilgileri = [
        ('KSYM', secilen_ksym, secilen_ksym_kategori),
        ('PROSES', secilen_proses, secilen_proses_kategori),
        ('TASARIM', secilen_tasarim, secilen_tasarim_kategori)
    ]
    for sira, (rol, kisi, kidem_etiketi) in enumerate(takim_bilgileri):
        x = 0.055 + sira * 0.115
        yuvarlak_kutu(x, 0.565, 0.102, 0.18, dolgu=yumusak, kenar=cizgi, yaricap=0.01)
        ana.text(x + 0.051, 0.718, rol, ha='center', fontsize=8.5,
                 color=soluk, fontweight='bold')
        ana.add_patch(Circle((x + 0.051, 0.677), 0.021, facecolor=lacivert, edgecolor='none'))
        ana.add_patch(FancyBboxPatch(
            (x + 0.027, 0.625), 0.048, 0.035,
            boxstyle='round,pad=0.004,rounding_size=0.012',
            facecolor=lacivert, edgecolor='none'
        ))
        ana.text(x + 0.051, 0.598, kisi, ha='center', fontsize=10.5,
                 color=metin, fontweight='bold')
        ana.text(x + 0.051, 0.575, kidem_etiketi, ha='center', fontsize=8.5,
                 color=yesil, fontweight='bold')

    takim_notu = 'Kisitli Markowitz modeli, girilen is emrinde calismis adaylar arasindan\ntum rol kombinasyonlarini degerlendirip hedef normal ISKO degerini saglayanlar arasindan en dusuk performans varyansli takimi onermistir.'
    ana.text(0.055, 0.515, takim_notu, fontsize=8.5, color=soluk,
             va='top', linespacing=1.25)

    bolum_basligi(0.465, 0.79, 0.48, 'RISK VE VARYANS KARSILASTIRMASI', '02')
    metrik_karti(0.465, 0.678, 0.113, 0.082, 'GECMIS RISK', f'{eski_risk_siniri:.4f}', lacivert)
    metrik_karti(0.590, 0.678, 0.113, 0.082, 'YENI RISK', f'{yeni_risk_siniri:.4f}', yesil)
    metrik_karti(0.715, 0.678, 0.113, 0.082, 'GECMIS VARYANS', f'{gecmis_varyans:.4f}', lacivert)
    metrik_karti(0.840, 0.678, 0.105, 0.082, 'TAKIM VARYANSI', f'{markowitz_takim_beklenen_varyans:.4f}', yesil)

    yuvarlak_kutu(0.465, 0.515, 0.205, 0.13, dolgu='#EDF7F1', kenar='#BFD9C9')
    ana.text(0.480, 0.612, 'VARYANS AZALISI', fontsize=8.5,
             color=yesil, fontweight='bold')
    ana.text(0.480, 0.552, f'%{varyans_azalis_orani:.2f}', fontsize=25,
             color=yesil, fontweight='bold')
    ana.text(0.612, 0.557, '↓', fontsize=27, color=yesil,
             fontweight='bold', ha='center')

    yuvarlak_kutu(0.685, 0.515, 0.26, 0.13, dolgu=yumusak, kenar=cizgi)
    ana.text(0.700, 0.612, 'RISK IYILESMESI', fontsize=8.5,
             color=soluk, fontweight='bold')
    ana.text(0.700, 0.557, f'+{fark:.4f}', fontsize=21,
             color=mavi, fontweight='bold')
    ana.text(0.910, 0.535, f'Beklenen std: {yeni_std_sapma:.4f}',
             fontsize=8.5, color=soluk, ha='right')

    bolum_basligi(0.055, 0.405, 0.52, 'ISKO PERFORMANS OZETI', '03')
    isko_kartlari = [
        ('GECMIS ISKO', gecmis_isko_ortalama, lacivert),
        ('TAKIM GECMISI', markowitz_takim_gecmis_isko_ortalamasi, mavi),
        ('ML TAHMINI', tahmini_gelecek_isko, yesil)
    ]
    for sira, (etiket, deger, renk) in enumerate(isko_kartlari):
        x = 0.055 + sira * 0.17
        yuvarlak_kutu(x, 0.305, 0.155, 0.075, dolgu=yumusak, kenar=cizgi, yaricap=0.009)
        ana.text(x + 0.0775, 0.359, etiket, ha='center', va='center',
                 fontsize=7.7, color=soluk, fontweight='bold')
        ana.text(x + 0.0775, 0.327, f'%{deger * 100:.2f}', ha='center', va='center',
                 fontsize=16.5, color=renk, fontweight='bold')

    ax_isko = fig.add_axes([0.070, 0.155, 0.49, 0.125])
    isko_etiketleri = ['Gecmis', 'Takim gecmisi', 'ML tahmini']
    isko_degerleri = [
        gecmis_isko_ortalama * 100,
        markowitz_takim_gecmis_isko_ortalamasi * 100,
        tahmini_gelecek_isko * 100
    ]
    cubuklar = ax_isko.bar([0, 1, 2], isko_degerleri,
                           color=[lacivert, mavi, yesil], width=0.55)
    ax_isko.set_ylim(0, max(65, max(isko_degerleri) * 1.22))
    ax_isko.set_xticks([0, 1, 2])
    ax_isko.set_xticklabels(isko_etiketleri, fontsize=8.5)
    ax_isko.set_yticks([0, 20, 40, 60])
    ax_isko.tick_params(axis='y', labelsize=8)
    ax_isko.grid(axis='y', alpha=0.2, linestyle='--')
    ax_isko.set_axisbelow(True)
    for kenar in ['top', 'right', 'left']:
        ax_isko.spines[kenar].set_visible(False)
    ax_isko.spines['bottom'].set_color(cizgi)
    for cubuk, deger in zip(cubuklar, isko_degerleri):
        ax_isko.text(cubuk.get_x() + cubuk.get_width() / 2,
                     cubuk.get_height() + 1.4,
                     f'%{deger:.2f}',
                     ha='center', fontsize=8.5,
                     fontweight='bold', color=metin)

    bolum_basligi(0.635, 0.405, 0.31, 'MODEL GUVENI VE TAHMIN BILGISI', '04')
    ml_mae_metin = f'{ml_cv_mae * 100:.2f} puan' if pd.notna(ml_cv_mae) else 'Hesaplanamadi'
    model_satirlari = [
        ('Kullanilan model', ml_model_adi),
        ('Tahmin araligi', f'%{ml_tahmin_alt_sinir * 100:.2f} - %{ml_tahmin_ust_sinir * 100:.2f}'),
        ('CV MAE', ml_mae_metin),
        ('Gecmis performans agirligi', f'{ml_hibrit_agirlik:.2f}'),
        ('Egitim kaydi / is emri', f'{ml_egitim_kayit_sayisi} / {ml_egitim_is_emri_sayisi}'),
        ('Kisitli Markowitz agirliklari', f'{W_takim[0]:.3f} / {W_takim[1]:.3f} / {W_takim[2]:.3f}')
    ]
    satir_y = 0.355
    for etiket, deger in model_satirlari:
        ana.text(0.635, satir_y, etiket, fontsize=8.5, color=soluk,
                 fontweight='bold', va='center')
        ana.text(0.940, satir_y, deger, fontsize=9, color=metin,
                 fontweight='bold', ha='right', va='center')
        ana.add_line(Line2D([0.635, 0.940], [satir_y - 0.019, satir_y - 0.019],
                            color='#EDF0F4', linewidth=1))
        satir_y -= 0.044

    yuvarlak_kutu(0.635, 0.135, 0.305, 0.055,
                  dolgu='#FFF8E8', kenar='#EAD6A1', yaricap=0.01)
    ana.text(0.650, 0.173, 'DEGERLENDIRME NOTU', fontsize=7.9,
             color=altin, fontweight='bold', va='center')
    ana.text(0.650, 0.150,
             'Tahmin araligi genistir; sonuc karar destegi olarak kullanilmalidir.',
             fontsize=7.5, color=metin, va='center')

    yuvarlak_kutu(0.035, 0.035, 0.93, 0.06,
                  dolgu=lacivert, kenar=lacivert, yaricap=0.01)
    ana.text(0.055, 0.066, 'SONUC', fontsize=9, color='#A8C3DD',
             fontweight='bold', va='center')

    if varyans_farki >= 0:
        sonuc_varyans = f'varyansi %{varyans_azalis_orani:.2f} azaltmistir'
    else:
        sonuc_varyans = f'varyansi %{abs(varyans_azalis_orani):.2f} artirmistir'

    ana.text(
        0.120, 0.066,
        f'Markowitz takimi {sonuc_varyans}; ML modeli gelecekteki ISKO degerini '
        f'%{tahmini_gelecek_isko * 100:.2f} olarak tahmin etmistir.',
        fontsize=10.1, color='white', fontweight='bold', va='center'
    )

    plt.savefig(str(grafik_yolu), dpi=180, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()


    print("-" * 65)
    print(f"[RAPOR] {secilen_is_emri} IS EMRI KARSILASTIRMA SONUCU (k = {k_degeri})")
    print("-" * 65)
    
    print(f"[*] GECMIS DURUM (Rastgele Takimlar):")
    print(f"   -> Eski Riske Maruziyet Siniri : {eski_risk_siniri:.6f}")
    print(f"   -> Gecmis Varyans              : {gecmis_varyans:.6f}")
    print(f"   -> Gecmis Standart Sapma       : {eski_std:.6f}")
    print(f"   -> Gecmis ISKO Ortalamasi      : {gecmis_isko_ortalama:.6f} ({gecmis_isko_ortalama * 100:.2f}%)")
    
    print(f"\n[*] YENI DURUM (Markowitz Ruya Takimi):")
    print(f"   -> Secilen Takim : {secilen_ksym} (KSYM) | {secilen_proses} (Proses) | {secilen_tasarim} (Tasarim)")
    print(f"   -> KSYM Is Emri Deneyimi    : {secilen_ksym_kategori}")
    print(f"   -> Proses Is Emri Deneyimi  : {secilen_proses_kategori}")
    print(f"   -> Tasarim Is Emri Deneyimi : {secilen_tasarim_kategori}")
    print(f"   -> Yeni Riske Maruziyet Siniri : {yeni_risk_siniri:.6f}")
    print(f"   -> Markowitz Takimi Beklenen Varyansi      : {markowitz_takim_beklenen_varyans:.6f}")
    print(f"   -> Markowitz Takimi Beklenen Std. Sapmasi  : {yeni_std_sapma:.6f}")
    print(f"   -> Varyans Farki                            : {varyans_farki:.6f}")
    if varyans_farki > 0:
        print(f"   -> Varyans Azalis Orani                     : %{varyans_azalis_orani:.2f}")
    elif varyans_farki < 0:
        print(f"   -> Varyans Artis Orani                      : %{abs(varyans_azalis_orani):.2f}")
    else:
        print(f"   -> Varyans Degisimi                         : %0.00")
    print(f"   -> Markowitz Takimi Gecmis ISKO Ortalamasi : {markowitz_takim_gecmis_isko_ortalamasi:.6f} ({markowitz_takim_gecmis_isko_ortalamasi * 100:.2f}%)")
    print(f"   -> Markowitz Takimi ML Gelecek ISKO        : {tahmini_gelecek_isko:.6f} ({tahmini_gelecek_isko * 100:.2f}%)")
    print(f"   -> ML Tahmin Araligi                        : {ml_tahmin_alt_sinir:.6f} - {ml_tahmin_ust_sinir:.6f} ({ml_tahmin_alt_sinir * 100:.2f}% - {ml_tahmin_ust_sinir * 100:.2f}%)")
    print(f"   -> Kullanilan Model                         : {ml_model_adi}")
    if pd.notna(ml_cv_mae):
        print(f"   -> Grup Bazli Capraz Dogrulama MAE          : {ml_cv_mae:.6f} ({ml_cv_mae * 100:.2f} puan)")
    else:
        print(f"   -> Grup Bazli Capraz Dogrulama MAE          : Hesaplanamadi")
    print(f"   -> ISKO Tahmin Yontemi                      : {isko_tahmin_yontemi}")

    print("\n[>>] ANALIZ SONUCU:")
    if varyans_farki > 0:
        print(f"   [+] VARYANS AZALDI: Markowitz takimi gecmis duruma gore")
        print(f"       varyansi {varyans_farki:.6f} puan, yani %{varyans_azalis_orani:.2f} azaltti.")
    elif varyans_farki < 0:
        print(f"   [-] VARYANS ARTTI: Markowitz takiminin beklenen varyansi")
        print(f"       gecmis duruma gore {abs(varyans_farki):.6f} puan daha yuksek.")
    else:
        print(f"   [=] VARYANS DEGISMEDI: Gecmis ve takim varyansi ayni.")

    if fark > 0:
        print(f"   [+] YENI DURUM DAHA IYI! Markowitz takimi kalite riskini yukari tasiyarak")
        print(f"       is emrini {fark:.4f} puan daha GUVENLI hale getirdi.")
    elif fark < 0:
        print(f"   [-] YENI DURUM DAHA KOTU! Simule edilen takimin riski")
        print(f"       gecmise gore {abs(fark):.4f} puan DAHA YUKSEK cikti.")
    else:
        print(f"   [=] DURUM DEGISMEDI. Eski ve yeni takimlarin riski birebir ayni.")

    if isko_fark > 0:
        print(f"   [+] ISKO TAHMINI: Markowitz takiminin gelecek ISKO degeri")
        print(f"       gecmis is emri ortalamasindan {isko_fark:.4f} puan daha yuksek beklenmektedir.")
    elif isko_fark < 0:
        print(f"   [-] ISKO TAHMINI: Markowitz takiminin gelecek ISKO degeri")
        print(f"       gecmis is emri ortalamasindan {abs(isko_fark):.4f} puan daha dusuk beklenmektedir.")
    else:
        print(f"   [=] ISKO TAHMINI: Tahmini gelecek ISKO ile gecmis ortalama aynidir.")
        
    print("-" * 65)


    import os
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
        PageBreak,
        Image as RLImage,
        KeepTogether
    )


    def temizle(metin):
        degisimler = {
            'ç': 'c', 'Ç': 'C',
            'ğ': 'g', 'Ğ': 'G',
            'ı': 'i', 'İ': 'I',
            'ö': 'o', 'Ö': 'O',
            'ş': 's', 'Ş': 'S',
            'ü': 'u', 'Ü': 'U'
        }
        for tr, eng in degisimler.items():
            metin = str(metin).replace(tr, eng)
        return metin


    pdf_dosyasi = ANA_DIZIN / f"ROKETSAN_Markowitz_Raporu_{secilen_is_emri}.pdf"

    lacivert_pdf = colors.HexColor('#0B2545')
    yesil_pdf = colors.HexColor('#1F7A4D')
    kirmizi_pdf = colors.HexColor('#B42828')
    gri_pdf = colors.HexColor('#46505F')
    acik_gri_pdf = colors.HexColor('#F3F5F8')
    acik_yesil_pdf = colors.HexColor('#EEF7F1')

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name='RoketsanTitle',
        parent=styles['Title'],
        fontName='Helvetica-Bold',
        fontSize=16,
        leading=20,
        alignment=TA_CENTER,
        textColor=colors.white,
        spaceAfter=0
    ))
    styles.add(ParagraphStyle(
        name='ReportTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=13,
        leading=16,
        alignment=TA_CENTER,
        textColor=lacivert_pdf,
        spaceAfter=5
    ))
    styles.add(ParagraphStyle(
        name='ReportSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=12,
        alignment=TA_CENTER,
        textColor=gri_pdf,
        spaceAfter=8
    ))
    styles.add(ParagraphStyle(
        name='SectionText',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=12,
        textColor=colors.white
    ))
    styles.add(ParagraphStyle(
        name='LabelText',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.6,
        leading=11,
        textColor=gri_pdf
    ))
    styles.add(ParagraphStyle(
        name='ValueText',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.6,
        leading=11,
        textColor=colors.HexColor('#141923')
    ))
    styles.add(ParagraphStyle(
        name='ResultText',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9,
        leading=13,
        textColor=yesil_pdf
    ))

    def pdf_header_footer(canvas, doc):
        canvas.saveState()
        sayfa_no = canvas.getPageNumber()
        genislik, yukseklik = doc.pagesize

        if sayfa_no == 1:
            canvas.setFillColor(lacivert_pdf)
            canvas.rect(15 * mm, yukseklik - 28 * mm, genislik - 30 * mm, 17 * mm, fill=1, stroke=0)
            canvas.setFillColor(colors.white)
            canvas.setFont('Helvetica-Bold', 15)
            canvas.drawCentredString(genislik / 2, yukseklik - 21 * mm, 'ROKETSAN KARAR DESTEK SISTEMI')

        canvas.setStrokeColor(colors.HexColor('#D7DDE5'))
        canvas.line(15 * mm, 13 * mm, genislik - 15 * mm, 13 * mm)
        canvas.setFillColor(colors.HexColor('#787F8A'))
        canvas.setFont('Helvetica', 7.5)
        alt_metin = temizle(
            f"Is Emri: {secilen_is_emri} | "
            f"Is Emri Calisan Havuzu Markowitz Analizi | "
            f"Sayfa {sayfa_no}"
        )
        canvas.drawCentredString(genislik / 2, 8.5 * mm, alt_metin)
        canvas.restoreState()

    def bolum_tablosu(numara, baslik):
        tablo = Table(
            [[Paragraph(temizle(f"{numara}. {baslik}"), styles['SectionText'])]],
            colWidths=[180 * mm]
        )
        tablo.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), lacivert_pdf),
            ('BOX', (0, 0), (-1, -1), 0.5, lacivert_pdf),
            ('LEFTPADDING', (0, 0), (-1, -1), 7),
            ('RIGHTPADDING', (0, 0), (-1, -1), 7),
            ('TOPPADDING', (0, 0), (-1, -1), 5),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ]))
        return tablo

    def bilgi_tablosu(satirlar):
        veri = []
        for etiket, deger, renk in satirlar:
            deger_stili = ParagraphStyle(
                name=f'Deger_{len(veri)}_{id(satirlar)}',
                parent=styles['ValueText'],
                textColor=renk if renk is not None else colors.HexColor('#141923')
            )
            veri.append([
                Paragraph(temizle(etiket), styles['LabelText']),
                Paragraph(temizle(deger), deger_stili)
            ])

        tablo = Table(veri, colWidths=[72 * mm, 108 * mm], hAlign='LEFT')
        tablo.setStyle(TableStyle([
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('GRID', (0, 0), (-1, -1), 0.35, colors.HexColor('#E3E7ED')),
            ('BACKGROUND', (0, 0), (0, -1), acik_gri_pdf),
            ('LEFTPADDING', (0, 0), (-1, -1), 6),
            ('RIGHTPADDING', (0, 0), (-1, -1), 6),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ]))
        return tablo

    doc = SimpleDocTemplate(
        str(pdf_dosyasi),
        pagesize=A4,
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=34 * mm,
        bottomMargin=18 * mm,
        title='ROKETSAN Markowitz Raporu',
        author='ROKETSAN Karar Destek Sistemi'
    )

    story = []
    story.append(Paragraph('Markowitz Risk ve ISKO Optimizasyon Raporu', styles['ReportTitle']))
    story.append(Paragraph(
        temizle(
            f"Is Emri: {secilen_is_emri} &nbsp;&nbsp;&nbsp; "
            f"Risk Duzeyi: %{k_degeri * 100:.2f} &nbsp;&nbsp;&nbsp; "
            "Aday Havuzu: Is Emrinde Calismis Kisiler"
        ),
        styles['ReportSubtitle']
    ))

    story.append(bolum_tablosu(1, 'SECILEN OPTIMAL TAKIM'))
    story.append(Spacer(1, 2.5 * mm))
    story.append(bilgi_tablosu([
        ('KSYM (is emri deneyimi)', f'{secilen_ksym} - {secilen_ksym_kategori}', None),
        ('Proses (is emri deneyimi)', f'{secilen_proses} - {secilen_proses_kategori}', None),
        ('Tasarim (is emri deneyimi)', f'{secilen_tasarim} - {secilen_tasarim_kategori}', None),
        ('Secim kapsami', 'Girilen is emrinde calismis adaylar arasindan Markowitz optimizasyonu', None),
        ('Takim-ISKO eslestirmesi', 'Ayni is emri icindeki gorunme sirasina gore bire bir', None),
        ('Kisitli Markowitz agirliklari (KSYM / Proses / Tasarim)',
         f'{W_takim[0]:.6f} / {W_takim[1]:.6f} / {W_takim[2]:.6f}', None),
    ]))
    story.append(Spacer(1, 4 * mm))

    story.append(bolum_tablosu(2, 'RISK VE VARYANS KARSILASTIRMASI'))
    story.append(Spacer(1, 2.5 * mm))
    story.append(bilgi_tablosu([
        ('Gecmis risk siniri', f'{eski_risk_siniri:.6f}', None),
        ('Markowitz takim risk siniri', f'{yeni_risk_siniri:.6f}', yesil_pdf),
        ('Risk farki', f'{fark:+.6f}', yesil_pdf if fark >= 0 else kirmizi_pdf),
        ('Gecmis varyans', f'{gecmis_varyans:.6f}', None),
        ('Markowitz takim beklenen varyansi', f'{markowitz_takim_beklenen_varyans:.6f}', yesil_pdf),
        ('Varyans farki', f'{varyans_farki:.6f}', None),
        ('Varyans azalis orani' if varyans_farki >= 0 else 'Varyans artis orani',
         f'%{abs(varyans_azalis_orani):.2f}', yesil_pdf if varyans_farki >= 0 else kirmizi_pdf),
    ]))
    story.append(Spacer(1, 4 * mm))

    story.append(bolum_tablosu(3, 'ISKO PERFORMANS VE TAHMIN SONUCLARI'))
    story.append(Spacer(1, 2.5 * mm))
    cv_mae_metin = (
        f'{ml_cv_mae:.6f} ({ml_cv_mae * 100:.2f} puan)'
        if pd.notna(ml_cv_mae)
        else 'Hesaplanamadi'
    )
    story.append(bilgi_tablosu([
        ('Hedef normal ISKO', f'%{hedef_isko * 100:.2f}', yesil_pdf),
        ('Toplam degerlendirilen takim kombinasyonu', str(kombinasyon_sayisi), None),
        ('Hedef ISKO\'yu saglayan kombinasyon', str(uygun_kombinasyon_sayisi), yesil_pdf),
        ('Gecmis ISKO ortalamasi', f'%{gecmis_isko_ortalama * 100:.2f}', None),
        ('Markowitz takim gecmis ISKO ort.', f'%{markowitz_takim_gecmis_isko_ortalamasi * 100:.2f}', None),
        ('Markowitz takim gelecek ISKO tahmini', f'%{tahmini_gelecek_isko * 100:.2f}', yesil_pdf),
        ('Tahmin araligi', f'%{ml_tahmin_alt_sinir * 100:.2f} - %{ml_tahmin_ust_sinir * 100:.2f}', None),
        ('Kullanilan model', ml_model_adi, None),
        ('Capraz dogrulama MAE', cv_mae_metin, None),
        ('Gecmis performans agirligi', f'{ml_hibrit_agirlik:.2f}', None),
        ('Kucultulmus takim referansi', f'%{ml_takim_referansi * 100:.2f}', None),
        ('Egitim kaydi / is emri', f'{ml_egitim_kayit_sayisi} / {ml_egitim_is_emri_sayisi}', None),
        ('Rol gecmis kayit sayisi', str(ml_rol_gecmis_kayit_sayisi), None),
        ('Birebir takim kayit sayisi', str(ml_birebir_takim_kayit_sayisi), None),
    ]))
    story.append(Spacer(1, 4 * mm))

    story.append(bolum_tablosu(4, 'MUHENDISLIK DEGERLENDIRMESI'))
    story.append(Spacer(1, 2.5 * mm))

    hedef_degerlendirmesi = (
        f'Markowitz optimizasyonunda hedef normal ISKO %{hedef_isko * 100:.2f} olarak '
        f'belirlenmis; toplam {kombinasyon_sayisi} takim kombinasyonundan '
        f'{uygun_kombinasyon_sayisi} tanesi bu hedefi saglamistir.'
    )

    if fark > 0:
        risk_degerlendirmesi = (
            f'Girilen is emrinde calismis adaylar arasindan secilen Markowitz takimi, '
            f'kalite riskini gecmise gore {fark:.4f} puan daha guvenli bir seviyeye tasimistir.'
        )
    elif fark < 0:
        risk_degerlendirmesi = (
            f'Girilen is emrinde calismis adaylar arasindan secilen Markowitz takimi, '
            f'gecmise gore {abs(fark):.4f} puan daha riskli bir profil gostermektedir.'
        )
    else:
        risk_degerlendirmesi = 'Markowitz takiminin risk seviyesi, gecmis risk seviyesiyle ayni bulunmustur.'

    if varyans_farki > 0:
        varyans_degerlendirmesi = f'Varyans %{varyans_azalis_orani:.2f} oraninda azalmistir.'
    elif varyans_farki < 0:
        varyans_degerlendirmesi = f'Varyans %{abs(varyans_azalis_orani):.2f} oraninda artmistir.'
    else:
        varyans_degerlendirmesi = 'Varyans degismemistir.'

    if isko_fark > 0:
        isko_degerlendirmesi = (
            f'ML tahminine gore gelecek ISKO degeri, gecmis ortalamanin '
            f'{isko_fark:.4f} puan uzerindedir.'
        )
    elif isko_fark < 0:
        isko_degerlendirmesi = (
            f'ML tahminine gore gelecek ISKO degeri, gecmis ortalamanin '
            f'{abs(isko_fark):.4f} puan altindadir.'
        )
    else:
        isko_degerlendirmesi = 'ML tahminine gore gelecek ISKO degeri, gecmis ortalama ile ayni seviyededir.'

    sonuc_metni = temizle(
        risk_degerlendirmesi + ' ' +
        varyans_degerlendirmesi + ' ' +
        isko_degerlendirmesi
    )

    sonuc_kutusu = Table(
        [[Paragraph(sonuc_metni, styles['ResultText'])]],
        colWidths=[180 * mm]
    )
    sonuc_kutusu.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), acik_yesil_pdf),
        ('BOX', (0, 0), (-1, -1), 0.8, colors.HexColor('#BFD9C9')),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 7),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 7),
    ]))
    story.append(sonuc_kutusu)

    story.append(PageBreak())
    story.append(Paragraph(
        'Is Emri Calisan Havuzu Markowitz Analizi - Kurumsal Gorsel Ozet',
        styles['ReportTitle']
    ))
    story.append(Spacer(1, 4 * mm))

    if grafik_yolu.exists():
        gorsel = RLImage(str(grafik_yolu))
        azami_genislik = 180 * mm
        azami_yukseklik = 235 * mm
        oran = min(
            azami_genislik / float(gorsel.imageWidth),
            azami_yukseklik / float(gorsel.imageHeight)
        )
        gorsel.drawWidth = float(gorsel.imageWidth) * oran
        gorsel.drawHeight = float(gorsel.imageHeight) * oran
        gorsel.hAlign = 'CENTER'
        story.append(gorsel)
    else:
        story.append(Paragraph(
            temizle(f'Kurumsal gorsel bulunamadi: {grafik_yolu}'),
            styles['ResultText']
        ))

    doc.build(
        story,
        onFirstPage=pdf_header_footer,
        onLaterPages=pdf_header_footer
    )

    if not pdf_dosyasi.exists():
        raise FileNotFoundError(
            f"PDF dosyasi olusturulamadi: {pdf_dosyasi}"
        )

    print(f"[BILGI] PDF dosyasi hazir: {pdf_dosyasi}")

    try:
        os.startfile(str(pdf_dosyasi))
    except Exception:
        import subprocess
        subprocess.Popen(
            ['cmd.exe', '/c', 'start', '', str(pdf_dosyasi)],
            creationflags=getattr(
                subprocess,
                'CREATE_NO_WINDOW',
                0
            )
        )

except Exception as e:
    print(f"\n[HATA] Beklenmeyen bir hata olustu: {e}")
