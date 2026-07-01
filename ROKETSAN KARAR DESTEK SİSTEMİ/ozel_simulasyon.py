import sys
from pathlib import Path
import pandas as pd
import numpy as np
import scipy.stats as stats
from scipy.optimize import minimize
import warnings
import re
import unicodedata
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle
from matplotlib.lines import Line2D

warnings.filterwarnings('ignore')

def kisi_metni_duzelt(deger):
    if pd.isna(deger):
        return np.nan

    metin = unicodedata.normalize("NFKC", str(deger))
    metin = metin.replace("\u00a0", " ")

    for tire in ("‐", "‑", "‒", "–", "—", "−"):
        metin = metin.replace(tire, "-")

    metin = re.sub(r"\s+", " ", metin).strip()
    return metin

ANA_DIZIN = Path(__file__).resolve().parent
file_path = ANA_DIZIN / "Random_Sentetik3.xlsx"

if not file_path.exists():
    print(f"[HATA] Excel dosyasi bulunamadi: {file_path}")
    sys.exit(1)

print(f"[BILGI] Veri kaynagi: {file_path}")

try:

    if len(sys.argv) >= 6:
        secilen_is_emri = int(sys.argv[1])
        k_degeri = float(sys.argv[2])
        sec_ksym = kisi_metni_duzelt(sys.argv[3])
        sec_proses = kisi_metni_duzelt(sys.argv[4])
        sec_tasarim = kisi_metni_duzelt(sys.argv[5])
    else:
        print("[HATA] Access'ten eksik veri geldi.")
        sys.exit(1)

    takim = [sec_ksym, sec_proses, sec_tasarim]

    df1 = pd.read_excel(str(file_path), sheet_name="Sentetik Veri 1")
    df2 = pd.read_excel(str(file_path), sheet_name="Sentetik Veri 2")

    df1.columns = df1.columns.astype(str).str.strip()
    df2.columns = df2.columns.astype(str).str.strip()

    rol_kolonlari_temizleme = [
        'KSYM_SORUMLUSU',
        'PROSES_SORUMLUSU',
        'TASARIM_SORUMLUSU'
    ]

    for rol_kolonu in rol_kolonlari_temizleme:
        if rol_kolonu in df1.columns:
            df1[rol_kolonu] = df1[rol_kolonu].map(kisi_metni_duzelt)

    is_emri_kolonu1 = 'IS_EMRI' if 'IS_EMRI' in df1.columns else 'İŞ EMRİ'
    is_emri_kolonu2 = 'IS_EMRI' if 'IS_EMRI' in df2.columns else 'İŞ EMRİ'
    df1.rename(columns={is_emri_kolonu1: 'IS_EMRI'}, inplace=True)
    df2.rename(columns={is_emri_kolonu2: 'IS_EMRI'}, inplace=True)

    df1['IS_EMRI'] = pd.to_numeric(df1['IS_EMRI'], errors='coerce').fillna(-1).astype(int)
    df2['IS_EMRI'] = pd.to_numeric(df2['IS_EMRI'], errors='coerce').fillna(-1).astype(int)


    df1['_IS_EMRI_SIRA'] = df1.groupby('IS_EMRI', sort=False).cumcount()
    df2['_IS_EMRI_SIRA'] = df2.groupby('IS_EMRI', sort=False).cumcount()
    df2['_ZAMAN_INDEX'] = np.arange(len(df2))

    df1_is_emri_ham = df1[df1['IS_EMRI'] == secilen_is_emri].copy()
    df2_is_emri = df2[df2['IS_EMRI'] == secilen_is_emri].copy()

    if df1_is_emri_ham.empty or df2_is_emri.empty:
        print(
            f"[HATA] {secilen_is_emri} numarali is emri "
            "Sentetik Veri 1 ve Sentetik Veri 2 sayfalarinin ikisinde birden bulunamadi."
        )
        sys.exit(1)

    df2_is_emri['GERCEK_ISKO'] = 1 - (
        df2_is_emri['RED_SIRA_SERI_NO_TOPLAM'] /
        (df2_is_emri['IS_EMRI_BASLANGIC_MIKTARI'] - df2_is_emri['NOKSAN_MIKTARI'])
    )
    df2_is_emri['ISKO_10'] = df2_is_emri['GERCEK_ISKO'] * 10
    df2_is_emri = df2_is_emri[df2_is_emri['ISKO_10'] > 0]
    df2_is_emri['LN_ISKO'] = np.log(df2_is_emri['ISKO_10'])

    sirali_ln_degerleri = df2_is_emri['LN_ISKO'].sort_values().reset_index(drop=True)
    eski_risk_siniri = sirali_ln_degerleri.quantile(k_degeri, interpolation='linear')

    eski_ortalama = df2_is_emri['LN_ISKO'].mean()
    eski_std = df2_is_emri['LN_ISKO'].std(ddof=1) if len(df2_is_emri) > 1 else 0.1

    df2['GERCEK_ISKO'] = 1 - (
        df2['RED_SIRA_SERI_NO_TOPLAM'] /
        (df2['IS_EMRI_BASLANGIC_MIKTARI'] - df2['NOKSAN_MIKTARI'])
    )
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


    df1_is_emri = df1_is_emri_ham.copy()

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
        print(f"[HATA] {secilen_is_emri} numarali is emri icin takim verisi bulunamadi.")
        sys.exit(1)


    def is_emrinde_rol_dogrula(df_is_emri, rol_kolonu, secilen_kisi, rol_adi):
        rol_kisileri = (
            df_is_emri[rol_kolonu]
            .dropna()
            .map(kisi_metni_duzelt)
        )

        rol_kisileri = {
            kisi.casefold(): kisi
            for kisi in rol_kisileri.tolist()
            if isinstance(kisi, str) and kisi
        }

        secilen_kisi = kisi_metni_duzelt(secilen_kisi)
        secilen_anahtar = secilen_kisi.casefold()

        if secilen_anahtar not in rol_kisileri:
            print(
                f"\n[HATA] {secilen_kisi}, {secilen_is_emri} numarali "
                f"is emrinde {rol_adi} rolunde bulunamadi."
            )
            print(
                "Access ComboBox listesinin ayni Excel dosyasina bagli "
                "tablolardan beslendigini kontrol edin."
            )
            sys.exit(1)


    is_emrinde_rol_dogrula(
        df1_is_emri,
        'KSYM_SORUMLUSU',
        sec_ksym,
        'KSYM'
    )
    is_emrinde_rol_dogrula(
        df1_is_emri,
        'PROSES_SORUMLUSU',
        sec_proses,
        'Proses'
    )
    is_emrinde_rol_dogrula(
        df1_is_emri,
        'TASARIM_SORUMLUSU',
        sec_tasarim,
        'Tasarim'
    )


    def secilen_kisinin_kategorisini_bul(df_is_emri, rol_kolonu, secilen_kisi):
        seri = df_is_emri[rol_kolonu].dropna().astype(str).str.strip()
        seri = seri[seri != '']

        sayim = seri.value_counts().reset_index()
        sayim.columns = ['Kisi', 'Calisma_Sayisi']

        if sayim.empty:
            return 'Bilinmiyor'

        sayim = sayim.sort_values(['Calisma_Sayisi', 'Kisi'], ascending=[True, True]).reset_index(drop=True)

        n = len(sayim)
        junior_bitis = int(np.ceil(n / 3))
        mid_bitis = int(np.ceil(2 * n / 3))

        juniorlar = sayim.iloc[:junior_bitis]['Kisi'].tolist()
        midler = sayim.iloc[junior_bitis:mid_bitis]['Kisi'].tolist()
        seniorlar = sayim.iloc[mid_bitis:]['Kisi'].tolist()

        secilen_kisi = str(secilen_kisi).strip()
        if secilen_kisi in juniorlar:
            return 'Junior'
        if secilen_kisi in midler:
            return 'Mid'
        if secilen_kisi in seniorlar:
            return 'Senior'
        return 'Bilinmiyor'

    secilen_ksym_kategori = secilen_kisinin_kategorisini_bul(df1_is_emri, 'KSYM_SORUMLUSU', sec_ksym)
    secilen_proses_kategori = secilen_kisinin_kategorisini_bul(df1_is_emri, 'PROSES_SORUMLUSU', sec_proses)
    secilen_tasarim_kategori = secilen_kisinin_kategorisini_bul(df1_is_emri, 'TASARIM_SORUMLUSU', sec_tasarim)



    rol_kolonlari_ozel = {
        'KSYM': 'KSYM_SORUMLUSU',
        'Proses': 'PROSES_SORUMLUSU',
        'Tasarim': 'TASARIM_SORUMLUSU'
    }
    secilen_rol_kisileri = {
        'KSYM': sec_ksym,
        'Proses': sec_proses,
        'Tasarim': sec_tasarim
    }

    rol_istatistikleri_ozel = {}

    for rol_adi, rol_kolonu in rol_kolonlari_ozel.items():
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

        tipik_std = float(istatistik['ln_std'].median())
        if not np.isfinite(tipik_std) or tipik_std <= 0:
            tipik_std = float(df_merged['LN_ISKO'].std(ddof=1))
        if not np.isfinite(tipik_std) or tipik_std <= 0:
            tipik_std = 0.1

        istatistik['ln_std'] = (
            pd.to_numeric(istatistik['ln_std'], errors='coerce')
            .replace([np.inf, -np.inf], np.nan)
            .fillna(tipik_std)
            .clip(lower=1e-6)
        )

        guven = (istatistik['kayit_sayisi'] / 5.0).clip(upper=1.0)
        istatistik['duzeltilmis_varyans'] = (
            guven * (istatistik['ln_std'] ** 2) +
            (1.0 - guven) * (tipik_std ** 2)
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

        secilen_kisi = secilen_rol_kisileri[rol_adi]
        if secilen_kisi not in istatistik.index:
            raise RuntimeError(
                f"{secilen_kisi} icin {rol_adi} rolunde gecmis "
                "performans istatistigi bulunamadi."
            )

        rol_istatistikleri_ozel[rol_adi] = istatistik


    hedef_isko = float(df_merged['GERCEK_ISKO'].quantile(0.75))
    hedef_isko = float(np.clip(hedef_isko, 0.0, 1.0))

    isko_ortalamalari = np.array([
        float(rol_istatistikleri_ozel['KSYM'].loc[sec_ksym, 'isko_mean']),
        float(rol_istatistikleri_ozel['Proses'].loc[sec_proses, 'isko_mean']),
        float(rol_istatistikleri_ozel['Tasarim'].loc[sec_tasarim, 'isko_mean'])
    ])

    isko_std_degerleri = np.array([
        float(rol_istatistikleri_ozel['KSYM'].loc[sec_ksym, 'isko_duzeltilmis_std']),
        float(rol_istatistikleri_ozel['Proses'].loc[sec_proses, 'isko_duzeltilmis_std']),
        float(rol_istatistikleri_ozel['Tasarim'].loc[sec_tasarim, 'isko_duzeltilmis_std'])
    ])

    C_isko = np.outer(isko_std_degerleri, isko_std_degerleri) * 0.20
    np.fill_diagonal(C_isko, isko_std_degerleri ** 2)


    uygulanabilir_alt = float(np.min(isko_ortalamalari))
    uygulanabilir_ust = float(np.max(isko_ortalamalari))
    uygulanan_hedef_isko = float(
        np.clip(hedef_isko, uygulanabilir_alt, uygulanabilir_ust)
    )
    hedef_ayarlandi = not np.isclose(
        uygulanan_hedef_isko,
        hedef_isko,
        atol=1e-10
    )

    def isko_varyans_amaci(w):
        return float(w @ C_isko @ w.T)

    optimizasyon = minimize(
        isko_varyans_amaci,
        x0=np.array([1 / 3, 1 / 3, 1 / 3], dtype=float),
        method='SLSQP',
        bounds=[(0.0, 1.0)] * 3,
        constraints=[
            {
                'type': 'eq',
                'fun': lambda w: float(np.sum(w) - 1.0)
            },
            {
                'type': 'eq',
                'fun': lambda w: float(
                    w @ isko_ortalamalari - uygulanan_hedef_isko
                )
            }
        ],
        options={
            'ftol': 1e-12,
            'maxiter': 1000,
            'disp': False
        }
    )

    if not optimizasyon.success:
        raise RuntimeError(
            f"Manuel takim icin hedef ISKO Markowitz agirliklari "
            f"hesaplanamadi: {optimizasyon.message}"
        )

    W_takim = np.clip(
        np.asarray(optimizasyon.x, dtype=float),
        0.0,
        1.0
    )
    agirlik_toplami = float(W_takim.sum())
    if not np.isfinite(agirlik_toplami) or agirlik_toplami <= 0:
        raise RuntimeError("Manuel takim icin gecersiz Markowitz agirliklari olustu.")
    W_takim = W_takim / agirlik_toplami

    if abs(float(W_takim @ isko_ortalamalari) - uygulanan_hedef_isko) > 1e-5:
        raise RuntimeError("Markowitz agirliklari hedef normal ISKO kisitini saglamadi.")

    yeni_takim_ortalama = float(W_takim @ isko_ortalamalari)
    yeni_takim_varyans = float(W_takim @ C_isko @ W_takim.T)
    yeni_isko_std_sapma = float(np.sqrt(max(yeni_takim_varyans, 0.0)))


    ln_ortalamalari = np.array([
        float(rol_istatistikleri_ozel['KSYM'].loc[sec_ksym, 'ln_mean']),
        float(rol_istatistikleri_ozel['Proses'].loc[sec_proses, 'ln_mean']),
        float(rol_istatistikleri_ozel['Tasarim'].loc[sec_tasarim, 'ln_mean'])
    ])

    ln_std_degerleri = np.array([
        float(rol_istatistikleri_ozel['KSYM'].loc[sec_ksym, 'duzeltilmis_std']),
        float(rol_istatistikleri_ozel['Proses'].loc[sec_proses, 'duzeltilmis_std']),
        float(rol_istatistikleri_ozel['Tasarim'].loc[sec_tasarim, 'duzeltilmis_std'])
    ])

    C_takim = np.outer(ln_std_degerleri, ln_std_degerleri) * 0.20
    np.fill_diagonal(C_takim, ln_std_degerleri ** 2)

    yeni_risk_ortalama = float(W_takim @ ln_ortalamalari)
    yeni_risk_varyans = float(W_takim @ C_takim @ W_takim.T)
    yeni_std_sapma = float(np.sqrt(max(yeni_risk_varyans, 0.0)))
    yeni_risk_siniri = float(
        stats.norm.ppf(
            k_degeri,
            loc=yeni_risk_ortalama,
            scale=max(yeni_std_sapma, 1e-9)
        )
    )

    fark = yeni_risk_siniri - eski_risk_siniri
    gecmis_varyans = float(eski_std ** 2)
    ozel_takim_beklenen_varyans = float(yeni_risk_varyans)
    varyans_farki = gecmis_varyans - ozel_takim_beklenen_varyans
    varyans_azalis_orani = ((varyans_farki / gecmis_varyans) * 100) if gecmis_varyans > 0 else 0.0


    gecmis_isko_ortalama = float(df2_is_emri['GERCEK_ISKO'].mean())
    secilen_kisi_gecmis_isko_ortalamalari = [
        float(rol_istatistikleri_ozel['KSYM'].loc[sec_ksym, 'isko_mean']),
        float(rol_istatistikleri_ozel['Proses'].loc[sec_proses, 'isko_mean']),
        float(rol_istatistikleri_ozel['Tasarim'].loc[sec_tasarim, 'isko_mean'])
    ]
    ozel_takim_gecmis_isko_ortalamasi = float(np.mean(secilen_kisi_gecmis_isko_ortalamalari))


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
        tahmin_df['KSYM_SORUMLUSU'] = sec_ksym
        tahmin_df['PROSES_SORUMLUSU'] = sec_proses
        tahmin_df['TASARIM_SORUMLUSU'] = sec_tasarim
    else:
        tahmin_df['KSYM_SORUMLUSU'] = sec_ksym
        tahmin_df['PROSES_SORUMLUSU'] = sec_proses
        tahmin_df['TASARIM_SORUMLUSU'] = sec_tasarim

    kategorik_adaylar = [
        'Direktörlükler', 'GMY', 'IS_EMRI_TAMAMLANMA_ADRESI', 'IS_EMRI_TIPI',
        'KALEM_REVIZYONU', 'PROJE_ADI', 'PROJE_KODU', 'STOK_KODU',
        'STOK_TANIMI', 'Tüm_Üretim_Hatları', 'KSYM_SORUMLUSU',
        'PROSES_SORUMLUSU', 'TASARIM_SORUMLUSU'
    ]
    sayisal_adaylar = ['IS_EMRI_BASLANGIC_MIKTARI']

    kategorik_kolonlar = [c for c in kategorik_adaylar if c in egitim_df.columns and c in tahmin_df.columns]
    sayisal_kolonlar = [c for c in sayisal_adaylar if c in egitim_df.columns and c in tahmin_df.columns]
    rol_kolonlari = ['KSYM_SORUMLUSU', 'PROSES_SORUMLUSU', 'TASARIM_SORUMLUSU']

    def takim_anahtari(df):
        return (
            df['KSYM_SORUMLUSU'].fillna('Bilinmiyor').astype(str).str.strip() + '|' +
            df['PROSES_SORUMLUSU'].fillna('Bilinmiyor').astype(str).str.strip() + '|' +
            df['TASARIM_SORUMLUSU'].fillna('Bilinmiyor').astype(str).str.strip()
        )

    def kucultulmus_gecmis_referansi(referans_df, hedef_df, alpha=5.0):
        referans_df = referans_df.copy()
        hedef_df = hedef_df.copy()

        genel_ortalama = float(referans_df['GERCEK_ISKO'].mean())
        if pd.isna(genel_ortalama):
            genel_ortalama = gecmis_isko_ortalama

        rol_referanslari = []
        rol_sayilari = []

        for rol in rol_kolonlari:
            istatistik = referans_df.groupby(rol, dropna=False)['GERCEK_ISKO'].agg(['sum', 'count'])
            kucultulmus_ortalama = (istatistik['sum'] + alpha * genel_ortalama) / (istatistik['count'] + alpha)

            hedef_kisiler = hedef_df[rol].fillna('Bilinmiyor').astype(str).str.strip()
            rol_ort = hedef_kisiler.map(kucultulmus_ortalama).fillna(genel_ortalama)
            rol_sayi = hedef_kisiler.map(istatistik['count']).fillna(0)

            rol_referanslari.append(rol_ort.to_numpy(dtype=float))
            rol_sayilari.append(rol_sayi.to_numpy(dtype=float))

        rol_referansi = np.mean(np.vstack(rol_referanslari), axis=0)
        toplam_rol_kaydi = np.sum(np.vstack(rol_sayilari), axis=0)

        referans_df['_TAKIM_ANAHTARI'] = takim_anahtari(referans_df)
        hedef_takim_anahtari = takim_anahtari(hedef_df)

        takim_istatistik = referans_df.groupby('_TAKIM_ANAHTARI')['GERCEK_ISKO'].agg(['sum', 'count'])
        takim_kucultulmus_ortalama = (takim_istatistik['sum'] + alpha * genel_ortalama) / (takim_istatistik['count'] + alpha)

        rol_referansi_serisi = pd.Series(rol_referansi, index=hedef_df.index, dtype=float)

        birebir_takim_ort = hedef_takim_anahtari.map(takim_kucultulmus_ortalama).fillna(rol_referansi_serisi).to_numpy(dtype=float)
        birebir_takim_sayi = hedef_takim_anahtari.map(takim_istatistik['count']).fillna(0).to_numpy(dtype=float)

        takim_guveni = birebir_takim_sayi / (birebir_takim_sayi + alpha)
        hibrit_referans = takim_guveni * birebir_takim_ort + (1 - takim_guveni) * rol_referansi

        return np.clip(hibrit_referans, 0, 1), toplam_rol_kaydi, birebir_takim_sayi

    def model_girdisi_hazirla(df, sayisal_doldurma=None):
        X = df[kategorik_kolonlar + sayisal_kolonlar].copy()

        for kolon in kategorik_kolonlar:
            X[kolon] = X[kolon].fillna('Bilinmiyor').astype(str).str.strip().replace('', 'Bilinmiyor')

        if sayisal_doldurma is None:
            sayisal_doldurma = {}

        for kolon in sayisal_kolonlar:
            X[kolon] = pd.to_numeric(X[kolon], errors='coerce')
            if kolon not in sayisal_doldurma:
                medyan = X[kolon].median()
                sayisal_doldurma[kolon] = float(medyan) if pd.notna(medyan) else 0.0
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
            ('kodla', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
        ])
        sayisal_pipeline = Pipeline([('eksik', SimpleImputer(strategy='median'))])

        on_isleme = ColumnTransformer([
            ('kategorik', kategorik_pipeline, kategorik_kolonlar),
            ('sayisal', sayisal_pipeline, sayisal_kolonlar)
        ])

        return Pipeline([
            ('on_isleme', on_isleme),
            ('model', RandomForestRegressor(
                n_estimators=250, max_depth=6, min_samples_leaf=3,
                random_state=42, n_jobs=-1
            ))
        ])

    def modeli_uydur_ve_tahmin_et(X_train, y_train, X_test):
        try:
            model = catboost_modeli_olustur()
            kategorik_indeksler = [X_train.columns.get_loc(kolon) for kolon in kategorik_kolonlar]
            model.fit(X_train, y_train, cat_features=kategorik_indeksler)
            tahmin = model.predict(X_test)
            return np.asarray(tahmin, dtype=float), model, 'CatBoostRegressor'
        except Exception:
            try:
                model = yedek_model_olustur()
                model.fit(X_train, y_train)
                tahmin = model.predict(X_test)
                return np.asarray(tahmin, dtype=float), model, 'RandomForestRegressor (CatBoost yedegi)'
            except Exception:
                tahmin = np.repeat(float(np.mean(y_train)), len(X_test))
                return np.asarray(tahmin, dtype=float), None, 'Basit Ortalama Tahmini'

    def makine_ogrenmesi_isko_tahmini():
        try:
            from sklearn.model_selection import GroupKFold
            from sklearn.metrics import mean_absolute_error
        except Exception:
            alt = max(0.0, ozel_takim_gecmis_isko_ortalamasi - 0.10)
            ust = min(1.0, ozel_takim_gecmis_isko_ortalamasi + 0.10)
            return {
                'tahmin': ozel_takim_gecmis_isko_ortalamasi,
                'alt_sinir': alt,
                'ust_sinir': ust,
                'mae': np.nan,
                'model_adi': 'Sklearn yok - gecmis takim ortalamasi',
                'hibrit_agirlik': 1.0,
                'egitim_kayit_sayisi': len(egitim_df),
                'egitim_is_emri_sayisi': egitim_df['IS_EMRI'].nunique(),
                'takim_referansi': ozel_takim_gecmis_isko_ortalamasi,
                'rol_gecmis_kayit_sayisi': 0,
                'birebir_takim_kayit_sayisi': 0
            }

        minimum_kayit = 25
        grup_sayisi = egitim_df['IS_EMRI'].nunique()

        if len(egitim_df) < minimum_kayit or grup_sayisi < 3:
            alt = max(0.0, ozel_takim_gecmis_isko_ortalamasi - 0.10)
            ust = min(1.0, ozel_takim_gecmis_isko_ortalamasi + 0.10)
            return {
                'tahmin': ozel_takim_gecmis_isko_ortalamasi,
                'alt_sinir': alt,
                'ust_sinir': ust,
                'mae': np.nan,
                'model_adi': 'Yetersiz veri - gecmis takim ortalamasi',
                'hibrit_agirlik': 1.0,
                'egitim_kayit_sayisi': len(egitim_df),
                'egitim_is_emri_sayisi': grup_sayisi,
                'takim_referansi': ozel_takim_gecmis_isko_ortalamasi,
                'rol_gecmis_kayit_sayisi': 0,
                'birebir_takim_kayit_sayisi': 0
            }

        y = egitim_df['GERCEK_ISKO'].astype(float).to_numpy()
        gruplar = egitim_df['IS_EMRI'].to_numpy()
        n_splits = min(4, grup_sayisi)
        group_kfold = GroupKFold(n_splits=n_splits)

        oof_model_tahmini = np.full(len(egitim_df), np.nan)
        oof_gecmis_referansi = np.full(len(egitim_df), np.nan)

        for egitim_indeks, dogrulama_indeks in group_kfold.split(egitim_df, y, groups=gruplar):
            fold_egitim = egitim_df.iloc[egitim_indeks].copy()
            fold_dogrulama = egitim_df.iloc[dogrulama_indeks].copy()

            X_egitim, doldurma = model_girdisi_hazirla(fold_egitim)
            X_dogrulama, _ = model_girdisi_hazirla(fold_dogrulama, sayisal_doldurma=doldurma)

            fold_tahmini, _, _ = modeli_uydur_ve_tahmin_et(
                X_egitim, fold_egitim['GERCEK_ISKO'].astype(float), X_dogrulama
            )
            fold_referansi, _, _ = kucultulmus_gecmis_referansi(fold_egitim, fold_dogrulama)

            oof_model_tahmini[dogrulama_indeks] = np.clip(fold_tahmini, 0, 1)
            oof_gecmis_referansi[dogrulama_indeks] = fold_referansi

        gecerli = np.isfinite(oof_model_tahmini) & np.isfinite(oof_gecmis_referansi)
        if not np.any(gecerli):
            raise RuntimeError('Capraz dogrulama tahminleri olusturulamadi.')

        y_gecerli = y[gecerli]
        model_gecerli = oof_model_tahmini[gecerli]
        referans_gecerli = oof_gecmis_referansi[gecerli]

        aday_agirliklar = np.arange(0.0, 0.81, 0.10)
        en_iyi_agirlik = 0.0
        en_iyi_mae = np.inf
        en_iyi_oof = model_gecerli.copy()

        for gecmis_agirligi in aday_agirliklar:
            hibrit_oof = (1 - gecmis_agirligi) * model_gecerli + gecmis_agirligi * referans_gecerli
            mae = mean_absolute_error(y_gecerli, hibrit_oof)
            if mae < en_iyi_mae:
                en_iyi_mae = float(mae)
                en_iyi_agirlik = float(gecmis_agirligi)
                en_iyi_oof = hibrit_oof

        X_tam_egitim, tam_doldurma = model_girdisi_hazirla(egitim_df)
        X_tahmin, _ = model_girdisi_hazirla(tahmin_df, sayisal_doldurma=tam_doldurma)

        ham_tahminler, _, son_model_adi = modeli_uydur_ve_tahmin_et(
            X_tam_egitim, egitim_df['GERCEK_ISKO'].astype(float), X_tahmin
        )
        ham_model_tahmini = float(np.mean(np.clip(ham_tahminler, 0, 1)))

        tahmin_referanslari, rol_gecmis_sayilari, birebir_takim_sayilari = kucultulmus_gecmis_referansi(egitim_df, tahmin_df)
        takim_referansi = float(np.mean(tahmin_referanslari))
        rol_gecmis_kayit_sayisi = int(np.max(rol_gecmis_sayilari))
        birebir_takim_kayit_sayisi = int(np.max(birebir_takim_sayilari))

        nihai_tahmin = float(np.clip(
            (1 - en_iyi_agirlik) * ham_model_tahmini + en_iyi_agirlik * takim_referansi,
            0, 1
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
    isko_fark = tahmini_gelecek_isko - gecmis_isko_ortalama


    grafik_yolu = ANA_DIZIN / "ozel_risk_grafik.png"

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
    turuncu = '#D97706'

    def yuvarlak_kutu(x, y, w, h, dolgu=beyaz, kenar=cizgi, kalinlik=1.0, yaricap=0.012):
        parca = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f'round,pad=0.004,rounding_size={yaricap}',
            facecolor=dolgu, edgecolor=kenar, linewidth=kalinlik
        )
        ana.add_patch(parca)
        return parca

    def bolum_basligi(x, y, w, baslik, sira):
        ana.text(x, y, baslik, ha='left', va='center', fontsize=11.5, fontweight='bold', color=lacivert)
        ana.text(x + w, y, sira, ha='right', va='center', fontsize=9, color=soluk)
        ana.add_line(Line2D([x, x + w], [y - 0.018, y - 0.018], color=cizgi, linewidth=1))

    def metrik_karti(x, y, w, h, baslik, deger, vurgu=lacivert):
        yuvarlak_kutu(x, y, w, h, dolgu=yumusak, kenar=cizgi, yaricap=0.009)
        ana.text(x + w / 2, y + h - 0.018, baslik, ha='center', va='top', fontsize=7.4, color=soluk, fontweight='bold')
        ana.text(x + w / 2, y + 0.020, deger, ha='center', va='bottom', fontsize=15.2, color=vurgu, fontweight='bold')

    ana.add_patch(Rectangle((0, 0.91), 1, 0.09, facecolor=lacivert, edgecolor='none'))
    ana.text(0.045, 0.957, 'ROKETSAN', color='white', fontsize=21, fontweight='bold', ha='left', va='center')
    ana.text(0.185, 0.957, 'OZEL TAKIM SIMULASYONU', color='#C7D7E8', fontsize=11.5, fontweight='bold', ha='left', va='center')
    ana.text(0.955, 0.957, 'RISK + ISKO BEKLENTISI', color='white', fontsize=12, fontweight='bold', ha='right', va='center')
    ana.text(0.955, 0.929, 'Manuel secilen takim analizi', color='#C7D7E8', fontsize=9, ha='right', va='center')

    yuvarlak_kutu(0.035, 0.855, 0.93, 0.042, dolgu=beyaz, kenar=cizgi, yaricap=0.006)
    ust_bilgiler = [
        ('IS EMRI', str(secilen_is_emri)),
        ('RISK DUZEYI', f'%{k_degeri * 100:.0f}'),
        ('ANALIZ', 'Manuel takim + hedef ISKO'),
        ('MODEL', 'Markowitz + Risk + CatBoost')
    ]
    ust_x = [0.055, 0.285, 0.47, 0.72]
    for sira, ((etiket, deger), x) in enumerate(zip(ust_bilgiler, ust_x)):
        ana.text(x, 0.878, etiket, fontsize=7.7, color=soluk, fontweight='bold', va='center')
        ana.text(x + 0.075, 0.878, deger, fontsize=9.7, color=metin, fontweight='bold', va='center')
        if sira < 3:
            ana.add_line(Line2D([x + 0.19, x + 0.19], [0.863, 0.889], color=cizgi, linewidth=1))

    yuvarlak_kutu(0.035, 0.47, 0.39, 0.36, dolgu=panel, kenar=cizgi)
    yuvarlak_kutu(0.445, 0.47, 0.52, 0.36, dolgu=panel, kenar=cizgi)
    yuvarlak_kutu(0.035, 0.12, 0.56, 0.325, dolgu=panel, kenar=cizgi)
    yuvarlak_kutu(0.615, 0.12, 0.35, 0.325, dolgu=panel, kenar=cizgi)

    bolum_basligi(0.055, 0.79, 0.35, 'SECILEN OZEL TAKIM', '01')
    takim_bilgileri = [
        ('KSYM', sec_ksym, secilen_ksym_kategori),
        ('PROSES', sec_proses, secilen_proses_kategori),
        ('TASARIM', sec_tasarim, secilen_tasarim_kategori)
    ]
    for sira, (rol, kisi, kidem_etiketi) in enumerate(takim_bilgileri):
        x = 0.055 + sira * 0.115
        yuvarlak_kutu(x, 0.565, 0.102, 0.18, dolgu=yumusak, kenar=cizgi, yaricap=0.01)
        ana.text(x + 0.051, 0.718, rol, ha='center', fontsize=8.5, color=soluk, fontweight='bold')
        ana.add_patch(Circle((x + 0.051, 0.677), 0.021, facecolor=lacivert, edgecolor='none'))
        ana.add_patch(FancyBboxPatch((x + 0.027, 0.625), 0.048, 0.035,
                                     boxstyle='round,pad=0.004,rounding_size=0.012',
                                     facecolor=lacivert, edgecolor='none'))
        ana.text(x + 0.051, 0.598, kisi, ha='center', fontsize=10.5, color=metin, fontweight='bold')
        ana.text(x + 0.051, 0.575, kidem_etiketi, ha='center', fontsize=8.5, color=yesil, fontweight='bold')

    takim_notu = 'Takim manuel secilmistir. Markowitz agirliklari normal ISKO hedefi altinda hesaplanmistir.\nLN_ISKO yalnizca riske maruziyet siniri ve risk varyansi icin kullanilmistir.'
    ana.text(0.055, 0.515, takim_notu, fontsize=8.5, color=soluk, va='top', linespacing=1.25)

    bolum_basligi(0.465, 0.79, 0.48, 'RISK VE VARYANS KARSILASTIRMASI', '02')
    metrik_karti(0.465, 0.678, 0.113, 0.082, 'GECMIS RISK', f'{eski_risk_siniri:.4f}', lacivert)
    metrik_karti(0.590, 0.678, 0.113, 0.082, 'OZEL TAKIM RISK', f'{yeni_risk_siniri:.4f}', turuncu)
    metrik_karti(0.715, 0.678, 0.113, 0.082, 'GECMIS VARYANS', f'{gecmis_varyans:.4f}', lacivert)
    metrik_karti(0.840, 0.678, 0.105, 0.082, 'TAKIM VARYANSI', f'{ozel_takim_beklenen_varyans:.4f}', turuncu)

    degisim_metin = f'%{varyans_azalis_orani:.2f}' if varyans_farki >= 0 else f'%{abs(varyans_azalis_orani):.2f}'
    degisim_renk = yesil if varyans_farki >= 0 else '#B42318'
    degisim_baslik = 'VARYANS AZALISI' if varyans_farki >= 0 else 'VARYANS ARTISI'

    yuvarlak_kutu(0.465, 0.515, 0.205, 0.13, dolgu='#EDF7F1' if varyans_farki >= 0 else '#FDECEC', kenar='#BFD9C9' if varyans_farki >= 0 else '#E5B8B8')
    ana.text(0.480, 0.612, degisim_baslik, fontsize=8.5, color=degisim_renk, fontweight='bold')
    ana.text(0.480, 0.552, degisim_metin, fontsize=25, color=degisim_renk, fontweight='bold')
    ana.text(0.612, 0.557, '↓' if varyans_farki >= 0 else '↑', fontsize=27, color=degisim_renk, fontweight='bold', ha='center')

    yuvarlak_kutu(0.685, 0.515, 0.26, 0.13, dolgu=yumusak, kenar=cizgi)
    ana.text(0.700, 0.612, 'RISK DEGISIMI', fontsize=8.5, color=soluk, fontweight='bold')
    ana.text(0.700, 0.557, f'{fark:+.4f}', fontsize=21, color=mavi if fark >= 0 else '#B42318', fontweight='bold')
    ana.text(0.910, 0.535, f'Beklenen std: {yeni_std_sapma:.4f}', fontsize=8.5, color=soluk, ha='right')

    bolum_basligi(0.055, 0.405, 0.52, 'ISKO PERFORMANS OZETI', '03')
    isko_kartlari = [
        ('GECMIS ISKO', gecmis_isko_ortalama, lacivert),
        ('TAKIM GECMISI', ozel_takim_gecmis_isko_ortalamasi, mavi),
        ('ML TAHMINI', tahmini_gelecek_isko, yesil)
    ]
    for sira, (etiket, deger, renk) in enumerate(isko_kartlari):
        x = 0.055 + sira * 0.17
        yuvarlak_kutu(x, 0.305, 0.155, 0.075, dolgu=yumusak, kenar=cizgi, yaricap=0.009)
        ana.text(x + 0.0775, 0.359, etiket, ha='center', va='center', fontsize=7.7, color=soluk, fontweight='bold')
        ana.text(x + 0.0775, 0.327, f'%{deger * 100:.2f}', ha='center', va='center', fontsize=16.5, color=renk, fontweight='bold')

    ax_isko = fig.add_axes([0.070, 0.155, 0.49, 0.125])
    isko_etiketleri = ['Gecmis', 'Takim gecmisi', 'ML tahmini']
    isko_degerleri = [gecmis_isko_ortalama * 100, ozel_takim_gecmis_isko_ortalamasi * 100, tahmini_gelecek_isko * 100]
    cubuklar = ax_isko.bar([0, 1, 2], isko_degerleri, color=[lacivert, mavi, yesil], width=0.55)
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
        ax_isko.text(cubuk.get_x() + cubuk.get_width() / 2, cubuk.get_height() + 1.4,
                     f'%{deger:.2f}', ha='center', fontsize=8.5, fontweight='bold', color=metin)

    bolum_basligi(0.635, 0.405, 0.31, 'MODEL GUVENI VE TAHMIN BILGISI', '04')
    ml_mae_metin = f'{ml_cv_mae * 100:.2f} puan' if pd.notna(ml_cv_mae) else 'Hesaplanamadi'
    model_satirlari = [
        ('Kullanilan model', ml_model_adi),
        ('Tahmin araligi', f'%{ml_tahmin_alt_sinir * 100:.2f} - %{ml_tahmin_ust_sinir * 100:.2f}'),
        ('CV MAE', ml_mae_metin),
        ('Hedef normal ISKO', f'%{hedef_isko * 100:.2f}'),
        ('Uygulanan hedef ISKO', f'%{uygulanan_hedef_isko * 100:.2f}'),
        ('Markowitz agirliklari', f'{W_takim[0]:.3f} / {W_takim[1]:.3f} / {W_takim[2]:.3f}'),
        ('Egitim kaydi / is emri', f'{ml_egitim_kayit_sayisi} / {ml_egitim_is_emri_sayisi}'),
        ('Hedef ayarlandi mi', 'Evet' if hedef_ayarlandi else 'Hayir')
    ]
    satir_y = 0.355
    for etiket, deger in model_satirlari:
        ana.text(0.635, satir_y, etiket, fontsize=8.5, color=soluk, fontweight='bold', va='center')
        ana.text(0.940, satir_y, deger, fontsize=9, color=metin, fontweight='bold', ha='right', va='center')
        ana.add_line(Line2D([0.635, 0.940], [satir_y - 0.019, satir_y - 0.019], color='#EDF0F4', linewidth=1))
        satir_y -= 0.038

    yuvarlak_kutu(0.635, 0.135, 0.305, 0.055, dolgu='#FFF8E8', kenar='#EAD6A1', yaricap=0.01)
    ana.text(0.650, 0.173, 'DEGERLENDIRME NOTU', fontsize=7.9, color=altin, fontweight='bold', va='center')
    ana.text(0.650, 0.150, 'Tahmin araligi genistir; sonuc karar destegi olarak kullanilmalidir.', fontsize=7.5, color=metin, va='center')

    yuvarlak_kutu(0.035, 0.035, 0.93, 0.06, dolgu=lacivert, kenar=lacivert, yaricap=0.01)
    ana.text(0.055, 0.066, 'SONUC', fontsize=9, color='#A8C3DD', fontweight='bold', va='center')

    if varyans_farki >= 0:
        sonuc_varyans = f'varyansi %{varyans_azalis_orani:.2f} azaltmistir'
    else:
        sonuc_varyans = f'varyansi %{abs(varyans_azalis_orani):.2f} artirmistir'

    ana.text(0.120, 0.066,
             f'Manuel takimda hedef normal ISKO %{uygulanan_hedef_isko * 100:.2f} uygulanmis; ML modeli gelecekteki ISKO degerini %{tahmini_gelecek_isko * 100:.2f} tahmin etmistir.',
             fontsize=10.1, color='white', fontweight='bold', va='center')

    plt.savefig(str(grafik_yolu), dpi=180, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()



    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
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
        return "" if metin is None else str(metin)

    def pdf_fontlarini_hazirla():
        adaylar = [
            (
                "Roketsan",
                Path(r"C:\Windows\Fonts\arial.ttf"),
                Path(r"C:\Windows\Fonts\arialbd.ttf")
            ),
            (
                "Roketsan",
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
            ),
            (
                "Roketsan",
                Path("/usr/share/fonts/dejavu/DejaVuSans.ttf"),
                Path("/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf")
            )
        ]

        for ad, normal_yol, kalin_yol in adaylar:
            if normal_yol.exists() and kalin_yol.exists():
                pdfmetrics.registerFont(TTFont(ad, str(normal_yol)))
                pdfmetrics.registerFont(TTFont(ad + "-Bold", str(kalin_yol)))
                return ad, ad + "-Bold"

        return "Helvetica", "Helvetica-Bold"

    FONT_NORMAL, FONT_BOLD = pdf_fontlarini_hazirla()

    pdf_dosyasi = ANA_DIZIN / f"ROKETSAN_Ozel_Takim_Raporu_{secilen_is_emri}.pdf"

    lacivert_pdf = colors.HexColor("#0B2545")
    yesil_pdf = colors.HexColor("#1F7A4D")
    turuncu_pdf = colors.HexColor("#D97706")
    kirmizi_pdf = colors.HexColor("#B42318")
    acik_gri_pdf = colors.HexColor("#F3F5F8")
    cizgi_pdf = colors.HexColor("#D7DDE5")
    metin_pdf = colors.HexColor("#172033")

    stiller = getSampleStyleSheet()

    stil_baslik = ParagraphStyle(
        "RoketsanBaslik",
        parent=stiller["Title"],
        fontName=FONT_BOLD,
        fontSize=16,
        leading=20,
        textColor=colors.white,
        alignment=TA_CENTER,
        spaceAfter=0
    )

    stil_alt_baslik = ParagraphStyle(
        "RoketsanAltBaslik",
        parent=stiller["Heading2"],
        fontName=FONT_BOLD,
        fontSize=12,
        leading=15,
        textColor=lacivert_pdf,
        alignment=TA_LEFT,
        spaceBefore=4,
        spaceAfter=7
    )

    stil_normal = ParagraphStyle(
        "RoketsanNormal",
        parent=stiller["BodyText"],
        fontName=FONT_NORMAL,
        fontSize=9,
        leading=12,
        textColor=metin_pdf
    )

    stil_ortali = ParagraphStyle(
        "RoketsanOrtali",
        parent=stil_normal,
        alignment=TA_CENTER
    )

    def sayfa_altbilgisi(canvas, doc):
        canvas.saveState()
        genislik, _ = doc.pagesize
        canvas.setFont(FONT_NORMAL, 8)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawCentredString(
            genislik / 2,
            9 * mm,
            (
                f"İş Emri: {secilen_is_emri} | "
                f"Özel Takım Risk ve İSKO Simülasyonu | Sayfa {doc.page}"
            )
        )
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(pdf_dosyasi),
        pagesize=A4,
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=13 * mm,
        bottomMargin=18 * mm,
        title=f"ROKETSAN Özel Takım Raporu {secilen_is_emri}",
        author="ROKETSAN Karar Destek Sistemi"
    )

    hikaye = []

    ust_bant = Table(
        [[Paragraph("ROKETSAN KARAR DESTEK SİSTEMİ", stil_baslik)]],
        colWidths=[180 * mm],
        rowHeights=[18 * mm]
    )
    ust_bant.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), lacivert_pdf),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BOX", (0, 0), (-1, -1), 0, lacivert_pdf)
    ]))
    hikaye.append(ust_bant)
    hikaye.append(Spacer(1, 4 * mm))
    hikaye.append(Paragraph("Özel Takım Risk ve İSKO Simülasyon Raporu", stil_alt_baslik))
    hikaye.append(Paragraph(
        f"<b>İş Emri:</b> {secilen_is_emri} &nbsp;&nbsp;&nbsp; "
        f"<b>Risk Düzeyi:</b> %{k_degeri * 100:.2f}",
        stil_ortali
    ))
    hikaye.append(Spacer(1, 4 * mm))

    def bolum_basligi_pdf(metin):
        tablo = Table(
            [[Paragraph(metin, ParagraphStyle(
                "BolumBasligi",
                parent=stil_normal,
                fontName=FONT_BOLD,
                fontSize=10,
                leading=12,
                textColor=colors.white
            ))]],
            colWidths=[180 * mm]
        )
        tablo.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), lacivert_pdf),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6)
        ]))
        return tablo

    def bilgi_tablosu(satirlar, deger_renkleri=None):
        veri = []
        for etiket, deger in satirlar:
            veri.append([
                Paragraph(f"<b>{temizle(etiket)}</b>", stil_normal),
                Paragraph(temizle(deger), stil_normal)
            ])

        tablo = Table(veri, colWidths=[70 * mm, 110 * mm])
        komutlar = [
            ("GRID", (0, 0), (-1, -1), 0.35, cizgi_pdf),
            ("BACKGROUND", (0, 0), (0, -1), acik_gri_pdf),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5)
        ]

        if deger_renkleri:
            for satir_no, renk in deger_renkleri.items():
                komutlar.append(("TEXTCOLOR", (1, satir_no), (1, satir_no), renk))

        tablo.setStyle(TableStyle(komutlar))
        return tablo

    hikaye.append(bolum_basligi_pdf("1. SEÇİLEN ÖZEL TAKIM"))
    hikaye.append(Spacer(1, 2 * mm))
    hikaye.append(bilgi_tablosu([
        ("KSYM", f"{sec_ksym} - {secilen_ksym_kategori}"),
        ("Proses", f"{sec_proses} - {secilen_proses_kategori}"),
        ("Tasarım", f"{sec_tasarim} - {secilen_tasarim_kategori}"),
        (
            "Aday koşulu",
            f"Her çalışan {secilen_is_emri} iş emrinde kendi rolünde çalışmış olmalıdır."
        ),
        (
            "Takım-İSKO eşleştirmesi",
            "Aynı iş emri içindeki görünme sırasına göre bire bir."
        ),
        ("Hedef normal İSKO", f"%{hedef_isko * 100:.2f}"),
        ("Uygulanan hedef İSKO", f"%{uygulanan_hedef_isko * 100:.2f}"),
        (
            "Hedef ayarlaması",
            "Manuel takımın ulaşılabilir İSKO aralığına uyarlandı."
            if hedef_ayarlandi
            else "Genel hedef doğrudan uygulanabildi."
        ),
        (
            "Markowitz ağırlıkları (KSYM / Proses / Tasarım)",
            f"{W_takim[0]:.6f} / {W_takim[1]:.6f} / {W_takim[2]:.6f}"
        )
    ]))
    hikaye.append(Spacer(1, 4 * mm))

    hikaye.append(bolum_basligi_pdf("2. RİSK VE VARYANS KARŞILAŞTIRMASI"))
    hikaye.append(Spacer(1, 2 * mm))

    if varyans_farki >= 0:
        varyans_etiketi = "Varyans azalış oranı"
        varyans_degeri = f"%{varyans_azalis_orani:.2f}"
        varyans_renk = yesil_pdf
    else:
        varyans_etiketi = "Varyans artış oranı"
        varyans_degeri = f"%{abs(varyans_azalis_orani):.2f}"
        varyans_renk = kirmizi_pdf

    risk_renk = yesil_pdf if fark >= 0 else kirmizi_pdf

    hikaye.append(bilgi_tablosu([
        ("Geçmiş risk sınırı", f"{eski_risk_siniri:.6f}"),
        ("Özel takım risk sınırı", f"{yeni_risk_siniri:.6f}"),
        ("Risk farkı", f"{fark:+.6f}"),
        ("Geçmiş varyans", f"{gecmis_varyans:.6f}"),
        ("Özel takım beklenen varyansı", f"{ozel_takim_beklenen_varyans:.6f}"),
        ("Varyans farkı", f"{varyans_farki:.6f}"),
        (varyans_etiketi, varyans_degeri)
    ], {
        1: turuncu_pdf,
        2: risk_renk,
        4: turuncu_pdf,
        6: varyans_renk
    }))
    hikaye.append(Spacer(1, 4 * mm))

    hikaye.append(bolum_basligi_pdf("3. İSKO PERFORMANS VE TAHMİN SONUÇLARI"))
    hikaye.append(Spacer(1, 2 * mm))

    mae_metin = (
        f"{ml_cv_mae:.6f} ({ml_cv_mae * 100:.2f} puan)"
        if pd.notna(ml_cv_mae)
        else "Hesaplanamadı"
    )

    hikaye.append(bilgi_tablosu([
        ("Hedef normal İSKO", f"%{hedef_isko * 100:.2f}"),
        ("Uygulanan hedef İSKO", f"%{uygulanan_hedef_isko * 100:.2f}"),
        ("Markowitz beklenen normal İSKO", f"%{yeni_takim_ortalama * 100:.2f}"),
        ("Normal İSKO varyansı", f"{yeni_takim_varyans:.6f}"),
        ("Geçmiş İSKO ortalaması", f"%{gecmis_isko_ortalama * 100:.2f}"),
        ("Özel takım geçmiş İSKO ortalaması", f"%{ozel_takim_gecmis_isko_ortalamasi * 100:.2f}"),
        ("Özel takım gelecek İSKO tahmini", f"%{tahmini_gelecek_isko * 100:.2f}"),
        (
            "Tahmin aralığı",
            f"%{ml_tahmin_alt_sinir * 100:.2f} - %{ml_tahmin_ust_sinir * 100:.2f}"
        ),
        ("Kullanılan model", ml_model_adi),
        ("Çapraz doğrulama MAE", mae_metin),
        (
            "Eğitim kaydı / iş emri",
            f"{ml_egitim_kayit_sayisi} / {ml_egitim_is_emri_sayisi}"
        ),
        ("Rol geçmiş kayıt sayısı", str(ml_rol_gecmis_kayit_sayisi)),
        ("Birebir takım kayıt sayısı", str(ml_birebir_takim_kayit_sayisi))
    ], {
        0: yesil_pdf,
        1: turuncu_pdf,
        2: yesil_pdf,
        6: yesil_pdf
    }))
    hikaye.append(Spacer(1, 4 * mm))

    hikaye.append(bolum_basligi_pdf("4. MÜHENDİSLİK DEĞERLENDİRMESİ"))
    hikaye.append(Spacer(1, 2 * mm))

    hedef_yorumu = (
        f"Manuel seçilen takım için genel hedef normal İSKO "
        f"%{hedef_isko * 100:.2f} olarak belirlenmiştir. "
        f"Uygulanan hedef %{uygulanan_hedef_isko * 100:.2f}'dir. "
        + (
            "Genel hedef, seçilen üç çalışanın ulaşılabilir performans "
            "aralığı dışında olduğu için uygulanabilir sınıra uyarlanmıştır. "
            if hedef_ayarlandi
            else "Genel hedef doğrudan uygulanabilmiştir. "
        )
    )

    if fark > 0:
        risk_yorumu = (
            f"Yönetici tarafından seçilen takım, kalite riskini geçmişe göre "
            f"{fark:.4f} puan daha güvenli bir seviyeye taşımıştır."
        )
    elif fark < 0:
        risk_yorumu = (
            f"Seçilen takım, veri geçmişine göre {abs(fark):.4f} puan daha riskli "
            f"bir profil göstermektedir."
        )
    else:
        risk_yorumu = "Seçilen takım, geçmiş risk durumuyla aynı risk seviyesindedir."

    if varyans_farki > 0:
        varyans_yorumu = f"Varyans %{varyans_azalis_orani:.2f} oranında azalmıştır."
    elif varyans_farki < 0:
        varyans_yorumu = f"Varyans %{abs(varyans_azalis_orani):.2f} oranında artmıştır."
    else:
        varyans_yorumu = "Varyans değişmemiştir."

    if isko_fark > 0:
        isko_yorumu = (
            f"ML tahminine göre gelecek İSKO değeri, geçmiş ortalamanın "
            f"{isko_fark:.4f} puan üzerindedir."
        )
    elif isko_fark < 0:
        isko_yorumu = (
            f"ML tahminine göre gelecek İSKO değeri, geçmiş ortalamanın "
            f"{abs(isko_fark):.4f} puan altındadır."
        )
    else:
        isko_yorumu = "ML tahminine göre gelecek İSKO değeri geçmiş ortalama ile aynıdır."

    degerlendirme_kutusu = Table(
        [[Paragraph(
            hedef_yorumu + risk_yorumu + " " + varyans_yorumu + " " + isko_yorumu,
            stil_normal
        )]],
        colWidths=[180 * mm]
    )
    degerlendirme_kutusu.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF8E8")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#EAD6A1")),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8)
    ]))
    hikaye.append(degerlendirme_kutusu)

    hikaye.append(PageBreak())
    hikaye.append(Paragraph(
        "Özel Takım Simülasyonu - Kurumsal Görsel Özet",
        ParagraphStyle(
            "GorselBaslik",
            parent=stil_alt_baslik,
            alignment=TA_CENTER,
            fontSize=13
        )
    ))
    hikaye.append(Spacer(1, 3 * mm))

    if grafik_yolu.exists():
        sayfa_genisligi = A4[0] - (30 * mm)
        gorsel = RLImage(str(grafik_yolu))
        oran = gorsel.imageHeight / gorsel.imageWidth
        gorsel.drawWidth = sayfa_genisligi
        gorsel.drawHeight = sayfa_genisligi * oran

        kullanilabilir_yukseklik = A4[1] - (45 * mm)
        if gorsel.drawHeight > kullanilabilir_yukseklik:
            gorsel.drawHeight = kullanilabilir_yukseklik
            gorsel.drawWidth = kullanilabilir_yukseklik / oran

        hikaye.append(KeepTogether([gorsel]))
    else:
        hikaye.append(Paragraph(
            "Görsel rapor dosyası bulunamadı.",
            stil_ortali
        ))

    doc.build(
        hikaye,
        onFirstPage=sayfa_altbilgisi,
        onLaterPages=sayfa_altbilgisi
    )

    print('-' * 65)
    print(f'[RAPOR] PDF olusturuldu: {pdf_dosyasi}')
    print(
        'Takim ve ISKO kayitlari ayni is emri icindeki '
        'gorunme sirasina gore bire bir eslestirildi.'
    )
    print(f'Secilen Takim: {sec_ksym} | {sec_proses} | {sec_tasarim}')
    print(f'Kategoriler: {secilen_ksym_kategori} | {secilen_proses_kategori} | {secilen_tasarim_kategori}')
    print(
        f'Markowitz Agirliklari (KSYM/Proses/Tasarim): '
        f'{W_takim[0]:.6f} / {W_takim[1]:.6f} / {W_takim[2]:.6f}'
    )
    print(f'Hedef Normal ISKO: %{hedef_isko * 100:.2f}')
    print(f'Uygulanan Hedef ISKO: %{uygulanan_hedef_isko * 100:.2f}')
    print(f'Hedef Ayarlandi Mi: {"Evet" if hedef_ayarlandi else "Hayir"}')
    print(f'Markowitz Beklenen Normal ISKO: %{yeni_takim_ortalama * 100:.2f}')
    print(f'Normal ISKO Varyansi: {yeni_takim_varyans:.6f}')
    print(f'Gecmis Varyans: {gecmis_varyans:.6f}')
    print(f'Ozel Takim Varyansi: {ozel_takim_beklenen_varyans:.6f}')
    print(f'Gecmis ISKO: %{gecmis_isko_ortalama * 100:.2f}')
    print(f'Gelecek ISKO Tahmini: %{tahmini_gelecek_isko * 100:.2f}')
    print('-' * 65)


    print(f"[BILGI] PDF dosyasi hazir: {pdf_dosyasi}")

except Exception as e:
    print(f"\n[HATA] Beklenmeyen bir hata olustu: {e}")
    sys.exit(1)