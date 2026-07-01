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
from textwrap import fill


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


    def kidem_normalize(kidem):
        kidem = str(kidem).strip().lower()
        eslesmeler = {
            'junior': 'junior',
            'jr': 'junior',
            'j': 'junior',
            'mid': 'mid',
            'middle': 'mid',
            'm': 'mid',
            'senior': 'senior',
            'sr': 'senior',
            's': 'senior'
        }
        if kidem not in eslesmeler:
            print(f"\nHATA: Gecersiz kidem secimi: {kidem}")
            print("Gecerli degerler: Junior, Mid, Senior")
            sys.exit()
        return eslesmeler[kidem]

    def kidem_yaz(kidem):
        return {'junior': 'Junior', 'mid': 'Mid', 'senior': 'Senior'}[kidem]

    if len(sys.argv) >= 6:
        print("[BILGI] Parametreler MS Access arayuzunden basariyla alindi.")
        secilen_is_emri = int(sys.argv[1])
        k_degeri = float(str(sys.argv[2]).strip().replace(',', '.'))
        ksym_kidem = kidem_normalize(sys.argv[3])
        proses_kidem = kidem_normalize(sys.argv[4])
        tasarim_kidem = kidem_normalize(sys.argv[5])
    else:
        print("[UYARI] Access'ten tum parametreler gelmedi. Manuel giris moduna geciliyor...")
        secilen_is_emri_input = input("Lutfen analiz edilecek IS EMRI numarasini giriniz: ")
        secilen_is_emri = int(secilen_is_emri_input.strip())
        
        k_degeri_input = input("Lutfen hesaplanacak Yuzdebirlik (k) risk degerini giriniz (Orn: 0.01): ")
        k_degeri = float(k_degeri_input.strip().replace(',', '.'))

        ksym_kidem = kidem_normalize(input("KSYM sorumlusu hangi kidem torbasindan secilsin? (Junior/Mid/Senior): "))
        proses_kidem = kidem_normalize(input("Proses sorumlusu hangi kidem torbasindan secilsin? (Junior/Mid/Senior): "))
        tasarim_kidem = kidem_normalize(input("Tasarim sorumlusu hangi kidem torbasindan secilsin? (Junior/Mid/Senior): "))
        
    if not (0 < k_degeri < 1):
        print("\nHATA: k degeri 0 ile 1 arasinda bir ondalik sayi olmalidir.")
        sys.exit()

    print(f"\nSecilen is emrine ozel deneyim torbalari:")
    print(f"   -> KSYM    : {kidem_yaz(ksym_kidem)}")
    print(f"   -> Proses  : {kidem_yaz(proses_kidem)}")
    print(f"   -> Tasarim : {kidem_yaz(tasarim_kidem)}")
        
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
    df_merged = df_merged.sort_values('_ZAMAN_INDEX').reset_index(drop=True)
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

    def rol_torbalari_olustur(df_is_emri, rol_kolonu):
        """
        Yalnizca girilen is emrinde ilgili rolde calismis kisileri kullanir.
        Deneyim seviyesi de yine yalnizca bu is emrindeki tekrar sayisina
        gore belirlenir.

        Junior : ilgili rolde en az tekrar eden alt uc
        Mid    : orta uc
        Senior : en cok tekrar eden ust uc
        """
        seri = (
            df_is_emri[rol_kolonu]
            .dropna()
            .astype(str)
            .str.strip()
        )
        seri = seri[
            (seri != '') &
            (seri.str.lower() != 'nan')
        ]

        sayim = seri.value_counts().reset_index()
        sayim.columns = ['Kisi', 'Calisma_Sayisi']

        if sayim.empty:
            return {
                'junior': [],
                'mid': [],
                'senior': []
            }, sayim

        sayim = sayim.sort_values(
            ['Calisma_Sayisi', 'Kisi'],
            ascending=[True, True]
        ).reset_index(drop=True)

        n = len(sayim)
        junior_bitis = int(np.ceil(n / 3))
        mid_bitis = int(np.ceil(2 * n / 3))

        torbalar = {
            'junior': sayim.iloc[:junior_bitis]['Kisi'].tolist(),
            'mid': sayim.iloc[junior_bitis:mid_bitis]['Kisi'].tolist(),
            'senior': sayim.iloc[mid_bitis:]['Kisi'].tolist()
        }

        return torbalar, sayim

    def torbadan_adaylari_getir(df_is_emri, rol_adi, rol_kolonu, secilen_kidem):
        torbalar, sayim = rol_torbalari_olustur(
            df_is_emri,
            rol_kolonu
        )
        adaylar = torbalar[secilen_kidem]

        if len(adaylar) == 0:
            print(
                f"\nHATA: {secilen_is_emri} is emrinde {rol_adi} rolu icin "
                f"{kidem_yaz(secilen_kidem)} seviyesinde aday yok."
            )
            print(
                "Bu deneyim seviyesi, yalnizca girilen is emrinde calismis "
                "kisilerin tekrar sayilarina gore olusturulur."
            )
            sys.exit()


        is_emri_kisileri = set(
            df_is_emri[rol_kolonu]
            .dropna()
            .astype(str)
            .str.strip()
            .tolist()
        )
        adaylar = [
            kisi for kisi in adaylar
            if kisi in is_emri_kisileri
        ]

        if not adaylar:
            raise RuntimeError(
                f"{secilen_is_emri} is emrinde {rol_adi} rolu icin "
                "uygun aday bulunamadi."
            )

        return adaylar, torbalar, sayim

    ksym_adaylari, ksym_torbalari, ksym_sayim = torbadan_adaylari_getir(
        df_is_emri_merged, 'KSYM', 'KSYM_SORUMLUSU', ksym_kidem
    )
    proses_adaylari, proses_torbalari, proses_sayim = torbadan_adaylari_getir(
        df_is_emri_merged, 'Proses', 'PROSES_SORUMLUSU', proses_kidem
    )
    tasarim_adaylari, tasarim_torbalari, tasarim_sayim = torbadan_adaylari_getir(
        df_is_emri_merged, 'Tasarim', 'TASARIM_SORUMLUSU', tasarim_kidem
    )



    ksym_adaylari = [
        kisi for kisi in ksym_adaylari
        if kisi in rol_istatistikleri['KSYM'].index
    ]
    proses_adaylari = [
        kisi for kisi in proses_adaylari
        if kisi in rol_istatistikleri['PROSES'].index
    ]
    tasarim_adaylari = [
        kisi for kisi in tasarim_adaylari
        if kisi in rol_istatistikleri['TASARIM'].index
    ]

    if not ksym_adaylari or not proses_adaylari or not tasarim_adaylari:
        raise RuntimeError(
            "Secilen kidem torbalarindan en az birinde "
            "optimizasyona uygun aday bulunamadi."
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

    for ksym_kisi in sorted(set(ksym_adaylari)):
        ksym_stat = rol_istatistikleri['KSYM'].loc[ksym_kisi]

        for proses_kisi in sorted(set(proses_adaylari)):
            proses_stat = rol_istatistikleri['PROSES'].loc[proses_kisi]

            for tasarim_kisi in sorted(set(tasarim_adaylari)):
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
                        'agirliklar': aday_agirliklar,
                        'gecmis_isko_ortalamalari': [
                            float(ksym_stat['isko_mean']),
                            float(proses_stat['isko_mean']),
                            float(tasarim_stat['isko_mean'])
                        ]
                    }

    if en_iyi_sonuc is None:
        raise RuntimeError(
            "Secilen kidem havuzlarinda hedef ISKO'yu saglayan "
            "optimum takim bulunamadi. Farkli kidem secimleri deneyin."
        )

    secilen_ksym = en_iyi_sonuc['ksym']
    secilen_proses = en_iyi_sonuc['proses']
    secilen_tasarim = en_iyi_sonuc['tasarim']
    takim = [secilen_ksym, secilen_proses, secilen_tasarim]

    W_takim = en_iyi_sonuc['agirliklar']
    C_takim = en_iyi_sonuc['C_takim']
    C_risk = en_iyi_sonuc['C_risk']
    yeni_takim_ortalama = en_iyi_sonuc['ortalama']
    yeni_takim_varyans = en_iyi_sonuc['varyans']
    yeni_isko_std_sapma = en_iyi_sonuc['std']
    yeni_risk_siniri = en_iyi_sonuc['risk_siniri']
    yeni_risk_ortalama = en_iyi_sonuc['risk_ortalama']
    yeni_risk_varyans = en_iyi_sonuc['risk_varyans']
    yeni_risk_std_sapma = en_iyi_sonuc['risk_std']

    secilen_kisi_gecmis_isko_ortalamalari_opt = (
        en_iyi_sonuc['gecmis_isko_ortalamalari']
    )

    print(
        "[BILGI] Takim ve ISKO kayitlari ayni is emri icindeki "
        "gorunme sirasina gore bire bir eslestirildi."
    )
    print(
        f"[BILGI] Secilen kidem havuzlarinda "
        f"{kombinasyon_sayisi} takim kombinasyonu degerlendirildi."
    )
    print(
        f"[BILGI] Hedef normal ISKO: %{hedef_isko * 100:.2f}; "
        f"bu hedefi saglayan {uygun_kombinasyon_sayisi} kombinasyon bulundu."
    )
    print(
        "[BILGI] Kisitli Markowitz agirliklari "
        f"(KSYM / Proses / Tasarim): "
        f"{W_takim[0]:.6f} / "
        f"{W_takim[1]:.6f} / "
        f"{W_takim[2]:.6f}"
    )


    gecmis_varyans = float(eski_std ** 2)
    markowitz_takim_beklenen_varyans = float(yeni_risk_varyans)
    yeni_std_sapma = float(yeni_risk_std_sapma)
    varyans_farki = gecmis_varyans - markowitz_takim_beklenen_varyans

    if gecmis_varyans > 0:
        varyans_azalis_orani = (varyans_farki / gecmis_varyans) * 100
    else:
        varyans_azalis_orani = 0.0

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
        ('KSYM', secilen_ksym, kidem_yaz(ksym_kidem)),
        ('PROSES', secilen_proses, kidem_yaz(proses_kidem)),
        ('TASARIM', secilen_tasarim, kidem_yaz(tasarim_kidem))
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

    takim_notu = fill(
        "Kisitli Markowitz modeli, secilen deneyim seviyelerindeki adaylar arasinda hedef normal ISKO'yu saglayan kombinasyonlari tarayip normal ISKO varyansi en dusuk takimi onermistir.",
        width=64
    )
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
        ('Hedef normal ISKO', f'%{hedef_isko * 100:.2f}'),
        ('Hedefi saglayan takim', f'{uygun_kombinasyon_sayisi} / {kombinasyon_sayisi}'),
        ('Markowitz agirliklari', f'{W_takim[0]:.3f} / {W_takim[1]:.3f} / {W_takim[2]:.3f}')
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
    
    print(f"\n[*] YENI DURUM (Markowitz Kidem Filtreli Ruya Takimi):")
    print(f"   -> KSYM    : {secilen_ksym} ({kidem_yaz(ksym_kidem)})")
    print(f"   -> Proses  : {secilen_proses} ({kidem_yaz(proses_kidem)})")
    print(f"   -> Tasarim : {secilen_tasarim} ({kidem_yaz(tasarim_kidem)})")
    print(f"   -> Secilen Takim : {secilen_ksym} (KSYM) | {secilen_proses} (Proses) | {secilen_tasarim} (Tasarim)")
    print(f"   -> Markowitz Agirliklari (KSYM/Proses/Tasarim): {W_takim[0]:.6f} / {W_takim[1]:.6f} / {W_takim[2]:.6f}")
    print(f"   -> Hedef Normal ISKO                         : {hedef_isko:.6f} ({hedef_isko * 100:.2f}%)")
    print(f"   -> Hedefi Saglayan / Toplam Kombinasyon     : {uygun_kombinasyon_sayisi} / {kombinasyon_sayisi}")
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
    print(f"   -> Markowitz Takimi ML Tahmini Gelecek ISKO: {tahmini_gelecek_isko:.6f} ({tahmini_gelecek_isko * 100:.2f}%)")
    print(f"   -> ISKO Tahmin Yontemi                     : {isko_tahmin_yontemi}")

    print(f"\n[*] MAKINE OGRENMESI ISKO TAHMIN DETAYI:")
    print(f"   -> Kullanilan Model          : {ml_model_adi}")
    print(f"   -> Tahmin Araligi            : {ml_tahmin_alt_sinir:.6f} - {ml_tahmin_ust_sinir:.6f} ({ml_tahmin_alt_sinir * 100:.2f}% - {ml_tahmin_ust_sinir * 100:.2f}%)")
    if pd.notna(ml_cv_mae):
        print(f"   -> Grup Bazli Capraz Dogrulama MAE : {ml_cv_mae:.6f} ({ml_cv_mae * 100:.2f} puan)")
    else:
        print(f"   -> Grup Bazli Capraz Dogrulama MAE : Hesaplanamadi")
    print(f"   -> Gecmis Performans Agirligi      : {ml_hibrit_agirlik:.2f}")
    print(f"   -> Kucultulmus Takim Referansi     : {ml_takim_referansi:.6f} ({ml_takim_referansi * 100:.2f}%)")
    print(f"   -> Egitim Kaydi / Is Emri          : {ml_egitim_kayit_sayisi} / {ml_egitim_is_emri_sayisi}")
    print(f"   -> Rol Gecmis Kayit Sayisi         : {ml_rol_gecmis_kayit_sayisi}")
    print(f"   -> Birebir Takim Kayit Sayisi      : {ml_birebir_takim_kayit_sayisi}")

    print("\n[>>] ANALIZ SONUCU:")
    if varyans_farki > 0:
        print(f"   [+] VARYANS AZALDI: Markowitz takimi gecmis duruma gore")
        print(f"       varyansi {varyans_farki:.6f} puan, yani %{varyans_azalis_orani:.2f} azaltti.")
    elif varyans_farki < 0:
        print(f"   [-] VARYANS ARTTI: Markowitz takiminin beklenen varyansi")
        print(f"       gecmis duruma gore {abs(varyans_farki):.6f} puan daha yuksek.")
    else:
        print(f"   [=] VARYANS DEGISMEDI: Gecmis ve Markowitz takim varyansi ayni.")

    if fark > 0:
        print(f"   [+] YENI DURUM DAHA IYI! Markowitz takimi kalite riskini yukari tasiyarak")
        print(f"       is emrini {fark:.4f} puan daha GUVENLI hale getirdi.")
    elif fark < 0:
        print(f"   [-] YENI DURUM DAHA KOTU! Simule edilen takimin riski")
        print(f"       gecmise gore {abs(fark):.4f} puan DAHA YUKSEK cikti.")
    else:
        print(f"   [=] DURUM DEGISMEDI. Eski ve yeni takimlarin riski birebir ayni.")

    if isko_fark > 0:
        print(f"   [+] ISKO TAHMINI: Secilen takimin gelecekteki ISKO degeri gecmis ortalamadan")
        print(f"       {isko_fark:.4f} puan daha yuksek beklenmektedir.")
    elif isko_fark < 0:
        print(f"   [-] ISKO TAHMINI: Secilen takimin gelecekteki ISKO degeri gecmis ortalamadan")
        print(f"       {abs(isko_fark):.4f} puan daha dusuk beklenmektedir.")
    else:
        print(f"   [=] ISKO TAHMINI: Tahmini ISKO ile gecmis ISKO ortalamasi ayni seviyededir.")
        
    print("-" * 65)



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
    import os

    def temizle(metin):
        """ReportLab Unicode destekler; sadece None degerlerini guvenli metne cevirir."""
        return "" if metin is None else str(metin)

    pdf_dosyasi = ANA_DIZIN / f"ROKETSAN_Markowitz_Raporu_{secilen_is_emri}.pdf"

    lacivert_pdf = colors.HexColor('#0B2545')
    mavi_pdf = colors.HexColor('#174A7E')
    yesil_pdf = colors.HexColor('#1F7A4D')
    kirmizi_pdf = colors.HexColor('#B42318')
    acik_gri_pdf = colors.HexColor('#F3F5F8')
    cizgi_pdf = colors.HexColor('#D7DDE5')
    metin_pdf = colors.HexColor('#172033')


    def pdf_fontlarini_hazirla():
        windir = Path(os.environ.get('WINDIR', r'C:\\Windows'))
        adaylar = [
            (windir / 'Fonts' / 'arial.ttf', windir / 'Fonts' / 'arialbd.ttf'),
            (Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),
             Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')),
            (Path('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf'),
             Path('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf'))
        ]

        for normal_yol, kalin_yol in adaylar:
            if normal_yol.exists() and kalin_yol.exists():
                try:
                    pdfmetrics.registerFont(TTFont('RoketsanNormal', str(normal_yol)))
                    pdfmetrics.registerFont(TTFont('RoketsanBold', str(kalin_yol)))
                    return 'RoketsanNormal', 'RoketsanBold'
                except Exception:
                    continue

        print('[UYARI] Turkce karakter fontu bulunamadi; PDF Helvetica ile olusturulacak.')
        return 'Helvetica', 'Helvetica-Bold'

    FONT_NORMAL, FONT_BOLD = pdf_fontlarini_hazirla()

    stiller = getSampleStyleSheet()
    stil_baslik = ParagraphStyle(
        'RoketsanBaslik',
        parent=stiller['Title'],
        fontName=FONT_BOLD,
        fontSize=16,
        leading=20,
        textColor=colors.white,
        alignment=TA_CENTER,
        spaceAfter=0
    )
    stil_alt_baslik = ParagraphStyle(
        'RoketsanAltBaslik',
        parent=stiller['Heading2'],
        fontName=FONT_BOLD,
        fontSize=12,
        leading=15,
        textColor=lacivert_pdf,
        alignment=TA_LEFT,
        spaceBefore=5,
        spaceAfter=7
    )
    stil_normal = ParagraphStyle(
        'RoketsanNormal',
        parent=stiller['BodyText'],
        fontName=FONT_NORMAL,
        fontSize=9,
        leading=12,
        textColor=metin_pdf
    )
    stil_kucuk = ParagraphStyle(
        'RoketsanKucuk',
        parent=stil_normal,
        fontSize=8,
        leading=10,
        textColor=colors.HexColor('#5F6B7A')
    )
    stil_ortali = ParagraphStyle(
        'RoketsanOrtali',
        parent=stil_normal,
        alignment=TA_CENTER
    )

    def sayfa_numarasi(canvas, doc):
        canvas.saveState()
        genislik, _ = doc.pagesize
        canvas.setFont(FONT_NORMAL, 8)
        canvas.setFillColor(colors.HexColor('#777777'))
        canvas.drawCentredString(
            genislik / 2,
            9 * mm,
            f"Is Emri: {secilen_is_emri} | Deneyim Filtreli Markowitz + Makine Ogrenmesi | Sayfa {doc.page}"
        )
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(pdf_dosyasi),
        pagesize=A4,
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=13 * mm,
        bottomMargin=18 * mm,
        title=f"ROKETSAN Markowitz Raporu {secilen_is_emri}",
        author="ROKETSAN Karar Destek Sistemi"
    )

    hikaye = []

    ust_bant = Table(
        [[Paragraph('ROKETSAN KARAR DESTEK SISTEMI', stil_baslik)]],
        colWidths=[180 * mm],
        rowHeights=[18 * mm]
    )
    ust_bant.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), lacivert_pdf),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('BOX', (0, 0), (-1, -1), 0, lacivert_pdf)
    ]))
    hikaye.append(ust_bant)
    hikaye.append(Spacer(1, 5 * mm))
    hikaye.append(Paragraph('Markowitz Risk ve ISKO Optimizasyon Raporu', stil_alt_baslik))
    hikaye.append(Paragraph(
        f"<b>Is Emri:</b> {secilen_is_emri} &nbsp;&nbsp;&nbsp; "
        f"<b>Risk Duzeyi:</b> %{k_degeri * 100:.2f}",
        stil_ortali
    ))
    hikaye.append(Spacer(1, 5 * mm))

    def bolum(baslik):
        return Table(
            [[Paragraph(baslik, ParagraphStyle(
                'Bolum', parent=stil_normal, fontName=FONT_BOLD,
                fontSize=10, textColor=colors.white, leading=12
            ))]],
            colWidths=[180 * mm]
        )

    def bolum_stili(tablo):
        tablo.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), lacivert_pdf),
            ('LEFTPADDING', (0, 0), (-1, -1), 7),
            ('RIGHTPADDING', (0, 0), (-1, -1), 7),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6)
        ]))
        return tablo

    def bilgi_tablosu(satirlar, deger_renkleri=None):
        veri = []
        for etiket, deger in satirlar:
            veri.append([
                Paragraph(f"<b>{temizle(etiket)}</b>", stil_normal),
                Paragraph(temizle(deger), stil_normal)
            ])
        tablo = Table(veri, colWidths=[70 * mm, 110 * mm], repeatRows=0)
        komutlar = [
            ('GRID', (0, 0), (-1, -1), 0.35, cizgi_pdf),
            ('BACKGROUND', (0, 0), (0, -1), acik_gri_pdf),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('LEFTPADDING', (0, 0), (-1, -1), 6),
            ('RIGHTPADDING', (0, 0), (-1, -1), 6),
            ('TOPPADDING', (0, 0), (-1, -1), 5),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5)
        ]
        if deger_renkleri:
            for satir_no, renk in deger_renkleri.items():
                komutlar.append(('TEXTCOLOR', (1, satir_no), (1, satir_no), renk))
        tablo.setStyle(TableStyle(komutlar))
        return tablo

    b1 = bolum_stili(bolum('1. SECILEN OPTIMAL TAKIM'))
    takim_satirlari = [
        ('KSYM', f"{secilen_ksym} - {kidem_yaz(ksym_kidem)}"),
        ('Proses', f"{secilen_proses} - {kidem_yaz(proses_kidem)}"),
        ('Tasarim', f"{secilen_tasarim} - {kidem_yaz(tasarim_kidem)}"),
        ('Aday havuzu', f"{secilen_is_emri} is emrinde calismis ve secilen deneyim seviyesine uyan kisiler"),
        ('Takim-ISKO eslestirmesi', 'Ayni is emri icindeki gorunme sirasina gore bire bir'),
        ('Kisitli Markowitz agirliklari',
         f"KSYM {W_takim[0]:.6f} / Proses {W_takim[1]:.6f} / Tasarim {W_takim[2]:.6f}")
    ]
    hikaye.append(KeepTogether([b1, Spacer(1, 2 * mm), bilgi_tablosu(takim_satirlari)]))
    hikaye.append(Spacer(1, 5 * mm))

    b2 = bolum_stili(bolum('2. RISK VE VARYANS KARSILASTIRMASI'))
    risk_satirlari = [
        ('Gecmis risk siniri', f"{eski_risk_siniri:.6f}"),
        ('Markowitz takim risk siniri', f"{yeni_risk_siniri:.6f}"),
        ('Risk farki', f"{fark:+.6f}"),
        ('Gecmis varyans', f"{gecmis_varyans:.6f}"),
        ('Markowitz takim beklenen varyansi', f"{markowitz_takim_beklenen_varyans:.6f}"),
        ('Varyans farki', f"{varyans_farki:.6f}"),
        ('Varyans degisim orani',
         f"%{varyans_azalis_orani:.2f} azalis" if varyans_farki >= 0
         else f"%{abs(varyans_azalis_orani):.2f} artis")
    ]
    risk_renkleri = {
        1: yesil_pdf,
        2: mavi_pdf if fark >= 0 else kirmizi_pdf,
        4: yesil_pdf if varyans_farki >= 0 else kirmizi_pdf,
        6: yesil_pdf if varyans_farki >= 0 else kirmizi_pdf
    }
    hikaye.append(KeepTogether([b2, Spacer(1, 2 * mm), bilgi_tablosu(risk_satirlari, risk_renkleri)]))
    hikaye.append(Spacer(1, 5 * mm))

    b3 = bolum_stili(bolum('3. ISKO PERFORMANS VE TAHMIN SONUCLARI'))
    ml_mae_metin = (
        f"{ml_cv_mae:.6f} ({ml_cv_mae * 100:.2f} puan)"
        if pd.notna(ml_cv_mae) else 'Hesaplanamadi'
    )
    isko_satirlari = [
        ('Hedef normal ISKO', f"%{hedef_isko * 100:.2f}"),
        ('Toplam degerlendirilen takim kombinasyonu', str(kombinasyon_sayisi)),
        ('Hedef ISKO\'yu saglayan kombinasyon', str(uygun_kombinasyon_sayisi)),
        ('Gecmis ISKO ortalamasi', f"%{gecmis_isko_ortalama * 100:.2f}"),
        ('Markowitz takim gecmis ISKO ort.', f"%{markowitz_takim_gecmis_isko_ortalamasi * 100:.2f}"),
        ('Markowitz takim gelecek ISKO tahmini', f"%{tahmini_gelecek_isko * 100:.2f}"),
        ('Tahmin araligi', f"%{ml_tahmin_alt_sinir * 100:.2f} - %{ml_tahmin_ust_sinir * 100:.2f}"),
        ('Kullanilan model', ml_model_adi),
        ('Capraz dogrulama MAE', ml_mae_metin),
        ('Gecmis performans agirligi', f"{ml_hibrit_agirlik:.2f}"),
        ('Kucultulmus takim referansi', f"%{ml_takim_referansi * 100:.2f}"),
        ('Egitim kaydi / is emri', f"{ml_egitim_kayit_sayisi} / {ml_egitim_is_emri_sayisi}"),
        ('Rol gecmis kayit sayisi', str(ml_rol_gecmis_kayit_sayisi)),
        ('Birebir takim kayit sayisi', str(ml_birebir_takim_kayit_sayisi))
    ]
    hikaye.append(KeepTogether([b3, Spacer(1, 2 * mm), bilgi_tablosu(isko_satirlari, {0: yesil_pdf, 2: yesil_pdf, 5: yesil_pdf})]))
    hikaye.append(Spacer(1, 5 * mm))

    b4 = bolum_stili(bolum('4. MUHENDISLIK DEGERLENDIRMESI'))
    hedef_degerlendirmesi = (
        f"Secilen deneyim havuzlarinda hedef normal ISKO %{hedef_isko * 100:.2f} "
        f"olarak belirlenmis; toplam {kombinasyon_sayisi} takim kombinasyonundan "
        f"{uygun_kombinasyon_sayisi} tanesi bu hedefi saglamistir."
    )

    if fark > 0:
        risk_degerlendirmesi = (
            f"Secilen Markowitz takimi kalite riskini gecmise gore "
            f"{fark:.4f} puan daha guvenli bir seviyeye tasimistir."
        )
    elif fark < 0:
        risk_degerlendirmesi = (
            f"Secilen Markowitz takimi gecmise gore {abs(fark):.4f} puan "
            "daha riskli bir profil gostermektedir."
        )
    else:
        risk_degerlendirmesi = 'Markowitz takiminin risk seviyesi gecmis risk seviyesiyle aynidir.'

    if varyans_farki > 0:
        varyans_degerlendirmesi = f"Varyans %{varyans_azalis_orani:.2f} oraninda azalmistir."
    elif varyans_farki < 0:
        varyans_degerlendirmesi = f"Varyans %{abs(varyans_azalis_orani):.2f} oraninda artmistir."
    else:
        varyans_degerlendirmesi = 'Varyans degismemistir.'

    if isko_fark > 0:
        isko_degerlendirmesi = (
            f"ML tahminine gore gelecek ISKO degeri gecmis ortalamanin "
            f"{isko_fark:.4f} puan uzerindedir."
        )
    elif isko_fark < 0:
        isko_degerlendirmesi = (
            f"ML tahminine gore gelecek ISKO degeri gecmis ortalamanin "
            f"{abs(isko_fark):.4f} puan altindadir."
        )
    else:
        isko_degerlendirmesi = 'ML tahminine gore gelecek ISKO degeri gecmis ortalama ile aynidir.'

    degerlendirme_tablosu = Table(
        [[Paragraph(
            temizle(
                hedef_degerlendirmesi + ' ' +
                risk_degerlendirmesi + ' ' +
                varyans_degerlendirmesi + ' ' +
                isko_degerlendirmesi
            ),
            stil_normal
        )]],
        colWidths=[180 * mm]
    )
    degerlendirme_tablosu.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), acik_gri_pdf),
        ('BOX', (0, 0), (-1, -1), 0.6, cizgi_pdf),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8)
    ]))
    hikaye.append(KeepTogether([b4, Spacer(1, 2 * mm), degerlendirme_tablosu]))

    if grafik_yolu.exists():
        hikaye.append(PageBreak())
        hikaye.append(Paragraph('Kurumsal Gorsel Ozet', stil_alt_baslik))
        resim = RLImage(str(grafik_yolu))

        kullanilabilir_genislik = A4[0] - 30 * mm
        kullanilabilir_yukseklik = A4[1] - 55 * mm
        oran = min(
            kullanilabilir_genislik / float(resim.imageWidth),
            kullanilabilir_yukseklik / float(resim.imageHeight)
        )
        resim.drawWidth = resim.imageWidth * oran
        resim.drawHeight = resim.imageHeight * oran
        resim.hAlign = 'CENTER'
        hikaye.append(Spacer(1, 3 * mm))
        hikaye.append(resim)

    doc.build(hikaye, onFirstPage=sayfa_numarasi, onLaterPages=sayfa_numarasi)

    if not pdf_dosyasi.exists():
        raise FileNotFoundError(f"PDF dosyasi olusturulamadi: {pdf_dosyasi}")

    print(f"[BILGI] PDF dosyasi hazir: {pdf_dosyasi}")


    if os.name == 'nt':
        try:
            os.startfile(str(pdf_dosyasi))
        except Exception as acma_hatasi:
            print(f"[UYARI] PDF otomatik acilamadi: {acma_hatasi}")

except Exception as e:
    print(f"\n[HATA] Beklenmeyen bir hata olustu: {e}")
    sys.exit(1)