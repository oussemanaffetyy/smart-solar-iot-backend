import time
import json
import pandas as pd
import numpy as np
import paho.mqtt.client as mqtt
from datetime import datetime
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings("ignore")
pd.set_option('future.no_silent_downcasting', True)

# =============================================================================
#  1. PARAMÈTRES DU PROJET
# =============================================================================
PUISSANCE_KWP          = 3
PUISSANCE_W            = PUISSANCE_KWP * 1_000
I_STC                  = 1_000
CAPEX                  = 6_600
OPEX_PAR_AN            = 150
DUREE_ANS              = 25
TAUX_ACTUALISA         = 0.10
DEGRADATION_AN         = 0.007
TARIF_DT               = 0.350
T_REF                  = 25.0
COEFF_TEMP             = -0.004
GTI_MAX_PHYSIQUE       = 1_050
SEUIL_VENT_TEMPETE     = 6.0
GTI_MIN_VALIDE         = 50
ZONE_VERTE_MAX         = 2.0
ZONE_ORANGE_MAX        = 5.0
COUT_NETTOYAGE_DT      = 10
DT_H                   = 1.0

# =============================================================================
#  2 & 3. CHARGEMENT ET CONVERSION DES DONNÉES
# =============================================================================
print("⏳ Chargement des fichiers CSV et exécution des calculs IEC 61724-1...")
energy  = pd.read_csv("energy_3kw.csv",  sep=';', encoding='utf-8-sig')
weather = pd.read_csv("Weather1.csv",    sep=';', skiprows=[0, 2, 3], encoding='utf-8-sig')
dust    = pd.read_csv("dustIQ.csv",      sep=';', skiprows=[0, 2, 3], encoding='utf-8-sig')

for df in [energy, weather, dust]:
    df.columns = df.columns.str.strip()

energy['Datetime'] = pd.to_datetime(energy['Datetime'].astype(str).str.strip(), dayfirst=True, errors='coerce')
energy.rename(columns={'energy Wh': 'Energy_Wh'}, inplace=True)
energy['Energy_Wh'] = pd.to_numeric(energy['Energy_Wh'].astype(str).str.replace(',', '.').str.strip(), errors='coerce').fillna(0)
energy.dropna(subset=['Datetime'], inplace=True)
energy['Datetime'] = energy['Datetime'].dt.floor('h')

weather['Datetime'] = pd.to_datetime(weather['TIMESTAMP'], dayfirst=True, errors='coerce')
dust['Datetime']    = pd.to_datetime(dust['TIMESTAMP'],    dayfirst=True, errors='coerce')
weather.dropna(subset=['Datetime'], inplace=True)
dust.dropna(subset=['Datetime'], inplace=True)

for col in weather.columns:
    if col not in ('Datetime', 'TIMESTAMP'):
        weather[col] = pd.to_numeric(weather[col], errors='coerce')

# =============================================================================
#  4. SÉLECTION CAPTEUR ET TEMPÉRATURE
# =============================================================================
CAPTEURS = [c for c in ['SlrW', 'SlrW_2', 'SlrW_3'] if c in weather.columns]
for c in CAPTEURS:
    weather[c] = weather[c].clip(0, GTI_MAX_PHYSIQUE)

cols_resample = CAPTEURS + [c for c in ['T110PV_C_Avg', 'AirTC', 'WS_ms', 'Rain_mm_Tot'] if c in weather.columns]
weather_h = (weather.set_index('Datetime')[cols_resample].resample('1h').mean().reset_index())

if 'Rain_mm_Tot' in weather_h.columns and 'Rain_mm' not in weather_h.columns:
    weather_h.rename(columns={'Rain_mm_Tot': 'Rain_mm'}, inplace=True)

CAPTEUR_IRR = 'SlrW_2' if 'SlrW_2' in weather_h.columns else CAPTEURS[0]
weather_h['GTI'] = weather_h[CAPTEUR_IRR]

if 'T110PV_C_Avg' in weather_h.columns and weather_h['T110PV_C_Avg'].notna().sum() > 10:
    weather_h['T_module'] = weather_h['T110PV_C_Avg']
elif 'AirTC' in weather_h.columns:
    weather_h['T_module'] = weather_h['AirTC'] + 0.0342 * weather_h['GTI'].fillna(0)
else:
    weather_h['T_module'] = T_REF

# Approximation pour l'analyse financière (HSP annuel)
HEURES_SOLEIL_AN = 2080.0

# =============================================================================
#  5. DONNÉES POUSSIÈRE ET MÉTÉO (FUSION)
# =============================================================================
dust['sccp'] = pd.to_numeric(dust['sccp'], errors='coerce')
dust['SR'] = (dust['sccp'] / 1_000).clip(0.0, 1.0)
dust['soiling_pct'] = np.clip((1 - dust['SR']) * 100, 0, 50)
dust['date'] = dust['Datetime'].dt.date

poussiere_jour = dust.groupby('date').agg(soiling_pct=('soiling_pct', 'mean'), SR_mean=('SR', 'mean')).reset_index()

weather_h['date'] = weather_h['Datetime'].dt.date
weather_h['WS_ms'] = weather_h['WS_ms'].fillna(0) if 'WS_ms' in weather_h.columns else 0
weather_h['Rain_mm'] = weather_h['Rain_mm'].fillna(0) if 'Rain_mm' in weather_h.columns else 0

meteo_jour = weather_h.groupby('date').agg(rain_today=('Rain_mm', 'max'), ws_max=('WS_ms', 'max')).reset_index()
meteo_jour['rain_tomorrow'] = meteo_jour['rain_today'].shift(-1).fillna(0)
meteo_jour['ws_max_demain'] = meteo_jour['ws_max'].shift(-1).fillna(0)
meteo_jour['tempete_sable_today'] = meteo_jour['ws_max'] >= SEUIL_VENT_TEMPETE
meteo_jour['tempete_sable_tomorrow'] = meteo_jour['ws_max_demain'] >= SEUIL_VENT_TEMPETE

poussiere_jour = poussiere_jour.merge(meteo_jour, on='date', how='left').fillna(0)

energy_h = (energy[['Datetime', 'Energy_Wh']].set_index('Datetime').resample('1h').sum(min_count=1).reset_index())
meteo_h  = weather_h[['Datetime', 'GTI', 'T_module', 'WS_ms', 'Rain_mm']].copy()

data = energy_h.merge(meteo_h, on='Datetime', how='inner').dropna(subset=['Energy_Wh', 'GTI'])
data = data[(data['Energy_Wh'] > 0) & (data['GTI'] >= 0)].copy()

data['date'] = data['Datetime'].dt.date
data = data.merge(poussiere_jour, on='date', how='left').fillna(0)

# =============================================================================
#  6. CALCULS HORAIRES EXACTS IEC 61724-1
# =============================================================================
data['T_module']  = data['T_module'].fillna(T_REF)
data['F_temp']    = (1 + COEFF_TEMP * (data['T_module'] - T_REF)).clip(0.70, 1.05)
data['E_ref']     = PUISSANCE_W * (data['GTI'] / I_STC) * DT_H
data['Yf']        = data['Energy_Wh'] / PUISSANCE_W
data['Yr']        = data['GTI'] * DT_H / I_STC
data['PR_IEC']    = data['Yf'] / data['Yr'].clip(lower=1e-3)
data['Suspect']   = (data['PR_IEC'] >= 1.0) | (data['GTI'] < GTI_MIN_VALIDE)
data['PR_temp']   = (data['PR_IEC'] / data['F_temp']).clip(0)

def zone_soiling(pct):
    if pct < ZONE_VERTE_MAX: return "VERT"
    elif pct < ZONE_ORANGE_MAX: return "ORANGE"
    else: return "ROUGE"

data['Zone'] = data['soiling_pct'].apply(zone_soiling)

def decision_nettoyage(row):
    z = row['Zone']
    if z == 'VERT': return "OK — monitoring normal"
    elif z == 'ORANGE':
        if row['tempete_sable_today'] or row['tempete_sable_tomorrow']: return "ORANGE — ATTENDRE fin de tempête"
        if row['rain_today'] > 0 or row['rain_tomorrow'] > 0: return "ORANGE — ATTENDRE (pluie)"
        return "ORANGE — Préparer nettoyage"
    else:
        if row['rain_today'] > 0 or row['tempete_sable_today']: return "ROUGE — ATTENDRE (Météo défavorable)"
        return "ROUGE — NETTOYER MAINTENANT"

data['Decision'] = data.apply(decision_nettoyage, axis=1)

# =============================================================================
#  7. ANALYSE FINANCIÈRE (CALCULS GLOBAUX BATCH)
# =============================================================================
PR_global_approx = data['Yf'].sum() / data['Yr'].sum() if data['Yr'].sum() > 0 else 0.75
T_moy_global = data['T_module'].mean()
F_temp_global = 1 + COEFF_TEMP * (T_moy_global - T_REF)
PR_temp_global = PR_global_approx / F_temp_global

def prod_annee(annee, pr):
    return PUISSANCE_KWP * HEURES_SOLEIL_AN * pr * (1 - DEGRADATION_AN) ** annee

SR_5pct = 1 - 5.0 / 100

E_act_propre = sum(prod_annee(a, PR_temp_global) / (1 + TAUX_ACTUALISA)**a for a in range(1, DUREE_ANS+1))
E_act_5pct   = sum(prod_annee(a, PR_temp_global) * SR_5pct / (1 + TAUX_ACTUALISA)**a for a in range(1, DUREE_ANS+1))

OPEX_NETT_5PCT = OPEX_PAR_AN + (6 * COUT_NETTOYAGE_DT)
OPEX_act_propre = sum(OPEX_PAR_AN / (1 + TAUX_ACTUALISA)**a for a in range(1, DUREE_ANS+1))
OPEX_act_5pct   = sum(OPEX_NETT_5PCT / (1 + TAUX_ACTUALISA)**a for a in range(1, DUREE_ANS+1))

cout_total_propre = CAPEX + OPEX_act_propre
cout_total_5pct   = CAPEX + OPEX_act_5pct

LCOE_propre = cout_total_propre / max(E_act_propre, 1)
LCOE_5pct   = cout_total_5pct / max(E_act_5pct, 1)

revenus_act  = sum(prod_annee(a, PR_temp_global) * TARIF_DT / (1 + TAUX_ACTUALISA)**a for a in range(1, DUREE_ANS+1))
VAN_propre = revenus_act - cout_total_propre
economie_annuelle_an1 = prod_annee(0, PR_temp_global) * TARIF_DT
PAYBACK_ANS = CAPEX / economie_annuelle_an1 if economie_annuelle_an1 > 0 else float('inf')

# =============================================================================
#  8. MACHINE LEARNING (RF & Isolation Forest)
# =============================================================================
FEATURES_RF = ['GTI', 'T_module', 'soiling_pct', 'F_temp']
TARGET_RF   = 'Energy_Wh'

ml_data = data[~data['Suspect'] & (data['GTI'] >= GTI_MIN_VALIDE)].copy().dropna(subset=FEATURES_RF + [TARGET_RF])

# RF Train
X = ml_data[FEATURES_RF].values
y = ml_data[TARGET_RF].values
rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X, y)
ml_data['E_pred_Wh'] = rf.predict(X)

# Isolation Forest Train
FEATURES_ISO = ['GTI', 'T_module', 'PR_IEC', 'soiling_pct', 'F_temp']
scaler = StandardScaler()
X_iso = scaler.fit_transform(ml_data[FEATURES_ISO].values)
iso_model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42, n_jobs=-1)
iso_model.fit(X_iso)
ml_data['anomaly_flag'] = iso_model.predict(X_iso)

P10_E_RATIO  = 0.70
P90_T_MODULE = 46.6
P10_PR       = 0.70
P90_PR       = 0.74
P90_SOILING  = 0.80

def classifier_anomalie(row):
    if row['anomaly_flag'] == 1: return "Normal"
    e_ratio = row['Energy_Wh'] / max(row['E_ref'], 1.0)
    if row['GTI'] > 150 and e_ratio < P10_E_RATIO: return "OMBRAGE"
    if row['T_module'] > P90_T_MODULE and row['PR_IEC'] < P10_PR: return "SURCHAUFFE"
    if row['soiling_pct'] > P90_SOILING and row['PR_IEC'] < P10_PR: return "ENCRASSEMENT"
    if row['PR_IEC'] > P90_PR: return "CAPTEUR"
    return "AUTRE"

ml_data['classe_anomalie'] = ml_data.apply(classifier_anomalie, axis=1)

# =============================================================================
#  9. INTÉGRATION MQTT (FINANCE + TEMPS RÉEL)
# =============================================================================
BROKER = "broker.hivemq.com"
PORT = 1883
TOPIC_LIVE = "smart_solar_iot/live_data"
TOPIC_FINANCE = "smart_solar_iot/financial_report"

client = mqtt.Client()
client.connect(BROKER, PORT, 60)
print(f"\nModèles entraînés. Connecté au Broker MQTT {BROKER}:{PORT}")

# --- A. ENVOI DU RAPPORT FINANCIER (BATCH) ---
financial_payload = {
    "lcoe_sans_soiling": round(LCOE_propre, 4),
    "lcoe_seuil_5": round(LCOE_5pct, 4),
    "van": round(VAN_propre, 2),
    "payback": round(PAYBACK_ANS, 1),
    "economies_annuelles": round(economie_annuelle_an1, 2),
    "capex": CAPEX,
    "opex": OPEX_PAR_AN
}

print("Publication du rapport financier en cours...")
client.publish(TOPIC_FINANCE, json.dumps(financial_payload), retain=True)
print(f"Payload Finance : {json.dumps(financial_payload)}")

# --- B. ENVOI DU STREAM TEMPS RÉEL (LIGNE PAR LIGNE) ---
print("\nLancement du Stream MQTT Temps Réel...")
GREEN = '\033[92m'
YELLOW = '\033[93m'
RED = '\033[91m'
RESET = '\033[0m'

for index, row in ml_data.iterrows():
    payload = {
        "timestamp": datetime.now().isoformat(),
        "original_time": str(row['Datetime']),
        "energy_wh": round(row['Energy_Wh'], 2),
        "energy_pred_wh": round(row['E_pred_Wh'], 2),
        "pr_iec": round(row['PR_IEC'] * 100, 2),
        "soiling_pct": round(row['soiling_pct'], 2),
        "temp_c": round(row['T_module'], 2),
        "wind_ms": round(row['WS_ms'], 2),
        "rain_mm": round(row['Rain_mm'], 2),
        "zone": row['Zone'],
        "decision": row['Decision'],
        "anomaly_class": row['classe_anomalie']
    }

    if payload['anomaly_class'] != "Normal" or payload['zone'] == "ROUGE":
        color = RED
    elif payload['zone'] == "ORANGE":
        color = YELLOW
    else:
        color = GREEN

    client.publish(TOPIC_LIVE, json.dumps(payload))
    
    print(f"{color}[{payload['original_time']}] | PR: {payload['pr_iec']}% | Zone: {payload['zone']} | Anomaly: {payload['anomaly_class']}")
    print(f"Data: {json.dumps(payload)}{RESET}\n")
    
    time.sleep(3)