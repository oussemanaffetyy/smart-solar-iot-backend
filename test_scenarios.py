import time
import json
import paho.mqtt.client as mqtt
from datetime import datetime

# =============================================================================
# 1. PARAMÈTRES DU BROKER MQTT
# =============================================================================

BROKER = "broker.hivemq.com" 
#BROKER = "192.168.1.16"
PORT = 1883

TOPIC_LIVE = "smart_solar_iot/live_data"
TOPIC_FINANCE = "smart_solar_iot/financial_report"

# Fix pour le DeprecationWarning (Paho MQTT v2)
if hasattr(mqtt, 'CallbackAPIVersion'):
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1)
else:
    client = mqtt.Client()

try:
    client.connect(BROKER, PORT, 60)
    print(f" Connecté au Broker : {BROKER}")
except Exception as e:
    print(f"Erreur de connexion : {e}")
    print("Astuce : Si c'est [Errno 13] Permission denied, essayez de partager la 4G de votre téléphone.")
    exit()

# =============================================================================
# 2. ENVOI DU RAPPORT FINANCIER (Une seule fois au début)
# =============================================================================
financial_payload = {
    "lcoe_sans_soiling": 0.1994,
    "lcoe_seuil_5": 0.2243,
    "van": 6011.0,
    "payback": 4.0,
    "economies_annuelles": 6457.0,
    "capex": 6600.0,
    "opex": 150.0
}

print("\n Publication du rapport financier en cours...")
client.publish(TOPIC_FINANCE, json.dumps(financial_payload), retain=True)
print(f" Payload Finance envoyé : {json.dumps(financial_payload)}")


# =============================================================================
# 3. SCÉNARIOS DE TEST POUR LE DASHBOARD (Boucle)
# =============================================================================
print("\nDébut de la simulation de TEST (Scénarios forcés)...")

scenarios = [
    {
        "name": "1. Normal (VERT)",
        "data": {"energy_wh": 2010.0, "energy_pred_wh": 2015.0, "pr_iec": 72.2, "soiling_pct": 0.5, "temp_c": 35.0, "wind_ms": 2.0, "rain_mm": 0.0, "zone": "VERT", "decision": "OK — monitoring normal", "anomaly_class": "Normal"}
    },
    {
        "name": "2. Zone ORANGE (Préparation)",
        "data": {"energy_wh": 1800.0, "energy_pred_wh": 1950.0, "pr_iec": 68.5, "soiling_pct": 3.8, "temp_c": 36.5, "wind_ms": 1.5, "rain_mm": 0.0, "zone": "ORANGE", "decision": "ORANGE — Préparer nettoyage", "anomaly_class": "Normal"}
    },
    {
        "name": "3. Zone ROUGE (Nettoyage immédiat !)",
        "data": {"energy_wh": 1400.0, "energy_pred_wh": 1900.0, "pr_iec": 60.1, "soiling_pct": 6.5, "temp_c": 38.0, "wind_ms": 1.0, "rain_mm": 0.0, "zone": "ROUGE", "decision": "ROUGE — NETTOYER MAINTENANT", "anomaly_class": "Normal"}
    },
    {
        "name": "4. Anomalie: OMBRAGE",
        "data": {"energy_wh": 500.0, "energy_pred_wh": 1800.0, "pr_iec": 40.5, "soiling_pct": 1.0, "temp_c": 30.0, "wind_ms": 2.5, "rain_mm": 0.0, "zone": "VERT", "decision": "OK — monitoring normal", "anomaly_class": "OMBRAGE"}
    },
    {
        "name": "5. Anomalie: SURCHAUFFE",
        "data": {"energy_wh": 1600.0, "energy_pred_wh": 2000.0, "pr_iec": 65.0, "soiling_pct": 0.8, "temp_c": 52.5, "wind_ms": 0.5, "rain_mm": 0.0, "zone": "VERT", "decision": "OK — monitoring normal", "anomaly_class": "SURCHAUFFE"}
    },
    {
        "name": "6. Météo défavorable (Attendre)",
        "data": {"energy_wh": 800.0, "energy_pred_wh": 850.0, "pr_iec": 71.0, "soiling_pct": 5.5, "temp_c": 22.0, "wind_ms": 8.5, "rain_mm": 5.0, "zone": "ROUGE", "decision": "ROUGE — ATTENDRE (Météo défavorable)", "anomaly_class": "Normal"}
    }
]

try:
    while True:
        for s in scenarios:
            payload = s["data"]
            # Mise à jour du temps en temps réel
            payload["timestamp"] = datetime.now().isoformat()
            payload["original_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            client.publish(TOPIC_LIVE, json.dumps(payload))
            
            print(f"\n {s['name']}")
            print(f"  Payload: {json.dumps(payload)}")
            
            # Pause de 5 secondes avant le prochain scénario
            time.sleep(5)
            
except KeyboardInterrupt:
    print("\n Test arrêté par l'utilisateur.")
    client.disconnect()