import json, os, base64, urllib.request, urllib.parse
import boto3

bedrock = boto3.client("bedrock-runtime")
polly = boto3.client("polly")
# Copy the exact model ID from the Bedrock playground and set it as an env var named MODEL_ID
MODEL_ID = os.environ.get("MODEL_ID", "amazon.nova-lite-v1:0")

LANGS = {"en": "English", "hi": "Hindi (Devanagari script)", "bn": "Bengali (Bengali script)"}
RED_FLAGS = ["chest pain", "can't breathe", "cannot breathe", "unconscious", "seene mein dard",
             "saans nahi", "सीने में दर्द", "सांस नहीं", "বুকে ব্যথা", "শ্বাস নিতে পারছি না"]


def get(url):
    with urllib.request.urlopen(url, timeout=8) as r:
        return json.loads(r.read())


def geocode(city):
    q = urllib.parse.urlencode({"name": city, "count": 1})
    r = get(f"https://geocoding-api.open-meteo.com/v1/search?{q}")["results"][0]
    return r["latitude"], r["longitude"], r["name"]


def live_data(lat, lon):
    w = get(f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            "&current=temperature_2m,relative_humidity_2m")["current"]
    a = get(f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={lat}"
            f"&longitude={lon}&current=us_aqi")["current"]
    return {"temp": w["temperature_2m"], "humidity": w["relative_humidity_2m"], "aqi": a["us_aqi"]}


def risk_level(d, age, conditions):
    aqi, t = d["aqi"], d["temp"]
    score = 0 if aqi <= 100 else 1 if aqi <= 150 else 2 if aqi <= 200 else 3
    score += 0 if t >= 12 else 1 if t >= 7 else 2 if t >= 3 else 3
    vulnerable = age in ("child", "elderly") or set(conditions) & {"asthma", "heart", "pregnancy"}
    if vulnerable and aqi > 100:
        score += 1
    return "Low" if score <= 1 else "Moderate" if score <= 3 else "High"


def ask_model(city, d, level, age, conditions, question, lang):
    system = ("You are SardiSaathi, a winter health helper for India. Give general wellness advice "
              "only. Never diagnose or give medicine doses. Use short, simple sentences.")
    prompt = f"""City: {city}. Temperature: {d['temp']}C. Humidity: {d['humidity']}%. AQI: {d['aqi']}.
Risk level (already computed, do not change): {level}.
Person: {age}, conditions: {', '.join(conditions) or 'none'}.
Question: {question or 'What should I do today?'}
Reply ONLY with JSON in {LANGS[lang]}, with keys:
"summary" (2 short spoken sentences), "do" (3 short items), "avoid" (3 short items)."""
    resp = bedrock.converse(modelId=MODEL_ID, system=[{"text": system}],
                            messages=[{"role": "user", "content": [{"text": prompt}]}],
                            inferenceConfig={"maxTokens": 600, "temperature": 0.3})
    text = resp["output"]["message"]["content"][0]["text"].strip()
    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(text)
    except Exception:
        return {"summary": text, "do": [], "avoid": []}


def speak(text, lang):
    if lang not in ("hi", "en"):
        return None  # Bengali: use browser speech on the frontend
    r = polly.synthesize_speech(Text=text, VoiceId="Kajal", Engine="neural", OutputFormat="mp3",
                                LanguageCode="hi-IN" if lang == "hi" else "en-IN")
    return base64.b64encode(r["AudioStream"].read()).decode()


def lambda_handler(event, context):
    body = json.loads(event.get("body") or "{}") if "body" in event else event
    city = body.get("city", "Delhi")
    age = body.get("ageGroup", "adult")
    conditions = body.get("conditions", [])
    question = body.get("question", "")
    lang = body.get("language", "en")
    want_audio = body.get("audio", False)

    if any(k in question.lower() for k in RED_FLAGS):
        out = {"riskLevel": "Emergency",
               "summary": "This may be serious. Please call 112 or 108 or see a doctor now.",
               "do": [], "avoid": [], "audio": None}
        return {"statusCode": 200, "body": json.dumps(out, ensure_ascii=False)}

    lat, lon, name = geocode(city)
    d = live_data(lat, lon)
    level = risk_level(d, age, conditions)
    ans = ask_model(name, d, level, age, conditions, question, lang)
    out = {"city": name, "riskLevel": level, **d, **ans,
           "audio": speak(ans.get("summary", ""), lang) if want_audio else None}
    return {"statusCode": 200, "body": json.dumps(out, ensure_ascii=False)}
