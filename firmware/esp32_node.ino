/*
 * Gage Monitoring Node — ESP32 (Wokwi / breadboard)
 * DHT22 + soil (pot) + LDR -> OLED, LED, buzzer, and POST to the Gage backend.
 * Libraries: "DHT sensor library" (Adafruit), "Adafruit SSD1306", "Adafruit GFX".
 *
 * Debugging: open the Serial Monitor at 115200 baud. Every step prints a line:
 *   [wifi] ...      joining the network (and the reason when it fails)
 *   [server] ...    startup check that the Gage server answers at BACKEND
 *   [sensors] ...   each reading and the HTTP code the server returned
 * HTTP codes: 200 sent | 401 wrong NODE_KEY | 422 bad payload | -1 not connected /
 * server unreachable (server not running, wrong BACKEND IP, firewall, or a network
 * that blocks device-to-device traffic).
 */
#include <WiFi.h>
#include <HTTPClient.h>
#include <DHT.h>
#include <Wire.h>
#include <Adafruit_SSD1306.h>

// ---- configuration ----
// Fill these in locally before flashing; never commit real credentials.
const char* WIFI_SSID = "Hide yo wifi";          // 2.4 GHz network (the ESP32 has no 5 GHz)
const char* WIFI_PASS = "YOUR_WIFI_PASSWORD";
// The PC running Gage, on the SAME network as the node. Find it with `ipconfig`
// (Wi-Fi -> IPv4 Address); it changes when the PC joins another network.
// Start the server with:  python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
const char* BACKEND   = "http://10.125.248.57:8000";
const char* NODE_KEY  = "demo-node-key-123";      // must match the key of node demo-node-1
const char* FIRMWARE  = "1.2.0";

// ---- pins ----
#define DHT_PIN     4     // DHT22 DATA
#define DHT_TYPE    DHT22
#define SOIL_PIN    34    // potentiometer SIG (input-only ADC1)
#define LIGHT_PIN   35    // LDR module AO    (input-only ADC1)
#define LED_PIN     2     // -> 220R -> LED anode, cathode -> GND
#define BUZZER_PIN  15    // buzzer +, other leg -> GND
#define SDA_PIN     21    // OLED SDA
#define SCL_PIN     22    // OLED SCL

// Calibration — every probe differs, measure yours once.
const int SOIL_DRY   = 3200;  // ADC in dry air -> 0 %   (pot demo: 4095)
const int SOIL_WET   = 1300;  // ADC in water   -> 100 % (pot demo: 0)
const int LIGHT_DARK = 3000;  // ADC in darkness -> 0 %
const int LIGHT_SUN  = 400;   // ADC in bright light -> 100 %

// Alert thresholds (mirror backend/config.py)
const float SOIL_MIN = 20.0, TEMP_MAX = 40.0, HUM_MAX = 85.0;

const unsigned long SENSOR_INTERVAL_MS    = 30000;
const unsigned long HEARTBEAT_INTERVAL_MS = 60000;
const unsigned long WIFI_TIMEOUT_MS       = 20000;
const unsigned long WIFI_RETRY_MS         = 10000;   // retry joining this often while offline
const uint16_t      HTTP_TIMEOUT_MS       = 8000;

DHT dht(DHT_PIN, DHT_TYPE);
Adafruit_SSD1306 display(128, 64, &Wire, -1);
unsigned long lastSensor = 0, lastHeartbeat = 0, lastBlink = 0, lastWifiTry = 0;
bool alert = false, firstReading = true;

float pct(int raw, int lo, int hi) {          // lo -> 0 %, hi -> 100 %
  return constrain(100.0f * (lo - raw) / (float)(lo - hi), 0.0f, 100.0f);
}

void showStatus(const String& l1, const String& l2, const String& l3 = "") {
  display.clearDisplay();
  display.setTextSize(1);
  display.setTextColor(SSD1306_WHITE);
  display.setCursor(0, 0);  display.println("Gage Node");
  display.setCursor(0, 20); display.println(l1);
  display.setCursor(0, 34); display.println(l2);
  display.setCursor(0, 48); display.println(l3);
  display.display();
}

void beep(int ms) { tone(BUZZER_PIN, 2000, ms); }   // works for passive piezo

const char* wifiReason(wl_status_t s) {
  switch (s) {
    case WL_NO_SSID_AVAIL:  return "network not found (name wrong, or 5 GHz only)";
    case WL_CONNECT_FAILED: return "connect failed (password wrong?)";
    case WL_CONNECTION_LOST:return "connection lost";
    case WL_DISCONNECTED:   return "disconnected (password wrong, or out of range)";
    case WL_IDLE_STATUS:    return "idle";
    default:                return "unknown";
  }
}

bool connectWifi(unsigned long timeoutMs) {
  if (WiFi.status() == WL_CONNECTED) return true;
  Serial.printf("[wifi] joining \"%s\" ...\n", WIFI_SSID);
  showStatus("Connecting WiFi", WIFI_SSID);
  WiFi.disconnect();
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  unsigned long t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < timeoutMs) {
    delay(250);
    digitalWrite(LED_PIN, !digitalRead(LED_PIN));
  }
  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("[wifi] connected: ip %s, gateway %s, signal %d dBm\n",
                  WiFi.localIP().toString().c_str(), WiFi.gatewayIP().toString().c_str(), WiFi.RSSI());
    return true;
  }
  Serial.printf("[wifi] FAILED: %s\n", wifiReason(WiFi.status()));
  return false;
}

// POST JSON with the node key. Returns the HTTP code, or a negative HTTPClient error.
int postJson(const char* path, const String& body) {
  if (WiFi.status() != WL_CONNECTED) return -1;
  HTTPClient http;
  http.setTimeout(HTTP_TIMEOUT_MS);
  http.setConnectTimeout(HTTP_TIMEOUT_MS);
  http.begin(String(BACKEND) + path);
  http.addHeader("Content-Type", "application/json");
  http.addHeader("X-Node-Key", NODE_KEY);
  int code = http.POST(body);
  if (code < 0) {
    Serial.printf("[http] %s failed: %s\n", path, http.errorToString(code).c_str());
  } else if (code != 200) {
    Serial.printf("[http] %s -> %d: %s\n", path, code, http.getString().c_str());
  }
  http.end();
  return code;
}

// Startup check: does the Gage server answer at BACKEND at all?
void checkServer() {
  if (WiFi.status() != WL_CONNECTED) return;
  HTTPClient http;
  http.setConnectTimeout(HTTP_TIMEOUT_MS);
  http.setTimeout(HTTP_TIMEOUT_MS);
  http.begin(String(BACKEND) + "/");
  int code = http.GET();
  http.end();
  if (code > 0) {
    Serial.printf("[server] %s answered (HTTP %d)\n", BACKEND, code);
    showStatus("Server OK", BACKEND);
  } else {
    Serial.printf("[server] %s UNREACHABLE (%s). Is uvicorn running with --host 0.0.0.0, "
                  "is the IP right, and is port 8000 allowed in the PC's firewall?\n",
                  BACKEND, HTTPClient::errorToString(code).c_str());
    showStatus("Server unreachable", BACKEND, "check IP/firewall");
    beep(400);
  }
  delay(1500);
}

void setup() {
  Serial.begin(115200);
  delay(200);
  Serial.printf("\nGage node firmware %s\n", FIRMWARE);
  pinMode(LED_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  analogReadResolution(12);            // 0..4095, matches the calibration above
  dht.begin();
  Wire.begin(SDA_PIN, SCL_PIN);
  if (!display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) Serial.println("no OLED at 0x3C");

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);                // steadier connection for regular uploads
  WiFi.setAutoReconnect(true);
  bool ok = connectWifi(WIFI_TIMEOUT_MS);
  lastWifiTry = millis();
  digitalWrite(LED_PIN, ok);
  showStatus(ok ? "WiFi connected" : "Offline mode",
             ok ? WiFi.localIP().toString() : "sensors only");
  beep(80);
  delay(1000);
  checkServer();
  delay(1000);                         // DHT22 needs ~1-2 s after power-up
}

void loop() {
  unsigned long now = millis();

  // Keep trying to (re)join the network while offline, without blocking for long.
  if (WiFi.status() != WL_CONNECTED && now - lastWifiTry >= WIFI_RETRY_MS) {
    lastWifiTry = now;
    if (connectWifi(5000)) checkServer();
  }

  if (firstReading || now - lastSensor >= SENSOR_INTERVAL_MS) {
    firstReading = false;
    lastSensor = now;
    float t = dht.readTemperature();
    float h = dht.readHumidity();
    int soilRaw = analogRead(SOIL_PIN), lightRaw = analogRead(LIGHT_PIN);
    float soil  = pct(soilRaw,  SOIL_DRY,   SOIL_WET);
    float light = pct(lightRaw, LIGHT_DARK, LIGHT_SUN);

    if (isnan(t) || isnan(h)) {
      Serial.printf("[sensors] DHT22 read error (pin %d); nothing sent\n", DHT_PIN);
      showStatus("DHT read error", "check pin " + String(DHT_PIN));
      alert = true;
    } else {
      alert = soil < SOIL_MIN || t > TEMP_MAX || h > HUM_MAX;
      String body = "{\"temperature\":" + String(t, 1) +
                    ",\"humidity\":" + String(h, 1) +
                    ",\"soil_moisture\":" + String(soil, 1) +
                    ",\"battery\":100}";
      int code = postJson("/node/sensors", body);
      Serial.printf("[sensors] T %.1f C, H %.1f %%, soil %.1f %% (raw %d), light %.0f %% (raw %d) -> %s\n",
                    t, h, soil, soilRaw, light, lightRaw,
                    code == 200 ? "sent (200)" : (code < 0 ? "NOT sent (offline/unreachable)"
                                                            : ("NOT sent, HTTP " + String(code)).c_str()));
      showStatus("T:" + String(t, 1) + "C  H:" + String(h, 0) + "%",
                 "Soil:" + String(soil, 0) + "%  Lux:" + String(light, 0) + "%",
                 code == 200 ? "sent" : (code < 0 ? "offline" : "http " + String(code)));
      if (alert || (code > 0 && code != 200)) beep(150);
      if (light < 15) Serial.println("too dark for a useful camera shot");
    }
  }

  if (now - lastHeartbeat >= HEARTBEAT_INTERVAL_MS) {
    lastHeartbeat = now;
    int code = postJson("/node/heartbeat",
             "{\"source\":\"esp32\",\"battery\":100,\"wifi_strength\":" +
             String(WiFi.RSSI()) + ",\"firmware_version\":\"" + FIRMWARE + "\"}");
    Serial.printf("[heartbeat] -> %d\n", code);
  }

  // LED: steady = healthy, blinking = alert
  if (alert && now - lastBlink >= 400) {
    lastBlink = now;
    digitalWrite(LED_PIN, !digitalRead(LED_PIN));
  } else if (!alert) {
    digitalWrite(LED_PIN, HIGH);
  }
}
