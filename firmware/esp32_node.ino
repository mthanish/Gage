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
#include <LittleFS.h>
#include <esp_system.h>
#include <sys/time.h>
#include <time.h>
#include <math.h>

// ---- configuration ----
// Fill these in locally before flashing; never commit real credentials.
const char* WIFI_SSID = "Hide yo wifi";          // 2.4 GHz network (the ESP32 has no 5 GHz)
const char* WIFI_PASS = "YOUR_WIFI_PASSWORD";
// The PC running Gage, on the SAME network as the node. Find it with `ipconfig`
// (Wi-Fi -> IPv4 Address); it changes when the PC joins another network.
// Start the server with:  python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
const char* BACKEND   = "http://10.125.248.57:8000";
const char* NODE_KEY  = "demo-node-key-123";      // must match the key of node demo-node-1
const char* FIRMWARE  = "1.3.0";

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
const unsigned long REPLAY_INTERVAL_MS    = 1000;
const unsigned long REPLAY_BACKOFF_MS     = 10000;
const unsigned long CLOCK_RETRY_MS        = 60000;
const unsigned long CLOCK_SYNC_MS         = 600000;
const unsigned int  QUEUE_LIMIT           = 120;  // 1 hour at 30-second sample interval
const unsigned int  RAM_QUEUE_LIMIT       = 8;    // fallback if flash cannot be mounted
const char* QUEUE_DIR = "/gage_queue";

DHT dht(DHT_PIN, DHT_TYPE);
Adafruit_SSD1306 display(128, 64, &Wire, -1);
unsigned long lastSensor = 0, lastHeartbeat = 0, lastBlink = 0, lastWifiTry = 0;
bool alert = false, firstReading = true;
bool storageReady = false, clockReady = false;
unsigned long lastReplay = 0, replayDelay = REPLAY_INTERVAL_MS, lastClockSync = 0;
unsigned int queueDepth = 0, ramDepth = 0;
uint32_t nextSequence = 1;
unsigned long droppedSinceBoot = 0;
String ramQueue[RAM_QUEUE_LIMIT];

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

// Server time is authoritative on this local network. Unlike public NTP, this
// works when the ESP32 and backend have only local Wi-Fi. The ESP32 keeps UTC
// while disconnected, but after reboot before synchronization timestamps are
// explicitly unknown (not substituted with a misleading upload timestamp).
bool syncClock() {
  if (WiFi.status() != WL_CONNECTED) return false;
  HTTPClient http;
  http.setTimeout(HTTP_TIMEOUT_MS);
  http.setConnectTimeout(HTTP_TIMEOUT_MS);
  http.begin(String(BACKEND) + "/node/time");
  http.addHeader("X-Node-Key", NODE_KEY);
  int code = http.GET();
  String body = code == 200 ? http.getString() : String();
  http.end();
  body.trim();
  char* end = nullptr;
  const char* raw = body.c_str();
  long long epoch = strtoll(raw, &end, 10);
  if (end == raw || *end != '\0' || epoch < 1704067200LL || epoch > 4102444800LL) {
    Serial.printf("[time] unavailable, HTTP %d; capture time may be unknown\n", code);
    return false;
  }
  struct timeval tv = {(time_t)epoch, 0};
  if (settimeofday(&tv, nullptr) != 0) return false;
  clockReady = true;
  Serial.println("[time] UTC synchronized with Gage");
  return true;
}

String captureTimestamp() {
  time_t t = time(nullptr);
  if (!clockReady || t < 1704067200) return "";
  struct tm utc;
  if (!gmtime_r(&t, &utc)) return "";
  char iso[25];
  if (!strftime(iso, sizeof(iso), "%Y-%m-%dT%H:%M:%SZ", &utc)) return "";
  return String(iso);
}

String readingId() {
  char id[34];
  snprintf(id, sizeof(id), "%08lx%08lx%08lx%08lx",
           (unsigned long)esp_random(), (unsigned long)esp_random(),
           (unsigned long)esp_random(), (unsigned long)esp_random());
  return String(id);
}

String jsonNumber(float value) { return isfinite(value) ? String(value, 1) : String("null"); }
String displayNumber(float value, int digits = 0) { return isfinite(value) ? String(value, digits) : String("--"); }

String basenameOf(const String& path) {
  int slash = path.lastIndexOf('/');
  return slash >= 0 ? path.substring(slash + 1) : path;
}

String oldestPath() {
  String best;
  File dir = LittleFS.open(QUEUE_DIR);
  if (!dir || !dir.isDirectory()) return best;
  File f = dir.openNextFile();
  while (f) {
    String name = basenameOf(String(f.name()));
    if (!f.isDirectory() && name.endsWith(".json") &&
        (!best.length() || name.compareTo(basenameOf(best)) < 0)) {
      best = String(QUEUE_DIR) + "/" + name;
    }
    f.close();
    f = dir.openNextFile();
  }
  dir.close();
  return best;
}

bool dropFile(const String& path) {
  if (!path.length() || !LittleFS.remove(path)) return false;
  if (queueDepth) --queueDepth;
  return true;
}

void reportDrop(const char* reason) {
  ++droppedSinceBoot;
  Serial.printf("[queue] DATA LOSS: %s (dropped since boot=%lu)\n", reason, droppedSinceBoot);
}

void initQueue() {
  // Never auto-format a failed filesystem: that could erase previously queued
  // data. Initialize a blank LittleFS partition explicitly on a new device.
  storageReady = LittleFS.begin(false);
  if (storageReady && !LittleFS.exists(QUEUE_DIR)) storageReady = LittleFS.mkdir(QUEUE_DIR);
  if (!storageReady) {
    Serial.println("[queue] flash unavailable; RAM-only fallback (not reboot durable)");
    return;
  }
  File dir = LittleFS.open(QUEUE_DIR);
  if (!dir || !dir.isDirectory()) { storageReady = false; return; }
  File f = dir.openNextFile();
  while (f) {
    String name = basenameOf(String(f.name()));
    bool partial = name.endsWith(".tmp");
    bool record = name.endsWith(".json");
    f.close();
    if (partial) {
      LittleFS.remove(String(QUEUE_DIR) + "/" + name);
      reportDrop("interrupted uncommitted flash write");
    } else if (record) {
      ++queueDepth;
      unsigned long seq = strtoul(name.c_str(), nullptr, 10);
      if (seq >= nextSequence) nextSequence = seq + 1;
    }
    f = dir.openNextFile();
  }
  dir.close();
  while (queueDepth > QUEUE_LIMIT) {
    if (!dropFile(oldestPath())) break;
    reportDrop("queue exceeded configured storage bound");
  }
  Serial.printf("[queue] restored %u durable sample(s)\n", queueDepth);
}

bool persistSample(const String& body) {
  if (!storageReady) return false;
  char name[24];
  snprintf(name, sizeof(name), "/%010lu.json", (unsigned long)nextSequence++);
  String path = String(QUEUE_DIR) + name;
  String tmp = path + ".tmp";
  File f = LittleFS.open(tmp, "w");
  if (!f) return false;
  size_t written = f.print(body);
  f.flush();
  f.close();
  // LittleFS rename makes a complete file discoverable; the spool never posts
  // a partial temp file. Keep existing samples if the new write fails.
  if (written != body.length() || !LittleFS.rename(tmp, path)) {
    LittleFS.remove(tmp);
    return false;
  }
  ++queueDepth;
  while (queueDepth > QUEUE_LIMIT) {
    if (!dropFile(oldestPath())) {
      // A failed removal should not lead to unlimited growth.
      if (dropFile(path)) return false;
      storageReady = false;
      Serial.println("[queue] flash removal failed, entering RAM fallback");
      break;
    }
    reportDrop("durable queue full; oldest sample expired");
  }
  return true;
}

void enqueueSample(const String& body) {
  if (persistSample(body)) return;
  if (ramDepth == RAM_QUEUE_LIMIT) {
    for (unsigned int i = 1; i < ramDepth; ++i) ramQueue[i - 1] = ramQueue[i];
    --ramDepth;
    reportDrop("RAM queue full; oldest volatile sample expired");
  }
  ramQueue[ramDepth++] = body;
  Serial.println("[queue] sample buffered in volatile RAM (flash unavailable/full)");
}

bool permanentlyRejected(int code) { return code == 409 || code == 422; }

void replayOne() {
  if (WiFi.status() != WL_CONNECTED || (!queueDepth && !ramDepth)) return;
  unsigned long now = millis();
  if (now - lastReplay < replayDelay) return;
  lastReplay = now;
  String path = storageReady && queueDepth ? oldestPath() : "";
  String body;
  if (path.length()) {
    File f = LittleFS.open(path, "r");
    if (!f) { replayDelay = REPLAY_BACKOFF_MS; return; }
    body = f.readString();
    f.close();
  } else if (ramDepth) body = ramQueue[0];
  else return;
  int code = postJson("/node/sensors", body);
  if (code == 200 || permanentlyRejected(code)) {
    if (permanentlyRejected(code)) reportDrop("server permanently rejected sample");
    if (path.length()) {
      // A lost acknowledgement leaves the exact sample on flash; retrying the
      // same reading_id is harmless on the updated backend.
      if (!dropFile(path)) { replayDelay = REPLAY_BACKOFF_MS; return; }
    } else {
      for (unsigned int i = 1; i < ramDepth; ++i) ramQueue[i - 1] = ramQueue[i];
      ramQueue[--ramDepth] = "";
    }
    replayDelay = REPLAY_INTERVAL_MS;
  } else replayDelay = REPLAY_BACKOFF_MS;
}

// Normal online uploads avoid unnecessary flash wear; failed/ambiguous uploads
// and offline captures have their original serialized payload persisted verbatim.
void sendOrQueue(const String& body) {
  if (!queueDepth && !ramDepth && WiFi.status() == WL_CONNECTED) {
    int code = postJson("/node/sensors", body);
    if (code == 200) return;
    if (permanentlyRejected(code)) { reportDrop("server permanently rejected sample"); return; }
  }
  enqueueSample(body);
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

  initQueue();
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
  if (ok) { syncClock(); lastClockSync = millis(); }
  delay(1000);                         // DHT22 needs ~1-2 s after power-up
}

void loop() {
  unsigned long now = millis();

  // Keep trying to (re)join the network while offline, without blocking for long.
  if (WiFi.status() != WL_CONNECTED && now - lastWifiTry >= WIFI_RETRY_MS) {
    lastWifiTry = now;
    if (connectWifi(5000)) { syncClock(); lastClockSync = millis(); }
  }

  if (WiFi.status() == WL_CONNECTED &&
      millis() - lastClockSync >= (clockReady ? CLOCK_SYNC_MS : CLOCK_RETRY_MS)) {
    lastClockSync = millis();
    syncClock();
  }
  now = millis();
  if (firstReading || now - lastSensor >= SENSOR_INTERVAL_MS) {
    firstReading = false;
    lastSensor = now;
    // Missing/invalid channels remain null; independent good channels survive
    // a DHT failure. ADC rail readings can mean an open/shorted probe.
    float t = dht.readTemperature(), h = dht.readHumidity();
    if (!isfinite(t) || t < -40 || t > 80) t = NAN;
    if (!isfinite(h) || h < 0 || h > 100) h = NAN;
    int soilRaw = analogRead(SOIL_PIN), lightRaw = analogRead(LIGHT_PIN);
    float soil = (soilRaw <= 10 || soilRaw >= 4085) ? NAN :
                 pct(soilRaw, SOIL_DRY, SOIL_WET);
    float light = pct(lightRaw, LIGHT_DARK, LIGHT_SUN);
    bool missing = !isfinite(t) || !isfinite(h) || !isfinite(soil);
    alert = missing || (isfinite(soil) && soil < SOIL_MIN) ||
            (isfinite(t) && t > TEMP_MAX) || (isfinite(h) && h > HUM_MAX);
    String timestamp = captureTimestamp();
    String body = "{\"reading_id\":\"" + readingId() + "\",\"temperature\":" + jsonNumber(t) +
                  ",\"humidity\":" + jsonNumber(h) + ",\"soil_moisture\":" + jsonNumber(soil) +
                  ",\"battery\":null";
    if (timestamp.length()) body += ",\"timestamp\":\"" + timestamp + "\",\"timestamp_quality\":\"device\"}";
    else body += ",\"timestamp_quality\":\"unknown\"}";
    sendOrQueue(body);
    Serial.printf("[sensors] T %.1f C, H %.1f %%, soil %.1f %% raw %d, queued %u (%u RAM)\n",
                  t, h, soil, soilRaw, queueDepth, ramDepth);
    showStatus("T:" + displayNumber(t, 1) + "C H:" + displayNumber(h) + "%",
               "Soil:" + displayNumber(soil) + "% Lux:" + displayNumber(light) + "%",
               droppedSinceBoot ? "LOSS:" + String(droppedSinceBoot) + " Q:" + String(queueDepth + ramDepth) :
               ramDepth ? "RAM Q:" + String(ramDepth) :
               queueDepth ? "Saved Q:" + String(queueDepth) : "Sent / no backlog");
    if (alert) beep(150);
    if (light < 15) Serial.println("too dark for a useful camera shot");
  }

  now = millis();
  if (WiFi.status() == WL_CONNECTED && now - lastHeartbeat >= HEARTBEAT_INTERVAL_MS) {
    lastHeartbeat = now;
    // No battery measurement circuit is connected. Explicit null for unknown.
    int code = postJson("/node/heartbeat",
             "{\"source\":\"esp32\",\"battery\":null,\"wifi_strength\":" +
             String(WiFi.RSSI()) + ",\"firmware_version\":\"" + FIRMWARE + "\"}");
    Serial.printf("[heartbeat] -> %d\n", code);
  }
  replayOne();
  now = millis();

  // LED: steady = healthy, blinking = alert
  if (alert && now - lastBlink >= 400) {
    lastBlink = now;
    digitalWrite(LED_PIN, !digitalRead(LED_PIN));
  } else if (!alert) {
    digitalWrite(LED_PIN, HIGH);
  }
}
