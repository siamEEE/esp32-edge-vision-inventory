// ESP32-S3 inspection-controller functional simulation.
// These are recorded scores from real six-class hardware examples (NOT live CNN inference).
// The decision logic and OLED output run on the simulated MCU. No camera or CNN is simulated.
#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <string.h>

Adafruit_SSD1306 oled(128, 64, &Wire, -1);
bool oledReady = false;

constexpr int N = 6;
constexpr int NEXT_PIN = 4, RUN_PIN = 5, ACCEPT_PIN = 6, UNCERTAIN_PIN = 7;
const char *labels[N] = {"NO_BREADBOARD","EMPTY_BREADBOARD","LED_OK","POTENTIOMETER","LED","IC_CHIP"};
struct Example { const char *scene; int truth; float score[N]; bool expectedAccepted; float cnnMs; };
const Example samples[] = {
  {"Complete LED assembly",2,{0.8,5.5,89.1,0.4,3.5,0.8},true,15.964f},
  {"Potentiometer",3,{0.0,1.6,0.0,91.8,0.0,6.6},true,15.990f},
  {"Loose LED",4,{23.1,14.8,8.2,1.2,42.6,9.8},false,15.966f},
  {"IC chip",5,{0.0,10.6,1.9,41.8,0.0,45.7},false,15.963f},
  {"Empty surface",0,{52.3,1.9,0.8,0.0,44.1,0.4},false,15.971f}
};
constexpr int COUNT = sizeof(samples)/sizeof(samples[0]);
int selected = 0;
struct Decision {int best; float score; float margin; bool accepted;};
Decision decide(const float *p) {
  int best = 0; float first = -1, second = -1;
  for (int i=0;i<N;i++) {
    if(p[i]>first){second=first;first=p[i];best=i;}
    else if(p[i]>second){second=p[i];}
  }
  return {best,first,first-second,first>=60.0f && first-second>=12.0f};
}
const char *displayLabels[N] = {"Empty surface", "Empty breadboard", "LED circuit", "Potentiometer", "LED", "IC chip"};
void showOLED(int index, const Decision &d) {
  if (!oledReady) return;
  const Example &e = samples[index];
  oled.clearDisplay();
  oled.setTextColor(SSD1306_WHITE);
  oled.setTextWrap(false);
  oled.setTextSize(1);
  oled.setCursor(0,0);
  oled.print("INVENTORY / REPLAY");
  oled.drawFastHLine(0,10,128,SSD1306_WHITE);
  oled.setCursor(0,14);
  oled.print(d.accepted ? "DETECTED:" : "CANDIDATE:");
  oled.setCursor(0,24);
  oled.setTextSize(strlen(displayLabels[d.best]) <= 10 ? 2 : 1);
  oled.print(displayLabels[d.best]);
  oled.setTextSize(1);
  oled.setCursor(0,40);
  oled.print("Conf: "); oled.print(d.score,1); oled.print("%");
  oled.setCursor(0,48);
  oled.print("CNN: "); oled.print(e.cnnMs,3); oled.print(" ms");
  oled.setCursor(0,56);
  oled.print(d.accepted ? "ACCEPTED" : "UNCERTAIN");
  oled.setCursor(102,56);
  oled.print(index+1); oled.print("/"); oled.print(COUNT);
  oled.display();
}

void inspect(int index) {
  const Example &e=samples[index]; const Decision d=decide(e.score);
  showOLED(index,d);
  digitalWrite(ACCEPT_PIN,d.accepted?HIGH:LOW);
  digitalWrite(UNCERTAIN_PIN,d.accepted?LOW:HIGH);
  Serial.printf("\n--- Sample %d/%d: %s ---\n",index+1,COUNT,e.scene);
  Serial.println("Input: recorded hardware CNN scores (replay)");
  Serial.printf("Actual scene label: %s\n",labels[e.truth]);
  for(int i=0;i<N;i++) Serial.printf("  %-18s %5.1f%%\n",labels[i],e.score[i]);
  Serial.printf("Top-1: %s | score %.1f%% | margin %.1f points\n",labels[d.best],d.score,d.margin);
  Serial.printf("Decision: %s%s%s\n",d.accepted?"":"UNCERTAIN (",labels[d.best],d.accepted?"":")");
  Serial.printf("Recorded CNN latency: %.3f ms (physical ESP32-S3)\n",e.cnnMs);
  Serial.printf("Top-1 comparison: %s\n",d.best==e.truth?"MATCH":"MISMATCH");
  Serial.printf("Acceptance-policy check: %s\n",d.accepted==e.expectedAccepted?"PASS":"FAIL");
}
void runAll() {
  int pass=0,accepted=0,correct=0;
  Serial.println("\n=== RECORDED-SCORE CONTROLLER TEST ===");
  for(int i=0;i<COUNT;i++){
    inspect(i); Decision d=decide(samples[i].score);
    pass += d.accepted==samples[i].expectedAccepted;
    accepted += d.accepted; correct += d.best==samples[i].truth;
  }
  Serial.printf("\nPolicy checks: %d/%d PASS\n",pass,COUNT);
  Serial.printf("Accepted: %d | Uncertain: %d\n",accepted,COUNT-accepted);
  Serial.printf("Top-1 matches on these selected examples: %d/%d\n",correct,COUNT);
  Serial.println("Not a model accuracy benchmark; CNN scores were replayed.");
}
void menu() {
  Serial.println("\nNEXT button or n = next scene and inspect");
  Serial.println("INSPECT button or i = inspect selected scene");
  Serial.println("a = run all policy checks");
}
void setup() {
  Serial.begin(115200);
  Wire.begin(8,9);
  oledReady = oled.begin(SSD1306_SWITCHCAPVCC, 0x3C, true, false);
  if (!oledReady) Serial.println("OLED allocation failed; serial output still available.");
  pinMode(NEXT_PIN,INPUT_PULLUP);pinMode(RUN_PIN,INPUT_PULLUP);
  pinMode(ACCEPT_PIN,OUTPUT);pinMode(UNCERTAIN_PIN,OUTPUT);
  delay(500);
  Serial.println("ESP32-S3 | Visual inventory verification");
  Serial.println("Wokwi functional prototype: recorded-output replay");
  Serial.println("Gate: score >= 60%, top-two margin >= 12 percentage points");
  runAll(); inspect(selected); menu();
}
void loop() {
  static bool prevNext=HIGH,prevRun=HIGH;
  bool next=digitalRead(NEXT_PIN),run=digitalRead(RUN_PIN);
  if(prevNext==HIGH && next==LOW){selected=(selected+1)%COUNT;inspect(selected);}
  if(prevRun==HIGH && run==LOW)inspect(selected);
  prevNext=next;prevRun=run;
  while(Serial.available()){
    int c=Serial.read();
    if(c=='n'||c=='N'){selected=(selected+1)%COUNT;inspect(selected);}
    if(c=='i'||c=='I')inspect(selected);
    if(c=='a'||c=='A')runAll();
  }
  delay(30);
}
