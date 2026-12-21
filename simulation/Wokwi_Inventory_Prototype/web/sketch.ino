// ESP32-S3 inspection-controller functional simulation.
// These are recorded scores from real six-class hardware examples (NOT live CNN inference).
// The decision logic runs on the simulated MCU. No camera or OLED is simulated.
#include <Arduino.h>

constexpr int N = 6;
constexpr int NEXT_PIN = 4, RUN_PIN = 5, ACCEPT_PIN = 6, UNCERTAIN_PIN = 7;
const char *labels[N] = {"NO_BREADBOARD","EMPTY_BREADBOARD","LED_OK","POTENTIOMETER","LED","IC_CHIP"};
struct Example { const char *scene; int truth; float score[N]; bool expectedAccepted; };
const Example samples[] = {
  {"Complete LED assembly",2,{0.8,5.5,89.1,0.4,3.5,0.8},true},
  {"Potentiometer",3,{0.0,1.6,0.0,91.8,0.0,6.6},true},
  {"Loose LED",4,{23.1,14.8,8.2,1.2,42.6,9.8},false},
  {"IC chip",5,{0.0,10.6,1.9,41.8,0.0,45.7},false},
  {"Empty surface",0,{52.3,1.9,0.8,0.0,44.1,0.4},false}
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
void inspect(int index) {
  const Example &e=samples[index]; const Decision d=decide(e.score);
  digitalWrite(ACCEPT_PIN,d.accepted?HIGH:LOW);
  digitalWrite(UNCERTAIN_PIN,d.accepted?LOW:HIGH);
  Serial.printf("\n--- Sample %d/%d: %s ---\n",index+1,COUNT,e.scene);
  Serial.println("Input: recorded hardware CNN scores (replay)");
  Serial.printf("Actual scene label: %s\n",labels[e.truth]);
  for(int i=0;i<N;i++) Serial.printf("  %-18s %5.1f%%\n",labels[i],e.score[i]);
  Serial.printf("Top-1: %s | score %.1f%% | margin %.1f points\n",labels[d.best],d.score,d.margin);
  Serial.printf("Decision: %s%s%s\n",d.accepted?"":"UNCERTAIN (",labels[d.best],d.accepted?"":")");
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
