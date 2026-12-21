#pragma once
#include <string>
#include <cstdio>
#include "Wire.h"
constexpr int SSD1306_WHITE=1,SSD1306_SWITCHCAPVCC=2;
struct Adafruit_SSD1306 {
  std::string screen;
  Adafruit_SSD1306(int,int,TestWire*,int){}
  bool begin(int,int,bool,bool){return true;}
  void clearDisplay(){screen.clear();}
  void setTextColor(int){}
  void setTextWrap(bool){}
  void setTextSize(int){}
  void setCursor(int,int){}
  void drawFastHLine(int,int,int,int){}
  void display(){}
  void print(const char* s){screen+=s;}
  void print(int x){screen+=std::to_string(x);}
  void print(float x,int decimals){char b[64];snprintf(b,sizeof(b),"%.*f",decimals,(double)x);screen+=b;}
};
