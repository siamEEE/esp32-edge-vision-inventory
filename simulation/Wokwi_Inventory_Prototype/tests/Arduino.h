#pragma once
#include <cstdio>
#include <cstdarg>
constexpr int HIGH=1, LOW=0, INPUT_PULLUP=2, OUTPUT=3;
inline void pinMode(int,int){}
inline void digitalWrite(int,int){}
inline int digitalRead(int){return HIGH;}
inline void delay(int){}
struct HostSerial {
    void begin(int){}
    void println(const char*s){puts(s);}
    void printf(const char*f,...){va_list a;va_start(a,f);vprintf(f,a);va_end(a);}
    int available(){return 0;} int read(){return -1;}
};
inline HostSerial Serial;
