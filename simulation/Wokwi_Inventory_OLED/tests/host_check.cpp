#include <cassert>
#include "../sketch.ino"
int main(){
    setup();
    for(int i=0;i<COUNT;i++){
        inspect(i);
        auto d=decide(samples[i].score);
        assert(d.best==samples[i].truth);
        assert(d.accepted==samples[i].expectedAccepted);
        assert(oled.screen.find("REPLAY")!=std::string::npos);
        assert(oled.screen.find(displayLabels[d.best])!=std::string::npos);
        assert(oled.screen.find(d.accepted?"ACCEPTED":"UNCERTAIN")!=std::string::npos);
        char b[32];snprintf(b,sizeof(b),"%.3f",samples[i].cnnMs);
        assert(oled.screen.find(b)!=std::string::npos);
    }
    const float boundary[N]={60,48,0,0,0,0};
    const float below[N]={59.9,0,0,0,0,0};
    const float ambiguous[N]={61,50,0,0,0,0};
    assert(decide(boundary).accepted && !decide(below).accepted && !decide(ambiguous).accepted);
    puts("HOST CHECK: all five cases, OLED content, and three gate boundaries PASS.");
}
