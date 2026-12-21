// Host functional check of the exact sketch's acceptance-policy code.
// Does not emulate an ESP32 or validate TFLite Micro.
#include <cassert>
#include "../web/sketch.ino"
int main() {
    for(int i=0;i<COUNT;i++) {
        auto d=decide(samples[i].score);
        assert(d.best==samples[i].truth);
        assert(d.accepted==samples[i].expectedAccepted);
    }
    const float boundary[N]={60,48,0,0,0,0};
    const float below[N]={59.9,0,0,0,0,0};
    const float ambiguous[N]={61,50,0,0,0,0};
    assert(decide(boundary).accepted);
    assert(!decide(below).accepted);
    assert(!decide(ambiguous).accepted);
    setup();
    puts("\nHOST CHECK: 5 recorded cases + 3 boundary cases PASS.");
}
