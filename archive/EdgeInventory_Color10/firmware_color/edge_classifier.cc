// ESP32-S3: existing main.c calls edge_classify_jpeg() with VGA JPEG frames.
// Stay with the validated 96x96 CNN operator family.
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "esp_camera.h"
#include "img_converters.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#if __has_include("tensorflow/lite/schema/schema_generated.h")
#include "tensorflow/lite/schema/schema_generated.h"
#else
#include "tensorflow/lite/micro/schema/schema_generated.h"
#endif
#include "component_model.h"
#include "component_labels.h"
#include "golden_test.h"

namespace {
constexpr int W=640,H=480,N=96;
constexpr size_t kArenaSize=163840;
constexpr float kMinimumScore=0.60f;
constexpr float kMinimumMargin=0.12f;
uint8_t *rgb=nullptr, *arena=nullptr;
tflite::MicroInterpreter *interpreter=nullptr;
TfLiteTensor *input=nullptr,*output=nullptr;
bool attempted=false,ready=false;
float elapsed(int64_t start) {return (esp_timer_get_time()-start)/1000.0f;}

bool init() {
    if (attempted) return ready;
    attempted=true;
    const tflite::Model *model=tflite::GetModel(g_component_model);
    if(model->version()!=TFLITE_SCHEMA_VERSION){printf("EDGE_ERROR schema mismatch\n");return false;}
    static tflite::MicroMutableOpResolver<5> resolver;
    if(resolver.AddConv2D()!=kTfLiteOk || resolver.AddAveragePool2D()!=kTfLiteOk ||
       resolver.AddReshape()!=kTfLiteOk || resolver.AddFullyConnected()!=kTfLiteOk ||
       resolver.AddSoftmax()!=kTfLiteOk){printf("EDGE_ERROR resolver\n");return false;}
    arena=(uint8_t*)heap_caps_aligned_alloc(16,kArenaSize,MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT);
    if (!arena) {
        arena=(uint8_t*)heap_caps_aligned_alloc(16,kArenaSize,MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
        printf("EDGE_ARENA PSRAM fallback\n");
    } else printf("EDGE_ARENA internal SRAM\n");
    rgb=(uint8_t*)heap_caps_malloc(W*H*3,MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
    if(!arena||!rgb){printf("EDGE_ERROR allocation\n");return false;}
    static tflite::MicroInterpreter instance(model,resolver,arena,kArenaSize);
    interpreter=&instance;
    if(interpreter->AllocateTensors()!=kTfLiteOk){printf("EDGE_ERROR tensor allocation\n");return false;}
    input=interpreter->input(0);output=interpreter->output(0);
    if(!input||!output||input->type!=kTfLiteInt8||output->type!=kTfLiteInt8||
       input->bytes!=N*N*3||output->bytes!=(size_t)kComponentCount||
       input->params.scale<=0||output->params.scale<=0){
        printf("EDGE_ERROR tensor contract mismatch\n");return false;
    }
    if(input->dims->size!=4||input->dims->data[0]!=1||input->dims->data[1]!=N||
       input->dims->data[2]!=N||input->dims->data[3]!=3||
       output->dims->size!=2||output->dims->data[0]!=1||output->dims->data[1]!=kComponentCount){
        printf("EDGE_ERROR unexpected tensor dimensions\n");return false;
    }
    printf("EDGE_MODEL bytes=%u classes=%d arena_used=%u\n",g_component_model_len,kComponentCount,
           (unsigned)interpreter->arena_used_bytes());
    // Golden vector verifies only the new model compute path, not camera preprocessing.
    if(sizeof(g_golden_input)!=input->bytes||sizeof(g_golden_output)!=output->bytes){
        printf("EDGE_ERROR golden size\n");return false;
    }
    memcpy(input->data.int8,g_golden_input,input->bytes);
    if(interpreter->Invoke()!=kTfLiteOk){printf("EDGE_ERROR golden invoke\n");return false;}
    int best=0,maxdiff=0;
    for(int i=0;i<kComponentCount;++i){
        int d=(int)output->data.int8[i]-(int)g_golden_output[i];if(d<0)d=-d;
        if(d>maxdiff)maxdiff=d;
        if(output->data.int8[i]>output->data.int8[best])best=i;
    }
    printf("EDGE_GOLDEN class=%s expected=%s max_int8_difference=%d %s\n",
           kComponentLabels[best],kComponentLabels[kGoldenExpectedClass],maxdiff,
           (best==kGoldenExpectedClass&&maxdiff<=2)?"PASS":"FAIL");
    if(best!=kGoldenExpectedClass||maxdiff>2)return false;
    ready=true;return true;
}
}

extern "C" void edge_classify_jpeg(uint8_t *jpeg,size_t length) {
    if(!init())return;
    int64_t total=esp_timer_get_time(),t=total;
    // Existing main.c validates VGA dimensions before calling.
    if(!fmt2rgb888(jpeg,length,PIXFORMAT_JPEG,rgb)){
        printf("EDGE_ERROR JPEG decode\n");return;
    }
    const float decode=elapsed(t);t=esp_timer_get_time();
    // Match color_features.py. Middle channel is green; R/B swap is immaterial.
    const float inv=1.0f/(255.0f*input->params.scale);
    for(int y=0;y<N;++y)for(int x=0;x<N;++x){
        unsigned s[3]={0,0,0};
        for(int dy=0;dy<5;++dy)for(int dx=0;dx<5;++dx){
            size_t i=((y*5+dy)*W+80+x*5+dx)*3;
            for(int c=0;c<3;++c)s[c]+=rgb[i+c];
        }
        const int a=s[0]/25,g=s[1]/25,b=s[2]/25;
        int hi=a>g?a:g; if(b>hi)hi=b;
        int lo=a<g?a:g; if(b<lo)lo=b;
        int chroma=2*(hi-lo); if(chroma>255)chroma=255;
        int green=128+2*g-a-b; if(green<0)green=0; if(green>255)green=255;
        const int features[3]={(int)((s[0]+s[1]+s[2])/75),chroma,green};
        for(int c=0;c<3;++c){
            int q=(int)floorf(features[c]*inv+0.5f)+input->params.zero_point;
            if(q<-128)q=-128;
            if(q>127)q=127;
            input->data.int8[(y*N+x)*3+c]=(int8_t)q;
        }
    }
    const float pre=elapsed(t);t=esp_timer_get_time();
    if(interpreter->Invoke()!=kTfLiteOk){printf("EDGE_ERROR invoke\n");return;}
    const float infer=elapsed(t);
    float top=-1,second=-1;int best=0;
    for(int i=0;i<kComponentCount;++i){
        float score=(output->data.int8[i]-output->params.zero_point)*output->params.scale;
        if(score>top){second=top;top=score;best=i;}else if(score>second)second=score;
    }
    printf("EDGE_V3\n");
    for(int i=0;i<kComponentCount;++i){
        float score=(output->data.int8[i]-output->params.zero_point)*output->params.scale;
        printf("%s: %.2f%%\n",kComponentLabels[i],100.0f*score);
    }
    if(top>=kMinimumScore&&top-second>=kMinimumMargin)printf("Prediction: %s\n",kComponentLabels[best]);
    else printf("Prediction: UNCERTAIN (%s)\n",kComponentLabels[best]);
    printf("JPEG decode: %.3f ms\nPreprocessing: %.3f ms\nCNN inference: %.3f ms\nTotal processing: %.3f ms\n",
           decode,pre,infer,elapsed(total));
}
