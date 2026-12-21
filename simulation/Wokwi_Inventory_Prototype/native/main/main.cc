// REAL INT8 CNN invocation on the simulated ESP32-S3.
// The preprocessed golden tensor replaces the unsupported live camera.
// Golden label means the desktop TFLite top-1, NOT ground truth.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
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
constexpr size_t kArenaBytes=98304;
alignas(16) static uint8_t arena[kArenaBytes];
void fail(const char *why){printf("SIMULATION FAIL: %s\n",why);fflush(stdout);}
}

extern "C" void app_main() {
    printf("\n========================================\n");
    printf("ESP32-S3 | INT8 CNN golden-vector test\n");
    printf("Wokwi: stored tensor, no camera capture\n");
    printf("========================================\n");
    const tflite::Model *model=tflite::GetModel(g_component_model);
    if(model->version()!=TFLITE_SCHEMA_VERSION){fail("schema mismatch");return;}
    static tflite::MicroMutableOpResolver<5> resolver;
    if(resolver.AddConv2D()!=kTfLiteOk || resolver.AddAveragePool2D()!=kTfLiteOk ||
       resolver.AddReshape()!=kTfLiteOk || resolver.AddFullyConnected()!=kTfLiteOk ||
       resolver.AddSoftmax()!=kTfLiteOk){fail("operator registration");return;}
    static tflite::MicroInterpreter interpreter(model,resolver,arena,kArenaBytes);
    if(interpreter.AllocateTensors()!=kTfLiteOk){fail("tensor allocation");return;}
    TfLiteTensor *in=interpreter.input(0),*out=interpreter.output(0);
    if(!in||!out||!in->dims||!out->dims||in->type!=kTfLiteInt8||out->type!=kTfLiteInt8||
       in->dims->size!=4||in->dims->data[0]!=1||in->dims->data[1]!=96||
       in->dims->data[2]!=96||in->dims->data[3]!=1||
       out->dims->size!=2||out->dims->data[0]!=1||out->dims->data[1]!=kComponentCount||
       in->bytes!=sizeof(g_golden_input)||out->bytes!=sizeof(g_golden_output)||
       in->bytes!=9216||out->bytes!=(size_t)kComponentCount||
       kComponentCount<2||kGoldenExpectedClass<0||kGoldenExpectedClass>=kComponentCount||
       in->params.scale<=0||out->params.scale<=0){fail("tensor/golden contract");return;}
    printf("Model bytes: %u\nClasses: %d\nArena used: %u / %u bytes\n",
           (unsigned)g_component_model_len,kComponentCount,
           (unsigned)interpreter.arena_used_bytes(),(unsigned)kArenaBytes);
    printf("Input: 1 x 96 x 96 x 1 INT8\nTensor allocation: OK\n");
    printf("Input scale %.9f, zero point %d\n",in->params.scale,in->params.zero_point);
    printf("Output scale %.9f, zero point %d\n",out->params.scale,out->params.zero_point);
    printf("Executing actual CNN...\n");fflush(stdout);
    memcpy(in->data.int8,g_golden_input,in->bytes);
    if(interpreter.Invoke()!=kTfLiteOk){fail("invoke");return;}
    int best=0,maxdiff=0;float top=-1,second=-1;
    printf("\n%-25s %6s %6s %6s %9s\n","Class","MCU","PC","Diff","Score");
    for(int i=0;i<kComponentCount;i++){
        int q=out->data.int8[i],ref=g_golden_output[i],d=abs(q-ref);
        if(d>maxdiff)maxdiff=d;
        float score=(q-out->params.zero_point)*out->params.scale;
        if(score>top){second=top;top=score;best=i;}else if(score>second)second=score;
        printf("%-25s %6d %6d %6d %8.2f%%\n",kComponentLabels[i],q,ref,d,100*score);
    }
    bool same=best==kGoldenExpectedClass,numeric=maxdiff<=2,accepted=top>=.60f&&top-second>=.12f;
    printf("\nMCU top-1: %s\nDesktop reference top-1: %s\n",
           kComponentLabels[best],kComponentLabels[kGoldenExpectedClass]);
    printf("Policy: %s%s%s\n",accepted?"":"UNCERTAIN (",kComponentLabels[best],accepted?"":")");
    printf("Maximum INT8 difference: %d LSB\n",maxdiff);
    printf("Top-1 agreement: %s\n",same?"PASS":"FAIL");
    printf("Numerical agreement (<=2 LSB): %s\n",numeric?"PASS":"FAIL");
    printf("SIMULATION %s\n",same&&numeric?"PASS":"FAIL");
    printf("This verifies one compute-path vector, not physical camera accuracy or latency.\n");
    fflush(stdout);
}
