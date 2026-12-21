#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_camera.h"
#include "esp_err.h"
#include "esp_log.h"
extern void edge_classify_jpeg(uint8_t *jpeg, size_t length);
#define CAPTURE_SIZE FRAMESIZE_VGA
#define CAMERA_XCLK_HZ 15000000
static const char *TAG = "local_usb";
static esp_err_t camera_start(void)
{
    camera_config_t cfg = {
        .pin_pwdn = -1,
        .pin_reset = -1,

        .pin_xclk = 15,
        .pin_sccb_sda = 4,
        .pin_sccb_scl = 5,

        .pin_d0 = 11,
        .pin_d1 = 9,
        .pin_d2 = 8,
        .pin_d3 = 10,
        .pin_d4 = 12,
        .pin_d5 = 18,
        .pin_d6 = 17,
        .pin_d7 = 16,

        .pin_vsync = 6,
        .pin_href = 7,
        .pin_pclk = 13,

        .xclk_freq_hz = CAMERA_XCLK_HZ,

        .ledc_timer = LEDC_TIMER_0,
        .ledc_channel = LEDC_CHANNEL_0,

        .pixel_format = PIXFORMAT_JPEG,
        .frame_size = CAPTURE_SIZE,

        .jpeg_quality = 12,
        .fb_count = 1,

        .fb_location = CAMERA_FB_IN_PSRAM,
        .grab_mode = CAMERA_GRAB_WHEN_EMPTY,
    };

    esp_err_t err = esp_camera_init(&cfg);

    if (err != ESP_OK)
        return err;

    sensor_t *sensor = esp_camera_sensor_get();

    if (sensor) {
        ESP_LOGI(TAG, "Camera PID: 0x%04x",
                 (unsigned)sensor->id.PID);

        sensor->set_vflip(sensor, 1);
    }

    // Camera warm-up and auto-exposure settling
    for (int i = 0; i < 3; ++i) {

        camera_fb_t *fb = esp_camera_fb_get();

        if (!fb) {
            ESP_LOGW(TAG,
                     "Warm-up frame %d unavailable", i);
            continue;
        }

        esp_camera_fb_return(fb);

        vTaskDelay(pdMS_TO_TICKS(100));
    }

    return ESP_OK;
}


static void local_task(void *arg)
{
    (void)arg;
    setvbuf(stdout, NULL, _IONBF, 0);
    ESP_ERROR_CHECK(camera_start());
    printf("LOCAL_READY\n");
    unsigned seq = 0;
    static const char hex[] = "0123456789abcdef";
    while (1) {
        camera_fb_t *old = esp_camera_fb_get();
        if (old) esp_camera_fb_return(old);
        camera_fb_t *fb = esp_camera_fb_get();
        if (!fb || fb->format != PIXFORMAT_JPEG ||
            fb->width != 640 || fb->height != 480 ||
            fb->len < 4 || fb->buf[0] != 0xff || fb->buf[1] != 0xd8) {
            if (fb) esp_camera_fb_return(fb);
            printf("LOCAL_ERROR invalid camera frame\n");
            vTaskDelay(pdMS_TO_TICKS(1000));
            continue;
        }
        printf("LOCAL_BEGIN %u %zu\n", ++seq, fb->len);
        edge_classify_jpeg(fb->buf, fb->len);
        for (size_t off = 0; off < fb->len; off += 128) {
            size_t n = fb->len - off;
            if (n > 128) n = 128;
            char line[257];
            for (size_t i = 0; i < n; ++i) {
                uint8_t b = fb->buf[off+i];
                line[2*i] = hex[b >> 4];
                line[2*i+1] = hex[b & 15];
            }
            line[2*n] = 0;
            printf("LOCAL_JPEG %s\n", line);
            if ((off / 128) % 8 == 7) vTaskDelay(1);
        }
        esp_camera_fb_return(fb);
        printf("LOCAL_END %u\n", seq);
        vTaskDelay(pdMS_TO_TICKS(800));
    }
}

void app_main(void)
{
    if (xTaskCreate(local_task, "local_test", 12288, NULL, 5, NULL) != pdPASS) {
        ESP_LOGE(TAG, "Cannot allocate local test task");
    }
}
