#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "esp_camera.h"
#include "esp_err.h"
#include "esp_event.h"
#include "esp_http_server.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "nvs_flash.h"

#define AP_SSID "ESP32-Inventory"
#define AP_PASSWORD "REPLACE_WITH_LOCAL_SETTING"
// Start with QVGA. Change to FRAMESIZE_VGA and rebuild for 640x480.
#define CAPTURE_SIZE FRAMESIZE_QVGA
#define CAMERA_XCLK_HZ 15000000
static const char *TAG = "live_camera";
static SemaphoreHandle_t camera_lock;
static esp_err_t camera_result = ESP_FAIL;

// ESP-S3-EYE-compatible mapping. Compare with the working person_detection
// project's app_camera_esp.h before flashing; do not guess other board pins.
static esp_err_t camera_start(void)
{
    camera_config_t cfg = {
        .pin_pwdn = -1, .pin_reset = -1,
        .pin_xclk = 15, .pin_sccb_sda = 4, .pin_sccb_scl = 5,
        .pin_d0 = 11, .pin_d1 = 9, .pin_d2 = 8, .pin_d3 = 10,
        .pin_d4 = 12, .pin_d5 = 18, .pin_d6 = 17, .pin_d7 = 16,
        .pin_vsync = 6, .pin_href = 7, .pin_pclk = 13,
        .xclk_freq_hz = CAMERA_XCLK_HZ,
        .ledc_timer = LEDC_TIMER_0, .ledc_channel = LEDC_CHANNEL_0,
        .pixel_format = PIXFORMAT_JPEG, .frame_size = CAPTURE_SIZE,
        .jpeg_quality = 12, .fb_count = 1,
        .fb_location = CAMERA_FB_IN_PSRAM,
        .grab_mode = CAMERA_GRAB_WHEN_EMPTY,
    };
    esp_err_t err = esp_camera_init(&cfg);
    if (err != ESP_OK) return err;
    sensor_t *sensor = esp_camera_sensor_get();
    if (sensor) {
        ESP_LOGI(TAG, "Camera PID: 0x%04x", (unsigned)sensor->id.PID);
        // Same vertical orientation convention as the person-detection example.
        sensor->set_vflip(sensor, 1);
    }
    // Allow sensor auto-exposure to settle; return buffers immediately.
    for (int i = 0; i < 3; ++i) {
        camera_fb_t *fb = esp_camera_fb_get();
        if (!fb) { ESP_LOGW(TAG, "Warm-up frame %d unavailable", i); continue; }
        esp_camera_fb_return(fb);
        vTaskDelay(pdMS_TO_TICKS(100));
    }
    return ESP_OK;
}

static void wifi_event(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (id == WIFI_EVENT_AP_STACONNECTED) {
        wifi_event_ap_staconnected_t *e = data;
        ESP_LOGI(TAG, "Client joined AP (AID=%d)", e->aid);
    } else if (id == WIFI_EVENT_AP_STADISCONNECTED) {
        ESP_LOGI(TAG, "Client left AP");
    }
}

static esp_err_t wifi_start(void)
{
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_t *ap = esp_netif_create_default_wifi_ap();
    if (!ap) return ESP_FAIL;
    wifi_init_config_t init_cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&init_cfg));
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, wifi_event, NULL));
    // Keep temporary AP credentials in RAM rather than modifying saved Wi-Fi settings.
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    wifi_config_t cfg = {
        .ap = {
            .ssid = AP_SSID, .ssid_len = sizeof(AP_SSID) - 1,
            .password = [REDACTED] .channel = 1,
            .max_connection = 2, .authmode = WIFI_AUTH_WPA2_PSK,
        },
    };
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &cfg));
    ESP_ERROR_CHECK(esp_wifi_start());
    esp_netif_ip_info_t ip;
    ESP_ERROR_CHECK(esp_netif_get_ip_info(ap, &ip));
    ESP_LOGI(TAG, "Join Wi-Fi: %s (password: [REDACTED] AP_SSID, AP_PASSWORD);
    ESP_LOGI(TAG, "Open http://" IPSTR "/", IP2STR(&ip.ip));
    return ESP_OK;
}



#include "page.h"
static bool stream_ready = false;

static esp_err_t index_get(httpd_req_t *req)
{
    httpd_resp_set_type(req, "text/html; charset=utf-8");
    return httpd_resp_send(req, PAGE, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t health_get(httpd_req_t *req)
{
    char msg[192];
    snprintf(msg, sizeof(msg), "{\"camera_ready\":%s,\"camera_error\":\"%s\",\"stream_ready\":%s}",
        camera_result == ESP_OK ? "true" : "false", esp_err_to_name(camera_result), stream_ready ? "true" : "false");
    httpd_resp_set_type(req, "application/json");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    return httpd_resp_sendstr(req, msg);
}

static bool jpeg_valid(const camera_fb_t *fb)
{
    return fb && fb->format == PIXFORMAT_JPEG && fb->len >= 4 &&
           fb->buf[0] == 0xff && fb->buf[1] == 0xd8;
}

static esp_err_t frame_get(httpd_req_t *req)
{
    if (camera_result != ESP_OK) return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Camera initialization failed; inspect serial log");
    bool still = strncmp(req->uri, "/capture", 8) == 0;
    int64_t t0 = esp_timer_get_time();
    if (xSemaphoreTake(camera_lock, pdMS_TO_TICKS(6000)) != pdTRUE)
        return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Camera busy; stop live stream and retry");
    if (still) {
        camera_fb_t *stale = esp_camera_fb_get();
        if (stale) esp_camera_fb_return(stale);
    }
    camera_fb_t *fb = esp_camera_fb_get();
    int64_t t1 = esp_timer_get_time();
    if (!jpeg_valid(fb)) {
        if (fb) esp_camera_fb_return(fb);
        xSemaphoreGive(camera_lock);
        ESP_LOGW(TAG, "No valid JPEG frame");
        return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "No valid JPEG frame");
    }
    char dim[32], time[32];
    snprintf(dim,sizeof(dim),"%zux%zu",fb->width,fb->height);
    snprintf(time,sizeof(time),"%" PRId64,t1-t0);
    httpd_resp_set_type(req,"image/jpeg");
    httpd_resp_set_hdr(req,"Cache-Control","no-store");
    httpd_resp_set_hdr(req,"X-Frame-Size",dim);
    httpd_resp_set_hdr(req,"X-Capture-Us",time);
    size_t bytes=fb->len;
    esp_err_t err=httpd_resp_send(req,(const char *)fb->buf,bytes);
    int64_t t2=esp_timer_get_time();
    esp_camera_fb_return(fb);
    xSemaphoreGive(camera_lock);
    if (still) ESP_LOGI(TAG,"Still %s %zu bytes | wait=%" PRId64 " us | send=%" PRId64 " us | %s",dim,bytes,t1-t0,t2-t1,esp_err_to_name(err));
    return err;
}

static esp_err_t stream_get(httpd_req_t *req)
{
    if (camera_result != ESP_OK) return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR,"Camera initialization failed");
    esp_err_t err=httpd_resp_set_type(req,"multipart/x-mixed-replace; boundary=frame");
    if(err!=ESP_OK) return err;
    httpd_resp_set_hdr(req,"Cache-Control","no-store");
    ESP_LOGI(TAG,"MJPEG client connected");
    while (err==ESP_OK) {
        if(xSemaphoreTake(camera_lock,pdMS_TO_TICKS(6000))!=pdTRUE){err=ESP_FAIL;break;}
        camera_fb_t *fb=esp_camera_fb_get();
        if(!jpeg_valid(fb)) {
            if(fb) esp_camera_fb_return(fb);
            xSemaphoreGive(camera_lock);
            ESP_LOGW(TAG,"Invalid stream frame");err=ESP_FAIL;break;
        }
        char header[128];
        int n=snprintf(header,sizeof(header),"\r\n--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %zu\r\n\r\n",fb->len);
        if(n<0 || n>=sizeof(header)) err=ESP_FAIL;
        else err=httpd_resp_send_chunk(req,header,n);
        if(err==ESP_OK) err=httpd_resp_send_chunk(req,(const char *)fb->buf,fb->len);
        esp_camera_fb_return(fb);
        xSemaphoreGive(camera_lock);
        if(err==ESP_OK) vTaskDelay(pdMS_TO_TICKS(30)+1);
    }
    ESP_LOGI(TAG,"MJPEG client ended: %s",esp_err_to_name(err));
    return err;
}

static esp_err_t server_start(void)
{
    httpd_handle_t control=NULL, stream=NULL;
    httpd_config_t cfg=HTTPD_DEFAULT_CONFIG();
    cfg.stack_size=8192;cfg.max_open_sockets=2;cfg.lru_purge_enable=true;
    cfg.send_wait_timeout=3;cfg.recv_wait_timeout=3;
    // Start stream server first so /health has a stable stream_ready state.
    httpd_config_t scfg=cfg;scfg.server_port=81;scfg.ctrl_port=cfg.ctrl_port+1;
    esp_err_t err=httpd_start(&stream,&scfg);
    if(err==ESP_OK){
        const httpd_uri_t u={.uri="/stream",.method=HTTP_GET,.handler=stream_get};
        err=httpd_register_uri_handler(stream,&u);
        if(err==ESP_OK) {stream_ready=true;ESP_LOGI(TAG,"MJPEG server listening on port 81");}
        else httpd_stop(stream);
    }
    if(!stream_ready) ESP_LOGW(TAG,"Stream server unavailable: %s; use polling preview",esp_err_to_name(err));
    err=httpd_start(&control,&cfg);
    if(err!=ESP_OK)return err;
    const httpd_uri_t routes[]={
        {.uri="/",.method=HTTP_GET,.handler=index_get},
        {.uri="/health",.method=HTTP_GET,.handler=health_get},
        {.uri="/capture",.method=HTTP_GET,.handler=frame_get},
        {.uri="/preview",.method=HTTP_GET,.handler=frame_get},
    };
    for(size_t i=0;i<sizeof(routes)/sizeof(routes[0]);i++) {
        err=httpd_register_uri_handler(control,&routes[i]);if(err!=ESP_OK)return err;
    }
    ESP_LOGI(TAG,"Control server listening on port 80; /health available");
    return ESP_OK;
}

void app_main(void)
{
    ESP_ERROR_CHECK(nvs_flash_init());
    ESP_ERROR_CHECK(wifi_start());
    camera_lock=xSemaphoreCreateMutex();
    if(camera_lock) camera_result=camera_start();
    else camera_result=ESP_ERR_NO_MEM;
    if(camera_result!=ESP_OK) ESP_LOGE(TAG,"Camera startup failed: %s; HTTP diagnostics will remain available",esp_err_to_name(camera_result));
    else ESP_LOGI(TAG,"Camera initialized successfully");
    esp_err_t err=server_start();
    if(err!=ESP_OK) ESP_LOGE(TAG,"HTTP startup failed: %s",esp_err_to_name(err));
}
