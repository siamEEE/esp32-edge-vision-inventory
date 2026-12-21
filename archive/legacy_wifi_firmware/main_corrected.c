#include <inttypes.h>
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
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

#include "page.h"

extern void edge_classify_jpeg(
    uint8_t *jpeg, size_t length);

// ============================================
// Wi-Fi configuration
// ============================================

#define WIFI_SSID     "REPLACE_WITH_LOCAL_SETTING"
#define WIFI_PASSWORD "REPLACE_WITH_LOCAL_SETTING"

// ============================================
// Camera configuration
// ============================================

#define CAPTURE_SIZE FRAMESIZE_VGA
#define CAMERA_XCLK_HZ 15000000

static const char *TAG = "live_camera";

static SemaphoreHandle_t camera_lock;
static esp_err_t camera_result = ESP_FAIL;
static bool stream_ready = false;

// ============================================
// Camera initialization
// ============================================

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

// ============================================
// Wi-Fi connection helper
// ============================================

static void wifi_connect(void)
{
    esp_err_t err = esp_wifi_connect();

    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Wi-Fi connection request failed: %s",
                 esp_err_to_name(err));
    }
}

// ============================================
// Wi-Fi and IP event handler
// ============================================

static void wifi_event(void *arg,
                       esp_event_base_t base,
                       int32_t id,
                       void *data)
{
    if (base == WIFI_EVENT &&
        id == WIFI_EVENT_STA_START) {

        ESP_LOGI(TAG, "Connecting to Wi-Fi: %s",
                 WIFI_SSID);

        wifi_connect();
    }

    else if (base == WIFI_EVENT &&
             id == WIFI_EVENT_STA_CONNECTED) {

        ESP_LOGI(TAG, "Connected to Wi-Fi router");
        ESP_LOGI(TAG, "Waiting for DHCP IP address");
    }

    else if (base == WIFI_EVENT &&
             id == WIFI_EVENT_STA_DISCONNECTED) {

        wifi_event_sta_disconnected_t *event = data;

        ESP_LOGW(TAG,
                 "Wi-Fi disconnected, reason=%u",
                 (unsigned)event->reason);

        ESP_LOGI(TAG, "Reconnecting...");

        wifi_connect();
    }

    else if (base == IP_EVENT &&
             id == IP_EVENT_STA_GOT_IP) {

        ip_event_got_ip_t *event = data;

        ESP_LOGI(TAG, "Wi-Fi connection ready");

        ESP_LOGI(TAG, "IP address: " IPSTR,
                 IP2STR(&event->ip_info.ip));

        ESP_LOGI(TAG, "Subnet mask: " IPSTR,
                 IP2STR(&event->ip_info.netmask));

        ESP_LOGI(TAG, "Gateway: " IPSTR,
                 IP2STR(&event->ip_info.gw));

        ESP_LOGI(TAG, "================================");

        ESP_LOGI(TAG, "Camera website: http://" IPSTR "/",
                 IP2STR(&event->ip_info.ip));

        ESP_LOGI(TAG, "Live stream: http://" IPSTR ":81/stream",
                 IP2STR(&event->ip_info.ip));

        ESP_LOGI(TAG, "JPEG capture: http://" IPSTR "/capture",
                 IP2STR(&event->ip_info.ip));

        ESP_LOGI(TAG, "================================");
    }
}

// ============================================
// Wi-Fi Station initialization
// ============================================

static esp_err_t wifi_start(void)
{
    ESP_ERROR_CHECK(esp_netif_init());

    ESP_ERROR_CHECK(esp_event_loop_create_default());

    esp_netif_t *sta =
        esp_netif_create_default_wifi_sta();

    if (!sta)
        return ESP_FAIL;

    wifi_init_config_t init_cfg =
        WIFI_INIT_CONFIG_DEFAULT();

    ESP_ERROR_CHECK(esp_wifi_init(&init_cfg));

    ESP_ERROR_CHECK(
        esp_event_handler_register(
            WIFI_EVENT,
            ESP_EVENT_ANY_ID,
            wifi_event,
            NULL
        )
    );

    ESP_ERROR_CHECK(
        esp_event_handler_register(
            IP_EVENT,
            IP_EVENT_STA_GOT_IP,
            wifi_event,
            NULL
        )
    );

    ESP_ERROR_CHECK(
        esp_wifi_set_storage(WIFI_STORAGE_RAM)
    );

    wifi_config_t cfg = {
        .sta = {
            .ssid = WIFI_SSID,
            .password = WIFI_PASSWORD,
            .threshold.authmode = WIFI_AUTH_WPA2_PSK,
        },
    };

    ESP_ERROR_CHECK(
        esp_wifi_set_mode(WIFI_MODE_STA)
    );

    ESP_ERROR_CHECK(
        esp_wifi_set_config(WIFI_IF_STA, &cfg)
    );

    ESP_ERROR_CHECK(esp_wifi_start());

    // Disable Wi-Fi power saving for camera streaming.
    ESP_ERROR_CHECK(
        esp_wifi_set_ps(WIFI_PS_NONE)
    );

    return ESP_OK;
}

// ============================================
// Web interface
// ============================================

static esp_err_t index_get(httpd_req_t *req)
{
    httpd_resp_set_type(
        req, "text/html; charset=utf-8"
    );

    return httpd_resp_send(
        req, PAGE, HTTPD_RESP_USE_STRLEN
    );
}

// ============================================
// Health monitoring endpoint
// ============================================

static esp_err_t health_get(httpd_req_t *req)
{
    char msg[192];

    snprintf(
        msg,
        sizeof(msg),
        "{\"camera_ready\":%s,"
        "\"camera_error\":\"%s\","
        "\"stream_ready\":%s}",

        camera_result == ESP_OK ? "true" : "false",
        esp_err_to_name(camera_result),
        stream_ready ? "true" : "false"
    );

    httpd_resp_set_type(req, "application/json");

    httpd_resp_set_hdr(
        req, "Cache-Control", "no-store"
    );

    return httpd_resp_sendstr(req, msg);
}

// ============================================
// JPEG frame validation
// ============================================

static bool jpeg_valid(const camera_fb_t *fb)
{
    return fb &&
           fb->format == PIXFORMAT_JPEG &&
           fb->len >= 4 &&
           fb->buf[0] == 0xff &&
           fb->buf[1] == 0xd8;
}

// ============================================
// JPEG still capture and polling preview
// ============================================

static esp_err_t frame_get(httpd_req_t *req)
{
    if (camera_result != ESP_OK) {

        return httpd_resp_send_err(
            req,
            HTTPD_500_INTERNAL_SERVER_ERROR,
            "Camera initialization failed; inspect serial log"
        );
    }

    bool still =
        strncmp(req->uri, "/capture", 8) == 0;

    int64_t t0 = esp_timer_get_time();

    if (xSemaphoreTake(
            camera_lock,
            pdMS_TO_TICKS(6000)
        ) != pdTRUE) {

        return httpd_resp_send_err(
            req,
            HTTPD_500_INTERNAL_SERVER_ERROR,
            "Camera busy; stop live stream and retry"
        );
    }

    // Discard potentially stale frame for still capture.
    if (still) {

        camera_fb_t *stale = esp_camera_fb_get();

        if (stale)
            esp_camera_fb_return(stale);
    }

    camera_fb_t *fb = esp_camera_fb_get();

    int64_t t1 = esp_timer_get_time();

    if (!jpeg_valid(fb)) {

        if (fb)
            esp_camera_fb_return(fb);

        xSemaphoreGive(camera_lock);

        ESP_LOGW(TAG, "No valid JPEG frame");

        return httpd_resp_send_err(
            req,
            HTTPD_500_INTERNAL_SERVER_ERROR,
            "No valid JPEG frame"
        );
    }

    // Run the local CNN only on a valid still-capture frame.
    // Keep camera_lock held and retain ownership of fb until finished.
    if (still) {
        edge_classify_jpeg(fb->buf, fb->len);
    }

    char dim[32];
    char time[32];

    snprintf(
        dim, sizeof(dim),
        "%zux%zu", fb->width, fb->height
    );

    snprintf(
        time, sizeof(time),
        "%" PRId64, t1 - t0
    );

    httpd_resp_set_type(req, "image/jpeg");

    httpd_resp_set_hdr(
        req, "Cache-Control", "no-store"
    );

    httpd_resp_set_hdr(
        req, "X-Frame-Size", dim
    );

    httpd_resp_set_hdr(
        req, "X-Capture-Us", time
    );

    size_t bytes = fb->len;
    int64_t send_start = esp_timer_get_time();

    esp_err_t err = httpd_resp_send(
        req,
        (const char *)fb->buf,
        bytes
    );

    int64_t t2 = esp_timer_get_time();

    esp_camera_fb_return(fb);

    xSemaphoreGive(camera_lock);

    if (still) {

        ESP_LOGI(
            TAG,
            "Still %s %zu bytes | "
            "wait=%" PRId64 " us | "
            "send=%" PRId64 " us | %s",

            dim,
            bytes,
            t1 - t0,
            t2 - send_start,
            esp_err_to_name(err)
        );
    }

    return err;
}

// ============================================
// Continuous MJPEG streaming
// ============================================

static esp_err_t stream_get(httpd_req_t *req)
{
    if (camera_result != ESP_OK) {

        return httpd_resp_send_err(
            req,
            HTTPD_500_INTERNAL_SERVER_ERROR,
            "Camera initialization failed"
        );
    }

    esp_err_t err = httpd_resp_set_type(
        req,
        "multipart/x-mixed-replace; boundary=frame"
    );

    if (err != ESP_OK)
        return err;

    httpd_resp_set_hdr(
        req, "Cache-Control", "no-store"
    );

    ESP_LOGI(TAG, "MJPEG client connected");

    while (err == ESP_OK) {

        if (xSemaphoreTake(
                camera_lock,
                pdMS_TO_TICKS(6000)
            ) != pdTRUE) {

            err = ESP_FAIL;
            break;
        }

        camera_fb_t *fb = esp_camera_fb_get();

        if (!jpeg_valid(fb)) {

            if (fb)
                esp_camera_fb_return(fb);

            xSemaphoreGive(camera_lock);

            ESP_LOGW(TAG, "Invalid stream frame");

            err = ESP_FAIL;
            break;
        }

        char header[128];

        int n = snprintf(
            header,
            sizeof(header),

            "\r\n--frame\r\n"
            "Content-Type: image/jpeg\r\n"
            "Content-Length: %zu\r\n\r\n",

            fb->len
        );

        if (n < 0 || (size_t)n >= sizeof(header)) {

            err = ESP_FAIL;

        } else {

            err = httpd_resp_send_chunk(
                req, header, n
            );
        }

        if (err == ESP_OK) {

            err = httpd_resp_send_chunk(
                req,
                (const char *)fb->buf,
                fb->len
            );
        }

        esp_camera_fb_return(fb);

        xSemaphoreGive(camera_lock);

        if (err == ESP_OK) {

            vTaskDelay(pdMS_TO_TICKS(30) + 1);
        }
    }

    ESP_LOGI(
        TAG,
        "MJPEG client ended: %s",
        esp_err_to_name(err)
    );

    return err;
}

// ============================================
// HTTP server initialization
// ============================================

static esp_err_t server_start(void)
{
    httpd_handle_t control = NULL;
    httpd_handle_t stream = NULL;

    httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();

    cfg.stack_size = 8192;
    cfg.max_open_sockets = 2;
    cfg.lru_purge_enable = true;
    cfg.send_wait_timeout = 3;
    cfg.recv_wait_timeout = 3;

    // Dedicated MJPEG server on port 81
    httpd_config_t scfg = cfg;

    scfg.server_port = 81;
    scfg.ctrl_port = cfg.ctrl_port + 1;

    esp_err_t err = httpd_start(
        &stream, &scfg
    );

    if (err == ESP_OK) {

        const httpd_uri_t u = {
            .uri = "/stream",
            .method = HTTP_GET,
            .handler = stream_get
        };

        err = httpd_register_uri_handler(
            stream, &u
        );

        if (err == ESP_OK) {

            stream_ready = true;

            ESP_LOGI(
                TAG,
                "MJPEG server listening on port 81"
            );

        } else {

            httpd_stop(stream);
        }
    }

    if (!stream_ready) {

        ESP_LOGW(
            TAG,
            "Stream server unavailable: %s; "
            "use polling preview",
            esp_err_to_name(err)
        );
    }

    // Control and still-image server on port 80
    err = httpd_start(&control, &cfg);

    if (err != ESP_OK)
        return err;

    const httpd_uri_t routes[] = {

        {
            .uri = "/",
            .method = HTTP_GET,
            .handler = index_get
        },

        {
            .uri = "/health",
            .method = HTTP_GET,
            .handler = health_get
        },

        {
            .uri = "/capture",
            .method = HTTP_GET,
            .handler = frame_get
        },

        {
            .uri = "/preview",
            .method = HTTP_GET,
            .handler = frame_get
        },
    };

    for (size_t i = 0;
         i < sizeof(routes) / sizeof(routes[0]);
         i++) {

        err = httpd_register_uri_handler(
            control, &routes[i]
        );

        if (err != ESP_OK)
            return err;
    }

    ESP_LOGI(
        TAG,
        "Control server listening on port 80; "
        "/health available"
    );

    return ESP_OK;
}

// ============================================
// Application entry point
// ============================================

void app_main(void)
{
    ESP_ERROR_CHECK(nvs_flash_init());

    ESP_ERROR_CHECK(wifi_start());

    camera_lock = xSemaphoreCreateMutex();

    if (camera_lock) {

        camera_result = camera_start();

    } else {

        camera_result = ESP_ERR_NO_MEM;
    }

    if (camera_result != ESP_OK) {

        ESP_LOGE(
            TAG,
            "Camera startup failed: %s; "
            "HTTP diagnostics remain available",
            esp_err_to_name(camera_result)
        );

    } else {

        ESP_LOGI(
            TAG,
            "Camera initialized successfully"
        );
    }

    esp_err_t err = server_start();

    if (err != ESP_OK) {

        ESP_LOGE(
            TAG,
            "HTTP startup failed: %s",
            esp_err_to_name(err)
        );
    }
}
