#include <stdint.h>
#include <stddef.h>
/* Camera-only mode uses the same serial frame protocol, without an on-device model. */
void edge_classify_jpeg(uint8_t *jpeg, size_t length) {
    (void)jpeg;
    (void)length;
}
