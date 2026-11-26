#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "pico/stdlib.h"
#include "model_weights.h"

#define LINE_BUF_SIZE 128

static inline float relu(float x) {
    return (x > 0.0f) ? x : 0.0f;
}

static void dense_layer(const float* input, int input_size,
                        const float* weights, const float* biases, int output_size,
                        float* output, bool use_relu) {
    for (int o = 0; o < output_size; o++) {
        float sum = biases[o];
        for (int i = 0; i < input_size; i++) {
            sum += input[i] * weights[i * output_size + o];
        }
        output[o] = use_relu ? relu(sum) : sum;
    }
}

static void normalize_features(const float raw[NUM_FEATURES], float norm_out[NUM_FEATURES]) {
    for (int i = 0; i < NUM_FEATURES; i++) {
        norm_out[i] = (raw[i] - FEAT_MIN[i]) / FEAT_RANGE[i];
    }
}

static bool parse_csv_5(const char* line, float out[NUM_FEATURES]) {
    char copy[LINE_BUF_SIZE];
    strncpy(copy, line, sizeof(copy) - 1);
    copy[sizeof(copy) - 1] = '\0';

    char* ctx = NULL;
    char* tok = strtok_r(copy, ",", &ctx);
    for (int i = 0; i < NUM_FEATURES; i++) {
        if (!tok) {
            return false;
        }
        char* endptr = NULL;
        float val = strtof(tok, &endptr);
        if (tok == endptr) {
            return false;
        }
        out[i] = val;
        tok = strtok_r(NULL, ",", &ctx);
    }
    return true;
}

static void run_inference(const float raw[NUM_FEATURES], float* out_mae, uint32_t* out_us, bool* out_anom) {
    float x_norm[NUM_FEATURES];
    normalize_features(raw, x_norm);

    uint32_t t0 = time_us_32();

    float h1[8];
    dense_layer(x_norm, NUM_FEATURES, w_0, b_0, 8, h1, true);

    float h2[4];
    dense_layer(h1, 8, w_1, b_1, 4, h2, true);

    float h3[8];
    dense_layer(h2, 4, w_2, b_2, 8, h3, true);

    float x_hat[NUM_FEATURES];
    dense_layer(h3, 8, w_3, b_3, NUM_FEATURES, x_hat, false);

    *out_us = time_us_32() - t0;

    float mae = 0.0f;
    for (int i = 0; i < NUM_FEATURES; i++) {
        float diff = x_norm[i] - x_hat[i];
        mae += (diff < 0.0f) ? -diff : diff;
    }
    mae /= (float)NUM_FEATURES;

    *out_mae = mae;
    *out_anom = (mae > ANOMALY_THRESHOLD);
}

int main() {
    stdio_init_all();

    const uint LED_PIN = PICO_DEFAULT_LED_PIN;
    gpio_init(LED_PIN);
    gpio_set_dir(LED_PIN, GPIO_OUT);

    char line[LINE_BUF_SIZE];
    int pos = 0;
    int sample_idx = 0;

    while (true) {
        int ch = getchar_timeout_us(10000);
        if (ch == PICO_ERROR_TIMEOUT) {
            continue;
        }

        if (ch == '\r') {
            continue;
        }

        if (ch == '\n') {
            line[pos] = '\0';
            if (pos > 0) {
                float raw[NUM_FEATURES];
                if (parse_csv_5(line, raw)) {
                    float mae = 0.0f;
                    uint32_t dt_us = 0;
                    bool is_anom = false;

                    run_inference(raw, &mae, &dt_us, &is_anom);
                    gpio_put(LED_PIN, is_anom ? 1 : 0);

                    printf("RES #%d | MAE=%.5f | THR=%.5f | %lu us | %s\n",
                           sample_idx++, mae, ANOMALY_THRESHOLD,
                           (unsigned long)dt_us,
                           is_anom ? "ANOMALIE" : "NORMAL");
                } else {
                    printf("ERR_PARSE: %s\n", line);
                }
            }
            pos = 0;
        } else {
            if (pos < LINE_BUF_SIZE - 1) {
                line[pos++] = (char)ch;
            } else {
                pos = 0;
            }
        }
    }

    return 0;
}