#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {
float32x4_t exp4(float32x4_t x) {
    // Nearest power of two, then a Taylor expansion over |r| <= ln(2)/2.
    const int32x4_t exponent = vcvtnq_s32_f32(vmulq_n_f32(x, 1.4426950408889634f));
    const float32x4_t exponent_float = vcvtq_f32_s32(exponent);
    float32x4_t r = vfmsq_n_f32(x, exponent_float, 0.693145751953125f);
    r = vfmsq_n_f32(r, exponent_float, 1.428606765330187e-6f);
    float32x4_t value = vdupq_n_f32(1.0f / 5040.0f);
    value = vfmaq_f32(vdupq_n_f32(1.0f / 720.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(0.5f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f), value, r);
    value = vfmaq_f32(vdupq_n_f32(1.0f), value, r);
    const int32x4_t bits = vshlq_n_s32(vaddq_s32(exponent, vdupq_n_s32(127)), 23);
    return vmulq_f32(value, vreinterpretq_f32_s32(bits));
}

float dot10(const float* a, const float* b) {
    const float32x4_t x = vmulq_f32(vld1q_f32(a), vld1q_f32(b));
    const float32x4_t y = vfmaq_f32(x, vld1q_f32(a + 4), vld1q_f32(b + 4));
    const float32x2_t z = vmul_f32(vld1_f32(a + 8), vld1_f32(b + 8));
    return vaddvq_f32(y) + vaddv_f32(z);
}
}

extern "C" void sddf_fuse(const float* similarity, const float* context,
                          const float* gram, const uint8_t* mask, int positions,
                          int classes, float temperature, float scale, float bias,
                          float* logits) {
    constexpr int prototypes = 10;
    #pragma omp parallel for schedule(static)
    for (int position = 0; position < positions; ++position) {
        for (int cls = 0; cls < classes; ++cls) {
            const int offset = cls * prototypes;
            const float* scores = similarity + position * classes * prototypes + offset;
            float weights[prototypes];
            float largest = -std::numeric_limits<float>::infinity();
            for (int k = 0; k < prototypes; ++k) {
                weights[k] = mask[offset + k] ? (scores[k] - context[offset + k]) * temperature
                                            : -std::numeric_limits<float>::infinity();
                largest = std::max(largest, weights[k]);
            }

            float total = 0.0f;
            const float32x4_t maximum = vdupq_n_f32(largest);
            const float32x4_t minimum_exp_argument = vdupq_n_f32(-80.0f);
            for (int k = 0; k < 8; k += 4) {
                const float32x4_t delta = vsubq_f32(vld1q_f32(weights + k), maximum);
                vst1q_f32(weights + k, exp4(vmaxq_f32(delta, minimum_exp_argument)));
            }
            weights[8] = std::exp(weights[8] - largest);
            weights[9] = std::exp(weights[9] - largest);
            for (int k = 0; k < prototypes; ++k) {
                weights[k] = mask[offset + k] ? weights[k] : 0.0f;
                total += weights[k];
            }
            const float weighted_score = dot10(weights, scores);

            // Softmax's sum cancels in the cosine ratio. Rescale the norm floor
            // by its square to retain the original norm clamp.
            const float* matrix = gram + offset * prototypes;
            float square_norm = 0.0f;
            for (int k = 0; k < prototypes; ++k) {
                square_norm += dot10(matrix + k * prototypes, weights) * weights[k];
            }
            const float safe_norm = std::max(square_norm, 1e-12f * total * total);
            logits[position * classes + cls] = weighted_score / std::sqrt(safe_norm) * scale + bias;
        }
    }
}

extern "C" void sddf_gate(const float* feature, const float* saliency,
                          const float* decay, const float* weight, const float* bias,
                          int positions, int channels, float* output) {
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < positions; ++p) {
        const int offset = p * channels;
        const float32x4_t one = vdupq_n_f32(1.0f);
        const float32x4_t a = vdupq_n_f32(saliency[p]);
        const float32x4_t inverse_decay = vdupq_n_f32(1.0f / decay[p]);
        for (int c = 0; c < channels; c += 4) {
            float32x4_t logit = vfmaq_f32(vld1q_f32(bias + c), vld1q_f32(weight + c), a);
            logit = vnegq_f32(vmulq_f32(logit, inverse_decay));
            logit = vminq_f32(vmaxq_f32(logit, vdupq_n_f32(-80.0f)), vdupq_n_f32(80.0f));
            const float32x4_t gate = vaddq_f32(one, vdivq_f32(one, vaddq_f32(one, exp4(logit))));
            vst1q_f32(output + offset + c, vmulq_f32(vld1q_f32(feature + offset + c), gate));
        }
    }
}
