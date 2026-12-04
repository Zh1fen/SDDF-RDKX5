#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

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
            float weighted_score = 0.0f;
            for (int k = 0; k < prototypes; ++k) {
                weights[k] = std::exp(weights[k] - largest);
                total += weights[k];
                weighted_score += weights[k] * scores[k];
            }

            // Softmax's sum cancels in the cosine ratio. Rescale the norm floor
            // by its square to retain the original norm clamp.
            const float* matrix = gram + offset * prototypes;
            float square_norm = 0.0f;
            for (int k = 0; k < prototypes; ++k) {
                float dot = 0.0f;
                for (int l = 0; l < prototypes; ++l) {
                    dot += matrix[k * prototypes + l] * weights[l];
                }
                square_norm += dot * weights[k];
            }
            const float safe_norm = std::max(square_norm, 1e-12f * total * total);
            logits[position * classes + cls] = weighted_score / std::sqrt(safe_norm) * scale + bias;
        }
    }
}
