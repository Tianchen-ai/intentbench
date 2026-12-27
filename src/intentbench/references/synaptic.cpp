// One contiguous neuron strip per independent worker job.
#include <algorithm>
#include <cstring>

extern "C" void synaptic(const float *input, const float *current,
                         const float *voltage, float *events, float *last_s,
                         float *last_u, int batches, int steps, int width,
                         int tile, int threads) {
  const int strips = (width + tile - 1) / tile;
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int job = 0; job < batches * strips; ++job) {
    const int b = job / strips;
    const int col = (job % strips) * tile;
    const int start = b * width + col;
    const int live = std::min(tile, width - col);
    alignas(64) float s[4096], u[4096], fired[4096];
    std::memcpy(s, current + start, live * sizeof(float));
    std::memcpy(u, voltage + start, live * sizeof(float));
#pragma omp simd
    for (int j = 0; j < live; ++j)
      fired[j] = u[j] > 1.0f ? 1.0f : 0.0f;
    for (int step = 0; step < steps; ++step) {
      const int base = (b * steps + step) * width + col;
#pragma omp simd
      for (int j = 0; j < live; ++j) {
        s[j] = s[j] * 0.5f + input[base + j];
        u[j] = u[j] * 0.75f + s[j] - fired[j];
        fired[j] = u[j] > 1.0f ? 1.0f : 0.0f;
        events[base + j] = fired[j];
      }
    }
    std::memcpy(last_s + start, s, live * sizeof(float));
    std::memcpy(last_u + start, u, live * sizeof(float));
  }
}
