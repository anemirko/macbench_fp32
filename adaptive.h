#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

struct AdaptiveConfig {
    static constexpr int capacity = 50;
    int window = capacity;
    int max_interval = 64;
    double threshold = 0.03;
    double max_step = 0.05;
    double smoothing = 0.5;
};

inline int partition_step(int n) {
    return n >= 512 ? 64 : 1;
}

inline double relative_imbalance(double cpu, double gpu) {
    return std::abs(cpu - gpu) / std::max(cpu, gpu);
}

inline double balanced_fraction(int n, int count, double cpu, double gpu) {
    double cpu_rate = count / cpu;
    double gpu_rate = (n - count) / gpu;
    return cpu_rate / (cpu_rate + gpu_rate);
}

struct Adjustment {
    int previous = 0;
    int next = 0;
    double cpu = 0;
    double gpu = 0;
    double imbalance = 0;
};

// One controller per hybrid series. Only completed timed products enter the window.
class Balancer {
    using Window = std::array<double, AdaptiveConfig::capacity>;
    AdaptiveConfig config;
    Window cpu_times{}, gpu_times{};
    int size = 0;
    int cursor = 0;
    int last_direction = 0;
    int64_t next_check;

    double median(const Window& values) const {
        Window scratch;
        std::copy_n(values.begin(), size, scratch.begin());
        auto middle = scratch.begin() + size / 2;
        std::nth_element(scratch.begin(), middle, scratch.begin() + size);
        if (size % 2) return *middle;
        return (*middle + *std::max_element(scratch.begin(), middle)) / 2;
    }

    int quantize(int n, int current, double target) const {
        int step = partition_step(n);
        int limit = static_cast<int>(std::floor(config.max_step * n));
        int low = std::max(1, current - limit);
        int high = std::min(n - 1, current + limit);
        int first = (low + step - 1) / step;
        int last = high / step;
        if (first > last) return current;
        double desired = current + config.smoothing * (target * n - current);
        int nearest = static_cast<int>(std::lround(desired / step));
        int candidate = std::clamp(nearest, first, last) * step;
        // An unaligned initial share can be closer than any permitted grid point.
        return std::abs(candidate - desired) < std::abs(current - desired) ? candidate : current;
    }

public:
    int checks = 0;

    explicit Balancer(AdaptiveConfig settings)
        : config(settings), next_check(std::min(2, settings.max_interval)) {}

    bool observe(int64_t completed, bool has_next, int n, int current,
                 double cpu, double gpu, Adjustment& change) {
        if (cpu > 0 && gpu > 0 && std::isfinite(cpu) && std::isfinite(gpu)) {
            cpu_times[cursor] = cpu;
            gpu_times[cursor] = gpu;
            cursor = (cursor + 1) % config.window;
            size = std::min(size + 1, config.window);
        }
        if (completed != next_check) return false;
        ++checks;
        if (completed < config.max_interval)
            next_check = std::min<int64_t>(completed * 2, config.max_interval);
        else
            next_check += config.max_interval;
        if (!has_next || size < 2) return false;

        double cpu_time = median(cpu_times);
        double gpu_time = median(gpu_times);
        double imbalance = relative_imbalance(cpu_time, gpu_time);
        int direction = cpu_time < gpu_time ? 1 : -1;
        double threshold = config.threshold;
        // Preserve headroom for a reversal even at high user thresholds.
        if (direction == -last_direction)
            threshold += std::min(threshold, 1.0 - threshold) * 0.5;
        if (imbalance <= threshold) return false;

        double target = balanced_fraction(n, current, cpu_time, gpu_time);
        int next = quantize(n, current, target);
        if (next == current) return false;
        change = {current, next, cpu_time, gpu_time, imbalance};
        last_direction = direction;
        size = cursor = 0;
        return true;
    }
};
