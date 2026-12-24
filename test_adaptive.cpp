#include "adaptive.h"
#include <cassert>
#include <iostream>
#include <vector>

static void schedule(int interval, int iterations, const std::vector<int>& expected) {
    AdaptiveConfig config;
    config.max_interval = interval;
    Balancer controller(config);
    Adjustment change;
    std::vector<int> checks;
    for (int i = 1; i <= iterations; ++i) {
        int before = controller.checks;
        assert(!controller.observe(i, i < iterations, 8192, 2048, 1, 1, change));
        if (before != controller.checks) checks.push_back(i);
    }
    assert(checks == expected);
}

int main() {
    schedule(64, 192, {2, 4, 8, 16, 32, 64, 128, 192});
    schedule(5, 15, {2, 4, 5, 10, 15});
    schedule(1, 4, {1, 2, 3, 4});

    // Unequal work at equal completion times is already balanced.
    assert(balanced_fraction(8192, 2048, 1, 1) == 0.25);
    AdaptiveConfig config;
    config.max_interval = 1;
    Balancer controller(config);
    Adjustment change;
    assert(!controller.observe(1, true, 8192, 2048, 1, 0, change));
    assert(!controller.observe(2, true, 8192, 2048, NAN, 2, change));
    assert(!controller.observe(3, true, 8192, 2048, 1, 4, change));
    assert(controller.observe(4, true, 8192, 2048, 1, 4, change));
    assert(change.previous == 2048 && change.next == 2432);
    assert(change.next % 64 == 0 && change.imbalance == 0.75);

    // A slowdown reverses the adjustment after two fresh samples.
    assert(!controller.observe(5, true, 8192, 2432, 4, 1, change));
    assert(controller.observe(6, true, 8192, 2432, 4, 1, change));
    assert(change.next == 2048 && change.cpu == 4 && change.gpu == 1);
    assert(!controller.observe(7, true, 8192, 2048, 0.96, 1, change));
    assert(!controller.observe(8, true, 8192, 2048, 0.96, 1, change));

    // At two valid observations the median of each pair controls the split.
    Balancer early(config);
    assert(!early.observe(1, true, 8192, 4096, 0.9, 1, change));
    assert(!early.observe(2, true, 8192, 4096, 1.1, 1, change));
    for (int i = 3; i <= 100; ++i)
        assert(!early.observe(i, true, 8192, 4096, i % 2 ? 1.02 : 0.98, 1, change));

    config.window = 3;
    Balancer noisy(config);
    for (int i = 1; i <= 8; ++i)
        assert(!noisy.observe(i, true, 8192, 4096, i == 3 ? 100 : 1, 1, change));
    assert(!noisy.observe(9, true, 8192, 4096, 2, 1, change));
    assert(noisy.observe(10, true, 8192, 4096, 2, 1, change));
    assert(change.next == 3712);

    // A full step smaller than one tile cannot move an aligned partition.
    Balancer quantized(config);
    for (int i = 1; i <= 4; ++i)
        assert(!quantized.observe(i, true, 1024, 512, 1, 5, change));

    config.smoothing = 0.5;
    config.max_step = 1;
    Balancer smoothed(config);
    assert(!smoothed.observe(1, true, 400, 100, 1, 3, change));
    assert(smoothed.observe(2, true, 400, 100, 1, 3, change));
    assert(change.next == 150);
    assert(!smoothed.observe(3, true, 400, 150, 3, 1, change));
    assert(!smoothed.observe(4, false, 400, 150, 3, 1, change));

    // Simulate a long run with uneven, changing rates on an odd dimension.
    Balancer varying(config);
    int count = 17;
    for (int i = 1; i <= 200; ++i) {
        double cpu = count / (i < 100 ? 100.0 : 400.0);
        double gpu = (8193 - count) / 300.0;
        if (varying.observe(i, true, 8193, count, cpu, gpu, change)) {
            count = change.next;
            assert(count > 0 && count < 8193 && count % 64 == 0);
        }
        if (i == 99) assert(std::abs(count - 2048) <= 128);
    }
    assert(std::abs(count - 4682) <= 128);
    std::cout << "Adaptive controller tests passed\n";
}
