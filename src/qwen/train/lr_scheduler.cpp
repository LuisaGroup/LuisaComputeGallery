#include "train/lr_scheduler.h"

#include <algorithm>
#include <cmath>

namespace luisa::qwen::train
{

[[nodiscard]] double compute_lr(const SchedulerConfig& cfg, double base_lr, uint64_t step) noexcept
{
    if (cfg.warmup_steps > 0 && step < cfg.warmup_steps)
    {
        return base_lr * static_cast<double>(step) / static_cast<double>(cfg.warmup_steps);
    }
    if (cfg.kind == SchedulerKind::constant) { return base_lr; }
    if (step >= cfg.total_steps) { return base_lr * cfg.min_lr_ratio; }

    const uint64_t schedule_steps = cfg.total_steps > cfg.warmup_steps ? cfg.total_steps - cfg.warmup_steps : 1u;
    const uint64_t elapsed        = step - cfg.warmup_steps;
    const double   progress       = static_cast<double>(elapsed) / static_cast<double>(std::max<uint64_t>(1u, schedule_steps));
    if (cfg.kind == SchedulerKind::linear)
    {
        return base_lr * (cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * (1.0 - progress));
    }
    constexpr double pi = 3.141592653589793238462643383279502884;
    return base_lr * (cfg.min_lr_ratio + 0.5 * (1.0 - cfg.min_lr_ratio) * (1.0 + std::cos(pi * progress)));
}

[[nodiscard]] double LrScheduler::step_next() noexcept
{
    if (_step != UINT64_MAX) { ++_step; }
    return lr();
}

} // namespace luisa::qwen::train
