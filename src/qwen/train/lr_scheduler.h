#pragma once
// Qwen3.5 training -- pure host learning-rate schedules.

#include <cstdint>

#include "train/training_config.h"

namespace luisa::qwen::train
{

// Warmup follows HuggingFace get_cosine_schedule_with_warmup: while
// step < warmup_steps the multiplier is step / warmup_steps. Thus step zero
// has LR zero, and the first post-warmup step (step == warmup_steps) uses the
// un-warmed schedule at progress zero.
[[nodiscard]] double compute_lr(const SchedulerConfig& cfg, double base_lr, uint64_t step) noexcept;

class LrScheduler
{
public:
    LrScheduler() noexcept = default;
    LrScheduler(SchedulerConfig cfg, double base_lr, uint64_t initial_step = 0) noexcept
        : _cfg{ cfg }
        , _base_lr{ base_lr }
        , _step{ initial_step }
    {
    }

    [[nodiscard]] double lr() const noexcept { return compute_lr(_cfg, _base_lr, _step); }
    [[nodiscard]] double lr_at(uint64_t step) const noexcept { return compute_lr(_cfg, _base_lr, step); }
    [[nodiscard]] double step_next() noexcept;
    void                 set_step(uint64_t step) noexcept { _step = step; }

    [[nodiscard]] uint64_t               step() const noexcept { return _step; }
    [[nodiscard]] double                 base_lr() const noexcept { return _base_lr; }
    [[nodiscard]] const SchedulerConfig& config() const noexcept { return _cfg; }

private:
    SchedulerConfig _cfg{};
    double          _base_lr{ 0.0 };
    uint64_t        _step{ 0 };
};

} // namespace luisa::qwen::train
