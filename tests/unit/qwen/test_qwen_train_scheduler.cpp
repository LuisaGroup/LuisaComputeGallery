// Test for Qwen training LR schedulers.
// This test covers:
// - closed-form constant/linear/cosine curves including warmup and clamping
// - zero-warmup edges and stateful mid-run resume continuity

#include "ut/ut.hpp"

#include <algorithm>
#include <array>
#include <cmath>

#include "train/lr_scheduler.h"

using namespace luisa;
using namespace luisa::qwen::train;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace
{

void close(double actual, double expected)
{
    expect(std::abs(actual - expected) <= 1e-12) << actual << " != " << expected;
}

double reference_lr(SchedulerKind kind, double base, double ratio, uint64_t warmup, uint64_t total, uint64_t step)
{
    if (warmup != 0 && step < warmup)
    {
        return base * static_cast<double>(step) / static_cast<double>(warmup);
    }
    if (kind == SchedulerKind::constant) { return base; }
    if (step >= total) { return base * ratio; }
    const double p = static_cast<double>(step - warmup) /
                     static_cast<double>(std::max<uint64_t>(1, total - warmup));
    if (kind == SchedulerKind::linear) { return base * (ratio + (1.0 - ratio) * (1.0 - p)); }
    constexpr double pi = 3.141592653589793238462643383279502884;
    return base * (ratio + 0.5 * (1.0 - ratio) * (1.0 + std::cos(pi * p)));
}

} // namespace

static auto test_qwen_train_scheduler_registration = [] {
    "qwen_train_scheduler_closed_form_curves"_test = [] {
        constexpr double                  base   = 0.02;
        constexpr double                  ratio  = 0.1;
        constexpr uint64_t                warmup = 10;
        constexpr uint64_t                total  = 110;
        constexpr std::array<uint64_t, 6> steps{ 0, warmup / 2, warmup, 60, total, total + 10 };
        for (const auto kind : { SchedulerKind::constant, SchedulerKind::linear, SchedulerKind::cosine_with_warmup })
        {
            SchedulerConfig cfg{ kind, warmup, total, ratio };
            for (const uint64_t step : steps)
            {
                close(compute_lr(cfg, base, step), reference_lr(kind, base, ratio, warmup, total, step));
            }
            // Explicit anchors make accidental changes to the reference visible.
            close(compute_lr(cfg, base, 0), 0.0);
            close(compute_lr(cfg, base, warmup / 2), 0.5 * base);
            close(compute_lr(cfg, base, warmup), base);
            if (kind != SchedulerKind::constant)
            {
                close(compute_lr(cfg, base, 60), 0.55 * base);
                close(compute_lr(cfg, base, total), ratio * base);
                close(compute_lr(cfg, base, total + 10), ratio * base);
            }
        }
    };

    "qwen_train_scheduler_edge_cases"_test = [] {
        constexpr double base = 0.01;
        for (const auto kind : { SchedulerKind::linear, SchedulerKind::cosine_with_warmup })
        {
            SchedulerConfig zero_warmup{ kind, 0, 100, 0.2 };
            close(compute_lr(zero_warmup, base, 0), base);
            close(compute_lr(zero_warmup, base, 100), base * 0.2);
            SchedulerConfig warmup_covers_schedule{ kind, 100, 100, 0.2 };
            close(compute_lr(warmup_covers_schedule, base, 50), base * 0.5);
            close(compute_lr(warmup_covers_schedule, base, 100), base * 0.2);
            SchedulerConfig warmup_exceeds_schedule{ kind, 120, 100, 0.2 };
            close(compute_lr(warmup_exceeds_schedule, base, 119), base * 119.0 / 120.0);
            close(compute_lr(warmup_exceeds_schedule, base, 120), base * 0.2);
        }
        SchedulerConfig constant{ SchedulerKind::constant, 0, 0, 0.0 };
        close(compute_lr(constant, base, 0), base);
        close(compute_lr(constant, base, UINT64_MAX), base);
    };

    "qwen_train_scheduler_resume_continuity"_test = [] {
        SchedulerConfig cfg{ SchedulerKind::cosine_with_warmup, 10, 100, 0.1 };
        LrScheduler     original{ cfg, 0.01 };
        for (uint32_t i = 0; i < 37; ++i)
        {
            original.step_next();
        }
        expect(original.step() == 37);
        LrScheduler resumed{ cfg, 0.01 };
        resumed.set_step(original.step());
        close(resumed.lr(), original.lr());
        for (uint64_t step = 37; step < 110; ++step)
        {
            close(resumed.lr(), compute_lr(cfg, 0.01, step));
            close(resumed.step_next(), original.step_next());
        }
        resumed.set_step(5);
        close(resumed.lr(), resumed.lr_at(5));
        close(resumed.lr(), 0.005);
    };
    return 0;
}();

int main(int argc, char* argv[])
{
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char**>(argv)
    );
}
