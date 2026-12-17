// Copyright 2008 Dolphin Emulator Project / 2017 Citra Emulator Project
// Licensed under GPLv2+
// Refer to the license.txt file included.

#include <algorithm>
#include <cmath>
#include <random>
#include <tuple>
#include "common/assert.h"
#include "common/logging/log.h"
#include "common/settings.h"
#include "common/trace_markers.h"
#include "core/core_timing.h"

namespace Core {

// Sort by time, unless the times are the same, in which case sort by the order added to the queue
bool Timing::Event::operator>(const Timing::Event& right) const {
    return std::tie(time, fifo_order) > std::tie(right.time, right.fifo_order);
}

bool Timing::Event::operator<(const Timing::Event& right) const {
    return std::tie(time, fifo_order) < std::tie(right.time, right.fifo_order);
}

Timing::Timing(std::size_t num_cores, u32 cpu_clock_percentage, s64 override_base_ticks) {
    // Generate non-zero base tick count to simulate time the system ran before launching the game.
    // This accounts for games that rely on the system tick to seed randomness.
    const auto base_ticks = override_base_ticks >= 0 ? override_base_ticks : GenerateBaseTicks();

    timers.resize(num_cores);
    for (std::size_t i = 0; i < num_cores; ++i) {
        timers[i] = std::make_shared<Timer>(base_ticks);
    }
    UpdateClockSpeed(cpu_clock_percentage);
    current_timer = timers[0].get();
}

s64 Timing::GenerateBaseTicks() {
    if (Settings::values.init_ticks_type.GetValue() == Settings::InitTicks::Fixed) {
        return Settings::values.init_ticks_override.GetValue();
    }
    // Bounded to 32 bits to make sure we don't generate too high of a counter and risk overflowing.
    std::mt19937 random_gen(std::random_device{}());
    return random_gen();
}

void Timing::UpdateClockSpeed(u32 cpu_clock_percentage) {
    clock_percentage = cpu_clock_percentage;
    for (auto& timer : timers) {
        timer->cpu_clock_scale = 100.0 / (clock_percentage * processor_clock_granted);
    }
}

void Timing::SetProcessorClockMultiplier(u32 multiplier) {
    processor_clock_multiplier = std::max<u32>(multiplier, 1);
    processor_clock_granted = processor_clock_multiplier;
    processor_clock_logged = processor_clock_granted;
    clock_governor = {};
    UpdateClockSpeed(clock_percentage);
}

void Timing::GovernProcessorClock(std::chrono::microseconds emulated,
                                  std::chrono::microseconds host_work,
                                  std::chrono::microseconds host_cpu, double speed_limit,
                                  bool reproducible) {
    const double asked = processor_clock_multiplier;
    double granted = processor_clock_granted;
    if (reproducible || (Common::TraceMarkers::Experiments2() &
                         Common::TraceMarkers::FixedProcessorClock)) [[unlikely]] {
        granted = asked;
        clock_governor = {};
    } else {
        // A pause or a state being loaded says nothing about what the host can do
        constexpr std::chrono::milliseconds NOT_A_MEASURE{250};
        if (emulated <= std::chrono::microseconds::zero() || host_work > NOT_A_MEASURE ||
            speed_limit <= 0.0) {
            clock_governor = {};
            return;
        }
        // Decided anew every sixth of an emulated second
        constexpr u32 STRETCH_VBLANKS = 10;
        clock_governor.emulated_us += emulated.count();
        clock_governor.work_us += host_work.count();
        clock_governor.cpu_us += host_cpu.count();
        if (++clock_governor.vblanks < STRETCH_VBLANKS) {
            return;
        }

        // The share of the stretch in which the busiest emulated core ran the title's code
        double busiest = 0.0;
        const std::size_t cores = std::min(timers.size(), clock_governor.ticks.size());
        for (std::size_t core = 0; core < cores; core++) {
            const u64 ticks = timers[core]->GetTicks();
            const u64 idle_ticks = timers[core]->GetIdleTicks();
            const u64 passed = ticks - clock_governor.ticks[core];
            const u64 idled = idle_ticks - clock_governor.idle_ticks[core];
            if (clock_governor.has_baseline && passed > 0) {
                busiest = std::max(busiest, 1.0 - static_cast<double>(idled) / passed);
            }
            clock_governor.ticks[core] = ticks;
            clock_governor.idle_ticks[core] = idle_ticks;
        }
        // The host's work for the stretch against the real time the stretch may take
        const double load = static_cast<double>(clock_governor.work_us) * speed_limit /
                            static_cast<double>(clock_governor.emulated_us);
        // The same of the time the thread itself ran, its waits left out. Not known where the
        // system does not tell (zero), which then counts as no work at all.
        const double own_load = static_cast<double>(clock_governor.cpu_us) * speed_limit /
                                static_cast<double>(clock_governor.emulated_us);
        const bool measured = clock_governor.has_baseline;
        clock_governor.vblanks = 0;
        clock_governor.emulated_us = 0;
        clock_governor.work_us = 0;
        clock_governor.cpu_us = 0;
        clock_governor.has_baseline = true;
        if (!measured) {
            return;
        }

        // Less is given only to a title that uses all it gets, where the host's work goes with
        // what is given, and then as much less as the work is too much, with a margin. More
        // is given again while the host has room, a step at a time and no further than the
        // same margin. Not all of the host's work goes with what is given, so either way it
        // ends up between the two marks, where nothing is changed.
        constexpr double TOO_MUCH = 0.93;
        constexpr double AIM = 0.85;
        constexpr double ROOM = 0.80;
        constexpr double ALL_OF_IT = 0.9;
        constexpr double STEP_UP = 1.1;
        // The least a title is given, of the Old 3DS's clock
        constexpr double LEAST = 0.4;
        const double least =
            (Common::TraceMarkers::Experiments3() & Common::TraceMarkers::ConsoleClockFloor)
                ? 1.0
                : LEAST;
        if (granted < least) {
            // The switch came on with the title below the console's clock
            granted = least;
        } else if (granted > 1.0) {
            if (load > TOO_MUCH && busiest > ALL_OF_IT) {
                granted = std::clamp(granted * AIM / load, 1.0, asked);
            } else if (load < ROOM && granted < asked) {
                granted = std::min(asked, granted * std::min(STEP_UP, AIM / std::max(load, 0.01)));
            }
        } else if (own_load > TOO_MUCH && busiest > ALL_OF_IT) {
            // At the console's own clock the thread's work alone is more than real time
            // allows: below it then, by what the thread ran and not by what it waited, which
            // less of a clock would not shorten. Only when it has been so for a while, and a
            // step at a time: a burst of the host's own work (code being recompiled as a game
            // starts) looks the same for a moment and is not shortened by it either.
            constexpr u32 FOR_A_WHILE = 3;
            constexpr double STEP_DOWN = 0.75;
            if (++clock_governor.overloaded >= FOR_A_WHILE) {
                granted = std::clamp(std::max(granted * AIM / own_load, granted * STEP_DOWN), least,
                                     granted);
            }
        } else if (granted < 1.0) {
            clock_governor.overloaded = 0;
            if (own_load < ROOM) {
                granted =
                    std::min(1.0, granted * std::min(STEP_UP, AIM / std::max(own_load, 0.01)));
            }
        } else {
            clock_governor.overloaded = 0;
            if (load < ROOM && granted < asked) {
                granted = std::min(asked, granted * std::min(STEP_UP, AIM / std::max(load, 0.01)));
            }
        }
    }
    if (granted == processor_clock_granted) {
        return;
    }
    processor_clock_granted = granted;
    UpdateClockSpeed(clock_percentage);
    // Said when it has moved by a good part, and when it is back to all that was asked for
    if (std::abs(granted - processor_clock_logged) >=
            std::min(0.25, 0.15 * processor_clock_logged) ||
        (granted == asked && processor_clock_logged != asked)) {
        processor_clock_logged = granted;
        LOG_INFO(Core_Timing,
                 "Processor clock: {:.0f} MHz of the {:.0f} MHz asked for is what the host manages",
                 268.0 * granted, 268.0 * asked);
    }
}

TimingEventType* Timing::RegisterEvent(const std::string& name, TimedCallback callback) {
    // check for existing type with same name.
    // we want event type names to remain unique so that we can use them for serialization.
    auto info = event_types.emplace(name, TimingEventType{});
    TimingEventType* event_type = &info.first->second;
    event_type->name = &info.first->first;
    if (callback != nullptr) {
        event_type->callback = callback;
    }
    return event_type;
}

void Timing::ScheduleEvent(s64 cycles_into_future, const TimingEventType* event_type,
                           std::uintptr_t user_data, std::size_t core_id, bool thread_safe_mode) {
    if (event_queue_locked) {
        return;
    }

    ASSERT(event_type != nullptr);
    Timing::Timer* timer = nullptr;
    if (core_id == std::numeric_limits<std::size_t>::max()) {
        timer = current_timer;
    } else {
        ASSERT(core_id < timers.size());
        timer = timers.at(core_id).get();
    }

    if (thread_safe_mode) {
        // Events scheduled in thread safe mode come after blocking operations with
        // unpredictable timings in the host machine, so there is no need to be cycle accurate.
        // To prevent the event from scheduling before the next advance(), we set a minimum time
        // of MAX_SLICE_LENGTH * 2 cycles into the future.
        cycles_into_future = std::max(static_cast<s64>(MAX_SLICE_LENGTH * 2), cycles_into_future);

        timer->ts_queue.Push(Event{static_cast<s64>(timer->GetTicks() + cycles_into_future), 0,
                                   user_data, event_type});
    } else {
        s64 timeout = timer->GetTicks() + cycles_into_future;
        if (current_timer == timer) {
            // If this event needs to be scheduled before the next advance(), force one early
            if (!timer->is_timer_sane)
                timer->ForceExceptionCheck(cycles_into_future);

            timer->event_queue.emplace_back(
                Event{timeout, timer->event_fifo_id++, user_data, event_type});
            std::push_heap(timer->event_queue.begin(), timer->event_queue.end(), std::greater<>());
        } else {
            timer->ts_queue.Push(Event{static_cast<s64>(timer->GetTicks() + cycles_into_future), 0,
                                       user_data, event_type});
        }
    }
}

void Timing::UnscheduleEvent(const TimingEventType* event_type, std::uintptr_t user_data) {
    if (event_queue_locked) {
        return;
    }
    for (auto timer : timers) {
        auto itr = std::remove_if(
            timer->event_queue.begin(), timer->event_queue.end(),
            [&](const Event& e) { return e.type == event_type && e.user_data == user_data; });

        // Removing random items breaks the invariant so we have to re-establish it.
        if (itr != timer->event_queue.end()) {
            timer->event_queue.erase(itr, timer->event_queue.end());
            std::make_heap(timer->event_queue.begin(), timer->event_queue.end(), std::greater<>());
        }
    }
    // TODO:remove events from ts_queue
}

void Timing::RemoveEvent(const TimingEventType* event_type) {
    if (event_queue_locked) {
        return;
    }
    for (auto timer : timers) {
        auto itr = std::remove_if(timer->event_queue.begin(), timer->event_queue.end(),
                                  [&](const Event& e) { return e.type == event_type; });

        // Removing random items breaks the invariant so we have to re-establish it.
        if (itr != timer->event_queue.end()) {
            timer->event_queue.erase(itr, timer->event_queue.end());
            std::make_heap(timer->event_queue.begin(), timer->event_queue.end(), std::greater<>());
        }
    }
    // TODO:remove events from ts_queue
}

void Timing::SetCurrentTimer(std::size_t core_id) {
    current_timer = timers[core_id].get();
}

s64 Timing::GetTicks() const {
    return current_timer->GetTicks();
}

s64 Timing::GetGlobalTicks() const {
    const auto& timer =
        std::max_element(timers.cbegin(), timers.cend(), [](const auto& a, const auto& b) {
            return a->GetTicks() < b->GetTicks();
        });
    return (*timer)->GetTicks();
}

std::chrono::microseconds Timing::GetGlobalTimeUs() const {
    return std::chrono::microseconds{GetGlobalTicks() * 1000000 / BASE_CLOCK_RATE_ARM11};
}

std::shared_ptr<Timing::Timer> Timing::GetTimer(std::size_t cpu_id) {
    return timers[cpu_id];
}

Timing::Timer::Timer(s64 base_ticks) : executed_ticks(base_ticks) {}

Timing::Timer::~Timer() {
    MoveEvents();
}

u64 Timing::Timer::GetTicks() const {
    u64 ticks = static_cast<u64>(executed_ticks);
    if (!is_timer_sane) {
        ticks += slice_length - downcount;
    }
    return ticks;
}

void Timing::Timer::AddTicks(u64 ticks) {
    if (cpu_clock_scale == 1.0) {
        downcount -= ticks;
        return;
    }
    // What is left of a tick counts with the next ones. Dropped, a loop of a few instructions
    // would take no time at all at a fast clock, and one that waits for an event would never
    // see it come.
    const double scaled = static_cast<double>(ticks) * cpu_clock_scale + tick_remainder;
    const u64 whole = static_cast<u64>(scaled);
    tick_remainder = scaled - static_cast<double>(whole);
    downcount -= whole;
}

u64 Timing::Timer::GetIdleTicks() const {
    return static_cast<u64>(idled_cycles);
}

void Timing::Timer::ForceExceptionCheck(s64 cycles) {
    cycles = std::max<s64>(0, cycles);
    if (downcount > cycles) {
        slice_length -= downcount - cycles;
        downcount = cycles;
    }
}

void Timing::Timer::MoveEvents() {
    for (Event ev; ts_queue.Pop(ev);) {
        ev.fifo_order = event_fifo_id++;
        event_queue.emplace_back(std::move(ev));
        std::push_heap(event_queue.begin(), event_queue.end(), std::greater<>());
    }
}

s64 Timing::Timer::GetMaxSliceLength() const {
    const auto& next_event = event_queue.begin();
    if (next_event != event_queue.end()) {
        ASSERT(next_event->time - executed_ticks > 0);
        return next_event->time - executed_ticks;
    }
    return MAX_SLICE_LENGTH;
}

void Timing::Timer::Advance() {
    MoveEvents();

    s64 cycles_executed = slice_length - downcount;
    idled_cycles = 0;
    executed_ticks += cycles_executed;
    slice_length = 0;
    downcount = 0;

    is_timer_sane = true;

    while (!event_queue.empty() && event_queue.front().time <= executed_ticks) {
        Event evt = std::move(event_queue.front());
        std::pop_heap(event_queue.begin(), event_queue.end(), std::greater<>());
        event_queue.pop_back();
        if (evt.type->callback != nullptr) {
            evt.type->callback(evt.user_data, static_cast<int>(executed_ticks - evt.time));
        } else {
            LOG_ERROR(Core, "Event '{}' has no callback", *evt.type->name);
        }
    }

    is_timer_sane = false;
}

void Timing::Timer::SetNextSlice(s64 max_slice_length) {
    slice_length = max_slice_length;

    // Still events left (scheduled in the future)
    if (!event_queue.empty()) {
        slice_length = static_cast<int>(
            std::min<s64>(event_queue.front().time - executed_ticks, max_slice_length));
    }

    downcount = slice_length;
}

void Timing::Timer::Idle() {
    idled_cycles += downcount;
    downcount = 0;
}

s64 Timing::Timer::GetDowncount() const {
    return downcount;
}

u64 Timing::Timer::GetInstructionTicksLeft() const {
    if (downcount <= 0) {
        return 0;
    }
    if (cpu_clock_scale == 1.0) {
        return static_cast<u64>(downcount);
    }
    // The fewest that AddTicks takes all of the downcount for (the loop: for the rounding)
    const double left = static_cast<double>(downcount) - tick_remainder;
    u64 ticks = static_cast<u64>(std::ceil(left / cpu_clock_scale));
    while (static_cast<double>(ticks) * cpu_clock_scale + tick_remainder <
           static_cast<double>(downcount)) {
        ticks++;
    }
    return ticks;
}

} // namespace Core
