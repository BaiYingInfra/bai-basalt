#pragma once

#include <cstdint>

namespace basalt::prefill::detail {

struct StreamEntry {
    int32_t l, e;
    const uint8_t* blob;
    int job;
    const uint8_t* pdev;
};

inline bool uses_route_snapshot(const StreamEntry& entry) {
    return entry.job < 0 && entry.pdev == nullptr;
}

// One copy stream reuses ring slots in order. A release event recorded on
// a group's last slot cannot be recorded again until that slot is issued.
// Forget the wait at the owner slot, including when a group wraps the ring.
class BatchWait {
public:
    bool needed(int slot, int event) {
        const bool wait = event >= 0 && event != previous_;
        previous_ = slot == event ? -1 : event;
        return wait;
    }

private:
    int previous_ = -1;
};

class PinnedCopyDecision {
public:
    template<class WaitForSlot, class RecordedLayer, class ReadyCounts>
    bool skip(const StreamEntry& entry, bool has_snapshot, bool slot_live,
              WaitForSlot wait_for_slot, RecordedLayer recorded_layer, ReadyCounts ready_counts) {
        if (!has_snapshot || !uses_route_snapshot(entry)) return false;
        if (layer_ != entry.l) {
            layer_ = entry.l;
            counts_ = nullptr;
        }
        // A reused slot already depends on its previous consumer. Probe its event without blocking the
        // issuer thread: a still-running consumer falls back to the copy path instead of stalling the host.
        if (!counts_ && slot_live && !wait_for_slot()) return false;
        if (!counts_ && layer_ <= recorded_layer()) counts_ = ready_counts(layer_);
        return counts_ && counts_[entry.e] == 0;
    }

private:
    int32_t layer_ = -1;
    const uint32_t* counts_ = nullptr;
};

}  // namespace basalt::prefill::detail
