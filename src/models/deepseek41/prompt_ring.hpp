// Host-side tags for the pinned prompt ring. Each PromptHost serves one immutable pack.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <utility>
#include <vector>

namespace basalt::models::deepseek41 {

class PromptRing {
    struct Tag {
        int layer = -1, expert = -1;
    };
    std::vector<Tag> tags_;
    std::vector<std::vector<int>> history_;

public:
    // Quantization block sizes need not align a mapped vector load. Round the
    // pitch to a sector and trade tail slots for padding within the same allocation.
    static std::pair<size_t, int> layout(size_t slot, int pieces) {
        constexpr size_t alignment = 512;
        if (!slot || pieces <= 0) return {0, 0};
        const size_t stride = (slot + alignment - 1) / alignment * alignment;
        return {stride, (int) (slot * (size_t) pieces / stride)};
    }

    void reset() {
        tags_.clear();
        history_.clear();
    }

    // Called only after the previous DMA has drained. Claim all hits before reusing any slot.
    // Early layers have the longest gap between prompts and are the first to lose file pages.
    struct Slot {
        int index;
        bool hit;
    };
    std::vector<Slot> claim(int layer, int capacity, const std::vector<int>& experts) {
        if ((int) tags_.size() != capacity) tags_.assign((size_t) capacity, {});
        if (experts.empty() || experts.size() > tags_.size()) return {};
        std::vector<Slot> slots(experts.size(), {-1, false});
        std::vector<int> free;
        for (int i = 0; i < capacity; ++i) {
            const Tag t = tags_[(size_t) i];
            if (t.layer == layer) {
                const auto it = std::find(experts.begin(), experts.end(), t.expert);
                if (it != experts.end()) {
                    slots[(size_t) (it - experts.begin())] = {i, true};
                    continue;
                }
            }
            free.push_back(i);
        }
        std::stable_sort(free.begin(), free.end(), [&](int a, int b) {
            const int x = tags_[(size_t) a].layer, y = tags_[(size_t) b].layer;
            return x < 0 ? y >= 0 : y >= 0 && x > y;
        });
        size_t next = 0;
        for (Slot& s : slots) {
            if (s.hit) continue;
            s.index = free[next++];
            tags_[(size_t) s.index] = {};   // a failed or partial read must never be a hit
        }
        return slots;
    }

    void publish(int index, int layer, int expert) { tags_[(size_t) index] = {layer, expert}; }

    // Compare this layer to its previous prompt before replacing it. A similar layer can
    // predict the next layer's frequent experts, but never decides the actual routing.
    bool observe(int layer, const std::vector<std::vector<int32_t>>& by) {
        if (layer >= (int) history_.size()) history_.resize((size_t) layer + 1);
        auto& previous = history_[(size_t) layer];
        std::vector<int> frequent;
        for (size_t e = 0; e < by.size(); ++e)
            if (by[e].size() >= 2) frequent.push_back((int) e);
        int matches = 0;
        for (int e : previous) matches += by[(size_t) e].size() >= 2;
        const bool similar = matches > 0 && 5 * matches >= 4 * (int) std::max(previous.size(), frequent.size());
        std::stable_sort(frequent.begin(), frequent.end(), [&](int a, int b) { return by[(size_t) a].size() > by[(size_t) b].size(); });
        previous = std::move(frequent);
        return similar;
    }

    template<class Resident>
    std::vector<int> predict(int layer, int limit, Resident resident) const {
        std::vector<int> ids;
        if (layer >= (int) history_.size()) return ids;
        for (int e : history_[(size_t) layer]) {
            if ((int) ids.size() >= limit) break;
            if (resident(e)) continue;
            if (std::none_of(tags_.begin(), tags_.end(), [&](Tag t) { return t.layer == layer && t.expert == e; }))
                ids.push_back(e);
        }
        return ids;
    }
};

}  // namespace basalt::models::deepseek41
