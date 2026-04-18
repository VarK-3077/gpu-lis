#include "lis_cpu.h"

#include <algorithm>
#include <vector>

namespace lis {

rank_t compute_lis_seq(const val_t* input, size_t n, rank_t* dp_out) {
    if (n == 0) return 0;
    std::vector<val_t> tails;
    tails.reserve(256);
    for (size_t i = 0; i < n; ++i) {
        val_t v = input[i];
        auto it = std::lower_bound(tails.begin(), tails.end(), v);
        rank_t pos = static_cast<rank_t>(it - tails.begin());
        if (it == tails.end()) tails.push_back(v);
        else                   *it = v;
        dp_out[i] = pos + 1;
    }
    return static_cast<rank_t>(tails.size());
}

rank_t continue_lis_cpu(const val_t* act_vals, const idx_t* act_idx,
                        size_t m, rank_t round_offset, rank_t* dp_out) {
    rank_t maxr = round_offset > 0 ? round_offset - 1 : 0;
    if (m == 0) return maxr;

    // Claim: for any remaining element e, its absolute rank in the full
    // input equals its rank computed over the remaining subsequence alone,
    // shifted by (round_offset - 1). This holds because all chains ending
    // at e must lie entirely within elements still remaining (elements of
    // smaller rank were already processed and removed).
    std::vector<val_t> tails;
    tails.reserve(256);
    for (size_t i = 0; i < m; ++i) {
        val_t v = act_vals[i];
        auto it = std::lower_bound(tails.begin(), tails.end(), v);
        rank_t pos = static_cast<rank_t>(it - tails.begin());
        if (it == tails.end()) tails.push_back(v);
        else                   *it = v;
        rank_t r = pos + round_offset;  // absolute rank
        dp_out[act_idx[i]] = r;
        if (r > maxr) maxr = r;
    }
    return maxr;
}

} // namespace lis
