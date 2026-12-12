#pragma once
// Allreduce schedules, an alpha-beta cost model, and a data executor that
// checks every schedule produces the elementwise sum on every rank.
#include <cstdint>
#include <string>
#include <vector>

namespace ar {

struct Transfer {
    int src, dst;
    uint64_t lo, hi;  // element range [lo, hi)
    bool reduce;      // true: dst += data, false: dst = data
};
using Step = std::vector<Transfer>;  // transfers in one step run concurrently
using Schedule = std::vector<Step>;

enum class Algo { Ring, HalvingDoubling, Tree };

struct Params {
    double alpha_s = 5e-6;    // per-message latency
    double gbps = 100.0;      // per-rank egress bandwidth, gigabits per second
    int elem_bytes = 4;       // bytes per element in the model (float32)
    std::vector<double> rank_speed;  // optional per-rank bandwidth factor, default 1
};

struct Result {
    std::string algo;
    int ranks = 0;
    uint64_t elements = 0;
    int steps = 0;
    double time_s = 0;
    uint64_t max_bytes_sent = 0;  // busiest rank
    int verified = -1;            // -1 not run, 0 wrong, 1 correct
};

const char* name(Algo a);
Algo parse_algo(const std::string& s);  // throws std::invalid_argument

// Throws std::invalid_argument for halving-doubling when ranks is not a power of two.
Schedule make_schedule(Algo a, int ranks, uint64_t elements);

Result cost(const Schedule& s, Algo a, int ranks, uint64_t elements, const Params& p);

// Runs the schedule on int64 data and returns true when every rank ends with the elementwise sum.
bool verify(const Schedule& s, int ranks, uint64_t elements, uint64_t seed = 1);

// Picks the algorithm with the lowest modeled time. Skips halving-doubling for non power of two.
Algo best(int ranks, uint64_t elements, const Params& p);

Result run(Algo a, int ranks, uint64_t elements, const Params& p, bool check);

}  // namespace ar
