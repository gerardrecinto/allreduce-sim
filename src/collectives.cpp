#include "collectives.hpp"

#include <algorithm>
#include <stdexcept>

namespace ar {

const char* name(Algo a) {
    switch (a) {
        case Algo::Ring: return "ring";
        case Algo::HalvingDoubling: return "halving-doubling";
        case Algo::Tree: return "tree";
    }
    return "?";
}

Algo parse_algo(const std::string& s) {
    if (s == "ring") return Algo::Ring;
    if (s == "halving-doubling") return Algo::HalvingDoubling;
    if (s == "tree") return Algo::Tree;
    throw std::invalid_argument("algo must be ring, halving-doubling, tree or auto");
}

static bool pow2(int n) { return n > 0 && (n & (n - 1)) == 0; }

static Schedule ring(int P, uint64_t N) {
    Schedule out;
    if (P < 2) return out;
    auto lo = [&](int c) { return (uint64_t)c * N / P; };
    auto mod = [&](int x) { return ((x % P) + P) % P; };
    for (int phase = 0; phase < 2; ++phase) {
        for (int s = 0; s < P - 1; ++s) {
            Step st;
            for (int r = 0; r < P; ++r) {
                int c = phase == 0 ? mod(r - s) : mod(r + 1 - s);
                st.push_back({r, (r + 1) % P, lo(c), lo(c + 1), phase == 0});
            }
            out.push_back(std::move(st));
        }
    }
    return out;
}

static Schedule halving_doubling(int P, uint64_t N) {
    if (!pow2(P)) throw std::invalid_argument("halving-doubling needs a power of two rank count");
    Schedule out;
    std::vector<uint64_t> lo(P, 0), hi(P, N);
    for (int d = P / 2; d >= 1; d /= 2) {
        Step st;
        std::vector<uint64_t> nlo = lo, nhi = hi;
        for (int r = 0; r < P; ++r) {
            int q = r ^ d;
            uint64_t mid = lo[r] + (hi[r] - lo[r]) / 2;
            if ((r & d) == 0) { st.push_back({r, q, mid, hi[r], true}); nhi[r] = mid; }
            else { st.push_back({r, q, lo[r], mid, true}); nlo[r] = mid; }
        }
        lo = nlo; hi = nhi;
        out.push_back(std::move(st));
    }
    for (int d = 1; d < P; d *= 2) {
        Step st;
        std::vector<uint64_t> nlo = lo, nhi = hi;
        for (int r = 0; r < P; ++r) {
            int q = r ^ d;
            st.push_back({r, q, lo[r], hi[r], false});
            nlo[r] = std::min(lo[r], lo[q]);
            nhi[r] = std::max(hi[r], hi[q]);
        }
        lo = nlo; hi = nhi;
        out.push_back(std::move(st));
    }
    return out;
}

static Schedule tree(int P, uint64_t N) {
    Schedule out;
    if (P < 2) return out;
    for (int d = 1; d < P; d *= 2) {
        Step st;
        for (int r = 0; r < P; ++r)
            if (r % (2 * d) == d) st.push_back({r, r - d, 0, N, true});
        out.push_back(std::move(st));
    }
    int top = 1;
    while (top < P) top *= 2;
    for (int d = top / 2; d >= 1; d /= 2) {
        Step st;
        for (int r = 0; r < P; ++r)
            if (r % (2 * d) == 0 && r + d < P) st.push_back({r, r + d, 0, N, false});
        out.push_back(std::move(st));
    }
    return out;
}

Schedule make_schedule(Algo a, int P, uint64_t N) {
    if (P < 1) throw std::invalid_argument("ranks must be at least 1");
    switch (a) {
        case Algo::Ring: return ring(P, N);
        case Algo::HalvingDoubling: return halving_doubling(P, N);
        case Algo::Tree: return tree(P, N);
    }
    throw std::invalid_argument("bad algo");
}

Result cost(const Schedule& s, Algo a, int P, uint64_t N, const Params& p) {
    Result r;
    r.algo = name(a); r.ranks = P; r.elements = N; r.steps = (int)s.size();
    std::vector<uint64_t> sent(P, 0);
    for (const Step& st : s) {
        double worst = 0;
        for (const Transfer& t : st) {
            uint64_t bytes = (t.hi - t.lo) * (uint64_t)p.elem_bytes;
            double speed = (size_t)t.src < p.rank_speed.size() ? p.rank_speed[t.src] : 1.0;
            double bw = p.gbps * 1e9 / 8.0 * speed;
            worst = std::max(worst, p.alpha_s + (double)bytes / bw);
            sent[t.src] += bytes;
        }
        r.time_s += worst;
    }
    for (uint64_t b : sent) r.max_bytes_sent = std::max(r.max_bytes_sent, b);
    return r;
}

bool verify(const Schedule& s, int P, uint64_t N, uint64_t seed) {
    std::vector<std::vector<int64_t>> d(P, std::vector<int64_t>(N));
    std::vector<int64_t> want(N, 0);
    for (int r = 0; r < P; ++r)
        for (uint64_t i = 0; i < N; ++i) {
            d[r][i] = (int64_t)((seed * 1315423911u + (uint64_t)r * 2654435761u + i * 40503u) % 1000) - 500;
            want[i] += d[r][i];
        }
    for (const Step& st : s) {
        std::vector<std::vector<int64_t>> payload;  // read every send before any write lands
        payload.reserve(st.size());
        for (const Transfer& t : st) payload.emplace_back(d[t.src].begin() + t.lo, d[t.src].begin() + t.hi);
        for (size_t k = 0; k < st.size(); ++k) {
            const Transfer& t = st[k];
            for (uint64_t i = t.lo; i < t.hi; ++i) {
                int64_t v = payload[k][i - t.lo];
                d[t.dst][i] = t.reduce ? d[t.dst][i] + v : v;
            }
        }
    }
    for (int r = 0; r < P; ++r)
        if (d[r] != want) return false;
    return true;
}

Result run(Algo a, int P, uint64_t N, const Params& p, bool check) {
    Schedule s = make_schedule(a, P, N);
    Result r = cost(s, a, P, N, p);
    if (check) r.verified = verify(s, P, N) ? 1 : 0;
    return r;
}

Algo best(int P, uint64_t N, const Params& p) {
    Algo pick = Algo::Ring;
    double t = cost(make_schedule(Algo::Ring, P, N), Algo::Ring, P, N, p).time_s;
    for (Algo a : {Algo::Tree, Algo::HalvingDoubling}) {
        if (a == Algo::HalvingDoubling && !pow2(P)) continue;
        double x = cost(make_schedule(a, P, N), a, P, N, p).time_s;
        if (x < t) { t = x; pick = a; }
    }
    return pick;
}

}  // namespace ar
