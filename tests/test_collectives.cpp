#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "collectives.hpp"

using namespace ar;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

static bool close(double a, double b) { return std::fabs(a - b) <= 1e-9 * std::fmax(1.0, std::fabs(b)); }

int main() {
    Params p;
    // Every schedule gives the elementwise sum on every rank, including odd rank counts and tiny inputs.
    for (int P : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16})
        for (uint64_t N : {1ull, 7ull, 100ull, 1000ull}) {
            CHECK(verify(make_schedule(Algo::Ring, P, N), P, N));
            CHECK(verify(make_schedule(Algo::Tree, P, N), P, N));
            if ((P & (P - 1)) == 0) CHECK(verify(make_schedule(Algo::HalvingDoubling, P, N), P, N));
        }

    // Halving-doubling refuses a non power of two instead of returning a wrong answer.
    bool threw = false;
    try { make_schedule(Algo::HalvingDoubling, 6, 100); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);

    // Simulated time equals the closed forms when the input divides evenly.
    const double B = p.gbps * 1e9 / 8.0;
    for (int P : {2, 4, 8, 16, 64}) {
        uint64_t N = 1ull << 24;  // divisible by P
        double n = (double)N * p.elem_bytes;
        Result r = run(Algo::Ring, P, N, p, false);
        CHECK(close(r.time_s, 2.0 * (P - 1) * (p.alpha_s + n / P / B)));
        Result h = run(Algo::HalvingDoubling, P, N, p, false);
        int lg = 0; while ((1 << lg) < P) ++lg;
        CHECK(close(h.time_s, 2.0 * lg * p.alpha_s + 2.0 * (P - 1.0) / P * n / B));
        Result t = run(Algo::Tree, P, N, p, false);
        CHECK(close(t.time_s, 2.0 * lg * (p.alpha_s + n / B)));
        CHECK(r.steps == 2 * (P - 1) && h.steps == 2 * lg && t.steps == 2 * lg);
    }

    // Ring and halving-doubling send 2(P-1)/P of the message from the busiest rank.
    {
        int P = 8; uint64_t N = 1ull << 20;
        uint64_t want = 2ull * (P - 1) * (N / P) * p.elem_bytes;
        CHECK(run(Algo::Ring, P, N, p, false).max_bytes_sent == want);
        CHECK(run(Algo::HalvingDoubling, P, N, p, false).max_bytes_sent == want);
    }

    // A slow rank limits a bandwidth-bound ring by about its factor.
    {
        int P = 8; uint64_t N = 1ull << 28;
        Params slow = p; slow.rank_speed.assign(P, 1.0); slow.rank_speed[3] = 0.25;
        double base = run(Algo::Ring, P, N, p, false).time_s;
        double hit = run(Algo::Ring, P, N, slow, false).time_s;
        CHECK(hit / base > 3.8 && hit / base < 4.05);
    }

    // Halving-doubling has the tree's step count and moves less data, so it wins on powers of two.
    // The tree is the small-message answer only when the rank count is not a power of two.
    CHECK(best(64, 16, p) == Algo::HalvingDoubling);
    CHECK(best(100, 16, p) == Algo::Tree);
    CHECK(best(100, 1ull << 28, p) == Algo::Ring);
    CHECK(best(6, 1ull << 28, p) == Algo::Ring);  // never halving-doubling for 6 ranks

    if (failures) { std::printf("%d failures\n", failures); return 1; }
    std::puts("all tests passed");
    return 0;
}
