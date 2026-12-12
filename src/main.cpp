#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>

#include "collectives.hpp"

using namespace ar;

static void usage() {
    std::fputs(
        "usage: allreduce_sim --algo ring|halving-doubling|tree|auto --ranks N --elements N\n"
        "                     [--elem-bytes 4] [--alpha-us 5] [--gbps 100]\n"
        "                     [--straggler RANK:FACTOR] [--verify]\n"
        "       allreduce_sim --sweep [--alpha-us 5] [--gbps 100]\n",
        stderr);
}

static void print(const Result& r, bool with_verify) {
    std::printf("{\"algo\":\"%s\",\"ranks\":%d,\"elements\":%llu,\"steps\":%d,\"time_us\":%.3f,\"max_bytes_sent\":%llu",
                r.algo.c_str(), r.ranks, (unsigned long long)r.elements, r.steps, r.time_s * 1e6,
                (unsigned long long)r.max_bytes_sent);
    if (with_verify) std::printf(",\"verified\":%s", r.verified == 1 ? "true" : "false");
    std::printf("}\n");
}

int main(int argc, char** argv) {
    try {
        std::string algo = "ring";
        int ranks = 8;
        uint64_t elements = 1u << 20;
        Params p;
        bool sweep = false, check = false;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> const char* {
                if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
                return argv[++i];
            };
            if (a == "--algo") algo = next();
            else if (a == "--ranks") ranks = std::atoi(next());
            else if (a == "--elements") elements = std::strtoull(next(), nullptr, 10);
            else if (a == "--elem-bytes") p.elem_bytes = std::atoi(next());
            else if (a == "--alpha-us") p.alpha_s = std::atof(next()) * 1e-6;
            else if (a == "--gbps") p.gbps = std::atof(next());
            else if (a == "--verify") check = true;
            else if (a == "--sweep") sweep = true;
            else if (a == "--straggler") {
                std::string v = next();
                size_t c = v.find(':');
                if (c == std::string::npos) throw std::invalid_argument("--straggler wants RANK:FACTOR");
                int rk = std::atoi(v.substr(0, c).c_str());
                double f = std::atof(v.substr(c + 1).c_str());
                if (rk < 0 || f <= 0) throw std::invalid_argument("bad straggler");
                p.rank_speed.assign((size_t)rk + 1, 1.0);
                p.rank_speed[rk] = f;
            } else { usage(); return 2; }
        }
        if (ranks < 1 || elements < 1) throw std::invalid_argument("ranks and elements must be at least 1");
        if (sweep) {
            std::printf("[");
            bool first = true;
            for (int P : {2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128}) {
                for (int e = 8; e <= 30; ++e) {
                    uint64_t n = 1ull << e;
                    for (Algo a : {Algo::Ring, Algo::HalvingDoubling, Algo::Tree}) {
                        if (a == Algo::HalvingDoubling && (P & (P - 1)) != 0) continue;
                        Result r = run(a, P, n, p, false);
                        std::printf("%s{\"algo\":\"%s\",\"ranks\":%d,\"elements\":%llu,\"time_us\":%.3f}",
                                    first ? "" : ",", r.algo.c_str(), P, (unsigned long long)n, r.time_s * 1e6);
                        first = false;
                    }
                }
            }
            std::printf("]\n");
            return 0;
        }
        Algo a = algo == "auto" ? best(ranks, elements, p) : parse_algo(algo);
        if (check && elements > (1u << 22)) throw std::invalid_argument("--verify moves real data; use at most 4194304 elements");
        print(run(a, ranks, elements, p, check), check);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
