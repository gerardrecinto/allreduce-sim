# allreduce-sim

**Live site:** [https://gerardrecinto.github.io/allreduce-sim/](https://gerardrecinto.github.io/allreduce-sim/)

C++17 simulator for the collective that syncs gradients in distributed training. It builds ring, halving-doubling and tree allreduce schedules, prices them with an alpha-beta cost model, and runs each one on real data to prove every rank ends with the right sum. No dependencies.

## Why

The best algorithm changes with message size and rank count. Small messages are limited by the number of steps, large ones by bytes sent, and one slow rank slows a whole ring. This tool shows where those lines cross.

## Run it

```bash
git clone https://github.com/gerardrecinto/allreduce-sim && cd allreduce-sim
cmake -S . -B build && cmake --build build && ctest --test-dir build
./build/allreduce_sim --algo auto --ranks 8 --elements 1048576 --verify
```

```
{"algo":"halving-doubling","ranks":8,"elements":1048576,"steps":6,"time_us":617.203,"max_bytes_sent":7340032,"verified":true}
```

One slow rank on a bandwidth-bound ring:

```bash
./build/allreduce_sim --algo ring --ranks 8 --elements 268435456 --straggler 3:0.25
```

```
{"algo":"ring","ranks":8,"elements":268435456,"steps":14,"time_us":601365.421,"max_bytes_sent":1879048192}
```

Halving-doubling needs a power of two and says so:

```
$ ./build/allreduce_sim --algo halving-doubling --ranks 6 --elements 100
error: halving-doubling needs a power of two rank count
```

Options: `--algo ring|halving-doubling|tree|auto`, `--ranks`, `--elements`, `--elem-bytes` (default 4), `--alpha-us` (5), `--gbps` (100), `--straggler RANK:FACTOR`, `--verify`, `--sweep`.

## How it works

| Piece | File |
|---|---|
| A schedule is a list of steps, each a set of concurrent transfers (source, destination, element range, reduce or copy) | `include/collectives.hpp` |
| Ring: reduce-scatter then all-gather, 2(P-1) steps. Halving-doubling: 2 log2 P steps. Binomial tree: reduce then broadcast, any rank count | `src/collectives.cpp` |
| Cost: each step takes the slowest transfer, alpha plus bytes over that rank's egress rate | `cost()` |
| Verify: executes the schedule on int64 data and compares every rank with the elementwise sum | `verify()` |
| Sweep: 759 model runs (13 rank counts by 23 message sizes) as JSON for the site | `--sweep` |

Trade-off: the cost model counts one egress rate per rank and ignores topology, congestion and compute overlap. That keeps it exact and testable against closed forms; it will not predict a real cluster.

## Tests

`ctest` runs `tests/test_collectives.cpp`:

- every schedule gives the correct sum for 1 to 9 and 16 ranks with inputs of 1, 7, 100 and 1000 elements
- simulated time equals the closed forms for ring, halving-doubling and tree
- ring and halving-doubling send 2(P-1)/P of the message from the busiest rank
- a rank at quarter speed slows a bandwidth-bound ring by about 4x
- halving-doubling refuses 6 ranks instead of returning a wrong answer
- on powers of two halving-doubling beats the tree, which only wins on other counts

CI builds on Linux and macOS and runs the tests under ASan and UBSan.

## Not covered

No real network, no NCCL or MPI, no topology awareness (rings over a torus, trees over a switch fabric), no compute overlap, no fault handling. The schedules are the textbook ones, and the cost model is the standard alpha-beta form.

MIT licensed.
