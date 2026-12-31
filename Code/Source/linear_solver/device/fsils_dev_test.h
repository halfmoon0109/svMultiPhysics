// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

// What the parts of the test program of the FSILS device solver share:
// its options, the bookkeeping of checks, and a few helpers.
//
//   fsils_dev_test.cpp           main(): options, the two parts, the summary
//   fsils_dev_test_backend.cpp   part 1: every operation of the interface of
//                                fsils_dev.h against loops written in the
//                                test; each process for itself, no MPI
//   fsils_dev_test_solver.cpp    part 2: the solver layer against the FSILS
//                                routines it replaces, on meshes split among
//                                the processes; all processes together
//
// A check never ends the program: it is counted, and printed if it fails
// (or always, with --verbose). The exit status is 1 if any check of any
// process failed.

#ifndef FSILS_DEV_TEST_H
#define FSILS_DEV_TEST_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace fsils_dev_test {

struct Args
{
  std::string backend = "host";  // --backend host|cuda
  bool backend_part = true;      // --only backend|solver switches one of them off
  bool solver_part = true;
  bool verbose = false;          // --verbose: print the checks that pass too
  int fail_rank = -1;            // --fail-rank R: see run_solver_tests()
  std::uint64_t seed = 0;        // --seed N: other test data, see seeded()
};

extern Args args;

// Rank of this process and number of processes (MPI_COMM_WORLD).
extern int rank;
extern int size;

// The place of this process among the processes of its node that see the
// same CUDA devices (with --backend host: among all of its node) and their
// number, found as the solver layer finds them: a CUDA back end spreads
// the processes over the devices by them. Part 1 hands them to the CUDA
// back end it makes, so that a process uses the same device in both parts
// and the processes of a run do not all use device 0. node_size is the
// number of all processes of the node.
extern int local_rank;
extern int local_size;
extern int node_size;

// Finds the three numbers above. A collective routine, called once by
// main() before either part runs. It lies with part 2
// (fsils_dev_test_solver.cpp), the only part that uses the solver layer,
// because it calls the routine of the solver layer that places the
// processes of the solver; a build of part 1 alone
// (tests/fsils_dev/mutate_device_layer.py) gives an empty one, which
// leaves the numbers as they are for the one process it runs on.
void find_place();

// The seed of some test data, changed by --seed N: with N = 0 it is 'seed'
// itself, with every other N another number. What a check expects must
// not depend on the data it happens to get; running the program with other
// values of N shows where it does.
std::uint64_t seeded(const std::uint64_t seed);

// Records one check. 'name' says what is checked, 'detail' what was found
// (shown when it fails). Returns 'ok'.
bool check(const bool ok, const std::string& name, const std::string& detail = "");

// Records that a check could not be made here and why (no failure).
void not_run(const std::string& name, const std::string& why);

// Says what this process is about to do, for the line the program leaves
// behind when std::terminate ends it (an exception that left a destructor
// does that): a test that may end so names its step here first. "" takes
// the text back. The line is written to the stdout the program was started
// with, wherever a test has sent stdout and stderr at that moment.
void doing(const std::string& what);

// True if fn() throws a std::runtime_error whose text contains every
// one of the parts in 'parts' (separated by '|'); recorded as a check.
bool check_throws(const std::function<void()>& fn, const std::string& parts, const std::string& name);

// Number of entries of a and b that differ in any bit (NaN equals NaN of
// the same bits).
size_t bit_differences(const double* a, const double* b, const size_t n);

// Largest |a[i] - b[i]| divided by the largest |a[i]| (0 if all are 0;
// infinity if a value is not finite in one array only).
double relative_difference(const double* a, const double* b, const size_t n);

// Records the check 'a and b have the same bits' with the count and the
// relative difference as detail.
bool check_same_bits(const double* a, const double* b, const size_t n, const std::string& name);

// Records the check 'relative_difference(a, b) <= tol'.
bool check_close(const double* a, const double* b, const size_t n, const double tol, const std::string& name);

// Deterministic numbers in (-1, 1) from a 64-bit state (the same on every
// machine; a process may seed with its rank or with a global node number).
double random_value(std::uint64_t& state);

// Part 1 and part 2, see above.
void run_backend_tests();
void run_solver_tests();

};

#endif
