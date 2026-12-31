// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

// Test program of the FSILS device solver, see fsils_dev_test.h.
//
//   mpirun -np N fsils_dev_test [--backend host|cuda] [--only backend|solver]
//                               [--verbose] [--seed N] [--fail-rank R]
//
// Output: one line 'FAIL ...' for every check that fails ('PASS ...' too
// with --verbose), each with the rank of the process, and at the end
//   N checks passed, N failed, N not run
// --seed N runs the same checks on other random data (N = 0 is the data of
// a run without the option); the last line then names N.
// The exit status is 0 if no check failed, 1 if one did, 2 for a wrong
// command line.

#include "fsils_dev_test.h"

#include "mpi.h"

#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>

namespace fsils_dev_test {

Args args;
int rank = 0;
int size = 1;
int local_rank = 0;
int local_size = 1;

namespace {

long n_passed = 0;
long n_failed = 0;
long n_not_run = 0;

// For ended_by_terminate(): what doing() was told, the name of the last
// check, and stdout and stderr as they were when the program started.
char doing_text[700] = "";
char last_check[700] = "";
int started_stdout = -1;
int started_stderr = -1;

//---------------------
// ended_by_terminate
//---------------------
// The terminate handler of the program. Without it, an exception that
// leaves a destructor ends the program with the signal of abort() and
// nothing else: the text of the C++ library goes to stderr, which a test
// may have sent to a socket, and no line says which test it was. No memory
// is asked for here: the test in question may be the one that makes
// allocations fail.
//
void ended_by_terminate()
{
  char why[400] = "no exception is active";
  try {
    if (std::current_exception()) {
      std::rethrow_exception(std::current_exception());
    }
  } catch (const std::exception& e) {
    std::snprintf(why, sizeof(why), "%s", e.what());
  } catch (...) {
    std::snprintf(why, sizeof(why), "an exception that is no std::exception");
  }
  char line[2200];
  int n = std::snprintf(line, sizeof(line), "ERROR [rank %d] the test program is ended by std::terminate (an exception left a "
      "destructor or a function that does not throw): %s%s%s%s%s\n", rank, why, doing_text[0] != 0 ? "; it was here: " : "",
      doing_text, last_check[0] != 0 ? "; the last check before that: " : "", last_check);
  if (n >= static_cast<int>(sizeof(line))) {
    n = static_cast<int>(sizeof(line)) - 1;
    line[n - 1] = '\n';
  }
  if (started_stdout >= 0) {
    dup2(started_stdout, 1);
  }
  if (started_stderr >= 0) {
    dup2(started_stderr, 2);
  }
  for (int done = 0; n > 0 && done < n;) {
    const ssize_t w = write(1, line + done, static_cast<size_t>(n - done));
    if (w <= 0) {
      break;
    }
    done += static_cast<int>(w);
  }
  std::abort();
}

};

std::uint64_t seeded(const std::uint64_t seed)
{
  return seed + 0xD6E8FEB86659FD93ull * args.seed;
}

void doing(const std::string& what)
{
  std::snprintf(doing_text, sizeof(doing_text), "%s", what.c_str());
}

bool check(const bool ok, const std::string& name, const std::string& detail)
{
  std::snprintf(last_check, sizeof(last_check), "%s", name.c_str());
  if (ok) {
    n_passed++;
  } else {
    n_failed++;
  }
  if (!ok || args.verbose) {
    std::printf("%s [rank %d] %s%s%s\n", ok ? "PASS" : "FAIL", rank, name.c_str(), detail.empty() ? "" : ": ", detail.c_str());
    std::fflush(stdout);
  }
  return ok;
}

void not_run(const std::string& name, const std::string& why)
{
  n_not_run++;
  std::printf("NOT RUN [rank %d] %s: %s\n", rank, name.c_str(), why.c_str());
  std::fflush(stdout);
}

bool check_throws(const std::function<void()>& fn, const std::string& parts, const std::string& name)
{
  std::string text;
  try {
    fn();
    return check(false, name, "nothing was thrown");
  } catch (const std::runtime_error& e) {
    text = e.what();
  } catch (...) {
    return check(false, name, "something other than std::runtime_error was thrown");
  }
  size_t begin = 0;
  while (begin <= parts.size()) {
    size_t end = parts.find('|', begin);
    if (end == std::string::npos) {
      end = parts.size();
    }
    const std::string part = parts.substr(begin, end - begin);
    if (!part.empty() && text.find(part) == std::string::npos) {
      return check(false, name, "the error does not say '" + part + "': " + text);
    }
    begin = end + 1;
  }
  return check(true, name, text);
}

size_t bit_differences(const double* a, const double* b, const size_t n)
{
  size_t count = 0;
  for (size_t i = 0; i < n; i++) {
    if (std::memcmp(a + i, b + i, sizeof(double)) != 0) {
      count++;
    }
  }
  return count;
}

double relative_difference(const double* a, const double* b, const size_t n)
{
  double largest = 0.0;
  double difference = 0.0;
  for (size_t i = 0; i < n; i++) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      if (std::memcmp(a + i, b + i, sizeof(double)) != 0) {
        return std::numeric_limits<double>::infinity();
      }
      continue;
    }
    largest = std::max(largest, std::fabs(a[i]));
    difference = std::max(difference, std::fabs(a[i] - b[i]));
  }
  if (difference == 0.0) {
    return 0.0;
  }
  return (largest > 0.0) ? difference / largest : std::numeric_limits<double>::infinity();
}

bool check_same_bits(const double* a, const double* b, const size_t n, const std::string& name)
{
  const size_t count = bit_differences(a, b, n);
  if (count == 0) {
    return check(true, name);
  }
  char text[160];
  std::snprintf(text, sizeof(text), "%zu of %zu values differ, relative difference %.3e", count, n,
      relative_difference(a, b, n));
  return check(false, name, text);
}

bool check_close(const double* a, const double* b, const size_t n, const double tol, const std::string& name)
{
  const double difference = relative_difference(a, b, n);
  char text[160];
  std::snprintf(text, sizeof(text), "relative difference %.3e, allowed %.1e", difference, tol);
  return check(difference <= tol, name, text);
}

// splitmix64, mapped to (-1, 1)
double random_value(std::uint64_t& state)
{
  state += 0x9E3779B97F4A7C15ull;
  std::uint64_t z = state;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z = z ^ (z >> 31);
  return (static_cast<double>(z >> 11) + 0.5) / 4503599627370496.0 - 1.0;
}

};

int main(int argc, char* argv[])
{
  using namespace fsils_dev_test;

  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  started_stdout = dup(1);
  started_stderr = dup(2);
  std::set_terminate(ended_by_terminate);
  {
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    MPI_Comm_rank(node, &local_rank);
    MPI_Comm_size(node, &local_size);
    MPI_Comm_free(&node);
  }

  bool usage = false;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    const std::string value = (i + 1 < argc) ? argv[i + 1] : "";
    if (a == "--backend" && (value == "host" || value == "cuda")) {
      args.backend = value;
      i++;
    } else if (a == "--only" && (value == "backend" || value == "solver")) {
      args.backend_part = (value == "backend");
      args.solver_part = (value == "solver");
      i++;
    } else if (a == "--verbose") {
      args.verbose = true;
    } else if (a == "--seed" && !value.empty() && value.size() <= 18 && value.find_first_not_of("0123456789") == std::string::npos) {
      args.seed = std::strtoull(value.c_str(), nullptr, 10);
      i++;
    } else if (a == "--fail-rank" && !value.empty() && value.find_first_not_of("0123456789") == std::string::npos) {
      args.fail_rank = std::atoi(value.c_str());
      i++;
    } else {
      usage = true;
    }
  }
  if (usage) {
    if (rank == 0) {
      std::fprintf(stderr,
          "usage: fsils_dev_test [--backend host|cuda] [--only backend|solver] [--verbose] [--seed N] [--fail-rank R]\n");
    }
    MPI_Finalize();
    return 2;
  }

  // An exception that reaches this point is a failure of the test program
  // or of what it tests, on this process only: the others may be waiting
  // for it in an MPI call, so the run is ended.
  try {
    if (args.backend_part) {
      run_backend_tests();
    }
    if (args.solver_part) {
      run_solver_tests();
    }
  } catch (const std::exception& e) {
    std::printf("ERROR [rank %d] the test program stops: %s\n", rank, e.what());
    std::fflush(stdout);
    MPI_Abort(MPI_COMM_WORLD, 3);
  }

  long mine[3] = {n_passed, n_failed, n_not_run};
  long all[3] = {0, 0, 0};
  MPI_Allreduce(mine, all, 3, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0) {
    const std::string seedText = (args.seed == 0) ? "" : ", seed " + std::to_string(args.seed);
    std::printf("%ld checks passed, %ld failed, %ld not run (%d process%s, back end %s%s)\n", all[0], all[1], all[2], size,
        size == 1 ? "" : "es", args.backend.c_str(), seedText.c_str());
    std::fflush(stdout);
  }
  MPI_Finalize();
  return (all[1] == 0) ? 0 : 1;
}
