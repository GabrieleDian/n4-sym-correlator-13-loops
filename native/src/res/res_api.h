// gpu_rewrite GR-3b: the native residue pass as seen by plrun (no Boost or nauty headers here). The modes and their
// binary protocol are harness/residue.py's: mode nullptr = the residue pairs, "walk", "survey", "index", "oracle".
// SINGLE-THREADED by contract: the context (the nonzero table, loaded lazily) and the mapped loop_<L>.idx are mutable
// globals (residue.cpp), so callers must not run res_native concurrently (GR-3b review, finding 6).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

// false, with `err` set, where production raises (the caller refuses)
bool res_native(const char *mode, int L, const std::vector<uint8_t> &in, std::vector<uint8_t> &out, std::string &err);
// the nonzero loop-(L-1) table (harness/gr3b_prep.py) and the directory of loop_<L>.idx
void res_configure(const std::string &nzprev_path, const std::string &packed_dir);
