#pragma once
#include <string>

// Resolves this Node's stable identity per
// docs/architecture/node-identity-uuid.md §3.2:
//   1. `cli_override` (--node-uuid) if non-empty -- used as-is (testing / running
//      multiple node_agent instances on one host, e.g. tests/e2e/smoke_test.sh).
//   2. The persisted state file, if it already holds a UUID.
//   3. Otherwise derived deterministically (UUIDv5) from /etc/machine-id -- same
//      machine always yields the same node_uuid, no state file required to
//      survive a restart -- or a hostname+random fallback if /etc/machine-id is
//      unreadable, then persisted so the identity is stable even without it on
//      later runs.
//
// state_dir_override lets callers (tests) point at a scratch directory instead
// of the real home directory; production callers should pass "".
//
// Never returns empty: a UUID is always produced, at worst from the random
// fallback path. (A truly unresolvable identity is not modeled -- if this ever
// needs to fail closed, that is a future change, not silently returning "".)
std::string resolve_node_uuid(const std::string& cli_override, const std::string& state_dir_override = "");
