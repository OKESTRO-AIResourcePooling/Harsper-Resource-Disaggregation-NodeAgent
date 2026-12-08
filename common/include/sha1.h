#pragma once
#include <array>
#include <cstdint>
#include <string>

// Minimal self-contained SHA-1 (RFC 3174), added so node_agent can derive a
// deterministic UUIDv5 node identity (docs/architecture/node-identity-uuid.md)
// without a new external dependency (DEC-009 precedent: prefer self-contained
// implementations over pulling in a library for a small, bounded need).
//
// NOTE: SHA-1 is not collision-resistant against a motivated attacker. It is
// used here only to derive a stable, well-distributed identifier from
// /etc/machine-id -- not for anything security-sensitive (see design doc §8).
// Do not reuse this for password hashing, signatures, or similar.
std::array<uint8_t, 20> sha1(const std::string& data);
