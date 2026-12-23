#pragma once

namespace koneko {

// The threads to start with when none are asked for: the physical cores among the CPUs the process may run on, capped
// by its cgroup's CPU quota rounded up; on macOS the performance cores.
int default_threads();

} // namespace koneko
