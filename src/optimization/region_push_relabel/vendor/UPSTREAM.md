# RegionPushRelabel 1.08
Source: https://github.com/samehkhamis/RegionPushRelabel
Pinned revision: 7f389c028b7e9572bf57341b76db0871fb9de9a5
Sameh Khamis, 2010–2011. Original research-use terms in README.
Modified 2026-12-01: paging resources use RAII and anonymous temporary file,
checked I/O, C++17 compatibility and missing destructor cleanup.
Initial binding uses one worker to avoid propagating worker exceptions across threads.

Boost MPL/Parameter/Thread replaced with C++17 constexpr arrays, tagged templates and standard synchronization; current single-worker path unchanged in algorithm and exception behavior.
