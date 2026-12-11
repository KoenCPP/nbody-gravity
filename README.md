# N-body gravity

A 2-D gravitational N-body simulation rendered with SFML: a heavy star with
thousands of bodies in orbit around it. Pairwise Newtonian gravity with Plummer
softening and velocity-Verlet integration. Forces come from a Barnes-Hut
quadtree, O(N log N), with the tree walk spread over all CPU cores; a direct
O(N²) sum is available for comparison. Bodies can optionally merge on contact.

## Run

```
nbody [N] [R]
```

`N` is the body count (default 1500). `R` is the merge radius; leave it out
for no merging, `R = 1` is a good start.

| Key                | Action                              |
| ------------------ | ----------------------------------- |
| Space              | pause                               |
| B                  | Barnes-Hut / direct sum             |
| T                  | one thread / all threads            |
| M                  | merging on / off                    |
| Up / Down          | G 10% larger / smaller              |
| Mouse wheel, drag  | zoom, pan                           |
| R                  | reset the camera                    |
| Esc                | quit                                |

## Build

Needs CMake and vcpkg; the `vcpkg.json` manifest pulls in SFML.

```sh
cmake -B build -DCMAKE_TOOLCHAIN_FILE=<vcpkg root>/scripts/buildsystems/vcpkg.cmake
cmake --build build --config Release
```
