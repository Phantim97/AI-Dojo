# AI-Dojo
Using AI Examples to bolster knowledge
from beginner to advanced.

Including projects of my own to reinforce muscle memory
## Tests

Needs libtorch:

```sh
cmake -S tests -B build-tests -DCMAKE_PREFIX_PATH=/path/to/libtorch
cmake --build build-tests
ctest --test-dir build-tests --output-on-failure
```
