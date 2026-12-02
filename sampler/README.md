# Native sampler

Build from the project root:

```bash
cmake -S sampler -B cmake-build-m321a -DCMAKE_BUILD_TYPE=Release
cmake --build cmake-build-m321a --config Release
ctest --test-dir cmake-build-m321a --output-on-failure
```

`m321a_render` is the native renderer. The Python interface is `scripts/music_functions.py`; `sampler/scripts/render_performance.py` provides a direct command-line bridge for a performance JSON and zone manifest. The bank must contain the referenced WAV samples. Generated test fixtures are created in the build directory.
